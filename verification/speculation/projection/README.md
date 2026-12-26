# 投机验证 Q8 投影 L2 预取候选（`MOE_TURBO_VERIFY_Q8=1`）

## 1. 真实目标与不重复边界

`profile12-code-decode.json`（337 输出，4,582 ms，104 轮验证）中 prefill_q8 小行投影为：

| 路径 | 调用数 | 累计 ms | 轮数/分布 |
| --- | ---: | ---: | --- |
| `q8p_multi_tc_kernel<1,1,2,1>`（4..8 行） | 8,520 | 419.85 | 71 轮 × 120 次：每层 1 次注意力投影 + 1 次 `wo` + 1 次 `sh_down` |
| `q8p_multi_gemv_kernel<3>`（3 行） | 2,880 | 107.51 | 18 轮 × 160 次：每层再加 1 次共享专家 gate/up |
| `q8p_multi_gemv_kernel<2>`（2 行） | 1,920 | 71.70 | 12 轮 × 160 次 |
| `q8p_multi_gemv_kernel<1>`（1 行） | 160 | 5.93 | 1 轮 × 160 次 |
| `q8p_multi_tc_kernel<2,1,2,1>`（9..16 行） | 240 | 13.57 | 2 轮 × 120 次 |
| `q8p_swiglu_q8_1_tc_kernel<1,1>/<2,1>` | 2,920 | 33.56 | 40 层/轮共享专家融合投影 |

按 Qwen4-35B-A3B 形状（`n_embd=2048`，GDN `wqkv_gate 12288+beta_alpha 64`，QSA
`wq/idx 8192+512×3+128`，`wo 2048×4096`，共享专家 `512×2048` 双门 + `2048×512`），
每轮 Q8 权重读取合计 **1,511.0 MB**：

- 注意力投影 1,020.8 MB（67.6%）：30×GDN 26.879 MB + 10×QSA 21.447 MB；
- `wo` 356.5 MB（23.6%）；共享专家 gate+up 89.1 MB（5.9%）；`sh_down` 44.6 MB（2.9%）。

按 34/32 B/权重与 profile 时间折算，上述内核在真实解码中分别为：
4..8 行 240 GB/s、2..3 行 253 GB/s、16 行 210 GB/s、swiglu 194 GB/s；
已达到/接近本机 237 GB/s D2D 与 256 GB/s 理论上限。现有
`upstream/patches/q8-projection.patch` 已实现 sm89 8 列零 SMEM 寄存器核，本切片**不复制**
该核、不改任何投影计算或精度，而是补足另一条未覆盖的带宽窗口。

`bell_add_kernel` 在 profile 中运行 4,160 次（40 层 × 104 轮），累计 **1,836.5 ms**，
均值 441 µs/次；它只有 1 个 512 线程 CTA，线程 0 在 `bell_wait()` 轮询主机回执，其余线程
在屏障等待。全部内核时间和 4,079 ms 与内核并集 4,047 ms 相差仅 31 ms，提示存在利用等待时间的机会，
尚需实测重叠和实际带宽；而等待结束后下一层 GR 注意力仅约 4.5 MB 权重便进入下一层
注意力 Q8 投影（GDN 26.9 MB / QSA 21.4 MB）。本候选只把下一层注意力 Q8_0 平面权重逐 128 B
行向 L2 发出预取提示；全部 1..8、15 行（≤16）共用同一套权重流量，且不重新量化/改写任何
激活、scale、权重或路由。

## 2. 候选行为与开关

- `MOE_TURBO_VERIFY_Q8=1`：严格十进制 `1` 才启用，默认关闭。
- `MOE_TURBO_VERIFY_Q8_BUDGET_MIB=N`：可选预算（默认 24 MiB，0 禁用；严格十进制 0..256）。
- 描述符构造（`verify_q8_policy.hpp::build_prefetch_desc`）：
  - 仅在 `1 <= rows <= 16`、顺序执行下一层（`next_il == il+1`、非 split/next/loop）、
    `bell_` 生效时，收集下一层注意力 Q8_0 平面矩阵；
  - 每矩阵先放 fp16 scale 平面、再放 int8 code 平面，按 128 B 整行裁剪到预算内；
    GDN 24 MiB 覆盖 25.17 MB（93.6%，含全部 scale 与 23.59 MB code），QSA 21.45 MB 全覆盖；
  - 指针按值打进内核参数（`PrefetchSlice[16]`），CUDA Graph 捕获/重放无需主机侧 H2D。
- 等待内核由线程 0 等待 CPU 回执，其余完整 warp 通过共享原子标志和 warp 广播判断何时停止发送提示。回执到达后，所有线程同步并按原顺序累加。
- 行数、下一层、类型、形状、预算和归还路径不符时走原有等待逻辑。CUDA 提交报错时抛出异常，避免因重复提交而多加一次结果。
- `verify-q8`、`verify-q8-8`、`verify-q8-16` 分别选择 24、8、16 MiB。要求原始归还路径，与 `bell-fan`、`bell-staged`、`bell-profile` 互斥。
- 在上述预算内，`projection-step-32` 和 `projection-step-64` 分别按 32、64 字节间隔发出提示。省略时保持 128 字节。不同步长使用相同的切片起止位置和权重地址。主机测试逐个检查各块负责的地址，设备测试覆盖 5 种网格、5 种返回长度和 3 种步长。
- [NVIDIA PTX 指令说明](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prefetch-prefetchu)将预取定义为性能提示。实际比较以完整请求的延迟和输出为准，不能用提示数乘步长估算物理带宽。
- 进程退出输出 `moe-turbo: verify_q8`。主机 `scheduled`、`bytes` 仅计入计划，设备 `device_execs`、`device_hint_bytes` 包括 CUDA Graph 重放。提示字节数按指令覆盖范围统计，不能作为 L2 命中、实际传输字节或性能收益。

## 3. 文件

- `inference/speculation/projection/verify_q8_types.hpp`：POD 描述符/枚举（host+device 共用，无 CUDA 依赖）。
- `inference/speculation/projection/verify_q8_policy.hpp`：严格开关/预算解析、描述符构造、遥测与退出报告。
- `inference/speculation/projection/verify_q8_api.hpp`：`strata::poly::verify_q8_bell_add` / `verify_q8_prefetch_only` / `verify_q8_report_telemetry` 声明。
- `inference/speculation/projection/verify_q8_prefetch.cuh`：等待+预取内核、仅预取内核与宿主启动器。
- `verification/speculation/projection/contract.cpp`：离线 host 合约（解析、预算顺序、全部旁路原因、遥测格式）。
- `verification/speculation/projection/verify_q8_device_check.cu`：Windows CUDA A/B 设备检查。
- `verification/speculation/projection/compile_stub_check.py`：Clang CUDA host/sm89 前端语法检查。
- `verification/speculation/projection/test_projection_slice.py`：布局、合约、语法与补丁正反向检查。
- `upstream/patches/verify-q8.patch`：仅挂接 `engine.hpp`、`engine.cpp`、`kernels.cu`、`qwen4.cpp`。

## 4. 验证

`verify_q8_contract` 检查形状、预算与退回条件。`verification/gpu/device` 已注册 `verify_q8_device_check`，在真实 CUDA 设备上校验等待、逐位累加和不同批宽的重放。性能验收需另跑相同模型的冷前缀单请求对照，并检查输出、状态和回退次数。
