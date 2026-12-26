# 精确门控残差（GR）大批量预填充

针对 RTX 4070 Laptop 8GB（sm_89）上 Qwen4-35B-A3B 自然 21,166 新词元预填充的精确优化。
实测 CUPTI 热点为 `q4_gr_norm_kernel<true,false,false,false>`（660 ms）、
`q4_gr_gate_mean_kernel<true,4>`（517 ms）以及 6,720 次
`quantize_q8_planes_vec4_kernel`（344 ms）。候选只减少显存往返与冗余归约/量化，
不改变路由、精度、FP32 累加顺序或舍入。

## 开关与模式

单一环境变量 `MOE_TURBO_GR_PREFILL` 为十进制位掩码（0..15），默认未设置即 `0`（完全走上游）。
非法或空值回退 `0`。

| 位 | 值 | 路径 | 说明 |
| --- | --- | --- | --- |
| 0 | `1` | `q4_gr_write_norm_quant` | 每个词元一个 CTA，`block_out` 在 hc=4 流间只读一次，保留每流原求和顺序 |
| 1 | `2` | `gr_read_after_write` | RMSNorm 直接写出 `q8_planes` 激活，跳过 `xn` 存储/再量化；gate_mean 用 `r`、逆 RMS、`w_norm` 按位重建 `xn` |
| 2 | `4` | `gr_finish` | SiLU(/split) 直接写出 `q8_planes` 激活并调用 `DenseTc::mul_q8_prepared`，跳过 `lo` 的 FP32 往返与单独量化 |
| 3 | `8` | `q4_gr_gate_mean_quant` | 128 位读取 + shared 暂存，保持每元素 FP32 顺序与 Q8_1 字节不变 |

位 1 内部按位 2 是否开启选择融合或基线 SiLU/up；位 2 也可单独开启（只加速 down 之后部分）。
位 1 要求合并 `down_inject` 或未启用独立 inject，且 `DenseTc` 支持 Q8_0/Q8_planes 权重；
不满足形状、对齐、权重类型、录制/图捕获、`--dump`、已有 GR 优化开关或 `q_first` 时在修改任何模型
缓冲前原样回退并记录旁路计数。位 0/3 的独立包装入口也保留原样回退与计数。

## 文件

- `inference/prefill/residual/policy.hpp`：位掩码解析、形状/对齐/类型谓词、q8 平面布局、旁路计数。
- `inference/prefill/residual/exact_gr.cuh`：设备内核与外部链接的 host 启动器。
- `inference/prefill/residual/exact_gr_api.hpp`：host/设备 TU 间声明。
- `inference/prefill/residual/orchestration.hpp`：`Qwen4::{try_gr_residual_exact, try_gr_residual_up_q8}`。
- `upstream/patches/residual-prefill.patch`：按锁文件中的依赖顺序应用到
  `qwen4.cpp` / `qwen4.cu` / `qwen4.hpp` 增量挂接（新头文件由准备入口按 `inference/prefill/residual` 投放）。

### 框架入口

通过计划的 `experiments` 选择一个模式。`gr-norm`、`gr-quant`、`gr-up`、`gr-mean` 分别对应 1、2、4、8，`gr-all` 对应 15。它们与 `gr-mma` 互斥。进程退出时，`prefill_residual` 输出各条路径的命中次数，以及旁路调用总数、最后的位和原因。计数涵盖热身，CUDA 图捕获的调用数不等于重放次数。

## 检查

离线（本机或 Windows）：

```powershell
.venv\Scripts\python -m pytest verification/prefill/residual
ctest --test-dir build/contracts -R prefill_residual_contract -V
```

`contract.cpp` 检查默认关闭、严格十进制解析、形状/对齐/q8 布局、全部旁路原因名与计数重置；
`compile_stub_check.py` 用 Clang CUDA 前端（host 与 sm_89 device 两遍）实例化 `exact_gr.cuh` 全部内核与包装器；
`test_residual_slice.py` 还检查补丁仅在 LF 下正反向 `git apply --whitespace=error`（存在冻结基线时）。

真机（Windows CUDA 12.8 / MSVC 14.42 / sm_89）：

```powershell
ctest --test-dir build/device-tests -R residual_check -V
.\build\device-tests\residual_check_cuda.exe --require-speedup --reps 16
```

设备测试对每个模式做逐字节（`memcmp == 0`）A/B：

- 位 0/3 经生产入口 `q4_gr_write_norm_quant` / `q4_gr_gate_mean_quant`，覆盖 rows 32/127/128/129/1024、
  零词元、负零、次正规数、长尾 scale 清零，以及 rows 过小、n_embd≠2048、`mixed_xq == nullptr` 的旁路回退与计数；
- `norm_q8act_2048` 对基线 `q4_gr_norm_rs_quant`（r、rs 位一致）+ `prefill_q8::quantize_f32`（完整 q8 平面字节一致）；
- `silu_q8act_256`（split 与 in-place）对基线 `q4_gr_split_silu_quant`/`q4_gr_silu_quant` + `quantize_f32`
  （lo、inject、q8 平面字节一致）；
- `gate_mean_recompute_{scalar,vector}_2048` 对基线 `q4_gr_gate_mean_quant`（mixed 与 Q8_1 字节一致）；
- 合并 GR 全链（norm → DenseTc down → split-SiLU → DenseTc up → 重建 gate_mean）对基线全链，
  比较 r、lo_inj、inject、gate、mixed、Q8_1；以及 1024 行预热后交错中位数计时。
- 可选 `--require-speedup` 使全链候选不更快时失败；默认仅打印计时结果。真实模型级 A/B 仍需在
  Windows 上以 `MOE_TURBO_GR_PREFILL=0/1/2/4/8/15` 运行并记录逐题输出摘要、状态与速度。

设备测试会先把 `STRATA_POLY_CUDA_GR_PREFILL_OPT`、`STRATA_POLY_CUDA_GR_PLANES_MMA`、
`STRATA_POLY_GR_NORM_Q8_FUSED` 置 0，保持基线标量路径；`STRATA_POLY_DENSE_TC` 与 `STRATA_POLY_Q8_TC`
需保持默认开启，否则全链检查会明确报错。测试需链接与 `gdn_prefill_check` 相同的引擎库（含
`strata_poly_qwen4_opt.lib`、`strata_poly_kernels.lib`、`strata_poly_upstream_min.lib`、CUDA/cuBLAS），
以使用 `DenseTc` 与 GR 包装入口。
补丁只含 `qwen4.cpp/.cu/.hpp` 增量；`inference/prefill/residual/*.{hpp,cuh}` 由准备入口按既有
`prefill/gather` 方式投放到 `engine/src/poly/inference/prefill/residual/`，并需在锁与 `prepare.py`
中登记（由主流程负责）。
