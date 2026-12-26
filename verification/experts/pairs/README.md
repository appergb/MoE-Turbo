# 冷专家恰好 2 行批次派发 (`cold-pairs`)

默认关闭的 exact-`m == 2`（同一专家恰好用于 2 行）冷专家优化。实现位于
`inference/experts/compute/pairs/{policy,runtime}.hpp`，只通过
`upstream/patches/cold-pairs.patch` 钩接 `engine/src/poly/cpu_experts.cpp`；
不修改既有自有头文件（无 `owned.patch`）。

## 为什么不是另一个 multi_tile 内核

检查 `.work/frozen15b/engine` 与现有 x86 内核：

- 现有 `qk_multi_tile<2>` / `q6k_multi_tile<2,PF3>` 在 clang x86 交叉编译中
  **0 个向量栈溢出**（Q4_K 131 条、Q5_K 152 条指令；Q6_K PF3 284 条）。
- 尝试把两行权重×两行激活做成 2×2 寄存器块共享激活载入时，受 AVX2 16 个
  YMM 寄存器限制，Q4_K/Q5_K 每块出现 20–26 个向量栈引用，Q6_K 出现 24–60 个，
  动态指令数反而接近或超过两次原始内核调用；把累加器强制放栈也会增加 16 次
  向量存取/块。因此该方向不交付重复且溢出的新内核。
- 同路径真实剩余开销在 **调用粒度**：`gu_rows` 对每 4 行调用一次外部
  `products()`（Q4_K/Q5_K 每专家默认 `per=32` 时 gate/up 共 `2*128=256` 次外部
  产品内核调用），`down_task` 的 Q6_K 分支每 4 行调用一次 `run_q6k()`（每专家
  128 个 down 任务 ×4 =512 次）。clang x86 交叉编译显示 `q4k_products_avxvnni`
  入口带 **736 B 栈帧** + 5 个 callee-saved 寄存器保存和形状/`nt/nr` 分派，
  `q6k_products_avxvnni` 也有 24 B 栈帧与完整检查；原路径每 4 行重复一次。
  `bell-step14.json` 中 CPU gate/down 为 6,920.54/5,044.07 ms，
  `routes/groups=1.2737`，低重用 m=2 组占相当比例。
- 现有 `qk_multi_tile`/`q6k_multi_tile` 本身已按 `nr` 行循环且每行完全独立，
  输出与 4 行分块调用逐位一致，因此把整个任务行块一次交给现有内核即可减少调用
  与预取头重启，而不改变任何每行整数/浮点顺序。

## 新路径

- **Gate/Up**：在 raw Q4_K/Q5_K、`m == 2`、同类型时，`gu_m2_batch_dispatch()` 一次
  对 `span` 行（≤32）调用既有 `q4k::run_q4k()` 两次（gate、up），写入原
  `gs_tile`/`us_tile` 的第 0/1 列；原路径是每个 4 行块各调一次外部 `products()`。
  默认 `per=32` 时每专家外部 gate/up 产品调用从 256 次降为 32 次。
- **Q6_K Down**：原分支已有条件不变；当 `d_type == 14` 且该专家 run 长度恰为 2、
  当前 down 任务行跨度 ≤16 时，`q6k_down_m2_batch_dispatch()` 用 `nr = r1 - r0`
  一次调用既有 `q6k::run_q6k()`，替代 4 行分块循环（每专家调用 512→128 次）。
  输出 `o[q][k]` 按原 `one[(q0+q)*n + byp[...]]` 布局复制，专家求和顺序不变。
- 不新增 SIMD 代码；既有内核的 per-row 整数累加、块级 FMA、hsum 与 4 行分块完全
  相同（见 `batch_parity.cpp` 的 3246 个逐位用例）。只处理实际格式：Q4_K/Q5_K
  gate/up 使用 144/176B 块缓冲，Q6_K Down 使用 210B 块缓冲；混合测试显式按格式
  分配独立缓冲并加 canary。

### 开关、计数与回退

`MOE_TURBO_COLD_PAIRS`（严格解析、默认关闭、首次缓存）：

| 值 | 行为 |
| --- | --- |
| 未设置 / `0` / `off` / `false` / `no` | 关闭，原路径 |
| `1` / `on` / `pairs` / `true` / `yes` | 启用批次派发 |
| `observe` / `obs` / `shadow` | 只计候选，不改路径 |

可选键：`gu=0|1`、`down=0|1` 分别隔离 Gate/Up 与 Q6_K Down。默认 On 路径无计时、
无每任务原子；`MOE_TURBO_COLD_PAIRS_TRACE=1`、`observe` 或测试 override 时才累加
relaxed 计数并打印退出报告 `moe-turbo: cold_pairs ...`：

- `gu_calls`/`gu_rows`：批次派发次数（每次调用既有 q4k 内核两次：gate+up）与每矩阵
  行数；`down_calls`/`down_rows`：Q6_K 批次调用次数与行数；`would_*` 为 observe 值。
- 回退计数 `disabled/type/shape/isa/mode`；On/observe 下每次调用最多几条计数器。

回退条件（任一不满足即不写输出并返回 false，调用方执行原路径）：
- Gate/Up：仅 Q4_K(12)/Q5_K(13)、`m == 2`、`gu_type == u_type`、`n_embd % 256 == 0`、
  `nr > 0`、`out_stride >= 2`、`row_bytes == (n_embd/256)*block_bytes`、无 T-MAC/LUT、
  非 NVFP4/ungated/own-activation、Q5_K `cpu_q5k` 对齐为 `Off` 且
  `q5k_rowdot_baseline(n_embd, 2)` 为真、`q4k::active_for(true)`。
- Q6_K Down：保持原分支条件（`d_type==14`、`!any_lut_d`、`q6k_shape_ok`、
  `q6k::active_for(i1-i0>1)`），仅在 `i1-i0 == 2` 且 `r1-r0 <= 16` 时尝试；形状/
  ISA 由 dispatch 复核。`m == 1`（稀疏单例）、`m >= 3`、奇数/超额行跨度与
  Q4_K/Q5_K Down 全部走原实现。

## 运行与复核

锁定补丁已注册在 [上游准备脚本](../../../upstream/prepare.py)，默认关闭。
使用 `cold_kernel=all` 和 `cold-q6`，一次选择一个实验。

| 实验 | 用途 |
| --- | --- |
| `pairs-observe` | 只统计候选 |
| `cold-pairs` | 同时合并门控、上投影和下投影的行区间 |
| `pairs-gu` | 仅测试门控和上投影 |
| `pairs-down` | 仅测试下投影 |

添加 `pairs-trace` 可核对调用计数，计数与观察模式均排除在速度验收之外。
移除上述选项恢复原有分派。Windows 编译和逐位检查可用以下命令。

```powershell
cmake --build build/contracts --target cold_pairs_contract cold_pairs_parity
ctest --test-dir build/contracts -R cold_pairs --output-on-failure -V
```

## 已做本地验证

- `.venv/bin/python -m pytest -p no:cacheprovider verification/experts/pairs/test_pairs_slice.py -q`：
  **8 passed**。
- `verification/experts/pairs/contract.cpp`：C++17/C++20/ASan+UBSan 通过
  （策略解析、覆盖、observe/禁用/形状/类型/ISA 回退计数、16 线程×20,000 次并发
  分发守恒、回退时不写输出）。
- `verification/experts/pairs/batch_parity.cpp`（可移植模拟器，链接现有
  `q4k_emu_{avx2,avxvnni}` 与 `q6k_emu_{avx2,avxvnni}`）：**3246 个定向用例**
  （Q4_K/Q5_K/Q6_K × AVX2/VNNI × n/nr/out_stride/极端块/非对齐权重偏移/预取模式）
  比较整段 `nr` 一次调用与原 4 行分块调用，逐位一致、输出填充列不变、canary 不变；
  混合 Q4_K gate/up + Q6_K down 按各自格式分配缓冲；**16 线程×32** 并发压力 0 失败。
- `verification/experts/pairs/parity.cpp` 通过锁定上游头布局
  的 `clang++ -fsyntax-only` 检查（本地无 Windows/x86 执行）。
- `upstream/patches/cold-pairs.patch`（仅 `cpu_experts.cpp`）在冻结副本上正反向
  `git apply --check --whitespace=error` 及恢复后 SHA-256 一致。

## 限制

- 没有 Windows 实机执行；**不宣称实测提速**。减少的是外部内核调用/分派与预取头
  次数；真实收益取决于 MSVC 下 `run_q4k`/`run_q6k` 调用开销与 4 行分块开销占比，
  内存带宽上限下可能很小；需父线程 A/B 判断。
- 仅 exact `m == 2` 的 raw Q4_K/Q5_K gate/up 与 Q6_K down；其他精度/行数/对齐模式
  /形状/ISA 完全回退。2×2 新内核因寄存器溢出未交付；若需覆盖 `m == 3–4` 需另行
  评估寄存器预算与实测。
