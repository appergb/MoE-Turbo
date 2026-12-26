# Cold-Expert Runahead Offline Verification (`verification/experts/runahead`)

All tests run completely offline without CUDA, SSH, or real GGUF weights.

## Targets

1. `contract.cpp` — Portable standalone C++20 unit & concurrency contract tests:
   - `MOE_TURBO_COLD_RUNAHEAD` fail-closed parser & RAII override
   - Strict physical-mapping / hot-rejection / T-MAC-rejection / mmap `FileView` bounds & zero-overlap checks
   - Exact conservation law (`issued == hit + waste + pending`; `pending == 0` at step boundaries)
   - Multi-row predictor & 3-state circuit breaker (`Closed -> Open -> HalfOpen -> Closed`)
   - Same-layer deterministic DRAM hider bounds & disjoint wave-0 partitioning
   - Multi-threaded `RunaheadChannel` concurrency, hybrid P/E admission, preemption, and quiescence
2. `parity.cpp` — Real patched PolyStrata `Workers` + `cpu_experts()` bit-exact FP32 parity (`Q4_K`/`Q6_K`, `Q5_K`/`Q5_1`, `Q8_0`/`Q8_0`, DFlash2 `rows={1,2,6,8}`, `late={false,true}`, `cold_team={0,1}`) plus live idle-gap misprediction isolation.
3. `bench_offline.cpp` — Local host CPU synthetic DFlash2 8-window trace replay and memory-latency microbenchmark (explicitly offline synthetic data, not real Windows/RTX 4070 measurements).

## Local macOS / Linux Build Commands (Scratch Outputs in `.work/runahead-work/`)

```bash
mkdir -p .work/runahead-work

# 1. Standalone contract test (ASan + UBSan)
clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined \
  -I. verification/experts/runahead/contract.cpp -o .work/runahead-work/runahead_contract
.work/runahead-work/runahead_contract

# 2. Standalone contract test (ThreadSanitizer)
clang++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -fsanitize=thread \
  -I. verification/experts/runahead/contract.cpp -o .work/runahead-work/runahead_contract_tsan
.work/runahead-work/runahead_contract_tsan

# 3. Synthetic trace replay + local microbenchmark
clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
  -I. verification/experts/runahead/bench_offline.cpp -o .work/runahead-work/runahead_bench
.work/runahead-work/runahead_bench
```

## Windows 实机验证

由已注册的 `cold-runahead.patch` 接入原生引擎。先在项目目录执行 `.\MoE-Turbo.cmd rebuild`。根目录 CTest 的 `cold_runahead_contract` 和 `cold_runahead_parity` 分别覆盖调度契约和 CPU 算子逐位对照。运行算子对照时需指定 `MOE_NATIVE_EXPERT_TESTS=ON` 和已安装补丁的 `POLY_ENGINE`。

默认关闭。执行计划的 `experiments` 中最多选用一种策略。

| 选择 | 行为 |
| --- | --- |
| `cold-same` | 只预读本层已经确定的下一批权重 |
| `cold-next` | 仅在完成当前 Bell 应答后，利用闲置线程预读下一层候选 |
| `cold-runahead` | 同时使用以上两条路径 |

先固定上卡专家和输入，核对输出、实际专家路由、GDN、卷积和 KV 状态，再启用动态驻留做独立的单请求计时。预测命中率按 `hit / (hit + waste)` 统计，未决项不计入。候选命中只表示模型确实选中了该冷专家。预取指令覆盖的字节与实际 DRAM 流量、PCIe 上传量和 GPU 驻留命中率分开计量。
