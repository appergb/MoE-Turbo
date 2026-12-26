# 目标 LM head（Q6_K 大词表投影）路径核查与结论

**结论：不新增 `MOE_TURBO_Q6_HEAD` CUDA kernel，也不生成 `upstream/patches/q6-head.patch` 或 `verification/gpu/device/head_check.cpp`。**
对“全词表 float logits 逐位一致”这一约束而言，当前默认路径本身已经是逐位等价的既有优化路径：
`t=3..8` 走 `wide_mmvq::poly_q6k_mma_fast_kernel<1>`（64/70 次调用），`t=2` 走 `b6_mmvq_rows_kernel<Q6KTraits,2,2>`，
`t=1` 走 `native_q6_k_mmvq_kernel<false>`；三种 Q6_K 实现都落在同一显存带宽上限附近。
任何保持全词表 float logits 逐位一致的新 kernel 都必须读完全部 417,177,600 B 权重，理论上就不可能带来有意义的端到端收益。
另有无需改代码即可实测的既有精确贪心 bit-plane head（`STRATA_POLY_LM_HEAD_SM120=1`），它只保证贪心 token 一致、
不输出全词表 float logits，应先作为现成实验候选验证，而不是重写。

本文所有数字来自已存在的 [profile-kernels.json](../../../verification/evidence/rtx4070-laptop/profile-kernels.json) 与
[profile-workload.jsonl.gz](../../../verification/evidence/rtx4070-laptop/profile-workload.jsonl.gz)（均已按
[digests.json](../../../verification/evidence/rtx4070-laptop/digests.json) 校验 SHA-256 通过），以及
`.work/polystrata` 锁定工作树。未修改 `.work/polystrata` 或任何既有文件。

## 1. 实际调用路径（调用栈与 kernel 归属）

模型形状：`n_embd = 2048`（`qwen4.cpp:752,2370,1997` 的 Qwen4-35B-A3B 形状守卫）、`n_vocab = 248320`
（`docs/CONTINUATIONS.md:23`、`verification/reference/continuations/suite.json:5`）、`output_.type = 14`（Q6_K）。
每行 8 个 210 B block = 1680 B，整矩阵 248320 × 1680 = **417,177,600 B（397.85 MiB）**。

```
Engine::window / step / burst_window  (engine.cpp:42656 / 39365 / 43058)
  -> lin(output_, h, wlogits_, t)     (engine.cpp:42818, step:39664, burst:43058)
  -> Engine::lin -> Engine::lin_raw   (engine.cpp:22947 / 23472)
  -> wide_mmvq::run(14, ..., n_in=2048, n_out=248320, ncols=t)   (engine.cpp:23871)
       ncols = 3..8  -> poly_q6k_mma_fast_kernel<1>              (wide_mmvq.cu:1253,1273)
       ncols = 1..2  -> run() 返回 false，落入 native_mmvq      (engine.cpp:23898-23900)
                        ncols = 2 -> launch_multi<Q6KTraits> -> b6_launch
                                     -> b6_mmvq_rows_kernel<Q6KTraits,2,2>  (native_mmvq.cu:1933,1816)
                        ncols = 1 -> native_q6_k_mmvq_kernel<false>         (native_mmvq.cu:4272-4276)
```

`b6_rows=2` 由 Qwen4 初始化时默认开启（`qwen4.cpp:1697-1704`，`STRATA_B6_MMVQ_ROWS` 未设置时）。
`fast_kq` 默认开启（`STRATA_POLY_WIDE_MMA_FAST` 未设为 `0`，`wide_mmvq.cu:1249-1253`）。

profile 与调用栈的精确对应（measured 单请求，192 committed tokens）：

| kernel | 调用数 | CUPTI graph_calls | 单次均值 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| `poly_q6k_mma_fast_kernel<1>` (t=3..8) | 64 | 0 | 1,632.44 µs | 104.476 ms |
| `b6_mmvq_rows_kernel<Q6KTraits,2,2>` (t=2) | 4 | 0 | 1,602.78 µs | 6.411 ms |
| `native_q6_k_mmvq_kernel<false>` (t=1) | 2 | 2 | 1,576.41 µs | 3.153 ms |
| **合计** | **70** | — | — | **114.040 ms** |

对应关系（仅引用 measured trace；warmup trace 的 72 steps/261 offered 不混入）：measured trace 中
`decode_window` 共 70 steps，`drafts_offered=221`、`drafts_accepted=122`、`committed_tokens=122+70=192`。
每次 window 的 token 数满足 `t = step_offered + 1`（bonus 位），因此各 window 的 `t` 分布与 kernel 调用数一致：
2 次 `t=1`（native 单列）、4 次 `t=2`（B6 双列）、64 次 `t=3..8`（fast MMA），合计 70 次，正好等于 70 个 window。
（“t=1/2 分别对应哪几个 window”属于由调用数反推，不是逐步 trace 直接记录。）
draft head 走 `draft_head_screen`（`screen_score_cols_kernel` 与 `screen_topk_rescore_kernel` 各 70 次），
不占用这三个 Q6_K kernel；`t>8` 的 `poly_q6k_mma_*` 分支未出现，因为 `window=8` 时 `t≤8`。

## 2. 带宽 Roofline：三种实现都已接近上限

`417,177,600 B / mean_us`：

| kernel | 有效速率 |
| --- | ---: |
| `poly_q6k_mma_fast_kernel<1>` | **255.55 GB/s** |
| `b6_mmvq_rows_kernel` | 260.28 GB/s |
| `native_q6_k_mmvq_kernel` | 264.64 GB/s |

- 该卡 128-bit 级显存的理论量级约 256 GB/s（本机 [TRANSFER.md](../../../docs/TRANSFER.md:24,29) 的 D2D 拷贝
  “读写合计”实测 237.449 GB/s，约为该上限的 93%；单向只读可以略高，profile 中单列内核达到 264.6 GB/s
  也可能含少量 L2 复用/计时差异）。
- 以 spec 256 GB/s 计算的物理下限为 **1.6296 ms/次**；当前 `poly_q6k_mma_fast_kernel<1>` 均值 **1.6324 ms**，
  已经是理论最小值的 **99.8%**。
- 即便假设新 kernel 能让所有 64 次调用都达到本机已实测最快的 1.5764 ms（264.6 GB/s），最多节省
  `64 × (1.6324 − 1.5764) = 3.6 ms`，占本次 2199.4 ms decode 的 **0.16%**。
- 要“显著”加速只能减少读取字节数（例如短表/bit-plane 近似筛选或只算 argmax），但这不满足
  “保持所有词表、全精度 float logits 逐位一致”的要求。对每个词表行，精确 logit 都依赖该行全部 2048 个 Q6_K 值，
  不存在无损跳过字节的通用方法。

## 3. 目标收益上限（Amdahl）

- 本次 profile（诊断负载，87.30 tok/s）：head 三 kernel 合计 114.040 ms / 2199.416 ms = **5.19%**
  （占 kernel union 1756.66 ms 的 6.49%）。即使 head 耗时为 0，也只有 `192 / (2.1994 − 0.1140) = 92.07 tok/s`。
- 按实机结果 [RESULTS.md](../../../docs/RESULTS.md:34) 的 115.14 tok/s 折算：head 每个输出 token 成本
  114.040 ms / 192 = **0.594 ms**；115.14 tok/s 每 token 8.685 ms，head 占 **6.8%**；
  即使 head 完全免费，上限也只有 `1 / (8.685 − 0.594) ms = 123.6 tok/s`，距 150 tok/s 仍差 21%。
  在保持全词表逐位一致的现实条件下，head 可贡献的加速 <0.2%。

因此目标 `≥150 tok/s` 不可能通过目标 LM head 达成；应从 profile 中更大的项入手，例如
`prefill_q8` 系列 438.7 ms（其中 `q8p_multi_tc_kernel` 318.7 ms）、`bell_add_kernel` 310.2 ms、
MoE grouped `poly_gu_fused` 228.3 ms + `poly_down_lds` 150.4 ms、`dflash2` 87.1 ms 等。

## 4. 已有路径与可复用候选

1. **逐位等价的当前默认路径本身已是优化路径**：`t=3..8` 使用 `wide_mmvq::poly_q6k_mma_fast_kernel<1>`
   （8-block cp.async SMEM staging + `mma.sync.m16n8k32.s8` Tensor Core，4 warp 分片 K 后按固定顺序归并），
   已在上游默认开启；`t=1..2` 使用 bitwise 等价于单列 native 的 native / B6 精确布局 kernel。无需重复实现。
2. **现成的 4-bit bit-plane 精确贪心 argmax head（可零代码实测，但不等价于全词表 logits）**：
   `qwen4_lm_head_sm120.cu` / `qwen4_lm_head_sm120.hpp`，由 `STRATA_POLY_LM_HEAD_SM120=1` 启用
   （`qwen4.cpp:2604`、`qwen4_lm_head_sm120.cu:2177`），支持 CUDA sm_80+（含 sm89，
   `qwen4_lm_head_sm120.cu:2168-2173`），支持 Q6_K 且 `n_in % 256 == 0`、`T ≤ 16`（CUDA）。
   - 行为：Stage 1 用 4-bit nibble Tensor Core 扫描所有 248,320 行得到近似分数与严格上界，
     Stage 2 仅对可能包含最大值的 16 行 tile 用原始 Q6_K 行做精确重算；用 `pack_val_row(val,row)`
     （高 32 位 float 有序值、低 32 位 `~row`）保证精确 tie 时最小 token id 胜出
     （测试见 `qwen4_lm_head_sm120_test.cu:123-127` 将第 17 行复制到第 73 行验证 tie）。
   - 仅走 `picks && !keep_logits` 的贪婪路径（`engine.cpp:42810`、`main.cpp:2119,2237`），
     不产生全词表 float logits；如果路径需要 logits（非贪婪/grammar `keep_logits=true`）会自动回退到完整 head。
     因此它不满足“所有词表 float logits 逐位对照”，但对 T=0 贪心等价（token 结果一致）。
   - 显存：估算 `hi_tiled` 242.5 MiB + `d_tiled` 30.3 MiB + `rho_sb` 3.79 MiB + scratch ≈ **277.6 MiB**
     （291,036,032 B），要求创建时另有 **512 MiB** 余量（`qwen4.cpp:2625-2631`）。
     不满足时会打印 `STRATA_POLY_LM_HEAD_SM120=1 skipped (need ... MiB + 512 MiB guard, ... MiB free)` 并回退。
   - 证据中的 profile 未启用它（`all_cached=false`，仅 2014/10240 专家驻留，且 profile 无 `vhead_*` kernel）。
     上游自带测试目标 `poly_qwen4_lm_head_sm120_test`（`strata_poly.cmake:1197-1204`），
     可先跑 parity/CUDA Graph 对照，再跑 `--bench`（含 248320×2048 Q6_K T=1,4,8,16）。
   - 预期收益有限：即使只计 Stage 1 的 276.6 MiB，在 256 GB/s 下也需约 1.13 ms（Stage 2 还需读原始 Q6_K 行），
     相对 1.63 ms 即使乐观估计也只省约 0.5 ms/step；按 70 步计约 1%–2% 端到端，且仅适用于贪心 picks 路径。
     是否在 8GB 上放得下、sm89 实测快多少仍未验证。
3. **`STRATA_Q6_PACKED=1`（不推荐在 poly 路径使用）**：`native_mmvq.cu:3202-3635` 的 packed 四平面
   Q6_K head 路径（bitwise 等价于 native_mmvq），需要额外约 417 MB 显存拷贝；poly 引擎的
   `Qwen4::prepare_lm_head()` 并未调用 `native_q6_k_pack`，且其输出与 `poly_q6k_mma_fast_kernel<1>`
   也非逐位一致（见下），因此不能作为满足逐位约束的替代。
4. **逐位风险提示**：上游 `wide_mmvq_test.cu:214-217` 对 Q6_K `ncols=3..8` 的 fast 路径只断言
   `max_abs < 1e-4`、`rel_l2 < 1e-5`，**没有**断言与单列 `native_mmvq` 的 `bit_diffs == 0`
   （只有 Q8_0 或 `ncols>8 && !fast_n32` 才断言逐位相同）。因此当前目标 logits 在 `t=1/2`（native/B6）与
   `t=3..8`（fast MMA）之间可能本来就有末位差异；任何替代 kernel 必须按实际 `t` 复现对应基线位型，
   这进一步降低了新 kernel 的可行性与收益。

## 5. Windows 端建议的最小实测（无需改代码）

1. **A/B 现有 bit-plane 精确贪心 head**：同一 16K+512、T=0、代码任务下比较
   `STRATA_POLY_LM_HEAD_SM120` 未设置/`0` 与 `1`：
   - 查 stderr 是否出现 `STRATA_POLY_LM_HEAD_SM120=1 active (...)` 或 `skipped (...)`；
   - 核对两条输出的 token/SHA 完全一致（上游声称 0-ULP greedy parity，但尚未在 sm89/Windows 验证）；
   - 记录额外 277.6 MiB 是否挤压专家缓存导致命中率/其他 kernel 变化；按请求总耗时与输出比较，不能只看 head 时间。
   - 若跳过（free VRAM 不足 `est + 512 MiB`），可仅在实验组临时降低 `moe_cache_mib` 再测，但要同时报告专家命中变化。
2. **可选实测 fast MMA vs native/B6 布局**：在仅测量用途下对比默认与 `STRATA_POLY_WIDE_MMA=0`
   （使 t=3..8 也走 native/B6 路径），确认在 RTX 4070 Laptop 上当前 `poly_q6k_mma_fast_kernel<1>`
   是否确实比 native/B6 快；注意输出末位可能因归并顺序变化而不同，若要求逐位一致则不能直接切换。
3. **基线复现**：运行上游 `poly_qwen4_lm_head_sm120_test` 与 `wide_mmvq_test` 可分别核对
   `q4_lm_head_sm120` 的精确 argmax/CUDA Graph，以及 Q6_K 各路径的位差/耗时。

## 6. 未验证项（Mac ARM 无 CUDA GPU）

- 真实 GGUF 的 `output.weight` 形状/类型未在本机直接读取；2048×248320 Q6_K 由 profile kernel 符号与
  实测带宽（417.18 MB / 1.632 ms ≈ 255.6 GB/s，与 256 GB/s 级上限吻合）、`qwen4.cpp` 形状守卫和
  上游 Qwen4-35B 测试形状共同支持。若 Windows 启动日志显示 `output.weight` 不是 Q6_K 或 `n_in != 2048`，
  应以实际张量形状重算本文所有字节/带宽数字。
- “当前目标 float logits 逐位一致”这一前提本身尚未被上游测试证明：`wide_mmvq_test.cu:214-217` 对 Q6_K
  `ncols=3..8` 只断言误差上界，不断言 `bit_diffs == 0`。Windows 侧在谈任何新 kernel 前，应先对真实
  `t=3..8` 的 `poly_q6k_mma_fast_kernel<1>` 输出与单列 `native_mmvq`/B6 做逐位（逐 uint32）对照，
  并记录差异位数；若基线本身就有末位差异，则需先确认验收要对照哪一条基线。
- RTX 4070 Laptop 的真实只读显存峰值未直接测量（spec 256 GB/s；profiles 中单列 kernel 264.6 GB/s，
  可能含 L2 保留/计时因素）；单位为十进制 GB/s。
- `STRATA_POLY_LM_HEAD_SM120=1` 在 sm89/Windows 的实际速度、显存是否放得下、是否影响专家驻留，
  以及严格逐位/平局/CUDA Graph 对照，均需 Windows 实机验证。
- 本次离线执行的检查：evidence SHA-256 校验（`profile-kernels.json`、`profile-workload.jsonl.gz`、`logits-5.json` 均通过）；
  `verification/gpu/test_report.py` 5/5 通过；未生成 patch 故无 patch 应用检查。
