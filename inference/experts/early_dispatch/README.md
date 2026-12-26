# CUDA Early Dispatch (`inference/experts/early_dispatch`)

Opt-in, default-OFF CUDA-side optimization for the Bell doorbell serial bridge on Qwen4 MoE decode (`rows = 1..8`, `n_expert = 256`, `n_used = 8`, `n_embd = 2048`). Strictly preserves exact routing, FP32 accumulation order, weights, precision, tokens, and state (`0-ULP` bit-exact).

## Bottleneck Targeted (from `profile12-code-decode.json` & `device-13a.json`)

On RTX 4070 Laptop 8 GB (`sm_89`, `strict14-fixed`, DFlash2 `window=8`, 40 layers, `bell_add` waiting `~441.5 us/layer` for CPU cold experts):

1. **Pre-Bell Serial Path** (`~25.8 us/layer` kernel time + 3 CUDA Graph barriers across 4 sequential launches before `bell->ring` reaches CPU):
   - `gemv_rows_bf16_vec8_kernel` (`11.74 us`, 257 CTAs, 2 waves on 36 SMs, 4x redundant `xn_` L2 traffic)
   - `route_kernel<8>` (`3.75 us`)
   - `count_picks_kernel` (`0.87 us`)
   - `publish_cold_jobs` (`9.43 us`, 1 CTA copying `<= 64 KiB` scalar `hx[i] = x[i]` over PCIe *after* routing finishes)
   - `early_router_bell_kernel` collapses all four launches into **1 CUDA Graph node**:
     - Copy CTAs `0..K-1` (`K=1/2/4` for `rows=1/2..3/4..8`) start `float4` 16-byte PCIe transfer `xn_ -> h_x_` on Cycle 1 in parallel with router GEMV and fence at system scope before signaling arrival.
     - Router CTAs `K..K+63` compute 4 output rows/CTA (`64` CTAs total -> single wave on 36 SMs, 4x less `xn_` L2 reads) using the exact 0-ULP `fmaf` + `warp_sum` + 8-warp reduction order of `gemv_rows_bf16_vec8_kernel`.
     - Optional uncounted `sh_gate` CTA `K+64` computes `B.sh_gate_inp -> sg_` without delaying `bell->ring` (or `sh_gate_inp` can be deferred into `moe_shared` after `bell->ring` in `*_defer_shgate` modes).
     - The last arriving CTA immediately runs 0-ULP `route_kernel<8>` across `rows` warps in parallel (reading `rl_` from L2 via acquire loads), runs `count_picks` + warp-ballot cold job compaction, pokes `bell->ring`, and strictly *after* `bell->ring` populates `PolyMoeGroups` (`d_grp_`) for `moe_card` (eliminating `poly_moe_group_kernel<64>`).

2. **Post-Ack Return Merge** (`15.74 us` for 64 KiB in `device-13a.json` under `bell-fan`, only ~34% of PCIe Gen4 x8 UVA read bandwidth due to scalar `const volatile float*` loads):
   - `early_bell_return_vec4_kernel` replaces scalar volatile loads with 128-bit `ld.global.cv.v4.f32` PCIe loads + `float4` `acc += hy` across 1/2/4 CTAs (0-ULP bit-exact to `bell_add_kernel`).

## Modes (`MOE_TURBO_EARLY_DISPATCH`, default OFF)

| Value | Pre-Bell Fused Kernel | `sh_gate_inp` Placement | 128-bit `vec4` Bell Return |
| :--- | :---: | :---: | :---: |
| unset / `0` / `off` (default) | Off | Original | Off |
| `1` / `bell` | On | Uncounted CTA (non-blocking) | Off |
| `bell_defer_shgate` | On | Deferred into `moe_shared` (post-bell) | Off |
| `return` | Off | Original | On |
| `all` | On | Uncounted CTA (non-blocking) | On |
| `all_defer_shgate` | On | Deferred into `moe_shared` (post-bell) | On |

Optional diagnostic trace: `MOE_TURBO_EARLY_DISPATCH_TRACE=1` (default OFF; records device execution counters and prints a one-line teardown report to `stderr`).

## Architecture (Vertical Slice + Clean Architecture)

- `domain/types.hpp`, `domain/ports.hpp`: pure types and outbound ports (`ConfigSource`, `TelemetrySink`).
- `policy/gate.hpp`: pure host eligibility gate + exact bypass reasons + launch-plan builder (zero CUDA/env deps).
- `adapters/env_config.hpp`, `adapters/telemetry.hpp`: concrete environment and atomic telemetry adapters.
- `cuda/api.hpp`, `cuda/kernels.cuh`: C++17/20 CUDA host API and device kernels.
- `reference/cpu_reference.hpp`: portable 0-ULP host reference model for offline verification.
- `runtime.hpp`: single Composition Root wiring adapters and policy.

## Scope & Safety Invariants

- Activates strictly inside `whole_rec_` loops (`run()` / `step()` / `step_batch()` whole-pass CUDA Graph capture and whole-pass `run_direct()` fallback), where `moe_card_ring()` runs immediately after `layer_head()`; bypasses standalone per-layer `L.heads` recording and non-whole `up()`/`on_card()` token-0 paths that do not invoke `moe_card_ring()`.
- Falls back cleanly whenever `bell_defer_`, `bell_chunk_rows_` dual-bell, `ecard_`, `tail_skip`/`tail_renorm`, `cache_bias`/`consensus_bias`, `block_pass_`, `dump`, `cuda_bf16_tc_decode`, `cuda_bf16_wide_gemv`, non-BF16 router weights, unaligned pointers, or `rows > 8` apply.
- `vec4` return yields automatically to `ReturnPath::profile` and active `MOE_TURBO_VERIFY_Q8` prefetch plans.
- `h_x_` write safety: prior layer `bell_add(L-1)` waited for `bell->ack`, which CPU publishes strictly after both `cpu_experts` and `router_lens_capture_bell` finish reading `h_x_`.
