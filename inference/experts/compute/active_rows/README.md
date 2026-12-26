# Active-Row Compacted Persistent MoE (`inference/experts/compute/active_rows`)

Opt-in, default-OFF SM80+ CUDA optimization for grouped small-batch hot-expert verification (`rows = 1..8`, up to `rr <= 128`, `Q4_K / Q5_K / Q6_K`). Preserves exact CUDA Graph captureability and 0-ULP bit-exact FP32 accumulation/reduction order.

## Real Bottlenecks Addressed Beyond `short-rows` and `q4-tiles`

On RTX 4070 Laptop 8 GB (`sm_89`, 36 SMs, Qwen4-35B-A3B UD-Q4_K_XL, DFlash2 `rows = 1..8`, `cold14d-formal` 72.8% expert hit rate):

1. **Unfiltered CPU Placeholder Matmul in Production**:
   In `cold14d-formal`, `MOE_TURBO_ZERO_PLACEHOLDER` is OFF, so `fa.cpu_placeholder` is `nullptr` and GPU `GU + DOWN` executes full Q4_K / Q5_K / Q6_K matrix products over `zero_slot_` (~2.0-2.3 MiB/group) for all 3.6-13.7 cold groups per layer (~35-45% of all unique routed groups). When `MOE_TURBO_ACTIVE_ROWS` is enabled, `Engine::moe_card()` passes `zero_slot_` as `fa.cpu_placeholder` (under `rings && !defer_active && !opt_.tail_skip`), while leaving default-OFF completely unchanged.
2. **Massive Dead-CTA Launch Explosion (`grid.y = rr`)**:
   Both upstream `poly_gu_fused` / `poly_down_lds` and `short-rows` / `q4-tiles` launch `grid_gu = (16, rr)` and `grid_dn = (32, rr)` (up to `1,024 + 2,048 = 3,072` CTAs/layer at `rows = 8`), of which **54%-70%** are empty (`g >= n_groups`) or CPU placeholder CTAs.
3. **Heavy-First Active Compaction + Persistent Hybrid Grid**:
   - `active_rows_plan_kernel` (1 CTA, parallel warp ballot + scan inside existing 6,144 B `grp_buf`, zero extra VRAM) partitions slots into resident GPU hot groups (`cn >= 2` first, then `cn == 1`) and cold/invalid slots (`id < 0`, `table[e] == nullptr`, or `table[e] == cpu_placeholder`).
   - `active_rows_gu_kernel` and `active_rows_down_kernel` launch a fixed CUDA-Graph-captureable persistent grid (`min(max_tasks, sm_count * ctas_per_sm)` — 144 CTAs each on 36-SM RTX 4070 Laptop, up to **10.7x fewer CTAs**), executing wave-1 directly with zero atomics and dynamically work-stealing (or static-striding) remaining active hot tiles only.
   - `active_rows_down_kernel` folds coalesced 128-bit `float4` zeroing of all cold/invalid slots into the tail shadow of hot tiles (1 CTA per cold slot vs 32 CTAs in baseline) and adds cross-row weight software pipelining for `cn >= 3` SingleStep (`n_ff == 512`) down projections.

## Experimental Switch (`MOE_TURBO_ACTIVE_ROWS`, default OFF)

| Value | Schedule | CTAs/SM Cap | Description |
| :--- | :--- | :---: | :--- |
| unset / `0` / `off` (default) | Original | - | 100% disabled, zero overhead, untouched original path |
| `1` / `compact` | Hybrid wave-1 + work-stealing | 4 (144 on 36 SM) | Recommended primary mode |
| `static` | Static strided (0 atomics) | 4 (144 on 36 SM) | A/B comparison against dynamic work-stealing |
| `compact_wide` | Hybrid wave-1 + work-stealing | 6 (216 on 36 SM) | A/B comparison for higher SM occupancy |

Optional trace: `MOE_TURBO_ACTIVE_ROWS_TRACE=1` (records exact replay-time device active-group / cold-slot / invalid-slot / active-tile counts and emits a one-line teardown summary to `stderr`).

## Architecture

- `domain/{types.hpp,ports.hpp,codec.hpp}`: pure value types, ports, and host+device Q4_K/Q5_K/Q6_K bit-unpack helpers.
- `policy/gate.hpp`: pure host eligibility gate and persistent grid planner (zero CUDA/env deps).
- `adapters/{env_config.hpp,telemetry.hpp}`: strict env parser and lock-free atomic telemetry.
- `cuda/{api.hpp,kernels.cuh}`: SM80+ CUDA kernels and host device-counter APIs.
- `reference/cpu_reference.hpp`: portable C++ host reference model for offline contract tests.
- `runtime.hpp`: single Composition Root (`process_runtime()`).
