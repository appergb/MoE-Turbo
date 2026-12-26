# Early Dispatch Verification (`verification/experts/early_dispatch`)

## 1. Hardware-Free Offline C++20 Test (`offline_contract_test.cpp`)

Verifies:
- Strict allowlist parsing of `MOE_TURBO_EARLY_DISPATCH` and `MOE_TURBO_EARLY_DISPATCH_TRACE` (default OFF).
- Complete pre-bell and vec4-return eligibility/fallback matrix (including rejecting standalone `L.heads` capture, `bell_defer_`, dual-bell, `ecard_`, `tail_skip`/`tail_renorm`, `cache_bias`/`consensus_bias`, `bf16_tc`/`bf16_wide` overrides, non-BF16 weights, unaligned pointers, `ReturnPath::profile`, and `MOE_TURBO_VERIFY_Q8` handoff).
- Dependency-injected `EarlyDispatchRuntime` and lock-free `AtomicTelemetryAdapter` under concurrent multi-threaded stress (ASan/UBSan + TSan).
- 0-ULP bit-exact reference simulation of `early_router_bell_kernel` vs sequential `gemv_rows_bf16_vec8 + route_kernel<8> + count_picks + publish_cold_jobs + poly_moe_group<64>` across `rows=1..8`, all-hot/mixed/all-cold residency, exact expert ties, degenerate `NaN`/`-inf` rows, `0xffffffff -> 1` sequence wrap, `bell->abort`, and `vec4` return parity.

Run offline on macOS/Linux:

```bash
clang++ -std=c++20 -O2 -I. -Wall -Wextra -Wpedantic -Werror \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  verification/experts/early_dispatch/offline_contract_test.cpp -o /tmp/ed_contract && /tmp/ed_contract
```

## 2. Real CUDA Device Test (`early_dispatch_cuda_check.cu`)

Designed for Windows `verification/gpu/device/CMakeLists.txt` (linked with patched `strata_poly_kernels.lib` + `strata_poly_moe_grouped.lib` + `CUDA::cudart`, C++17/C++20 compatible).

Verifies on real GPU hardware:
- `memcmp == 0` bit-exact parity of `early_router_bell_launch()` vs upstream `gemv_pair + route_rows + count_picks + bell_ring + poly_moe_group_run` across `rows=1..8`, all-hot/mixed/all-cold, exact ties, NaN row, `w_sh == nullptr`, `0xffffffff -> 1` wrap, `bell->abort`, and `done_cnt` self-reset.
- 40-layer CUDA Graph capture & 3x replay with a live host doorbell thread checking `h_x_` and `ExpertBell` on all 120 rings.
- `memcmp == 0` parity of `early_bell_return_vec4()` vs `bell_add()`, `seq[1]==0` no-op, and delayed host ack coherence.
- Synthetic 40-layer CUDA Graph replay microbenchmarks (not model tok/s) for pre-bell and ready-ack return.
