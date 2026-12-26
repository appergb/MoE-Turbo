# CPU cold-expert Q4_K-family compute (MoE Turbo)

This package adds runtime-dispatched AVX2 / AVX-VNNI CPU kernels for the routed-expert
formats used by Unsloth UD-Q4_K_XL files, plus a CPU microbenchmark and bitwise parity
checks. It is delivered as `upstream/patches/expert-compute.patch`, applicable to the
shared PolyStrata tree after `upstream/patches/expert-pipeline.patch`.

## Formats covered

`Q4_K_XL` is a mixed-format quant tier. The engines' own notes (`docs/QUANTS.md`,
`src/kernels/cpu/kq_avx512.hpp`) list routed experts as:

| Role | GGML type | Activation | Block | Patch treatment |
| --- | --- | --- | --- | --- |
| gate / up | `Q4_K` (12) | `Q8_K` (292 B / 256) | 144 B / 256 | multi-token 8-row kernel + decode row-stream kernel |
| gate / up | `Q5_K` (13) | `Q8_K` | 176 B / 256 | same (both `opt` and row-dot min-term roundings preserved) |
| down | `Q5_1` (7) | `Q8_1` (36 B / 32) | 24 B / 32 | 8-token weight-reuse kernel + decode row-stream kernel |
| down | `Q8_0` (8) | `Q8_0` (34 B / 32) | 34 B / 32 | 8-token weight-reuse kernel + decode row-stream kernel |

All other weight types (including any `Q6_K` tensors if a mixed file has them) keep the
existing engine path untouched. Dispatch checks the type, shapes, block bytes and ISA and
otherwise declines so the caller keeps its baseline code.

## Files

Runtime code (created under `engine/src/poly/` by the patch; source of truth here):

- `cpu_q4k_compute.hpp` — declarations, runtime switches/overrides, guarded dispatch.
- `cpu_q4k_compute.inc` — kernels; included into the already-built
  `src/poly/cpu_iq_avx2_8row.cpp` (AVX2+FMA+F16C) and
  `src/poly/cpu_iq_avxvnni_8row.cpp` (AVX-VNNI). No new CMake target or compile unit is
  required; the two existing units are already compiled with the needed ISA flags.

Patch hooks in `engine/src/poly/cpu_experts.cpp`:

- `products()`: dispatches gate/up products through the new kernels when eligible.
- down phase: for eligible Q4_K/X formats, computes 4-row x m-token tiles through the
  new kernels (preserving the existing expert/token accumulation order).
- optional Q4_K-expert task-size overrides (`MOE_TURBO_Q4K_PER`,
  `MOE_TURBO_Q4K_DPER`); defaults are unchanged.

Verification and benchmark sources (`verification/experts/compute/`):

- `q4k_emu_simd.hpp`, `q4k_emu_avx2.cpp`, `q4k_emu_avxvnni.cpp`, `q4k_emu_test.cpp` —
  portable lane-exact emulator of the small AVX2/VNNI subset; executes the exact `.inc`
  kernel source on non-x86 hosts (e.g. Apple Silicon) against scalar models of the
  baseline kernels. 3820 cases covering types 7/8/12/13, n in 64..4096, m in 1..16,
  nr in 1/3/4, out strides, extreme byte patterns, finite fp16 spectrum, Q5_K min-style
  variants, and prefetch modes 0..5.
- `q4k_dispatch_test.cpp` — portable runtime-policy/fallback checks across env values.
- `q4k_parity.cpp` — x86 hardware bitwise parity against:
  - `strata::quant::dot_kernel` / `dot_kernels` one-row kernels (opt and ISA kernels),
  - `cpu_experts.cpp`'s `cpu_iq8_dot_rows` 8-row kernels for Q4_K/Q5_K m>1,
  - `cpu_dot_x4` baseline kernels for m=1 nr=4,
  - Q5_K row-dot single-token path (`q5k_rowdot_min=true`).
- `q4k_e2e.cpp` — end-to-end `cpu_experts()` baseline (`override_mode(0)`) vs optimized
  (`override_mode(1)`) bitwise comparison for mixed format triples
  (Q4_K/Q5_K gate+up x Q4_K/Q5_K/Q5_1/Q8_0 down, including 17-use down runs),
  rows 1/2/5/8, AVX2/VNNI, prefetch 0..5, and partial-mode fallbacks.
- `q4k_bench.cpp` — real-CPU microbenchmark: baseline vs new AVX2/VNNI kernels at
  engine-shaped task sizes (gate/up 32 rows, down 16 rows), cold DRAM pool (256 MiB) and
  warm 2 MiB buffer, multi-threaded, with decode prefetch sweep 0..5; reports ns/task,
  GB/s and prefill GMAC/s.

## Runtime switches

Read once at first use (overrides below are atomic and intended for tests/benchmarks):

| Environment variable | Values | Effect |
| --- | --- | --- |
| `MOE_TURBO_Q4K_COMPUTE` | `0` off; `1` default on; `2` decode-only; `3` multi-only | master switch; `0` is a no-rebuild rollback to baseline |
| `MOE_TURBO_Q4K_PREFETCH` | `0` none; `1` near (T0 256/2 blocks); `2` default mid (T0 512 B / 4 blocks); `3` far (T0 1024 B / 8 blocks); `4` mid T1, `5` bounded cross-row lookahead on multi-token Q4_K/Q5_K tiles | software prefetch |
| `MOE_TURBO_Q4K_VNNI` | `1` default; `0` | force AVX2 variant on an AVX-VNNI CPU (A/B) |
| `MOE_TURBO_Q4K_PER` | 4..32, multiple of 4 | gate/up task rows override when all layer types are covered by this patch |
| `MOE_TURBO_Q4K_DPER` | 4..64 | down task rows override when down type is covered |

Fallback conditions: unsupported weight type/shape/block bytes, non-x86 build,
missing AVX2/AVX-VNNI at runtime, mode `0`, or Q5_K baseline-style mismatch (see below)
all call the original engine code path. `STRATA_POLY_CPU_IQ8=0` / `STRATA_POLY_CPU_IQ8_MIN_M`
are respected for Q5_K's opt-vs-row-dot min-term selection so the patched path produces
the same bits as the baseline selected by those switches.

### Exactness notes

- Q4_K/Q5_K multi-token and Q4_K decode reproduce `dot_q4_K_q8_K_opt`,
  `row_dot_q4k`, `row_dot_q5k` and `dot_q5_K_q8_K_opt` arithmetic bit for bit:
  vectorized scale/min unpack produces the same 16 int16 lanes; VPDPWSSD is the exact
  modulo-2^32 integer sum of VPMADDWD+VPADDD (no overflow in these ranges); per-block
  float FMA and final hsum order are preserved.
- Q5_K has two different baseline min-term roundings: `m=1` uses the opt kernel's
  integer-sum scalar min term; `m>1` (or a down run of length >= `STRATA_POLY_CPU_IQ8_MIN_M`,
  or products when MIN_M=1) uses the 8-row kernel's 4-lane min FMA. The patch mirrors
  the baseline choice and passes the `q5k_rowdot_min` flag accordingly.
- Q5_1/Q8_0: AVX2 uses VPMADDUBSW + VPMADDWD(ones); AVX-VNNI uses VPDPBUSD; both produce
  identical int32 lanes for the sign-trick/5-bit products (no int16 saturation possible).
  Q5_1's scalar `summs += m * s` uses the same source expression/contraction settings as
  `strata::quant` (GCC fast-contract pragma, MSVC/Clang same default flags as quant TUs).
- For finite inputs all outputs are bitwise equal; parity tests use raw random bytes and
  extreme nibbles/bit patterns, finite fp16 scale spectra (including signed zeros,
  subnormals, max finite), and real activation quantizer outputs.

## Local verification performed (Apple M4 arm64, Darwin 27.3, clang 21)

Environment: no Rosetta/QEMU, no x86 execution locally; x86 code was cross-compiled to
assembly and gate-level checked, kernels were executed through the portable emulator.

- Emulated parity (exact `.inc` source compiled for arm64 against emulator):
  `clang++ -std=c++20 -O2 -fno-strict-aliasing -DMOE_TURBO_Q4K_EMU=1 \
    -I inference/experts/compute -I verification/experts/compute -I .work/polystrata/engine/include \
    verification/experts/compute/q4k_emu_avx2.cpp \
    verification/experts/compute/q4k_emu_avxvnni.cpp \
    verification/experts/compute/q4k_emu_test.cpp -o /tmp/q4k_emu_test && /tmp/q4k_emu_test`
  → `q4k_emu_test: 4420 cases, 0 failed`. Same under
  `-O1 -g -fsanitize=address,undefined`: 4420 cases, 0 failed, no sanitizer reports.
- Runtime policy/fallback test (`q4k_dispatch_test.cpp`) run with env values
  `{}` / `COMPUTE=0` / `COMPUTE=2 PREFETCH=1` / `COMPUTE=3 PREFETCH=9` /
  `PREFETCH=4 VNNI=0` / `COMPUTE=weird`: all PASS; on this arm64 host dispatch declines.
- x86 cross-compilation with `clang++ -target x86_64-apple-macos13 -O2 -std=c++20`
  for the new TUs and staged patched `cpu_experts.cpp` (with `-mavx2 -mfma -mf16c
  -mavxvnni` and the usual `STRATA_POLY_HAVE_*` defines): clean, no warnings under
  `-Wall -Wextra`. New exported symbols present as expected.
- Patch applies cleanly after `expert-pipeline.patch`
  (`git -C .work/polystrata apply --check ../../upstream/patches/expert-compute.patch`).
- Static instruction-count checks from clang-generated x86 assembly (VNNI):
  `row_dot_q4k<8>` baseline ~462 instructions/block (8 tokens) with ~110 stack refs vs new
  Q4_K 8-token kernel ~357 dynamic instructions/block (inner loop 16 VPMADDUBSW +
  16 VPDPWSSD, zero stack refs); Q4_K 1-token stripe ~86 instructions/block-row vs ~104
  for baseline x4 (VNNI); Q5_1 one-row baseline loop 29 instructions/row-token-block vs
  new 8-token kernel 131/8 ≈ 16.4 per token-block; Q8_0 NT8 kernel 95/8 ≈ 11.9 per
  token-block vs baseline x4 60/4 = 15 (AVX2) or 17 one-row (VNNI). Actual CPU timing
  must come from the Windows host.

## Not tested locally (required on target Windows machine)

- No native x86 execution (AVX2/AVX-VNNI) on this arm64 Mac; no MSVC/clang-cl build.
- No Windows 4070 Laptop / i9-13900HX end-to-end measurement; no claim of measured
  speedup until `q4k_bench`, `q4k_parity`, `q4k_e2e` run there.
- No real Heretic-v3 GGUF loaded here; verify the routed expert tensor types in the
  actual shard (the patch covers types 7/8/12/13; Q6_K or others fall back to baseline).
- No T-MAC / cold-LUT interaction test on real model (`any_lut_d` guard disables the
  patched down branch and falls back to existing code when T-MAC down is active).

## Windows integration (main process)

1. Apply `upstream/patches/expert-compute.patch` on top of the `.work/polystrata` state
   with `expert-pipeline.patch` applied. No CMake source-list edit is needed for runtime:
   the new headers/`.inc` live in `engine/src/poly/`, and the existing
   `strata_poly_cpu_iq8` units compile them. If the main process copies files instead of
   applying the patch, copy `cpu_q4k_compute.hpp` and `cpu_q4k_compute.inc` into
   `engine/src/poly/` and apply the same three hooks in `cpu_experts.cpp` +
   include lines in `cpu_iq_avx2_8row.cpp` / `cpu_iq_avxvnni_8row.cpp`.
2. Build the engine; run parity/e2e tests (example CMake additions next to the existing
   `poly_cpu_iq8_test` target in `engine/cmake/strata_poly.cmake`; adjust paths):
   ```cmake
   add_executable(q4k_parity <repo>/verification/experts/compute/q4k_parity.cpp src/poly/cpu_experts.cpp)
   target_link_libraries(q4k_parity PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
   target_include_directories(q4k_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
   add_test(NAME q4k_parity COMMAND q4k_parity)

   add_executable(q4k_e2e <repo>/verification/experts/compute/q4k_e2e.cpp src/poly/cpu_experts.cpp)
   target_link_libraries(q4k_e2e PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
   target_include_directories(q4k_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
   add_test(NAME q4k_e2e COMMAND q4k_e2e)

   add_executable(q4k_bench <repo>/verification/experts/compute/q4k_bench.cpp src/poly/cpu_experts.cpp)
   target_link_libraries(q4k_bench PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
   target_include_directories(q4k_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
   ```
   `q4k_parity` and `q4k_e2e` exit 77 if the host/build lacks AVX2; run them on the
   Windows target to verify 0 failures before enabling any performance claim.
3. Microbenchmark: `q4k_bench --threads 15 --pool-mb 256 --min-ms 120` (also `--quick`),
   comparing `MOE_TURBO_Q4K_COMPUTE=0` vs default and sweeping
   `MOE_TURBO_Q4K_PREFETCH=0..5`, `MOE_TURBO_Q4K_VNNI=0/1`.
   Engine end-to-end sweeps: `MOE_TURBO_Q4K_PER` {8,16,32}, `MOE_TURBO_Q4K_DPER`
   {8,16,32}; always re-run `q4k_e2e`/existing parity after tuning.
4. Confirm tensor types in the actual GGUF (e.g. with upstream `terminal/tools/quant_formats.py`
   or `gguf-py`): if routed experts contain formats outside 7/8/12/13, those remain on
   baseline; report their share before interpreting end-to-end gains.

## Rollback / removal

- Rollback without rebuild: `MOE_TURBO_Q4K_COMPUTE=0` (baseline path; bit-identical).
- Per-feature fallback: `MOE_TURBO_Q4K_COMPUTE=2|3`, `MOE_TURBO_Q4K_VNNI=0`,
  `MOE_TURBO_Q4K_PREFETCH=0`.
- Remove this patch if upstream ships equivalent multi-format (Q4_K/Q5_K/Q5_1/Q8_0)
  AVX2/VNNI multi-token and streaming decode kernels with bit-identical parity and
  no slower measured throughput; the patch touches only its new headers plus the three
  small hooks in `cpu_experts.cpp` and two include lines in the iq8 units.
