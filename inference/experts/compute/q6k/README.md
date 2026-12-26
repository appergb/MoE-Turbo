# CPU cold-expert Q6_K compute (MoE Turbo)

This package adds runtime-dispatched AVX2 / AVX-VNNI CPU kernels for the **Q6_K**
(GGML type 14) routed-expert matrices found in Unsloth UD-Q4_K_XL files (Qwen4-35B-A3B
Heretic-v3 has 24/123 expert matrices as Q6_K, 210-byte blocks of 256 values).  It is
the Q6_K companion to the existing `../cpu_q4k_compute.*` kernels and preserves the
engine's CPU/GPU expert routing, task sizes, arithmetic order and GDN path.

## Files and single source

- `cpu_q6k_compute.hpp` — declarations, runtime switches/overrides, guarded dispatch.
- `cpu_q6k_compute.inc` — kernel implementation; compiled twice by the already-built
  `src/poly/cpu_iq_avx2_8row.cpp` (AVX2+FMA+F16C, suffix `_avx2`) and
  `src/poly/cpu_iq_avxvnni_8row.cpp` (AVX-VNNI, suffix `_avxvnni`).  No new CMake target
  or CMake source-list change is required for the runtime library.
- `../../../../upstream/patches/q6k-hook.patch` (repository root `upstream/patches/`)
  — standalone patch against the `.work/polystrata` state after `expert-compute.patch`:
  it adds the two `.inc` include blocks to the SIMD units and the two minimal hooks in
  `cpu_experts.cpp` (`products()` and the down run).

Verification sources live in `verification/experts/compute/q6k/` (emulator parity,
runtime-policy test, x86 parity, x86 end-to-end parity, cold/warm benchmark).

## Format and exact numeric contract

Q6_K block (`block_q6_K`, 210 B / 256 values): `ql[128]` at 0, `qh[64]` at 128,
`scales[16]` signed int8 at 192, fp16 `d` at 208.  Activation is Q8_K (`block_q8_K`,
292 B): fp32 `d`, int8 `qs[256]`, int16 `bsums[16]`.

Every writer reproduces bit for bit the arithmetic of the baseline kernels selected
by `strata::quant::dot_kernel()` and `cpu_iq8_dot_rows()` on the same ISA tier for
finite inputs:

- `dot_q6_K_q8_K_opt` (AVX2 tier, used for `m == 1` on AVX2 and AVX-VNNI CPUs because
  the AVX-VNNI tier has no Q6_K entry) and the 8-row `row_dot_q6k<NT>` (AVX2,
  AVX-VNNI; AVX-512 VNNI/VBMI units give the same bits) compute the identical per-block
  8-lane int32 value:
  - `sumi = -((madd_epi16(bsums, scales16)) << 5)` plus, for each of the 8 32-value
    chunks, `madd_epi16(maddubs_epi16(q6_unsigned, q8_signed), scale16)`.
  - `q6 = (ql_nibble) | ((qh_2bits) << 4)`, unsigned 0..63; `q8` signed -128..127;
    pair products never saturate int16: max `63 * 127 * 2 = 16002 < 32767`.
  - All integer adds are modulo 2^32.  The `-opt` order `(s0 + s1) - sclsub` and the
    row-dot order `(-sclsub) + ...` are therefore bit-identical.  VPDPWSSD accumulates
    the identical modulo-2^32 bits as VPMADDWD + VPADDD.
  - One per-block float FMA: `d = y.d * h2f(x.d)` (F16C `_mm_cvtph_ps` on the AVX2
    tier), `acc = fmadd(d, cvtepi32_ps(sumi), acc)`; final horizontal sum uses the
    exact `hsum_float_8` lane order (`((a4+a0)+(a6+a2)) + ((a5+a1)+(a7+a3))`).
- One-token `dot_q6_K_q8_K_opt` and multi-token `row_dot_q6k` agree; our kernel emits the
  same bits for `m = 1`, `m > 1` and every `nr`, out stride and prefetch mode.
- The kernel only replaces arithmetic with identical bits.  `cpu_experts()` still does
  the same routing, expert/token accumulation order, task shape and GDN work; the hook
  does not modify CPU/GPU selection or the engine's final reduction.

## Kernel strategy

- **Multi-token tile (`m > 1`)** — up to 8 tokens share one decoded weight block
  (`q6k_multi_tile<NT, PF>`): the 8 int32 `sumi[t]` live in registers during the block
  and the 8 float `accf[t]` are staged in memory between blocks, so the per-block
  register budget stays within 16 YMM without spilling the integer accumulators.
  Scales are converted to int16 once per block (`vpmovsxbw`) and selected with four
  32-byte `vpshufb` masks instead of per-chunk `vpshufb + vpmovsxbw`; the 6-bit `qh`
  extraction uses only two byte constants (`0x0F`, `0x30`) with post-shift masks,
  removing the baseline's five mask registers.  AVX-VNNI uses a forced VEX `vpdpwssd`
  (`q6k_iq_acc` inline asm on GCC/Clang) so LLVM cannot expand it back into
  `vpmaddwd + vpaddd`; AVX2 uses `vpmaddwd + vpaddd`.  `m > 8` tiles in groups of 8
  (same as the baseline; `m=16` reads the weight row a second time from L1/L2).
- **One-token row-stream (`m == 1`)** — `q6k_act1_impl<PF>` streams all `nr` rows as one
  contiguous sequence of 210-byte blocks: 4 independent int32 accumulator chains hide
  VPDPWSSD/VPMADDWD latency, integer sums fold once per block into the float FMA, and
  the rolling software-prefetch pointer continues from the tail of one row into the next
  row instead of restarting per row.
- **Cold-weight prefetch** — each 210-byte block can span five cache lines.  Every
  prefetched block issues four line prefetches (`+0,+64,+128,+192`; the next adjacent
  block's `+0` covers the fifth line of an offset >46 block), and `q6k_prefetch_head`
  preloads the first `distance` blocks before the loop starts so cold DRAM latency begins
  filling at kernel entry rather than being demand-stalled.  The rolling pointer is
  bounds-guarded against `w + nr * row_bytes`, so no prefetch address passes the
  allocation.  All `nr` rows are contiguous (`row_bytes == nb * 210`), so the flat
  block stream is exactly the weight bytes.

Prefetch mode mapping (`MOE_TURBO_Q6K_PREFETCH`, also honored for multi-token):

| Mode | Hint | Distance |
| --- | --- | --- |
| 0 | none | — |
| 1 | T0 | 2 blocks (420 B) |
| 2 (default) | T0 | 4 blocks (840 B) |
| 3 | T0 | 8 blocks (1680 B, closest to the baseline's 2048 B ahead) |
| 4 | T1 | 4 blocks (840 B) |

## Runtime switches

Read once and cached (test overrides via `override_mode`, `override_prefetch`,
`override_vnni` are atomic and shared across TUs):

| Environment variable | Values | Effect |
| --- | --- | --- |
| `MOE_TURBO_Q6K_COMPUTE` | `0` off; `1` default; `2` decode-only (`m == 1`); `3` multi-only (`m > 1`) | master switch; `0` is a no-rebuild rollback to baseline |
| `MOE_TURBO_Q6K_PREFETCH` | `0..4` (table above) | weight stream prefetch distance/hint |
| `MOE_TURBO_Q6K_VNNI` | `1` default; `0` | force AVX2 variant on an AVX-VNNI CPU (A/B) |

Fallback conditions (every one returns `false` from `products_dispatch` or leaves the
caller's baseline branch in place): type != 14, `n <= 0` or `n % 256 != 0`,
`row_bytes != (n / 256) * 210`, `nr <= 0`, `m <= 0`, null buffers, `out_stride < m`,
mode 0/2/3 exclusions, non-x86 build (`STRATA_POLY_HAVE_CPU_IQ8` absent), missing
AVX2/AVX-VNNI at runtime (`strata::quant::isa_ok`), or T-MAC LUT down
(`any_lut_d`, T-MAC capture in `products()` is untouched).

## Integration (main process)

The existing `inference/experts/compute/*`, CMake and `upstream/prepare.py` are not
modified by this package.  Recommended integration on the prepared tree:

1. Stage `.work/upstream/polystrata` with `upstream/prepare.py` as usual
   (state after `expert-pipeline.patch` + `expert-compute.patch`).
2. Copy the two runtime sources into `engine/src/poly/` (flat, next to
   `cpu_q4k_compute.*`):
   - `inference/experts/compute/q6k/cpu_q6k_compute.hpp` -> `engine/src/poly/cpu_q6k_compute.hpp`
   - `inference/experts/compute/q6k/cpu_q6k_compute.inc` -> `engine/src/poly/cpu_q6k_compute.inc`
   Add the same copy to `upstream/prepare.py`'s `overlay()` next to the q4k copy, e.g.:
   ```python
   for name in ("cpu_q4k_compute.hpp", "cpu_q4k_compute.inc"):
       ...
   for name in ("cpu_q6k_compute.hpp", "cpu_q6k_compute.inc"):
       src = ROOT / "inference/experts/compute/q6k" / name
       if not (poly / name).exists() or src.read_bytes() != (poly / name).read_bytes():
           shutil.copyfile(src, poly / name)
   ```
3. Apply the hook patch to the staged upstream tree:
   `git -C .work/polystrata apply --whitespace=error upstream/patches/q6k-hook.patch`
   It contains only:
   - `engine/src/poly/cpu_iq_avx2_8row.cpp` / `cpu_iq_avxvnni_8row.cpp`: include
     `cpu_q6k_compute.inc` after the q4k include with `MOE_TURBO_Q6K_VNNI` and
     `MOE_TURBO_Q6K_NAME` (both units are already compiled with the needed ISA flags).
   - `engine/src/poly/cpu_experts.cpp`: `#include "cpu_q6k_compute.hpp"`, one
     `products_dispatch` line beside the q4k dispatch, and one Q6_K down branch beside
     `q4k_down` looping `r += 4` rows and `i += m` tokens and writing the same
     `one[(q0+q)*n + use]` layout as the q4k hook.
   No CMake runtime change is required; the existing `cpu_experts.cpp` compile
   definitions propagate `STRATA_POLY_HAVE_CPU_IQ8` / `_VNNI` to the header.
4. Add the verification targets (example for the existing
   `verification/experts/compute/CMakeLists.txt`, which already defines
   `verified_cpu_experts` and links `strata_poly_cpu_iq8` / `strata_quant`):
   ```cmake
   foreach(name IN ITEMS q6k_parity q6k_e2e q6k_dispatch_test)
     add_executable(${name} "${name}.cpp")
     target_include_directories(${name} PRIVATE "${POLY_ENGINE}/src/poly"
                                                  "${CMAKE_SOURCE_DIR}/inference/experts/compute/q6k")
     target_link_libraries(${name} PRIVATE verified_cpu_experts)
     add_test(NAME ${name} COMMAND ${name})
     set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
   endforeach()
   add_executable(q6k_bench "${CMAKE_CURRENT_SOURCE_DIR}/q6k/q6k_bench.cpp")
   target_include_directories(q6k_bench PRIVATE "${POLY_ENGINE}/src/poly"
                                                "${CMAKE_SOURCE_DIR}/inference/experts/compute/q6k")
   target_link_libraries(q6k_bench PRIVATE verified_cpu_experts)
   ```
   (Place the sources under `verification/experts/compute/q6k/` or flatten their paths
   accordingly; the existing `verification/experts/compute/CMakeLists.txt` is owned by
   the main process.)  The portable `q6k_emu_test` builds on arm64/any host without
   engine linkage:
   ```sh
   clang++ -std=c++20 -O2 -fno-strict-aliasing \
     -I inference/experts/compute/q6k -I verification/experts/compute/q6k \
     -I .work/polystrata/engine/include -I .work/polystrata/engine/src \
     verification/experts/compute/q6k/q6k_emu_avx2.cpp \
     verification/experts/compute/q6k/q6k_emu_avxvnni.cpp \
     verification/experts/compute/q6k/q6k_emu_test.cpp -o /tmp/q6k_emu_test && /tmp/q6k_emu_test
   ```
5. Build and run the x86 tests on the Windows host (`q6k_parity`, `q6k_e2e` exit 77 if
   the build/CPU lacks AVX2; `q6k_dispatch_test` builds everywhere).  Verify the real
   GGUF tensor type distribution again (24/123 expert matrices Q6_K expected; other
   types stay on their existing q4k/q6k fallbacks).

## Verification and benchmark (run on target; no local speed claim)

- `q6k_emu_test` (M4 arm64 emulator, exact `.inc` source): **1012 cases, 0 failed** at
  `-O2`, and 1012 cases, 0 failed under `-O1 -g -fsanitize=address,undefined` (no
  sanitizer reports).  Covers Q6_K `n ∈ {256,512,2048,4096}`, `nr ∈ {1,3,4}`,
  `m ∈ {1..16}` tiles, finite fp16 special scales, extreme weight bytes, zero/extreme
  activations, random inconsistent `bsums`, padding preservation and prefetch modes 0..4,
  for both AVX2 and AVX-VNNI emulation.
- `q6k_dispatch_test` (arm64, no x86 macros): PASS for env combinations
  `{}`, `COMPUTE=0`, `COMPUTE=2 PREFETCH=1`, `COMPUTE=3 PREFETCH=9`,
  `PREFETCH=4 VNNI=0`, `COMPUTE=weird`; all malformed shapes decline.
- x86 cross-compilation with Apple clang 21 (`-target x86_64-apple-macos13 -O2
  -mavx2 -mfma -mf16c [-mavxvnni]`): the two kernel units, the staged patched
  `cpu_experts.cpp` (`-Wall -Wextra`; one pre-existing `cum` unused warning in
  `cpu_experts.cpp`), `q6k_parity.cpp`, `q6k_e2e.cpp`, `q6k_bench.cpp` compile cleanly;
  the new exported symbols are present.  A static assembly check shows the VNNI kernel
  emits true `vpdpwssd` in all 64 chunk slots per 8-token block (the baseline LLVM build
  expands much of them to `vpmaddwd + vpaddd`), folds most activation loads into
  `vpmaddubsw` memory operands, and stages the 8 `accf` vectors in memory between blocks
  while keeping the int32 sums in registers during each block's chunk loop.  These are
  instruction-count observations only, not timing.

**Not tested locally (x86 execution required; run these on Windows):**
- No native x86 AVX2/AVX-VNNI execution exists on this arm64 M4 (no Rosetta/QEMU), no
  MSVC/clang-cl build, no `q6k_parity`/`q6k_e2e` run, and no Windows 4070 Laptop /
  i9-13900HX measurements.  Do not cite speedups until `q6k_bench` and the engine
  end-to-end measurements run there.

### Windows command checklist

```powershell
# bitwise tests (0 failures required)
q6k_parity.exe
q6k_e2e.exe
q6k_dispatch_test.exe

# cold/warm microbenchmark: baseline vs new_avx2/new_vnni, 256 MiB pool and 2 MiB warm
q6k_bench.exe --threads 15 --pool-mb 256 --min-ms 120
q6k_bench.exe --quick
q6k_bench.exe --threads 20 --pool-mb 256 --min-ms 120 --pf-all

# engine end-to-end model run; A/B without rebuild:
#   MOE_TURBO_Q6K_COMPUTE=0  baseline
#   MOE_TURBO_Q6K_COMPUTE=1  default (also sweep PREFETCH=0..4, VNNI=0/1)
```

`q6k_bench` reports ns/task, GB/s (bytes read / ns), speedup ratio vs baseline and
GMAC/s for `m > 1`; cold = 256 MiB weight pool cycled by cursor, warm = 2 MiB buffer in
cache.  Also run `q6k_e2e`/engine acceptance with `STRATA_POLY_CPU_IQ8=0` and
`STRATA_POLY_CPU_IQ8_MIN_M=1` on at least one pass: Q6_K's opt and row-dot baselines
have equal bits, so the optimized results must remain bit-identical to baseline there
too (the parity/e2e tests already compare against both baseline functions).

## Rollback / removal

- No-rebuild rollback: `MOE_TURBO_Q6K_COMPUTE=0` (baseline Q6_K path; bit-identical).
- Per-feature fallback: `COMPUTE=2|3`, `MOE_TURBO_Q6K_VNNI=0`, `PREFETCH=0`.
- Source removal: delete the two files under `engine/src/poly/` and revert
  `upstream/patches/q6k-hook.patch`; the q4k hook and all existing engine code stay
  untouched.
