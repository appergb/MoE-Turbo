# Q6_K cold-expert verification and benchmark sources

Companion tests for `inference/experts/compute/q6k/cpu_q6k_compute.{hpp,inc}` (see the
package README there for the arithmetic contract, runtime switches, integration and
the full tested/untested report).  All files here are standalone; the main process
wires them into CMake.

| File | Purpose | Runs where |
| --- | --- | --- |
| `q6k_emu_simd` extras (`q6k_emu_extras.hpp`) | Missing AVX2-subset intrinsics layered on `../q4k_emu_simd.hpp` | any host |
| `q6k_emu_avx2.cpp`, `q6k_emu_avxvnni.cpp` | Compile the exact `.inc` source for the portable emulator | any host |
| `q6k_emu_test.cpp` | Bitwise parity of both kernel variants vs scalar baseline model: 1012 cases (n, nr, m, random/extreme weights, finite fp16 spectrum, zero/extreme/random-bsums activations, padding, prefetch 0..4) | any host (arm64 M4 verified) |
| `q6k_dispatch_test.cpp` | Runtime env parsing, override precedence, malformed-shape fallback | any host (arm64 M4 verified) |
| `q6k_parity.cpp` | x86 bitwise parity vs `dot_kernel(Q6_K, arith)`, every registered one-row tier kernel, `cpu_iq8_dot_rows(14, ...)`, and tier x4 when available; prefetch sweep | x86 AVX2/AVX-VNNI (exit 77 otherwise) |
| `q6k_e2e.cpp` | `cpu_experts()` mode 0 vs mode 1 bitwise parity for Q6_K/Q4_K/Q5_K/Q5_1/Q8_0 mixes, rows 1/2/5/8, AVX2/VNNI, prefetch modes, repeat17/repeat32 and partial modes 2/3 | x86 patched engine |
| `q6k_bench.cpp` | Cold (256 MiB pool) and warm (2 MiB) real-CPU microbenchmark of baseline vs `new_avx2`/`new_vnni` at engine shapes (gate/up n=2048 32 rows, down n=512 16 rows, 4-row chunks; m=1/8/16), prefetch sweep | x86 patched engine |

## Build on any host (arm64 example; verified locally)

```sh
clang++ -std=c++20 -O2 -fno-strict-aliasing \
  -I inference/experts/compute/q6k -I verification/experts/compute/q6k \
  -I .work/polystrata/engine/include -I .work/polystrata/engine/src \
  verification/experts/compute/q6k/q6k_emu_avx2.cpp \
  verification/experts/compute/q6k/q6k_emu_avxvnni.cpp \
  verification/experts/compute/q6k/q6k_emu_test.cpp -o /tmp/q6k_emu_test
/tmp/q6k_emu_test        # q6k_emu_test: 1012 cases, 0 failed

clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I inference/experts/compute/q6k -I .work/polystrata/engine/include \
  verification/experts/compute/q6k/q6k_dispatch_test.cpp -o /tmp/q6k_dispatch_test
/tmp/q6k_dispatch_test   # q6k_dispatch_test: PASS ...
```

Also verified under `-O1 -g -fno-strict-aliasing -fsanitize=address,undefined`:
`q6k_emu_test: 1012 cases, 0 failed`, no sanitizer reports.

## Build on Windows/x86 (CMake integration by main process)

Link against the existing `verified_cpu_experts` (which links
`strata_poly_cpu_iq8 strata_quant Threads::Threads`) and add
`${POLY_ENGINE}/src/poly` (and optionally
`${CMAKE_SOURCE_DIR}/inference/experts/compute/q6k`) to include directories; the Q6_K
sources must be staged flat in `engine/src/poly/` and `q6k-hook.patch` applied.  This
directory's `CMakeLists.txt` can be added from the parent compute CMakeLists with
`add_subdirectory(q6k)` (it expects `verified_cpu_experts` and `POLY_ENGINE` from the
parent); see the package README for the complete integration steps.

```powershell
q6k_parity.exe          # 0 failures required
q6k_e2e.exe             # 0 failures required
q6k_dispatch_test.exe
q6k_bench.exe --threads 15 --pool-mb 256 --min-ms 120
q6k_bench.exe --threads 20 --pool-mb 256 --min-ms 120 --pf-all
```

`q6k_parity`/`q6k_e2e` return 77 when the host/build lacks AVX2/AVX-VNNI; run them on
the target i9-13900HX before interpreting any benchmark numbers.  No x86 execution
was possible on the arm64 development host.
