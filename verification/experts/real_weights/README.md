# CPU Cold-Expert Real-Weights Verification (`verification/experts/real_weights`)

Reproducible offline verification and low-cost screening toolkit for CPU cold-expert execution (`strata::poly::cpu_experts`) against **real multi-shard GGUF weights** (`strata::GgufModel::open`) and **real MTHOT routing shapes** (`routed-code-01.mthot.gz`, `routed-zh-01.mthot.gz`).

> **Scope disclaimer**: Every latency and bandwidth figure emitted by this tool measures **isolated CPU cold-expert execution only** (without GPU attention/GDN/hot-expert work, PCIe handoff, speculation acceptance, or CPU/GPU overlap). It is **NOT** end-to-end model decode tok/s.

## Architecture (Vertical Slice + Dependency Inversion)

- **C++ native verifier (`native/`)**:
  - `native/domain/`: Pure models, ports (`IWeightStore`, `IManifestSource`, `IBenchKernel`, `IOutputSink`), FIPS-180-4 SHA-256, and platform-independent SplitMix64 activation/weight synthesis.
  - `native/gguf/`: `GgufWeightStore` wrapping `strata::GgufModel::open` (read-only mmap across all shards). Strictly validates the Qwen4-35B-A3B contract (`40` layers × `256` experts × `2048×512`, `Q4_K`/`Q5_K`/`Q6_K`, separate `gate`+`up` or fused `gate_up`, bounded file offsets, zero external scale tensors, `cpu_expert_types_ok`).
  - `native/manifest/`: Zero-dependency strict JSON manifest parser enforcing non-decreasing `row` order (required by `cpu_experts`), duplicate-free experts per row, and exact multiplicity conservation.
  - `native/runner/`: `CpuExpertKernel` (reuses `verified_cpu_experts`: `Workers`, `cpu_experts`, hybrid CPU pinning) and `BenchmarkService` (32 GiB working-set cap `--max-pool-mib`, page-warming of only sampled unique experts, `page_warmed_pool` vs `short_cache` separation, per-iteration finite/nonzero/SHA-256 verification).
  - `native/output/`: `JsonlSink` emitting `session_meta`, `case_result`, and `session_summary` JSONL lines.
  - `native/main.cpp`: Single C++ composition root.
- **Python manifest & matrix comparison (`domain/`, `manifest/`, `compare/`, `adapters/`, `cli.py`)**:
  - `adapters/trace_adapter.py`: Reuses `verification.experts.residency.adapters.MthotLogReader` directly (strips all non-MTHOT text; never reads prompts, generated text, or credentials).
  - `manifest/`: Deterministic fixed case selection across `rows ∈ {1, 2, 4, 8}` (`heavy_jobs`, `median_jobs`, `high_reuse`, `early_layer`) + Gale-Ryser least-loaded duplicate-free synthetic row assignment.
  - `compare/`: Independent-process launcher (scrubs inherited `MOE_TURBO_*` / `STRATA_*` env vars so `static const` caches in `cpu_experts.cpp` are isolated per arm), strict JSONL parser, and mandatory byte-for-byte SHA-256 parity gate (exits `3` on any 1-bit mismatch).

## Root CMake Integration

The top-level build includes this package under `if(POLY_ENGINE)` after `verified_cpu_experts` is available.

Targets added:
- `real_weight_bench_core` (static library, links `verified_cpu_experts` + `strata_artifact`, C++20, MSVC `/W4 /utf-8 /permissive- /EHsc`, inherits `/MT` from root `CMAKE_MSVC_RUNTIME_LIBRARY`)
- `real_weight_cpu_bench` (CLI executable)
- `real_weight_cpu_bench_test` (CTest target, label `moe-turbo`, enabled when `BUILD_TESTING=ON`)

## Windows RTX 4070 Laptop / i9-13900HX Verification Commands

### 1. Build (MSVC 14.42, C++20, `/MT`, native x86 AVX2/AVX-VNNI kernels)

```powershell
cmake -S . -B build/contracts -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBUILD_TESTING=ON `
  -DMOE_NATIVE_EXPERT_TESTS=ON `
  "-DPOLY_ENGINE=$PWD\.work\upstream\polystrata\engine"
cmake --build build/contracts --target real_weight_cpu_bench real_weight_cpu_bench_test
ctest --test-dir build/contracts -R real_weight_cpu_bench_test --output-on-failure
```

### 2. Regenerate or Reuse the Fixed Privacy-Safe Manifest

A fixed manifest generated from `routed-code-01.mthot.gz` and `routed-zh-01.mthot.gz` is provided at:
`verification/experts/real_weights/presets/rtx4070_code_zh_manifest.json`
(`24` fixed cases covering `rows = 1, 2, 4, 8`, `18` layers, `237` deduplicated unique experts ≈ `~480 MiB` page-warmed pool, well inside 32 GiB RAM).

To regenerate identically (or adjust `--max-per-row` / `--rows` / `--max-unique-experts`):

```powershell
python -m verification.experts.real_weights manifest `
  verification/evidence/rtx4070-laptop/routed-code-01.mthot.gz `
  verification/evidence/rtx4070-laptop/routed-zh-01.mthot.gz `
  --out verification/experts/real_weights/presets/rtx4070_code_zh_manifest.json
```

### 3. Single-Process Real-Weight Run (JSONL Output)

Run from the project root with the project environment activated.

```powershell
$model = (Get-ChildItem .runtime\model\weights -Filter '*UD-Q4_K_XL-00001-of-00002.gguf' -File).FullName
if (@($model).Count -ne 1 -or -not $model) { throw "Expected one first UD-Q4_K_XL shard" }
$bench = '.\build\contracts\verification\experts\real_weights\real_weight_cpu_bench.exe'
& $bench `
  --model $model `
  --manifest verification\experts\real_weights\presets\rtx4070_code_zh_manifest.json `
  --threads 16 --pin-workers auto --cache-regime both `
  --iters 15 --warmup 3 --llc-flush-mib 96 --max-pool-mib 2048 `
  --jsonl-out .work\rw-t16.jsonl
```

### 4. Independent-Process Matrix Screening (Mandatory Bitwise SHA-256 Parity)

Built-in presets: `screen_all`, `threads`, `chunking`, `scheduling`, `kernels` (or `--matrix-json custom.json`).

```powershell
# Compact combined screen (~11 isolated processes: threads, cold-wave, cold-team, tail, chunking, kernels)
python -m verification.experts.real_weights compare `
  --bench-bin $bench `
  --model $model `
  --manifest verification\experts\real_weights\presets\rtx4070_code_zh_manifest.json `
  --preset screen_all --base-threads 16 --pin-workers auto `
  --iters 15 --warmup 3 --llc-flush-mib 96 --max-pool-mib 2048 `
  --jsonl-dir .work\rw-screen-jsonl `
  --json-out .work\rw-screen-report.json

# Focused sweeps (each arm runs in a clean isolated process and must match reference SHA-256 bit-for-bit):
#   --preset threads     (4, 8, 12, 16, 20, 24 pinned + 16 unpinned)
#   --preset chunking    (MOE_TURBO_Q4K_PER x MOE_TURBO_Q4K_DPER)
#   --preset scheduling  (COLD_WAVE, COLD_TEAM, WORKER_TAIL=8, STRIPE_PREFETCH, SPIN_US=0)
#   --preset kernels     (Q4K/Q6K on vs upstream off vs AVX2-only vs PF=0/5)
```

To cut sweep cost on slower runs, narrow `--iters 7`, `--cache-regime page_warmed_pool`, or `--rows 1,4,8`.

## Explicit Assumptions & Limitations

1. **MTHOT aggregate counts only**: `*.mthot.gz` logs record per-round per-expert total multiplicity (`occ`) and residency (`res`), not per-row assignment, expert order within a row, router weights, or hidden activations. True per-row routing order cannot be recovered from MTHOT alone.
2. **Deterministic synthetic rows & inputs**: Job-to-row assignment uses least-loaded balancing (duplicate-free per row, exact multiplicity match, row load ≤ 8). Input activations and positive router weights are synthesized via SplitMix64 from a fixed seed; they exercise real GGUF weight layouts and kernel arithmetic, not live prompt hidden states.
3. **Cache regimes**:
   - `page_warmed_pool`: Pre-faults only the sampled unique GGUF expert pages into RAM (capped by `--max-pool-mib`, default `2048 MiB`), then flushes CPU caches across all workers (`--llc-flush-mib 96`) before each round-robin timed call to approximate RAM-resident, LLC-cold DRAM streaming without NVMe page faults.
   - `short_cache`: Repeats each case back-to-back without cache eviction to isolate L2/L3-warm compute and scheduling overhead.
4. **Strict bitwise equality gate**: Any candidate arm whose float output SHA-256 differs by even one bit from the reference arm causes `compare` to exit with code `3`. Note that comparing `STRATA_POLY_CPU_IQ8=0` vs `1` on `Q5_K` multi-token cases may intentionally differ due to baseline min-term rounding; default presets compare bit-exact paths.
5. **Not model speed**: Winners from this microbenchmark screen must be re-validated on the full Windows CUDA + CPU engine before making end-to-end tok/s claims.
