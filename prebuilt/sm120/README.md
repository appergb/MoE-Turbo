# Qwen4-8G-Turbo sm_120 (RTX 50 / Blackwell) prebuilt engine

This directory contains an isolated, drop-in rebuilt engine for NVIDIA RTX 50-series GPUs
(compute capability 12.0, `sm_120`). Everything here is additive: the existing `sm_89`
files at `native/build-info.json` and `native/qwen4-sm89.patch` are left untouched.

The official prebuilt `lowbit/poly/qwen4-sm89.exe` in `TRIPqing/Qwen4-8G-Turbo-Win64`
contains only `sm_89` SASS cubins (no PTX), so it fails on RTX 50 cards with
`CUDA error: no kernel image is available`. This rebuild applies this repository's own
`native/qwen4-sm89.patch` (unchanged, SHA-256
`c4686a3f55ce9502626914d6d24c81d0980e6abb73dca3fa87369c728f8eddb6`) to upstream
`simplexai-labs/PolyStrata` commit `5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30` and compiles
it with `-DCMAKE_CUDA_ARCHITECTURES=120` using CUDA Toolkit **13.2.86** (CUDA 12.8-built
sm_120 engines are known to crash on long prompts) and MSVC 14.44 (VS 2022 Build Tools),
with `STRATA_PORTABLE=ON` (static CRT, matching the release binary).

## Contents

```
prebuilt/sm120/qwen4-sm89.exe   rebuilt engine (sm_120, 102,152,192 bytes = 97.42 MiB)
prebuilt/sm120/build-info.json  updated build metadata (target_arch=sm_120, cuda_version=13.2.86, new installed_sha256)
prebuilt/sm120/verify_sm120.py  PE/.nv_fatb parser used to verify sm_120 cubins
prebuilt/sm120/BUILD-FLAGS.txt  full toolchain, configure/build commands and verification results
prebuilt/sm120/SHA256SUMS.txt   SHA-256 of this directory's files
```

The filename `qwen4-sm89.exe` is intentionally preserved because `local.py` hardcodes
`lowbit/poly/qwen4-sm89.exe`; the directory name `prebuilt/sm120/` and `build-info.json`
identify the actual architecture. This directory contains NO model weights; it is safe to
share as a build/PR artifact.

## Verification

```
python prebuilt/sm120/verify_sm120.py prebuilt/sm120/qwen4-sm89.exe
# file: prebuilt/sm120/qwen4-sm89.exe
# size: 102152192 bytes (97.42 MiB)
# sha256: 0fff4317e3c3e1f50abde4dec12a7e0921ece44bff3b61a57528340cb5bf17bd
# machine: x64
# sections: .text, .rdata, .data, .pdata, .nv_fatb, .nvFatBi, .fptable, .rsrc, .reloc
# .nv_fatb: file_offset=10438144 size=91699712 bytes (87.45 MiB)
# EM_CUDA ELF64 cubins found: 29 (raw ELF64 hits: 29)
#   sm_120: 29 cubin(s)
# sample e_flags (EM_CUDA): 0x06007802
# PASS: sm_120 cubin present - engine targets RTX 50 / Blackwell
```

Expected PE imports: `cublas64_13.dll` and `KERNEL32.dll` only (static MSVC CRT).
Runtime requires `cublas64_13.dll` / `cublasLt64_13.dll` from CUDA 13 (already shipped in
the portable package under `lowbit/tn/llama.cpp/build/bin/`, which
`qwen_local/lowbit_engine.py` adds to `PATH`).

### Validation performed

- `Qwen4.cmd check --full`: exit code 0; 15 production files verified by SHA-256
  (including `qwen4-sm89.exe 102152192`); `912 published tensors, 40 layers, 256 experts
  each, IQ4_NL PLE, high template OK`.
- Runtime smoke test on an RTX 5060 Laptop GPU (8 GB, `sm_120`) with context 131072:
  `/v1/health` returned `state=ready loaded=true`; `/v1/models` listed `Qwen4-35B-A3B`;
  `POST /v1/chat/completions` with `stream=true` returned `HTTP 200 text/event-stream`.
  Direct streaming gave first token in 3.54 s and completed in 4.29 s with answer
  `1+1等于2。`; `reasoning_content` streaming was also exercised successfully.

## Integration into the portable package

1. Back up the original: `lowbit/poly/qwen4-sm89.exe` ->
   `lowbit/poly/qwen4-sm89.exe.orig-sm89.bak`.
2. Replace `lowbit/poly/qwen4-sm89.exe` with `prebuilt/sm120/qwen4-sm89.exe`.
3. In your local installation, update `native/build-info.json`: either copy
   `prebuilt/sm120/build-info.json` over it, or set `installed_sha256` to
   `0fff4317e3c3e1f50abde4dec12a7e0921ece44bff3b61a57528340cb5bf17bd`,
   `target_arch` to `sm_120`, and `cuda_version` to `13.2.86`.
4. Run `Qwen4.cmd check --full`.

## Rebuilding from source

Apply `native/qwen4-sm89.patch` on top of PolyStrata
`5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30` and build with the flags in
`prebuilt/sm120/BUILD-FLAGS.txt`. No source changes beyond the repository's existing patch
were needed for `sm_120`.
