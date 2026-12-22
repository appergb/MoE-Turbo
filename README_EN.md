<div align="center">

<img src="assets/logo.svg" alt="Qwen4-8G-Turbo Logo" width="128" height="128" />

<h1>Qwen4-8G-Turbo</h1>

<p><strong>Flagship 35B Uncensored Local AI Engine — Built to Run on Any 8GB VRAM Laptop</strong></p>

<p>
  No 4090. No cloud subscription. No GPU cluster. Run full-capability <strong>Qwen4-35B-A3B (Uncensored)</strong><br />
  on an everyday <strong>8GB VRAM laptop</strong> at up to <strong>186.67 tok/s</strong>, with a full <strong>1,048,576 context window</strong>, <strong>99.80% Agent Prefix Cache</strong>, and native multimodality.
</p>

<p>
  <strong>8GB VRAM Ready · 186.67 tok/s Peak Decode · 1M Context &amp; 99.80% Agent Prefix Cache</strong>
</p>

<p>
  <a href="https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64"><strong>Hugging Face Portable</strong></a>
  &nbsp;·&nbsp;
  <a href="#-verified-benchmarks"><strong>Benchmarks</strong></a>
  &nbsp;·&nbsp;
  <a href="#-architecture-highlights"><strong>Architecture</strong></a>
  &nbsp;·&nbsp;
  <a href="#-quick-start"><strong>Quick Start</strong></a>
  &nbsp;·&nbsp;
  <a href="#-open-source-roadmap"><strong>Roadmap</strong></a>
  &nbsp;·&nbsp;
  <a href="README.md">简体中文</a> / <strong>English</strong>
</p>

<p>
  <a href="https://github.com/appergb/Qwen4-8G-Turbo/stargazers"><img src="https://img.shields.io/github/stars/appergb/Qwen4-8G-Turbo?style=flat-square&logo=github&color=8957e5&label=stars" alt="GitHub Stars" /></a>
  <a href="https://github.com/appergb/Qwen4-8G-Turbo/releases"><img src="https://img.shields.io/badge/release-v1.1.1--turbo-2563eb?style=flat-square" alt="Release v1.1.1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/source%20code-Open%20Sourced-16a34a?style=flat-square" alt="Source Code Open Sourced" />
</p>

<p>
  <img src="https://img.shields.io/badge/VRAM-8GB%20Ready-0f172a?style=flat-square&logo=nvidia&logoColor=76b900" alt="8GB VRAM Ready" />
  <img src="https://img.shields.io/badge/Decode-186.67%20tok%2Fs-06b6d4?style=flat-square" alt="Decode 186.67 tok/s" />
  <img src="https://img.shields.io/badge/Prefill-2%2C989%20tok%2Fs-3b82f6?style=flat-square" alt="Prefill 2989 tok/s" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576-6366f1?style=flat-square" alt="1M Context" />
  <img src="https://img.shields.io/badge/Prefix%20Cache-99.80%25%20Hit-10b981?style=flat-square" alt="99.80% Prefix Cache" />
  <img src="https://img.shields.io/badge/API-OpenAI%20Compatible-111827?style=flat-square" alt="OpenAI Compatible" />
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-0078d4?style=flat-square&logo=windows&logoColor=white" alt="Windows 10/11" />
</p>

<br />

<img src="assets/cover_1920x1080.png" alt="Qwen4-8G-Turbo Flagship Banner" width="100%" />

</div>

---

> [!IMPORTANT]
> **🚀 Latest Update (2026-12-22): Multi-protocol inference gateway, Phase 8 Precision & Long-Context Upgrades, and Chunked Resident Prefill Optimizations are LIVE on `main`!**
>
> - **Multi-protocol inference gateway**: Serves OpenAI Responses, Chat Completions, text Completions, Anthropic Messages and Gemini content generation with constant-time SHA-256 multi-key Bearer auth & tenant isolation, `/v1/conversations`, plaintext reasoning replay (no encrypted reasoning), and 16-image active vision sliding window. See [DEPLOYMENT.md](DEPLOYMENT.md).
> - **Precision Upgrades (`all` Top-1 vs BF16 ref, 3,591 positions: `89.17% → 90.09%`, Code `100.00%`)**:
>   - **PLE n-gram table**: `IQ4_NL` → **`Q8_0`** (`7.58% → 0.53%` row error vs BF16, `14×` lower)
>   - **Hyper-Connections (HC)**: `--hc-fp8` removed, native **`Q8_0`** (`STRATA_POLY_HC_NATIVE=1`)
>   - **Dense trunk**: lossless **Q8_0 planar repack** (`--dense-requant off`, no requant loss, faster INT8 Tensor Core prefill)
>   - **KV / Index / Snap / Checkpoint**: KV **`Q8_0`** · QSA `idx_pool` **`BF16`** · `--snap-dtype bf16` · `--checkpoint-dtype q8_0`
> - **Long-Context & VRAM Budget Upgrades (180K clean benchmark)**:
>   - **Bit-exact block cache**: single-slot `>= 64K` auto-enables **`--kv-block-cache 4096 --kv-block-stage-above 0`** (keeps CUDA graphs & DFlash2; `+60%` bulk at 100K, `+61%` at 160K, `+43%` bulk & `+21%` decode at 180.3K)
>   - **WDDM DXGI protection**: removed `--vram-physical`, dynamic `--vram-reserve-mib` (`448`/`384`/`512`) prevents WDDM spillover to system RAM
>   - **Dynamic cold-expert mirror**: `STRATA_POLY_MIRROR_PIN_GIB` auto-sizes pinned RAM from `(context, slots)` (`~7.98 GiB` / `4,832` experts at 256K single-slot)
> - **Editable Context Config & Effort Passthrough**:
>   - Context length lives in **[`config/context.txt`](config/context.txt)** (default **`262144` / 256K**; supports integers `8192`–`1048576`, `0` for 1M, or `128k` / `256k` / `1m`), re-read automatically on every restart.
>   - **`DEFAULT_EFFORT = None`** (passes through client `reasoning.effort` instead of forcing server-side `xhigh`).
> - **2026-12-22 Production Inference Optimizations**: Unified `config.md` profile with **chunked resident prefill** (`STRATA_POLY_READ_MIB=512`, ~16K-token chunks, up to 10 resident packs in VRAM eliminating residual PCIe round-trips) and **per-pack deferred GR residual write**; RTX 4070 Laptop 8GB Linux results: 16K prefill **5.33s** (~3,070 tok/s), 64K **19.28s**, 256K needle TTFT **82.1s** with recall, short decode **157 tok/s**, and all 4-way concurrent Agent quality checks passed.
> - **Note**: Hugging Face still hosts the `v1.1.1-turbo` base archives; `native/qwen4-sm89.patch` is updated to the 2026-12-22 snapshot (chunked resident prefill, deferred GR write, and Linux/CUDA production optimizations).
>
> **Build from source**  Run `deploy/linux/prepare-source.sh /tmp/PolyStrata` with a new destination, then `QWEN_CUDA_ARCH=89 QWEN_BUILD_JOBS=3 deploy/linux/build-engine.sh /tmp/PolyStrata` for SM89. Requires Git, Python 3, CUDA 12.x, CMake 3.24+, Ninja and GCC/G++ 13. The pinned patch includes `prefill_prof.hpp`. Profiling is off by default. See the [upstream MIT license](native/PolyStrata-LICENSE).

---

## ✨ Why Qwen4-8G-Turbo?

| Metric | Verified Result | Highlights |
| :--- | :---: | :--- |
| ⚡ **Peak Decode Speed** | **`186.67 tok/s`** | **`154.24 tok/s`** mean across 12 HumanEval tasks (**`2.16×`** faster than baseline) |
| 🚀 **Peak Prefill Throughput** | **`2,989 tok/s`** | Nearly 3,000 tok/s at 16K cold start; ~2,000 tok/s sustained at 32K–48K |
| 🧠 **1M Context Window** | **`1,048,576`** | Full 1M context with **`100%`** Needle-in-a-Haystack recall at 49K / 64K |
| 🎯 **Agent Prefix Cache** | **`99.80%` Hit Rate** | **`192.4 ms`** warm resume on 15.7K turns (**`17.7×`** TTFT speedup, **7.60M+** cached tokens reused) |
| 🏆 **Intelligence & Agent Readiness** | **`100%` Pass** | HumanEval **`12/12`** · Autonomous Agent **`32/32`** · Tool Calling **`30/30`** |
| 💻 **Hardware Requirement** | **`8GB VRAM`** | Runs smoothly on a standard **RTX 4070 Laptop 8GB** (`7,799 / 8,188 MiB`, **`48°C`**) |
| 🔓 **Uncensored · Reasoning · Multimodal** | **Out of the Box** | Uncensored model · Client-passthrough `reasoning.effort` · Native Vision / PDF / Video |

---

## 📊 Verified Benchmarks

> Every chart below is captured directly from a real **8GB VRAM consumer laptop (NVIDIA GeForce RTX 4070 Laptop GPU 8GB)** running live streaming HTTP inference.

<p align="center">
  <img src="assets/benchmarks/01_decode_speed_benchmark.png" alt="Decode Speed Benchmark" width="100%" />
</p>
<p align="center">
  <img src="assets/benchmarks/02_prefill_and_1m_context.png" alt="Prefill & 1M Context Benchmark" width="100%" />
</p>
<p align="center">
  <img src="assets/benchmarks/03_agent_prefix_cache.png" alt="Agent Prefix Cache Benchmark" width="100%" />
</p>
<p align="center">
  <img src="assets/benchmarks/04_intelligence_and_agent_combat.png" alt="Intelligence & Agent Verification" width="100%" />
</p>
<p align="center">
  <img src="assets/benchmarks/05_8gb_vram_live_telemetry.png" alt="8GB VRAM Live Telemetry" width="100%" />
</p>

---

## 🏗️ Architecture Highlights

```mermaid
flowchart LR
    A["AI Clients & Agents<br/>Cline · Roo Code · OpenCode<br/>Continue · Cherry Studio"] -->|"OpenAI Responses API<br/>POST /v1/responses"| B["Qwen4-8G-Turbo Gateway<br/>Client Effort Passthrough<br/>16-Image Vision Window"]
    B --> C{"Prefix Cache Hit?<br/>99.80% Hit"}
    C -->|"Warm Hit · 192.4 ms"| D["Zero-Recompute Resume<br/>17.7× TTFT Speedup"]
    C -->|"Cold Start · 2,989 tok/s"| E["High-Throughput Prefill"]
    D --> F["8GB VRAM Execution Core<br/>Dual-Tier Context Pool<br/>1,048,576 Context Window"]
    E --> F
    F -->|"186.67 tok/s Peak Stream"| A
```

---

## 🚀 Quick Start

1. **One-Click Install & Incremental Sync from Hugging Face (Recommended, supports `hf-mirror.com` auto-acceleration + SHA-256 skip)**:
   - 👉 **[Hugging Face Hub (`TRIPqing/Qwen4-8G-Turbo-Win64`)](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64)** (China mirror: **[`hf-mirror.com`](https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64)**)
   - Run `Install-From-HuggingFace.ps1` (zero prerequisites; uses built-in Windows `curl.exe` & `tar.exe`):
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
     ```
2. **Launch & Connect**: Run `.\Qwen4.cmd start` (or double-click the desktop launcher shortcut) and point any OpenAI-compatible tool (Cline, Roo Code, OpenCode, Continue, Cherry Studio) to `http://127.0.0.1:8051/v1` with model ID `Qwen4-35B-A3B`.

---

### Agent integration

Use `/v1/responses` for stateful turns, `/v1/chat/completions` for Chat, `/v1/completions` for single text prompts, `/v1/messages` for Anthropic Messages, or `/v1beta/models/Qwen4-35B-A3B:generateContent` for Gemini. Check `/v1/capabilities` for available routes. Messages also accepts `x-api-key` and Gemini accepts `x-goog-api-key`.

Tool-enabled requests stream long answers after a short initial buffer. Tool arguments and structured output are validated before delivery. Set `X-Qwen-Stream-Mode: live` for incremental text. A validation failure before headers returns HTTP 502. Once streaming begins, check the terminal event and finish reason before using the result. Treat a missing terminal event as a failure.

## 🗺️ Open-Source Roadmap

- [x] **Phase 1**: Verified 8GB VRAM flagship benchmarks & zero-dependency Windows portable package release
- [x] **Phase 2**: Full source code drop + Phase 8 precision/long-context upgrades (`PLE Q8_0`, native `Q8_0` HC, lossless `Q8_0` planar trunk with `--dense-requant off`, `--kv-block-cache 4096`, `config/context.txt`) and multi-protocol gateway
- [x] **Phase 3 — Cross-Platform Expansion (in progress)**:
  - [x] Linux / CUDA one-command production deployment (`deploy/linux/`)
  - [x] Read-only monitoring dashboard `/dashboard` and `/v1/metrics`
  - [ ] Docker image, multi-GPU presets & 12GB / 16GB / 24GB VRAM auto-tiers

---

## 📈 Star History

<div align="center">
  <a href="https://star-history.com/#appergb/Qwen4-8G-Turbo&Date">
    <img src="https://api.star-history.com/svg?repos=appergb/Qwen4-8G-Turbo&type=Date" alt="Star History Chart" width="100%" />
  </a>
</div>

---

## 📄 License

Distributed under the [Apache License 2.0](LICENSE).
