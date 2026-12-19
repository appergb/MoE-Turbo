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
  <a href="https://pan.quark.cn/s/e633f08abe26"><strong>Quark Drive (CN)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL"><strong>Google Drive</strong></a>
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
> **🚀 `v1.1.1-turbo` (2026-12-17) Full Source Code, Hybrid DDR5 1M Lossless `q8_0` KV & Hardware-Bandwidth Release is LIVE!**
>
> - **Full source code is now live in this repository**: OpenAI-compatible gateway (`serve.py`, `qwen_local/`), local service CLI (`local.py`, `desktop.py`), complete SM89 C++/CUDA patch (`native/qwen4-sm89.patch` + `native/build-info.json`), packaging pipeline (`setup_tools/`), and 39 unit tests (`tests/`).
> - **Already extracted v1.0.0 / v1.1.0?** No need to re-download 33.6 GiB — grab **`Qwen4-Update-20261217-Win64.zip` (~28.9 MB) + `Apply-Update.ps1`** from **[GitHub Releases (`v1.1.1-turbo`)](https://github.com/appergb/Qwen4-8G-Turbo/releases/tag/v1.1.1-turbo)**, **[Hugging Face Hub](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64)**, or Google Drive and upgrade in place in 10 seconds!
> - **Key v1.1.1 upgrades**: **Hybrid Pinned+Pageable DDR5 Cold-Expert Mirror (`STRATA_POLY_MIRROR_PIN_GIB`)** keeps 100% of all 7,477 offloaded experts (`12.5 GiB`) in contiguous DDR5 RAM for full-speed CPU MoE (`119.2–120.1 tok/s` cold/warm, zero SSD page faults) while pinning only the hottest `~3.0 GiB` for GPU DMA — lifting 32 GiB Windows WDDM GPU-mappable `HOST_NUMA` KV headroom from `3.25 GiB` (~350K) to **`11.00 GiB`** (covering full **1M-context lossless `q8_0` KV = `10.29 GiB`**, verified `100%` needle recall at `198K` and `934 tok/s` prefill at `270K`; ensure Windows `pagefile.sys >= 32 GB` on 32 GiB hosts); BF16 VRAM-resident QSA `idx_pool` to 1M + single-pass `window=6/8` scorer + `64 MiB` Q8 prefill staging (**`1.96×` faster `143.6K` prefill**, **`2.43×` lower warm TTFT**, `0` pinned OOM via `STRATA_POLY_READ_MIB=256`); `STRATA_POLY_WIDE_MMA=1` (**`+20.3%` Code decode**); L1/L2 SHA-256 vision cache + resident `strata-vision.exe` (**`405×` faster 3-image repeat TTFT: `79.4s → 196ms`**); **Plan B adaptive historical image downsampling** (zero HTTP 400 on `>4 × 1080p` multi-turn chats, `5 × 1080p` replay in **`392 ms`**).
>
> **⚙️ Configurable Context Length (`config/context.txt`)**: The server now runs as a pure OpenAI **Responses API (`/v1/responses`)** production gateway (see [DEPLOYMENT.md](DEPLOYMENT.md)). Context length lives in **`config/context.txt`** (default **`262144` / 256K**; supports integers `8192`–`1048576`, `0` for 1M, or `128k` / `256k` / `1m` shorthand). Edit it anytime and restart the service to apply—no script or daemon task changes required.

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
| 🔓 **Uncensored · `xhigh` · Multimodal** | **Out of the Box** | Uncensored model · Default **`xhigh`** deep reasoning · Native Vision / PDF / Video |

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
    A["AI Clients & Agents<br/>Cline · Roo Code · OpenCode<br/>Continue · Cherry Studio"] -->|"OpenAI Responses API<br/>POST /v1/responses"| B["Qwen4-8G-Turbo Gateway<br/>Default xhigh Reasoning<br/>Uncensored · Multimodal"]
    B --> C{"Prefix Cache Hit?<br/>99.80% Hit"}
    C -->|"Warm Hit · 192.4 ms"| D["Zero-Recompute Resume<br/>17.7× TTFT Speedup"]
    C -->|"Cold Start · 2,989 tok/s"| E["High-Throughput Prefill"]
    D --> F["8GB VRAM Execution Core<br/>Dual-Tier Context Pool<br/>1,048,576 Context Window"]
    E --> F
    F -->|"186.67 tok/s Peak Stream"| A
```

---

## 🚀 Quick Start

1. **Option A — One-Click Install & Incremental Sync from Hugging Face (Recommended, supports `hf-mirror.com` auto-acceleration + SHA-256 skip)**:
   - 👉 **[Hugging Face Hub (`TRIPqing/Qwen4-8G-Turbo-Win64`)](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64)** (China mirror: **[`hf-mirror.com`](https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64)**)
   - Run `Install-From-HuggingFace.ps1` (zero prerequisites; uses built-in Windows `curl.exe` & `tar.exe`):
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
     ```
2. **Option B — Single-Archive Direct Download via Quark Cloud Drive (China Fast Mirror)**:
   - 👉 **[Download from Quark Cloud Drive](https://pan.quark.cn/s/e633f08abe26)** (App share code: `/~78533d406h~:/`)
   - Extract the ZIP64 archive using **7-Zip** or built-in Windows `tar -xf` (do not use Windows Explorer's built-in "Extract All" for >4 GB ZIP64 files).
3. **Option C — All-in-One Split Archive from Google Drive** (includes split archives, SHA-256 manifest, one-click extractor, and setup guide):
   - 👉 **[Download from Google Drive](https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL)**
   - Verify & extract in one click:
     ```powershell
     .\Extract-Portable.ps1
     ```
4. **Launch & Connect**: Run `.\Qwen4.cmd start` (or double-click the desktop launcher shortcut) and point any OpenAI-compatible tool (Cline, Roo Code, OpenCode, Continue, Cherry Studio) to `http://127.0.0.1:8051/v1` with model ID `Qwen4-35B-A3B`.

---

## 🗺️ Open-Source Roadmap

- [x] **Phase 1**: Verified 8GB VRAM flagship benchmarks & zero-dependency Windows portable package release
- [x] **Phase 2**: Full source code drop (`v1.1.0-turbo`) — runtime scheduler, BF16 QSA & Plan B multimodal engine, unit tests, and 28 MB in-place updater pipeline
- [ ] **Phase 3**: Linux / Docker support, multi-GPU presets & live telemetry Web UI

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
