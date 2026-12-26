<div align="center">

<img src="assets/icon.svg" alt="MoE-Turbo Icon" width="108" height="108" />

<h1>MoE-Turbo</h1>

<p><strong>Run a 35B sparse MoE model on an 8 GB VRAM laptop — and still fly.</strong></p>

<p>
  High-performance local MoE inference engine for Windows · Full 1M context · OpenAI / Anthropic / Gemini native APIs · Clean vertical-slice codebase
</p>

<p>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-0F0F0F?style=flat-square&logo=windows&logoColor=E6E6E2&labelColor=404040" alt="Windows 10/11 x64" />
  <img src="https://img.shields.io/badge/VRAM-8GB%20Ready-E6E6E2?style=flat-square&logo=nvidia&logoColor=E6E6E2&labelColor=0F0F0F" alt="8GB VRAM Ready" />
  <img src="https://img.shields.io/badge/Peak%20Decode-186.67%20tok%2Fs-E6E6E2?style=flat-square&labelColor=0F0F0F" alt="Peak Decode 186.67 tok/s" />
  <img src="https://img.shields.io/badge/Prefill-3%2C000%2B%20tok%2Fs-8C8C8A?style=flat-square&labelColor=0F0F0F" alt="Prefill 3,000+ tok/s" />
  <img src="https://img.shields.io/badge/Context-1M%20(1%2C048%2C576)-404040?style=flat-square&labelColor=0F0F0F" alt="1M Context" />
  <img src="https://img.shields.io/badge/API-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Gemini-8C8C8A?style=flat-square&labelColor=404040" alt="OpenAI Anthropic Gemini API" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-E6E6E2?style=flat-square&logo=python&logoColor=E6E6E2&labelColor=404040" alt="Python 3.11+" />
</p>

<p>
  <strong>English</strong>
  &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
  &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a>
  &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p>
  <a href="#why-moe-turbo"><strong>Highlights</strong></a>
  &nbsp;·&nbsp;
  <a href="#clean-code-change-only-what-you-touch"><strong>Structure &amp; Customization</strong></a>
  &nbsp;·&nbsp;
  <a href="#up-and-running-in-minutes"><strong>Quick Start</strong></a>
  &nbsp;·&nbsp;
  <a href="#one-line-python-api"><strong>Python API</strong></a>
  &nbsp;·&nbsp;
  <a href="#native-apis-and-read-only-monitor"><strong>APIs &amp; Monitor</strong></a>
  &nbsp;·&nbsp;
  <a href="#further-reading"><strong>Docs</strong></a>
</p>

</div>

---

## Why MoE-Turbo?

Running a 35B model on an everyday Windows laptop used to leave you with two bad options: blow past VRAM and crash, or wait through output so slow you close the window.

**MoE-Turbo** breaks that wall. Hot experts stay pinned in GPU VRAM, cold experts and tiered KV flow across host RAM and NVMe, while prefetching, DFlash2 block speculation, and Windows-native scheduling pull the whole stack together. **No 4090, no rented cloud GPU, no truncated context.**

Early releases start with sparse MoE architectures like Qwen4-35B-A3B and community builds, while the codebase itself is built to stay clean, modular, and easy to extend.

| | Highlight | What you actually feel |
| :-: | :--- | :--- |
| ⚡ | **Up to 186.67 tok/s Decode** | Streaming speed that feels effortless on an 8 GB VRAM laptop (previously ~180 tok/s peak; reaches **186+** when thermals and environment cooperate) |
| 💨 | **3,000+ tok/s Cold Prefill** | Drop in 16K codebases, long docs, and deep sessions and start generating without watching a spinner |
| ♾️ | **Full 1,048,576 Context** | Every position kept intact — **no truncation, no summaries, no silent drops**, backed by 3-tier VRAM / pinned RAM / NVMe KV |
| 🎯 | **99%+ Agent Prefix Cache Hits** | Multi-turn coding, tool loops, and repo edits pick up almost instantaneously |
| 👁️ | **Multimodal &amp; Full Capabilities** | Text, images, video, reasoning effort levels, and tool calls — all enabled out of the box |
| 🛡️ | **Real Routing, Zero Cheating** | Prefetch only moves data early and drafts only look ahead; final routing and every committed token stay strictly in the target model's hands |
| ⇄ | **OpenAI / Anthropic / Gemini APIs** | Three native local streaming protocols ready for whatever client or SDK you already use |
| 📂 | **Clean Code, Change Only What You Touch** | Vertical slices, sharp boundaries, swappable backends — tweak a policy in one folder without spelunking through the repo |

> Real-world speed fluctuates with driver state, thermals, power mode, and background load — the same laptop can feel different on a cool desk versus under heavy load.

---

## Clean Code, Change Only What You Touch

This project cares just as much about **clean structure** as raw speed. You should be able to open the repository and immediately know where to make a change.

Everything is organized into vertical slices by feature and inference stage. Protocol layers never touch engine internals, policy layers never know about HTTP or monitoring, and concrete implementations are wired in one single composition root (`windows/launch/composition.py`):

```text
MoE-Turbo/
├── MoE-Turbo.cmd                 # One-click Windows entry point
├── moe_turbo/                    # Lightweight Python API (load / chat / image)
├── models/
│   └── qwen4_35b_a3b/            # Model manifest, asset checks, codec & decode helpers
├── inference/                    # Core inference engine (sliced by stage)
│   ├── execute/                  #   Executor ports & backends (PolyStrata / llama.cpp)
│   ├── placement/                #   Joint VRAM, RAM & hardware placement
│   ├── prefill/                  #   Chunking, gather, GDN, PLE & streaming prefill
│   ├── experts/                  #   Routing, residency, prefetch, balance & cold scheduling
│   ├── kv/                       #   Tiered KV, cold spill & anticipation
│   ├── speculation/              #   DFlash2 draft, commit & verification policies
│   ├── decoding/                 #   Sampling & output head
│   ├── vision/                   #   Image & video input handling
│   └── verification/             #   Inference-side verification entry points
├── serving/                      # Standard API layer (isolated, no cross-imports)
│   ├── openai/                   #   Chat Completions / Responses / Conversations
│   ├── anthropic/                #   Messages / count_tokens / thinking
│   ├── gemini/                   #   GenerateContent / Interactions / Files / Cache
│   ├── generation/               #   Protocol-agnostic generation use cases & ports
│   ├── resources/                #   Session & stream resource store
│   └── transport/                #   HTTP / SSE / WebSocket transport
├── monitoring/
│   ├── console/                  #   Dark monochrome read-only terminal dashboard
│   └── health/                   #   Metrics collection & tracing
├── windows/                      # Platform layer & single composition root
│   ├── launch/                   #   composition.py, build & server launcher
│   ├── machine/                  #   Hardware probe, topology & bandwidth calibration
│   ├── maintenance/              #   Local named-pipe maintenance actions
│   └── setup/                    #   Bootstrap, doctor, engine selection & incremental rebuild
├── upstream/                     # Pinned upstream manifests, original licenses & minimal patches
├── verification/                 # Regression suites, probes, ability checks & recorded evidence
└── docs/                         # Setup, usage, architecture & benchmark documentation
```

### Want to customize something? Go straight here

| What you want to change | Open this folder |
| :--- | :--- |
| Model assets, tokenizer, or encoding logic | `models/qwen4_35b_a3b/` |
| Expert residency, prefetching, cold balance, or Doorbell | `inference/experts/` |
| Tiered KV, NVMe spill, or block anticipation | `inference/kv/` |
| DFlash2 draft window, branching, or commit logic | `inference/speculation/` |
| Prefill scheduling, GDN, or PLE loading | `inference/prefill/` |
| Executor backend or default hardware placement | `inference/execute/`, `inference/placement/` |
| OpenAI / Anthropic / Gemini endpoints | `serving/openai/`, `serving/anthropic/`, `serving/gemini/` |
| Dashboard styling or read-only metrics | `monitoring/console/`, `monitoring/health/` |
| Startup wiring, ports, defaults, or calibration | `windows/launch/`, `windows/machine/` |
| Pinned upstream engine patches | `upstream/patches/`, `upstream/prepare.py` |

### Data flow at a glance

```mermaid
flowchart LR
    C[OpenAI / Anthropic / Gemini Clients] --> S[Local API Server]
    S --> R[Request & Session Slice]
    R --> P[Prefill / Decode Scheduler]
    P --> X[Expert Routing & Prefetch]
    P --> K[3-Tier KV & Prefix Reuse]
    P --> V[DFlash2 Draft & Token Verify]
    X --> E[Hot GPU Experts + Cold CPU Experts]
    K --> M[VRAM / Pinned RAM / NVMe]
    V --> P
    E --> O[Streaming Output + Read-Only Monitor]
    M --> O
```

Open [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html) for the full interactive diagram.

---

## Up and Running in Minutes

You'll want **Windows 10 / 11 x64**, ideally with an **8 GB+ NVIDIA RTX 40 series GPU** (RTX 20 / 30 / 50 are supported too, with Vulkan / CPU fallback when CUDA isn't available), **32 GB RAM**, and an **NVMe SSD**. Place the repo in a **path without spaces** (e.g. `D:\MoE-Turbo`).

Easiest option: double-click **`MoE-Turbo.cmd`**. The first run sets up the environment, engine, and model assets automatically and launches the server; every run after that starts right up.

Or from PowerShell:

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup      # Prepare isolated .venv, engine & model assets
.\MoE-Turbo.cmd doctor     # Check driver, disk, toolchain & model health
.\MoE-Turbo.cmd start      # Start the background service and wait until ready
.\MoE-Turbo.cmd status     # Inspect status, ports & log paths
```

Everyday commands:

```powershell
.\MoE-Turbo.cmd stop                       # Stop service and free VRAM
.\MoE-Turbo.cmd rebuild                    # Incrementally rebuild after kernel/patch edits (stop first)
.\MoE-Turbo.cmd fill --context 1048576     # Push full 1M context boundary check (stop first)
```

- Already have weights on disk? Pass `--reuse D:\your-models --no-download` to hardlink them without re-downloading.
- No MSVC / CUDA build tools? Pass `--stock` to fetch the pinned CUDA engine directly.
- All caches, temp files, Python environment, and model weights stay inside the project directory — zero system clutter, no admin rights required. See [docs/SETUP.md](docs/SETUP.md) for troubleshooting.

---

## One-Line Python API

Skip the HTTP server and load the model straight inside your Python code (stop the background service first on 8 GB cards with `.\MoE-Turbo.cmd stop`):

```python
from moe_turbo import load

with load(context=65_536) as model:
    result = model.generate(
        "Explain why sparse expert routing is fast and memory-efficient in two sentences.",
        effort="off",
        max_tokens=128,
    )
    print(result.text)
```

The loader automatically plans placement from your VRAM, RAM, CPU topology, and context window. Pass a dict or a full `Plan` whenever you want complete control. Streaming, multi-turn `Chat`, tool calls, image inputs, and cancellation live in [docs/USAGE.md](docs/USAGE.md).

---

## Native APIs and Read-Only Monitor

MoE-Turbo speaks OpenAI, Anthropic, and Gemini natively right on your machine — no cloud proxy, no vendor accounts, no client lock-in.

| Service | Default Address | What's Included |
| :--- | :--- | :--- |
| Monitor | `http://127.0.0.1:8090` | Monochrome dark terminal dashboard: throughput, GPU / CPU, VRAM, KV & cache hits |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions, Responses, Conversations, WebSocket streaming, tools & cancel |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages, `count_tokens`, thinking, tools & full streaming events |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent, `streamGenerateContent`, CachedContent, Files & Interactions |

Servers bind to loopback by default, and LAN monitoring stays strictly read-only. Start, stop, drain, reload, and cache clearing are restricted to local Windows commands. Local keys are generated on first launch at `.runtime/accounts.json` — keep `.runtime/` and `.work/` out of git.

---

## What's Pushing the Hardware

- **Heterogeneous Expert Scheduling**: Hot experts stay in VRAM while cold experts run in parallel across contiguous DDR5 on the CPU, with Doorbell signaling and prefetching hiding latency behind compute.
- **MFlashKV-Inspired 3-Tier KV**: VRAM hot tier, pinned-RAM warm tier, and NVMe cold tier (Windows Overlapped I/O / IOCP), turning 1M context into practical laptop capacity.
- **DFlash2 Block Speculation**: Draft ahead in multi-token blocks and verify in parallel with the target model — when predictions hit, accept the whole chunk at once.
- **Multi-Generation GPU Adaptation**: Probes RTX 20 / 30 / 40 / 50 Tensor Core features, precision paths, and WDDM pinning behavior dynamically behind a clean swappable executor port.

Deep dives and paper notes live in [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md) and [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md).

---

## Further Reading

- **Setup & Usage**: [Setup & Ops](docs/SETUP.md) · [Python API](docs/USAGE.md)
- **Architecture & Roadmap**: [Architecture & Contracts](docs/architecture/README.md) · [Runtime Diagram](docs/architecture/current-runtime.html) · [Iteration Plan](docs/ITERATION_PLAN.md) · [Research Handbook](NEXT_GEN_OPTIMIZATION_RESEARCH.md)
- **Verification & Records**: [Results](docs/RESULTS.md) · [Measurements](docs/MEASUREMENTS.md) · [Precision & Mixed Precision](docs/PRECISION_AND_MIXED_PRECISION.md) · [Ability Tests](docs/ABILITY.md) · [Protocol & Research Audit](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) · [Team](docs/TEAM.md)

---

## Upstream & Licenses

This project reuses and integrates open-source components such as PolyStrata, llama.cpp, and Chart.js, each under its original license. See [upstream/LICENSE.PolyStrata](upstream/LICENSE.PolyStrata), [upstream/chartjs/LICENSE.md](upstream/chartjs/LICENSE.md), and the pinned manifests and patch list under [upstream/](upstream/).
