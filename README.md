<div align="center">

<img src="assets/logo.svg" alt="Qwen4-8G-Turbo Logo" width="128" height="128" />

<h1>Qwen4-8G-Turbo</h1>

<p><strong>8G 显存电脑即可使用的 35B 无审查满血本地旗舰 AI 推理引擎</strong></p>

<p>
  无需 4090、无需云端订阅、无需算力集群。在一台普通 <strong>8GB 显存游戏本</strong> 上，<br />
  以高达 <strong>186.67 tok/s</strong> 的极速流畅运行 <strong>Qwen4-35B-A3B（无审查版）</strong>，支持完整 <strong>1,048,576 百万上下文</strong>、<strong>99.80% Agent 前缀缓存</strong> 与原生多模态。
</p>

<p>
  <strong>8G 显存电脑即可使用 · 186.67 tok/s 峰值吐字 · 1M 上下文 &amp; 99.80% Agent 智能缓存</strong>
</p>

<p>
  <a href="https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64"><strong>Hugging Face 便携包</strong></a>
  &nbsp;·&nbsp;
  <a href="https://pan.quark.cn/s/e633f08abe26"><strong>夸克网盘（国内直下）</strong></a>
  &nbsp;·&nbsp;
  <a href="https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL"><strong>Google Drive</strong></a>
  &nbsp;·&nbsp;
  <a href="#-实机压测数据一览"><strong>实机压测</strong></a>
  &nbsp;·&nbsp;
  <a href="#-核心架构亮点"><strong>核心亮点</strong></a>
  &nbsp;·&nbsp;
  <a href="#-开箱即用快速上手"><strong>快速上手</strong></a>
  &nbsp;·&nbsp;
  <a href="#-开源路线图"><strong>开源路线图</strong></a>
  &nbsp;·&nbsp;
  <strong>简体中文</strong> / <a href="README_EN.md">English</a>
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
> **🚀 `v1.1.1-turbo`（2026-12-17）完整源代码、混合 DDR5 百万上下文无损 `q8_0` KV 引擎与硬件带宽极限优化版已正式发布！**
>
> - **完整源码现已合入本仓库**：包含 OpenAI 兼容服务端（`serve.py` / `qwen_local/`）、本地运维脚手架（`local.py` / `desktop.py`）、完整 C++/CUDA 引擎补丁（`native/qwen4-sm89.patch` + `native/build-info.json`）、打包流水线（`setup_tools/`）与 39 项单元测试（`tests/`）。
> - **已下载旧版 33.6 GiB 便携包的老用户**：无需重下大包！直接前往 **[GitHub Releases (`v1.1.1-turbo`)](https://github.com/appergb/Qwen4-8G-Turbo/releases/tag/v1.1.1-turbo)**、**[Hugging Face 仓库](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64)**（国内免代理可用 [`hf-mirror.com`](https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64)）或原 Google Drive 分享目录，仅下载 **`Qwen4-Update-20261217-Win64.zip`（约 28.9 MB）+ `Apply-Update.ps1`**，一行命令即可原地升级！
> - **本次 v1.1.1 核心升级**：
>   - **混合 DDR5 镜像（`STRATA_POLY_MIRROR_PIN_GIB`）— 32 GB Windows 跑满 1M 无损 `q8_0` KV 零 503/502 零掉速**：100% 全部 7,477 个冷专家（`12.5 GiB`）仍常驻连续 DDR5 内存以保证满血 CPU MoE 速度（首跑即 `119.2–120.1 tok/s`），仅对最热 `~3.0 GiB` 做 GPU 锁页注册，将 32 GB Windows WDDM 下 GPU 可写 `HOST_NUMA` KV 上限从 `3.25 GiB`（~350K）跃升至 **`11.00 GiB`**（完全覆盖 1M 无损 `q8_0` KV 所需的 `10.29 GiB`，实测 `198K` 大海捞针 100% 召回、`270K` 预填充 `934 tok/s`；建议 32 GB Windows 确保虚拟内存页面文件 ≥ 32 GB）；
>   - **超 128K 上下文提速 `1.96×`**：新增单遍 `window=6/8` QSA 评分核 + 原生 **BF16 QSA `idx_pool`**（1M 全程 100% 常驻显存零 PCIe 溢出）+ `64 MiB` CUDA Q8 Prefill Staging + `STRATA_POLY_READ_MIB=256` 消除 2 GiB 锁页 OOM；`143.6K` 冷 Prefill 从 `260.0s`（`552 tok/s`）加速至 **`133.0s`（`1,080 tok/s`）**，热 TTFT 从 `378.2ms` 降至 **`155.5ms`**，Decode **`+17.5%`**；
>   - **Decode 带宽再提 `+20.3%`**：开启 `STRATA_POLY_WIDE_MMA=1` + `DF2_GEMM_TC=1`，Code Decode `111.4 → 134.0 tok/s`，短上下文热 TTFT **`76.0 ms`**；
>   - **多模态历史重放提速 `405×` + 方案 B 自适应历史图降采样**：新增 L1/L2 SHA-256 视觉缓存与常驻 `strata-vision.exe`（`--threads 16`），3 图重复轮次 TTFT 从 `79.41s` 降至 **`196 ms`**；新增**方案 B**，多轮超 `8,388,608` 像素时保留最新图片原分辨率并按从旧到新等比降采样历史旧图（下限 `224px`），实测 `5 × 1080p` 多轮对话 HTTP 200（彻底告别 HTTP 400），复放仅 **`392 ms`**（`99.71%` 缓存命中）！
>
> **⚙️ 动态上下文配置（`config/context.txt`）**：服务现已重构为纯 OpenAI **Responses API (`/v1/responses`)** 生产网关（详见 [DEPLOYMENT.md](DEPLOYMENT.md)）。上下文长度独立存放在 **`config/context.txt`**（默认 **`262144` / 256K**），支持整数、`0`（1M）或 `128k` / `256k` / `1m` 简写；随时修改后重启服务即可自动读取应用，无需改动启动脚本或守护任务。

---

## ✨ 为什么选择 Qwen4-8G-Turbo？

过去，想要在本地流畅运行 **35B 参数级别** 的旗舰大模型，往往意味着动辄数万元的多卡工作站或昂贵的云端 API 账单。**Qwen4-8G-Turbo** 打破硬件枷锁，将端侧显存调度、超长上下文管理与多轮 Agent 前缀缓存压榨至硬件物理极限：

| 极限维度 | 实机实测成绩 | 对比常规本地部署 |
| :--- | :---: | :--- |
| ⚡ **单流峰值吐字（Decode）** | **`186.67 tok/s`** | 12 题综合均值 **`154.24 tok/s`**，较常规部署提速 **`2.16×`** |
| 🚀 **极速首字吞吐（Prefill）** | **`2,989 tok/s`** | 16K 上下文冷启动逼近 3,000 tok/s，32K/48K 稳持 ~2,000 tok/s |
| 🧠 **百万级上下文窗口** | **`1,048,576`** | 完整 1M 上下文，49K / 64K 大海捞针测试 **`100%`** 精准召回 |
| 🎯 **Agent 智能前缀缓存** | **`99.80%` 命中率** | 15.7K 多轮历史热恢复仅 **`192.4 ms`**，首字响应提速 **`17.7×`** |
| 🏆 **满血智商 & 实战 Agent** | **`100%` 全过** | HumanEval **`12/12`** · 自主工程 **`32/32`** · 高频工具调用 **`30/30`** |
| 💻 **极致亲民硬件门槛** | **`8GB VRAM`** | **8G 显存电脑即可使用**（实机 RTX 4070 Laptop 8GB 满载仅 `48°C`） |
| 🔓 **无审查 + 深度思考 + 多模态** | **全特性开箱即享** | 无审查版本 · 默认 **`xhigh`** 深度推理 · 原生图文 / PDF / 视频理解 |

---

## 📊 实机压测数据一览

> 以下全部图表均采集自普通消费级 **8GB 显存笔记本电脑（NVIDIA GeForce RTX 4070 Laptop GPU 8GB）** 的真实 HTTP 生产服务流式压测，绝无水分。

### 1. 极限吐字速度：峰值 186.67 tok/s · 2.16× 加速
<p align="center">
  <img src="assets/benchmarks/01_decode_speed_benchmark.png" alt="Decode Speed Benchmark - 186.67 tok/s" width="100%" />
</p>

### 2. 极速吞吐与百万上下文：16K 峰值 2,989 tok/s · 1,048,576 窗口
<p align="center">
  <img src="assets/benchmarks/02_prefill_and_1m_context.png" alt="Prefill & 1M Context Benchmark" width="100%" />
</p>

### 3. 多轮 Agent 前缀缓存：99.80% 命中率 · 192.4 ms 瞬时热恢复
<p align="center">
  <img src="assets/benchmarks/03_agent_prefix_cache.png" alt="Agent Prefix Cache - 99.80% Hit Rate" width="100%" />
</p>

### 4. 满血智商与实战 Agent 验收：代码 / 工具调用 / 无审查零失误
<p align="center">
  <img src="assets/benchmarks/04_intelligence_and_agent_combat.png" alt="Intelligence & Agent Verification" width="100%" />
</p>

### 5. 8G 显存实机遥测：7,799 / 8,188 MiB · 48°C 冷静稳跑
<p align="center">
  <img src="assets/benchmarks/05_8gb_vram_live_telemetry.png" alt="8GB VRAM Live Telemetry" width="100%" />
</p>

---

## 🏗️ 核心架构亮点

```mermaid
flowchart LR
    A["客户端 / AI Agent<br/>Cline · Roo Code · OpenCode<br/>Continue · Cherry Studio"] -->|"OpenAI Responses API<br/>POST /v1/responses"| B["Qwen4-8G-Turbo 网关<br/>默认 xhigh 深度思考<br/>无审查 · 多模态解析"]
    B --> C{"前缀缓存命中?<br/>99.80% Hit"}
    C -->|"热命中 · 192.4 ms"| D["零重算瞬时续跑<br/>17.7× 首字加速"]
    C -->|"冷启动 · 2,989 tok/s"| E["超高速 Prefill 引擎"]
    D --> F["8GB 显存极限调度核心<br/>双层上下文虚拟内存池<br/>1,048,576 上下文窗口"]
    E --> F
    F -->|"186.67 tok/s 峰值流式输出"| A
```

- **🔥 8G 显存极限压榨**：专为消费级 8GB 显卡深度调优，无需高端工作站即可稳跑 35B 旗舰级模型，显存占用精准锁控、高负载运行依然冷静静音。
- **⚡ 毫秒级 Agent 多轮缓存**：针对长 System Prompt、密集 Tool Definitions 与多轮代码上下文，自动复用前缀计算状态，实跑已稳定复用 **760 万+ Tokens**，写代码、跑 Agent 告别重复等待。
- **🧩 原生多模态 + 默认 `xhigh` 思考**：默认开启 `xhigh` 旗舰级深度推理模式，同时支持高分辨率图片、PDF 文档与视频内容原生理解，全场景主力无缝切换。
- **🔒 100% 本地隐私与无审查自由**：所有推理与数据完全留存在你的个人电脑本地，断网可用、零云端上传、无内容审查限制、无按量计费焦虑。
- **📦 零依赖绿色便携设计**：免装 Python、免配 CUDA 环境、免折腾依赖冲突，一键校验解压，桌面双击快捷方式即可一键启停。

---

## 🚀 开箱即用快速上手

### 1. 获取完整离线便携包（国内推荐夸克网盘 / Hugging Face 镜像）

> [!TIP]
> **方式一（国内网盘整包直下）：夸克网盘**
>
> - 👉 **[点击打开夸克网盘下载整包（`Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip`）](https://pan.quark.cn/s/e633f08abe26)**
> - 夸克网盘 APP 口令：`/~78533d406h~:/`
> - ⚠️ 解压提示：压缩包为超过 4 GB 的 ZIP64 格式，请使用 **7-Zip**（推荐）或在 PowerShell 中运行 `tar -xf Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip` 解压，**切勿**使用 Windows 资源管理器自带的“全部解压缩”。
>
> **方式二（推荐 · 支持国内免代理高速下载 & 后续单文件增量升级）：Hugging Face Hub + `hf-mirror.com`**
>
> - 👉 **Hugging Face 官方仓库**：[`https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64`](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64)
> - 👉 **国内镜像直达（免代理）**：[`https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64`](https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64)
>
> 下载本仓库或 HF 仓库中的 **`Install-From-HuggingFace.ps1`**，在 PowerShell 中一行命令自动优先走国内镜像、断点续传、SHA-256 校验并解压内置 Python 运行时（以后出新版只需重跑同一条命令，只下载改动的小文件）：
> ```powershell
> powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
> ```
>
> **方式三（海外备用分卷包）：Google Drive 公开分享目录**（包含全套 9 分卷、一键校验解压脚本与 SHA-256 清单）：
>
> 👉 **[点击获取 Qwen4-8G-Turbo 完整便携包（Google Drive）](https://drive.google.com/drive/folders/1bb7ycUwhioXovh3XWQbGbYdIGDiNJ3cL)**

### 2. 三步极速启动（Windows 10 / 11 + NVIDIA GPU）

```powershell
# 夸克网盘整包：用 7-Zip 或 tar -xf 解压后进入目录执行 .\Qwen4.cmd start
# Hugging Face 一键脚本：运行 Install-From-HuggingFace.ps1 后进入目标目录执行 .\Qwen4.cmd start
# Google Drive 9 分卷包：将所有分卷下载至同一文件夹后运行一键校验与解压脚本
.\Extract-Portable.ps1

# 完成后双击桌面生成的「启动 Qwen4 推理服务」快捷方式，或在目录内运行 .\Qwen4.cmd start 即可投入使用！
```

### 3. 标准 OpenAI API 无缝接入

服务启动后默认提供标准 OpenAI 兼容接口（`http://127.0.0.1:8051/v1`），模型名称填写 **`Qwen4-35B-A3B`**：

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<YOUR_API_DOMAIN>/v1",
    api_key="sk-qwen4-primary-xxxxxxxxxxxxxxxx",
)

with client.responses.stream(
    model="Qwen4-35B-A3B",
    input="用 Python 写一个高性能异步任务调度器",
    reasoning={"effort": "xhigh", "summary": "concise"},
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

### 4. 主流 AI 编程与效率工具全兼容

| 客户端 / Agent 框架 | 接入方式 | 支持状态 |
| :--- | :--- | :---: |
| **Cline / Roo Code** | OpenAI Compatible · `http://127.0.0.1:8051/v1` | ✅ 完美支持（高频 Tool Calling + 缓存提速） |
| **OpenCode / Continue** | OpenAI Compatible · `Qwen4-35B-A3B` | ✅ 完美支持（1M 上下文代码库级理解） |
| **Cherry Studio / Chatbox** | 自定义 OpenAI 服务 | ✅ 完美支持（深度思考 + 原生图文多模态） |
| **Codex CLI / OpenAI Agents SDK** | 标准 `/v1/responses` | ✅ 完美支持（流式输出 + 结构化 JSON） |

---

## 🗺️ 开源路线图

本仓库目前处于 **第一阶段（旗舰文档 + 实机压测 + 零依赖便携包首发）**，后续完整源码与跨平台工具链将按以下节奏陆续合入：

- [x] **Phase 1 — 旗舰便携包与实测基准首发**
  - [x] 8GB 显存端侧 35B 无审查模型 186.67 tok/s 极限调优落地
  - [x] 1,048,576 上下文窗口与 99.80% Agent 前缀缓存生产验证
  - [x] Windows 一键离线便携包与中文部署配置指南公开发布
- [x] **Phase 2 — 完整工程源代码正式开源（✅ v1.1.0 已合入）**
  - [x] 开源高性能推理调度层、前缀缓存管理器、方案 B 多模态降采样与 OpenAI 网关源码（`serve.py`, `qwen_local/`）
  - [x] 开源完整 C++/CUDA 原生引擎优化补丁（`native/qwen4-sm89.patch`）与 39 项单元测试（`tests/`）
  - [x] 开源便携包构建、校验与老用户 28 MB 原地热更新流水线脚本（`setup_tools/`, `Extract-Portable.ps1`, `Apply-Update.ps1`）
- [ ] **Phase 3 — 跨平台生态扩展（📋 规划中）**
  - [ ] Linux / Docker 一键生产部署支持
  - [ ] 多卡并行与 12GB / 16GB / 24GB 显存自适应档位预设
  - [ ] Web 实时遥测仪表盘（显存、吞吐、缓存命中率可视化）

---

## ❓ 常见问题（FAQ）

<details>
<summary><strong>1. 真的只需要 8G 显存电脑就能跑吗？</strong></summary>

是的！本文档展示的全部实测数据均跑在普通消费级 **8GB 显存游戏本（RTX 4070 Laptop 8GB）** 上，系统内存建议 `32GB` 及以上即可流畅获得完整的 35B 无审查满血能力与超长上下文体验。

</details>

<details>
<summary><strong>2. 源代码什么时候提交到本仓库？</strong></summary>

当前我们正在进行代码脱敏、模块解耦与文档规范化，完成后将第一时间推送至本仓库。欢迎点击右上角 **⭐ Star** 与 **👀 Watch**，代码开源瞬间即可收到 GitHub 通知。

</details>

<details>
<summary><strong>3. 需要自己安装 Python、CUDA 或 PyTorch 吗？</strong></summary>

完全不需要！官方提供的便携包已将所有运行环境与组件绿色封装，下载并运行 `Extract-Portable.ps1` 后即可双击桌面图标一键启停，真正做到开箱即用。

</details>

<details>
<summary><strong>4. 我的代码和对话数据会上传到任何服务器吗？</strong></summary>

绝不会。所有模型权重加载、上下文缓存与推理计算均 100% 运行在你的本地机器上，拔掉网线也能照常高速运行，彻底保护代码与个人隐私安全。

</details>

---

## 📈 Star History

<div align="center">

如果你觉得「**8G 显存游戏本 186 tok/s 跑满血 35B**」足够硬核，请顺手点亮一颗 **⭐ Star**，这是推动完整源码加速开源的最大动力！

<a href="https://star-history.com/#appergb/Qwen4-8G-Turbo&Date">
  <img src="https://api.star-history.com/svg?repos=appergb/Qwen4-8G-Turbo&type=Date" alt="Star History Chart" width="100%" />
</a>

</div>

---

## 📄 License

本项目文档及后续开源代码将采用 [Apache License 2.0](LICENSE) 协议发布。

<div align="center">
  <br />
  <sub>Built with obsession for local AI performance · <strong>Qwen4-8G-Turbo</strong></sub>
</div>
