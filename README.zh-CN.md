<div align="center">

<img src="assets/icon.svg" alt="MoE-Turbo Icon" width="108" height="108" />

<h1>MoE-Turbo</h1>

<p><strong>把 35B 级稀疏 MoE 大模型压进 8 GB 显存笔记本，依旧快得像阵风。</strong></p>

<p>
  Windows 本地高性能 MoE 推理引擎 · 完整百万上下文 · 三家原生 API · 干净可改的垂直切片架构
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
  <a href="README.md">English</a>
  &nbsp;·&nbsp;
  <strong>简体中文</strong>
  &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a>
  &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p>
  <a href="#为什么是-moe-turbo"><strong>核心亮点</strong></a>
  &nbsp;·&nbsp;
  <a href="#源码清爽改哪算哪"><strong>目录与自定义</strong></a>
  &nbsp;·&nbsp;
  <a href="#几分钟跑起来"><strong>快速开始</strong></a>
  &nbsp;·&nbsp;
  <a href="#一行-python-直接调用"><strong>Python 直调</strong></a>
  &nbsp;·&nbsp;
  <a href="#三家原生-api-与只读监控"><strong>API 与监控</strong></a>
  &nbsp;·&nbsp;
  <a href="#更多文档"><strong>文档</strong></a>
</p>

</div>

---

## 为什么是 MoE-Turbo？

在普通 Windows 笔记本上跑 35B 大模型，以前多半只有两种结局：爆显存起不来，或者慢到让人关窗口。

**MoE-Turbo** 直接掀翻这个限制。热专家驻留 GPU 显存，冷专家和分级 KV 交由主机内存与 NVMe 承接，再把提前预取、DFlash2 块投机验证和 Windows 原生调度拧成一股劲——**不用 4090，不用租云卡，也不用截断上下文凑数。**

早期版本从 Qwen4-35B-A3B 这类稀疏 MoE 架构和社区版本切入，但整套代码是照着“能长久演进、随时能拆改”去写的。

| | 亮点 | 你能直接感受到的 |
| :-: | :--- | :--- |
| ⚡ | **最高 186.67 tok/s Decode** | 8 GB 显存笔记本也能飙出流式飞字感（以往最高 180 左右，散热和环境给力时能冲到 **186+**） |
| 💨 | **3,000+ tok/s 冷启动 Prefill** | 16K 级别的代码仓、长文档和复杂会话，丢进去就能开跑 |
| ♾️ | **1,048,576 完整百万上下文** | 每一个位置原样保留——**不截断、不摘要、不偷换**，显存 / 锁页内存 / NVMe 三级 KV 自动兜底 |
| 🎯 | **99%+ Agent 前缀缓存命中** | 多轮写代码、跑工具、改项目，长历史几乎瞬接 |
| 👁️ | **多模态与全能力在线** | 文本、图片、视频、思考档位、工具调用一次配齐，不为了速度暗地砍能力 |
| 🛡️ | **真路由，零作弊** | 预取只负责早点搬数据，草稿只负责提前探路，最终路由和每个 token 的拍板永远由模型自己决定 |
| ⇄ | **OpenAI / Anthropic / Gemini 三协议** | 本地直出三家原生流式接口，手头在用哪款客户端就直接接过来 |
| 📂 | **源码清爽，改哪算哪** | 按功能垂直切片，边界干净，执行器可替换；改一条策略只进一个目录，不用满仓库翻找 |

> 实际出字速度会随驱动、散热、电源策略和后台负载波动——同一台机器，状态好和状态差的时候体感会有差别。

---

## 源码清爽，改哪算哪

这个项目最看重的不是堆功能，而是**代码干净、边界硬朗、想改哪里一眼就能找到**。

所有模块按业务功能和推理阶段垂直切片，协议层不碰底层引擎，策略层不碰 HTTP 或监控，具体实现只在 `windows/launch/composition.py` 这一处组装：

```text
MoE-Turbo/
├── MoE-Turbo.cmd                 # Windows 一键入口
├── moe_turbo/                    # 轻量 Python 调用层（load / chat / image）
├── models/
│   └── qwen4_35b_a3b/            # 模型清单、资产校验、编码器与解码辅助
├── inference/                    # 推理核心（按阶段切片，互不缠绕）
│   ├── execute/                  #   执行器端口与后端适配（PolyStrata / llama.cpp）
│   ├── placement/                #   显存、内存与硬件联合放置
│   ├── prefill/                  #   分块、gather、GDN、PLE 与流式预填充
│   ├── experts/                  #   路由、驻留、预取、负载均衡与冷专家调度
│   ├── kv/                       #   分层 KV、冷热溢出与提前预读
│   ├── speculation/              #   DFlash2 草稿、提交与验证策略
│   ├── decoding/                 #   采样与输出头
│   ├── vision/                   #   图片与视频输入处理
│   └── verification/             #   推理侧校验入口
├── serving/                      # 标准协议层（各自独立，零互引）
│   ├── openai/                   #   Chat Completions / Responses / Conversations
│   ├── anthropic/                #   Messages / count_tokens / thinking
│   ├── gemini/                   #   GenerateContent / Interactions / Files / Cache
│   ├── generation/               #   协议无关的生成用例与约束端口
│   ├── resources/                #   会话与流资源存储
│   └── transport/                #   HTTP / SSE / WebSocket 传输
├── monitoring/
│   ├── console/                  #   纯黑终端风只读监控面板
│   └── health/                   #   指标采集与追踪
├── windows/                      # 平台层与唯一组装根
│   ├── launch/                   #   composition.py 组装根、构建与服务启动
│   ├── machine/                  #   硬件探测、拓扑与带宽校准
│   ├── maintenance/              #   本机命名管道运维动作
│   └── setup/                    #   一键安装、体检、引擎选择与增量重编
├── upstream/                     # 锁定的上游版本清单、原许可证与最小补丁集
├── verification/                 # 回归测试、状态探针、能力验证与实测归档
└── docs/                         # 设计、使用、架构与实测文档
```

### 想自定义？直接去这里

| 你想改什么 | 直接打开 |
| :--- | :--- |
| 替换或新增模型资产、词表、编码逻辑 | `models/qwen4_35b_a3b/` |
| 调整专家驻留、预取、冷热均衡、Doorbell | `inference/experts/` |
| 折腾分级 KV、NVMe 溢出或提前预读 | `inference/kv/` |
| 定制 DFlash2 投机窗口、分支与提交策略 | `inference/speculation/` |
| 改预填充调度、GDN 或 PLE 读取 | `inference/prefill/` |
| 换底层执行器或改默认硬件放置策略 | `inference/execute/`、`inference/placement/` |
| 扩展 OpenAI / Anthropic / Gemini 某套接口 | `serving/openai/`、`serving/anthropic/`、`serving/gemini/` |
| 改监控面板外观或新增只读指标 | `monitoring/console/`、`monitoring/health/` |
| 调整启动组装、端口、默认参数或校准 | `windows/launch/`、`windows/machine/` |
| 更新或调试上游引擎补丁 | `upstream/patches/`、`upstream/prepare.py` |

### 数据流一眼看懂

```mermaid
flowchart LR
    C[OpenAI / Anthropic / Gemini 客户端] --> S[本地 API 服务]
    S --> R[请求与会话切片]
    R --> P[Prefill / Decode 调度]
    P --> X[专家路由与预取]
    P --> K[三级 KV 与前缀复用]
    P --> V[DFlash2 草稿与逐 token 确认]
    X --> E[GPU 热专家 + CPU 冷专家]
    K --> M[显存 / 锁页内存 / NVMe]
    V --> P
    E --> O[流式输出 + 只读终端监控]
    M --> O
```

完整交互版架构图在 [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html)。

---

## 几分钟跑起来

准备一台 **Windows 10 / 11 x64** 机器：推荐 **8 GB+ 显存的 NVIDIA RTX 40 系列**（RTX 20 / 30 / 50 也有对应适配，无 CUDA 可自动回退 Vulkan / CPU），**32 GB 内存** + **NVMe SSD**，把项目放在**无空格路径**下（如 `D:\MoE-Turbo`）。

最省事：直接双击 **`MoE-Turbo.cmd`**。首次自动备齐环境、引擎和模型并拉起服务，以后双击直接启动。

习惯 PowerShell 的话：

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup      # 自动准备独立 .venv、引擎和模型资产
.\MoE-Turbo.cmd doctor     # 一键体检：驱动、空间、工具链、模型
.\MoE-Turbo.cmd start      # 启动后台服务并等待就绪
.\MoE-Turbo.cmd status     # 查看状态、端口与日志路径
```

日常顺手命令：

```powershell
.\MoE-Turbo.cmd stop                       # 停服并释放显存
.\MoE-Turbo.cmd rebuild                    # 改完原生算子或补丁后增量重编（先 stop）
.\MoE-Turbo.cmd fill --context 1048576     # 顶满 1M 上下文跑边界检查（先 stop）
```

- 已有模型权重：加 `--reuse D:\你的模型目录 --no-download`，同卷硬链接直接复用。
- 没有 MSVC / CUDA 编译环境：加 `--stock`，直接拉锁定版 CUDA 引擎。
- 所有缓存、临时文件、Python 环境和模型都收在项目根目录里，不污染系统盘，无需管理员权限。排错详见 [docs/SETUP.md](docs/SETUP.md)。

---

## 一行 Python 直接调用

不想起服务，直接把模型拉进脚本里用（8 GB 显卡记得先 `.\MoE-Turbo.cmd stop` 释放显存）：

```python
from moe_turbo import load

with load(context=65_536) as model:
    result = model.generate(
        "用两句话讲清楚稀疏专家路由为什么又省又快。",
        effort="off",
        max_tokens=128,
    )
    print(result.text)
```

加载器会自动根据显存、内存、CPU 拓扑和窗口大小排好计划；想完全接管，传字典或完整 `Plan` 即可。流式输出、多轮 `Chat`、工具调用、图像输入和取消控制见 [docs/USAGE.md](docs/USAGE.md)。

---

## 三家原生 API 与只读监控

MoE-Turbo 直接在本地提供三套标准接口，不转发云端，不要厂商账号，也不挑客户端。

| 服务 | 默认地址 | 覆盖内容 |
| :--- | :--- | :--- |
| 监控面板 | `http://127.0.0.1:8090` | 银盐黑底终端风只读面板：吞吐、GPU / CPU、显存、KV 与缓存命中 |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions、Responses、Conversations、WebSocket 流式、工具调用与取消 |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages、`count_tokens`、thinking、工具调用与完整流式事件 |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent、`streamGenerateContent`、CachedContent、Files、Interactions |

服务默认只监听回环地址，内网面板只读不改；启停、排空、重载和清缓存仅限 Windows 本机操作。本地密钥首次启动时生成在 `.runtime/accounts.json`，切勿提交 `.runtime/` 或 `.work/`。

---

## 引擎背后在压榨什么

- **异构专家协同**：热专家稳住显存，冷专家在连续 DDR5 上由 CPU 并行接管，配合 Doorbell 和预取把等待藏在计算后面。
- **MFlashKV 思路的三级 KV**：显存热区、锁页内存温层、NVMe 冷层（Windows Overlapped I/O / IOCP），把 1M 上下文变成笔记本真能跑的日常容量。
- **DFlash2 块投机验证**：草稿一次多探几步，目标模型并行核验，猜中就整段吃掉。
- **多代显卡分档适配**：针对 RTX 20 / 30 / 40 / 50 的 Tensor Core、精度能力和 WDDM 锁页行为按探测结果自动切换，底层执行器随时可通过端口替换。

更多路线拆解与论文脉络见 [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md) 与 [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md)。

---

## 更多文档

- **上手与开发**：[安装与运维](docs/SETUP.md) · [Python 源码调用](docs/USAGE.md)
- **架构与路线**：[架构与契约](docs/architecture/README.md) · [运行架构图](docs/architecture/current-runtime.html) · [迭代计划](docs/ITERATION_PLAN.md) · [研究手册](NEXT_GEN_OPTIMIZATION_RESEARCH.md)
- **验证与记录**：[实测记录](docs/RESULTS.md) · [计量规范](docs/MEASUREMENTS.md) · [精度与混合精度](docs/PRECISION_AND_MIXED_PRECISION.md) · [能力验收](docs/ABILITY.md) · [协议与研究审计](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) · [团队分工](docs/TEAM.md)

---

## 上游与许可

项目复用并集成了多个开源组件（如 PolyStrata、llama.cpp、Chart.js），各自保留原许可证；详见 [upstream/LICENSE.PolyStrata](upstream/LICENSE.PolyStrata)、[upstream/chartjs/LICENSE.md](upstream/chartjs/LICENSE.md) 及 [upstream/](upstream/) 下的锁定清单与补丁说明。
