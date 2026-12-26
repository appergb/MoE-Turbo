# MoE-Turbo

**MoE-Turbo** 是面向 Windows 10/11 x64 的本地 MoE 推理框架。首版专注于 **Qwen4-35B-A3B**，默认适配社区无审查版 **Heretic-v3 UD-Q4_K_XL**，目标是在普通 **8 GB 显存 Windows 笔记本**（以 RTX 4070 Laptop 8 GB 为主验证机）上提供简单的模型加载、可定制的垂直切片源码、标准本地 API 服务和可复现的性能/精度门禁。

项目采用垂直切片（Vertical Slice）与 Clean Architecture。模型资产、专家调度、分级 KV 生命周期、投机验证、协议服务、硬件探测和运维监控各自拥有清晰边界，具体实现只在唯一组装根 `windows/launch/composition.py` 注入。当前执行层优先复用锁定的 PolyStrata 与 llama.cpp 以及公开 CUDA/C++ 工程能力，并将 Windows 专属调度、锁页策略和验证逻辑留在适配层。

---

## 当前性能口径

测试平台：**RTX 4070 Laptop 8 GB VRAM · Intel i9-13900HX · 32 GB DDR5-5600 · Windows 11 x64**。

正式门禁条件：模型已加载、前缀缓存清空（`reused = 0`）、`UD-Q4_K_XL` + `FP16 KV`、**3 次热身 + 10 次独立 16,384 token 冷输入 / 1,024 token 输出**（记录：`final17a-formal.jsonl.gz`）。

| 指标 | 当前正式结果 | 目标或口径 |
| :--- | ---: | :--- |
| 冷前缀 Prefill 均值 | **3,469.66 tok/s** | 起步门槛 3,000 tok/s，**已通过** |
| 单请求 Decode 均值 | **122.99 tok/s** | 起步门槛 150 tok/s，距门槛差 27.01 tok/s，仍在优化 |
| Decode 历史峰值口径 | **最高 186.67 tok/s**（既有口径约 **180 tok/s**） | 见下方说明；不用于替代 10 轮均值门禁 |
| 完整上下文容量 | **1,048,576 位置** | 保留全部位置，不截断、不摘要替代 |

### 峰值口径说明

- 此前 README 的峰值表述为**最高约 180 tok/s**——在 RTX 4070 Laptop 8 GB 上最高 180 tok/s 可以跑到，只是受当天驱动状态、机身温度、后台负载和显存情况影响，环境好坏不一致会导致结果波动。
- 仓库内 [研究手册](NEXT_GEN_OPTIMIZATION_RESEARCH.md) 汇集的既有实测基线记录了更高的单请求 Decode 峰值 **`186.67 tok/s`**（均值区间 `130–154 tok/s`，另含 16K Prefill 峰值 `2,989 tok/s`、143.6K 冷启动 `1,080 tok/s` 与多轮 Agent 前缀缓存 `99.01%–99.80%` 命中率），因此这里同步采用 **`186.67 tok/s`** 作为更高峰值口径，并保留“受当天环境好坏波动”的客观说明。
- **峰值与既有基线均不用于替代当前重构主线的正式均值门禁**。在重构主线当前 10 轮冷前缀记录中，单轮 Decode 最高观测为 `132.41 tok/s`（`cold15a-grid8`）与 `137.18 tok/s`（`strict12-code`）。冷前缀、单请求 Decode、缓存重放、并发吞吐、单次峰值和长上下文召回在 `verification.acceptance` 中始终分开记录，完整复测方法和原始证据见 [docs/RESULTS.md](docs/RESULTS.md) 与 [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md)。

---

## 精度与能力边界

当前正式生产路径使用 **Q4_K/Q6_K 混合权重、FP16 KV、GDN FP32 状态和敏感归约 FP32**。DFlash2 线性草稿只用于提前准备，目标模型仍逐 token 验证；预取或预测不能改写真实专家路由。

| 对照对象（固定放置，425 位置全词表） | Top-1 一致 | 平均 KL |
| :--- | ---: | ---: |
| 同权重、同配置复跑 | **425/425** | **0** |
| 同版 Heretic-v3 BF16 | **415/425** | **0.012552** |
| 同版 Heretic-v3 FP16 | **417/425** | **0.011372** |
| UD 权重切换 Q8_0 KV 续写 | **420/425** | **0.005778** |

这些数据用于追踪量化与后端路径的数值漂移，**不能证明量化模型与官方 BF16 能力完全等价**。代码生成、长程推理、严格工具调用、视觉能力和 1M 长上下文仍按独立工作负载验收，详见 [docs/PRECISION_AND_MIXED_PRECISION.md](docs/PRECISION_AND_MIXED_PRECISION.md) 与 [docs/ABILITY.md](docs/ABILITY.md)。

---

## 硬件与系统要求

- **操作系统**：Windows 10 / 11 x64。
- **显卡**：推荐 NVIDIA RTX 40 系列（`sm_89`，显存 ≥ 8 GB）。同时支持其他受探测的 CUDA 架构（7.5 / 8.0 / 8.6 / 9.0 / 12.0 / 12.1）；非 NVIDIA 或无 CUDA 环境可按探测结果回退至 `llama-vulkan` / `llama-cpu`。
- **驱动**：锁定 stock CUDA 13 引擎要求 NVIDIA 驱动 **580+**。
- **内存与存储**：推荐 32 GB DDR5 与 NVMe SSD；资产与缓存建议预留 ≥ 45 GB 可用空间。项目路径请**不要包含空格**（默认 `D:\MoE-Turbo`）。
- **本地编译（可选）**：如需 `rebuild` 本地编译原生引擎，需要 MSVC（Visual Studio Build Tools / C++ 桌面开发）、CUDA Toolkit、Windows SDK，以及 `.venv` 中已锁定的 CMake 和 Ninja。缺少编译器时 `setup` 会按锁文件回退至 stock CUDA 引擎。

---

## Windows 快速开始

所有 Windows 工作目录默认以 `D:\MoE-Turbo` 为根（也支持其他无空格的可写本机盘符）。在 PowerShell 中运行：

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup      # 幂等安装/校验 .venv、锁定上游源码、引擎与 Heretic-v3 资产
.\MoE-Turbo.cmd doctor     # 检查系统、依赖、硬件、编译工具、引擎、模型与服务
.\MoE-Turbo.cmd start      # 启动后台本地服务并等待就绪
.\MoE-Turbo.cmd status     # 查看服务阶段、访问地址、日志与凭据路径
```

也可以直接双击 `MoE-Turbo.cmd`：首次运行会自动安装并启动服务，安装完成后再次双击直接启动。

### 常用运维与验收命令

```powershell
.\MoE-Turbo.cmd stop
.\MoE-Turbo.cmd rebuild    # 重新应用本地补丁并增量编译 CUDA 引擎（需先 stop）
.\MoE-Turbo.cmd bench --acceptance --plan verification\workloads\rtx4070-laptop.json --name laptop-run-01
.\MoE-Turbo.cmd fill --context 1048576   # 满上下文冷前向与越界拒绝检查（需先 stop）
```

- 已有模型目录可通过 `.\MoE-Turbo.cmd setup --reuse D:\已有模型 --no-download` 硬链接复用（需与工作目录同卷）；传 `--stock` 可跳过本地编译直接使用锁定 stock CUDA 引擎。
- 正式门禁先热身 3 轮，再执行 10 个独立冷前缀请求；任一起步门槛未达到时返回非零退出码。
- 完整安装隔离规则、故障排查与硬件校准说明见 [docs/SETUP.md](docs/SETUP.md)。

---

## Python 源码调用

`moe_turbo` 提供轻量的 Python 源码调用入口，不启动 HTTP 监听、不需要凭据，仍经由唯一组装根装配执行器、编码器与媒体投影（8 GB 显卡上请先执行 `.\MoE-Turbo.cmd stop` 释放显存）：

```python
from moe_turbo import load

with load(context=65_536) as model:
    result = model.generate(
        "请用两句话解释稀疏专家路由。",
        effort="off",
        max_tokens=128,
    )
    print(result.text)
```

加载器会结合显存、主机内存、CPU 拓扑、上下文窗口和并发数生成运行计划；显式传入字典或完整 `Plan` 可覆盖默认策略。流式输出、多轮 `Chat`、工具调用、图像输入、取消与异常处理见 [docs/USAGE.md](docs/USAGE.md)。

---

## 标准 API 服务

MoE-Turbo 是本地 API 服务提供方，不要求客户端接入内部实现，也不向云端转发请求。服务层复用公开协议和官方 SDK 类型，默认监听回环地址：

| 服务 / 协议 | 默认地址 | 已覆盖能力 |
| :--- | :--- | :--- |
| 只读监控面板 | `http://127.0.0.1:8090` | 中文纯黑终端风实时监控：吞吐、GPU/CPU、显存、KV 与缓存命中 |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions、Responses、Conversations、WebSocket 流式、工具调用与取消 |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages、`count_tokens`、thinking、工具调用与流式事件 |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent、`streamGenerateContent`、CachedContent、Files、Interactions |

当前测试回归基线：官方 SDK 协议回环回归为 **`114 passed`**，全量 Python 回归为 **`1304 passed, 1 skipped`**（跳过项依赖 Windows 原生 `MOE_LOGITS=ON` 构建）。

**明确能力边界**：云端托管工具（如 web search、服务器 MCP、托管容器）、音频输出、图像生成、采样 logprobs、Anthropic preserved-thinking signature 与 Gemini opaque thought signature 等超出本地执行范围的能力会被明确拒绝，不会被冒充为兼容能力，详见 [docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md)。

---

## 当前架构与目录

```mermaid
flowchart LR
    C[OpenAI / Anthropic / Gemini 客户端] --> S[Windows API 服务]
    S --> R[请求与会话切片]
    R --> P[Prefill / Decode 调度]
    P --> X[专家路由与预取]
    P --> K[分级 KV 与缓存命中]
    P --> V[DFlash2 草稿与逐 token 验证]
    X --> E[GPU 热专家 + CPU 冷专家]
    K --> M[显存 / 锁页内存 / NVMe]
    V --> P
    E --> O[流式输出与只读监控]
    M --> O
```

可打开 [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html) 查看带样式的架构图，依赖方向与契约见 [docs/architecture/README.md](docs/architecture/README.md)。

| 路径 | 职责 |
| :--- | :--- |
| `MoE-Turbo.cmd`、`pyproject.toml`、`uv.lock`、`CMakeLists.txt` | Windows 一键入口、锁定依赖与构建配置 |
| `moe_turbo/` | 轻量 Python 源码调用 API（`load`、`Chat`、`image`） |
| `models/qwen4_35b_a3b/` | 模型清单、资产摘要校验、原生编码器与解码辅助 |
| `inference/` | 垂直切片：执行端口（PolyStrata / llama.cpp）、专家调度/预取、分级 KV、投机验证与视觉 |
| `serving/` | OpenAI / Anthropic / Gemini 协议适配、生成用例、资源存储与传输层 |
| `monitoring/` | 脱敏指标采集、追踪与纯黑终端风只读监控面板 |
| `windows/` | 唯一组装根（`launch/`）、硬件探测与校准（`machine/`）、本机运维（`maintenance/`）与安装（`setup/`） |
| `upstream/` | 锁定的 PolyStrata / llama.cpp 版本配置、原许可证与最小补丁集 |
| `verification/` | 验收门禁（`acceptance/`）、能力评测（`ability/`）、协议回环（`provider/`）、状态探针、基准工作负载与实测证据 |
| `docs/` | 安装、使用、架构、性能、精度、能力、团队分工与审计文档 |

---

## 公开方案、自有实现与后续优化

研究手册中的路线已映射到实现和验证计划（见 [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md) 与 [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md)）：

- **公开工程复用**：PolyStrata Qwen4 Windows CUDA、llama.cpp 对照后端、CUDA、Windows Overlapped I/O / IOCP 与公开官方 SDK 类型。
- **公开论文与设计对照**：MFlashKV / MSA2 风格分级 KV、Fiddler / KTransformers / HybriMoE 异构放置、SP-MoE / DAOP 预取、DFlash2 草稿验证。
- **MoE-Turbo 自有实现**：唯一组装根与 ports/adapters、Windows WDDM 显存与锁页策略、专家预取契约、冷专家 Doorbell 调度、分级 KV 生命周期、精度与状态探针、正式门禁与能力验收套件。
- **硬约束**：预取只能提前搬运数据，不能跳过专家、改写真实路由或用摘要/截断替代 1,048,576 个上下文位置。

### 继续提速的优先级

当前重构主线 Decode 距 150 tok/s 门槛尚差 27.01 tok/s，历史诊断显示冷专家 Doorbell 等待和目标验证是主要耗时来源：

1. 在 Windows 正式二进制中加入低开销分阶段 Decode 计时，拆分冷专家等待、GPU kernel、H2D、Doorbell、草稿与目标验证。
2. 推进 deadline-aware 专家预取，记录 `issued`、`matched`、`wasted`、`late` 与 `cancelled`，只接纳同精度逐 token 一致的方案。
3. 评估目标验证小批内核、CUDA Graph 与 CPU/H2D 交界，压缩每 token 固定调度开销。
4. 在固定专家驻留清单和交换顺序下复测 `0/2/4 GiB` 镜像与混合锁页/可分页 DDR5 冷专家镜像，避免把输出变化误判成加速。
5. 推进 256K–1M 的 MFlashKV 风格三级 KV，优先隐藏长上下文 IO 等待（不预设其改善 16K Decode）。

所有候选都必须通过同一套 3 热身 + 10 轮正式门禁、逐 token 输出与状态核对后，才能进入默认路径。

---

## 运维监控与安全

- 只读监控面板（`:8090`）面向内网仅开放只读视图，展示吞吐、GPU/CPU、显存、KV 与缓存命中。
- 启停、排空、重载、清理缓存和跑基准等管理操作仅允许 Windows 本机通过命名管道执行。
- 服务默认监听回环地址；开启内网访问前请显式配置绑定地址和防火墙规则。
- 首次启动会在 `.runtime/accounts.json` 自动生成本地 API 密钥，切勿提交或分发 `.runtime/`、`.work/` 及本机连接配置文件。

---

## 文档导航

| 类别 | 文档 |
| :--- | :--- |
| 安装与使用 | [安装与运维](docs/SETUP.md) · [Python 源码调用](docs/USAGE.md) |
| 架构与审计 | [架构与契约总览](docs/architecture/README.md) · [当前运行架构图](docs/architecture/current-runtime.html) · [协议与研究审计](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) · [迭代计划](docs/ITERATION_PLAN.md) · [研究手册](NEXT_GEN_OPTIMIZATION_RESEARCH.md) |
| 性能与精度 | [实测结果归档](docs/RESULTS.md) · [性能与验收计量规范](docs/MEASUREMENTS.md) · [精度与混合精度](docs/PRECISION_AND_MIXED_PRECISION.md) · [能力验收](docs/ABILITY.md) · [团队分工](docs/TEAM.md) |

---

## 许可证

仓库中引用的上游组件保留其各自原许可证（如 [upstream/LICENSE.PolyStrata](upstream/LICENSE.PolyStrata)、[upstream/chartjs/LICENSE.md](upstream/chartjs/LICENSE.md)）。MoE-Turbo 自有代码和文档使用前请结合 [upstream/](upstream/) 下的许可证和补丁清单核查。
