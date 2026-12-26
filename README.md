# MoE-Turbo

**MoE-Turbo** 是面向 Windows 10/11 x64 的本地 MoE 推理框架。首版专注于 Qwen4-35B-A3B，默认适配社区无审查版 Heretic-v3 UD-Q4_K_XL，目标是在普通 Windows 笔记本上提供简单的模型加载、可定制源码和高性能推理。

项目采用垂直切片和 Clean Architecture。模型、专家调度、KV 生命周期、投机验证、协议服务、硬件探测和运维监控各自拥有清晰边界，具体后端只在 Windows 组装根注入。当前实现优先复用 PolyStrata、llama.cpp 以及公开的 CUDA/C++ 工程能力，并把 Windows 专属调度和验证逻辑留在适配层。

## 当前性能口径

在 RTX 4070 Laptop 8 GB、i9-13900HX、32 GB DDR5、Windows 11、模型已加载、前缀缓存清空、3 次热身、10 次独立 16,384 输入和 1,024 输出的正式门禁中，当前重构基线为：

| 指标 | 当前正式结果 | 目标或口径 |
| --- | ---: | --- |
| 冷前缀 Prefill 均值 | **3,469.66 tok/s** | 起步门槛 3,000 tok/s，已通过 |
| 单请求 Decode 均值 | **122.99 tok/s** | 起步门槛 150 tok/s，仍在优化 |
| Decode 历史峰值口径 | **最高约 180 tok/s** | 受驱动、温度、后台负载和显存状态影响，当天环境不同会波动 |
| 完整上下文容量 | **1,048,576 位置** | 保留全部位置，不截断、不摘要替代 |

峰值不用于替代正式均值门禁。缓存重放、并发吞吐、单次峰值和长上下文召回都单独记录。完整复测方法和原始证据见 [docs/RESULTS.md](docs/RESULTS.md) 与 [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md)。

## 精度与能力边界

当前生产路径使用 Q4/Q6 混合权重、FP16 KV、GDN FP32 状态和敏感归约 FP32。DFlash2 草稿只用于提前准备，目标模型仍逐 token 验证，预取或预测不能改写真实专家路由。

- 同权重逐位置对照 Top-1 为 **425/425**，平均 KL 为 **0**。
- 与同版 Heretic BF16 对照为 **415/425**，平均 KL **0.012552**。
- 与同版 Heretic FP16 对照为 **417/425**，平均 KL **0.011372**。
- 这些数据不能证明量化模型与官方 BF16 能力完全等价。代码生成、长程推理、工具调用、视觉能力和 1M 长上下文仍按独立工作负载验收。

## Windows 快速开始

所有 Windows 工作目录均以 `D:\MoE-Turbo` 为根。将源码和已授权的模型文件放入该目录后，在 PowerShell 中运行：

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup
.\MoE-Turbo.cmd doctor
.\MoE-Turbo.cmd start
.\MoE-Turbo.cmd status
```

停止、增量重编译和正式门禁：

```powershell
.\MoE-Turbo.cmd stop
.\MoE-Turbo.cmd rebuild
.\MoE-Turbo.cmd bench --acceptance --plan verification\workloads\rtx4070-laptop.json --name laptop-run-01
```

正式门禁会先热身 3 轮，再执行 10 个独立冷前缀请求。任一起步门槛未达到时返回非零状态。首次编译需要 CUDA、MSVC 和 Windows SDK，详细步骤见 [docs/SETUP.md](docs/SETUP.md)。

## Python 调用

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

加载器会结合显存、主机内存、CPU 拓扑、上下文窗口和并发数生成放置计划。显式传入完整 `Plan` 可以定制执行策略。模型能力范围按模型清单开放，未验证的实验开关不会自动进入默认路径。

## 标准 API 服务

MoE-Turbo 是本地 API 服务提供方，不要求客户端接入内部实现。服务层复用公开协议和官方 SDK 类型，提供三套流式接口：

| 协议 | 默认路径 | 已覆盖能力 |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions、Responses、Conversations、WebSocket 流式、工具调用和取消 |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages、count_tokens、thinking、工具调用和流式事件 |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent、streamGenerateContent、CachedContent、Files、Interactions |

协议回环回归当前为 **114 passed**，全量 Python 回归为 **1304 passed, 1 skipped**。云端托管工具、加密 reasoning replay 和未实现的多媒体托管能力不会被冒充为本地兼容能力，边界记录见 [docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md)。

## 当前架构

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

可打开 [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html) 查看带样式的架构图。目录按业务功能组织，详细依赖方向见 [docs/architecture/README.md](docs/architecture/README.md)。

## 公开方案与自有实现

研究手册中的路线已映射到实现和验证计划，见 [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md) 与 [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md)：

- 公开工程复用包括 PolyStrata、llama.cpp、CUDA、Windows IOCP 和公开 SDK。
- MFlashKV/MSA2 风格分级 KV、Fiddler 风格投机、KTransformers/HybriMoE 异构放置以及 DFlash2 草稿验证用于设计和对照。
- MoE-Turbo 自有部分包括 Windows WDDM 显存与锁页策略、专家预取合同、冷专家 Doorbell 调度、KV 生命周期、精度核对、状态探针和正式门禁。
- 预取只能提前搬运数据，不能跳过专家、改变路由或以摘要替代上下文。

## 继续提速的方向

当前 Decode 的主要瓶颈是冷专家 Doorbell 等待和目标验证，历史诊断显示它们占回传区间约九成以上。下一轮优先级如下：

1. 在 Windows 正式二进制中加入低开销的分阶段 Decode 计时，分别记录冷专家等待、GPU kernel、H2D、Doorbell、草稿和目标验证。
2. 继续做 deadline-aware 专家预取，记录 issued、matched、wasted、late 和 cancelled，并只接纳同精度逐 token 一致的方案。
3. 评估目标验证小批内核、CUDA Graph 和 CPU/H2D 交界，重点减少每 token 的固定调度开销。
4. 固定专家驻留清单和交换顺序后复测 0/2/4 GiB 镜像，避免把输出变化误判成加速。
5. 推进 256K–1M 的 MFlashKV 风格三级 KV，优先隐藏长上下文 IO 等待，不预设它会提高 16K Decode。

所有候选都必须通过同一套 3 热身加 10 轮正式门禁、同精度输出与状态核对，再考虑进入默认路径。

## 运维监控

默认提供纯黑终端风只读面板，重点显示吞吐、GPU/CPU、显存、KV 和缓存命中。内网访问只读，启停、排空、重载和清理缓存仅允许 Windows 本机执行。服务默认监听回环地址，开启内网访问前请显式配置绑定地址和防火墙规则。

## 主要文档

- [安装与运维](docs/SETUP.md)
- [使用与定制](docs/USAGE.md)
- [架构与契约](docs/architecture/README.md)
- [协议与研究审计](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md)
- [迭代计划](docs/ITERATION_PLAN.md)
- [性能结果](docs/RESULTS.md)
- [精度与混合精度](docs/PRECISION_AND_MIXED_PRECISION.md)
- [能力验收](docs/ABILITY.md)
- [团队分工](docs/TEAM.md)

## 许可证

仓库中包含的上游组件保留其原许可证。MoE-Turbo 自有代码和文档按仓库中的许可证文件发布，使用前请分别检查 [upstream](upstream/) 下的许可证和补丁清单。
