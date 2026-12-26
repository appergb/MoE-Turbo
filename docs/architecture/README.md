# MoE Turbo · Windows 本地推理框架

**已确认，2026-12-25。** 目标是让普通 Windows 笔记本用户能直接使用、自定义和加速本地 MoE 推理。框架提供可替换的执行端口、公开的源码和标准 API，优先优化 8 GB 及以上配置。这里给出设计和验收方法，具体进度须以实测结果为准。

| 阅读顺序 | 要解决的事 |
| --- | --- |
| 本页 | 产品边界、上游复用、依赖方向、目录与进程 |
| [推理和容量](INFERENCE.md) | 8 GiB 主机的计算与搬运、精确路由、1M、投机与硬件适配 |
| [接口与状态](CONTRACTS.md) | 三套原生 API、核心契约、缓存一致性、故障和运维权限 |
| [验证与交付](ACCEPTANCE.md) | 性能和质量怎么量、哪些结果可以发布、每个阶段交什么 |

## 1. 已对齐的产品目标

- Windows 10/11 x64、单机本地执行。当前只适配 Qwen4-35B-A3B。默认装载 [OS-Software Heretic-v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3)。模型、分词器、处理器、视觉投影、PLE、MTP 和可选草稿均按版本与摘要绑定。
- 以 RTX 4070 Laptop 8 GB 为主战场，Decode 均值 150 tok/s、Prefill 3,000 tok/s 为起步线。满足正确性、稳定性和能力约束后继续优化每种实际负载，保留最快且可复现的执行计划。千倍、万倍作为探索目标，每项倍率必须有同机同任务的对照分母。
- 完整保留 1,048,576 个上下文位置。允许通过质量验证的 KV 量化。同一精度下，存储层级、预取命中或失败不得改变结果。模型原生 QSA 和专家选择拥有最终决定权。
- 能力评估使用官方 BF16 与同版 Heretic BF16 双基准，另报官方权重转 FP16 的结果。代码、推理、中文、严格工具调用、长程召回、复读与多模态均需独立验证。
- 部署时开放模型支持的全部能力，包括文本、图片、视频理解、思考档位、工具调用及多轮续写。按资源调度视觉和推理，禁止为跑分静默关闭能力、截断历史、降低原图质量或减少专家。
- 产品直接提供 OpenAI、Anthropic、Gemini 三套原生推理 API，均支持流式和非流式。按官方公开协议与 SDK 验收。无客户端名单、云端路由、协议串联或厂商账号依赖。
- 中文、纯黑、终端风格、实时折线的内网监控面板只读。启停、排空、重载、清缓存和跑基准等管理动作限 Windows 本机。向使用者提供推理 API 与面板只读权限相互独立。

## 2. 复用决策

**先接入 PolyStrata 的 Qwen4 专用引擎，另以 llama.cpp 做独立对照。** 把上游引擎当作可替换的本地执行器。先用发行能力和已有测试，接着调整配置、补齐缺失接口，最后才针对有实测证据的瓶颈维护最小补丁。上游资料说明可用性，项目成绩须由目标机器复测。

| 层面 | 优先复用的材料 | 本项目负责的差额 |
| --- | --- | --- |
| 执行 | [PolyStrata Qwen4](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md) 的 Windows CUDA、GGUF 双分片、专家卸载、PLE、MTP、DFlash2、图片处理和 QSA | 对 Heretic-v3 校验张量与分词，测 8 GB，按瓶颈优化，核验长上下文、视频、并发组合 |
| 参考 | [官方 Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[原生编码规范](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)、[llama.cpp](https://github.com/ggml-org/llama.cpp) | 高精度参考与相同 GGUF 的对照分开跑。独立参考仅参与验证，不在用户请求中串行执行两遍 |
| 协议 | [PolyStrata 既有服务组件](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/DETAILS.md)、三家官方 SDK、OpenAPI、Google 服务定义与流式示例 | 复用符合契约的编解码和流式组件。补齐有状态 Responses、Gemini 及逐字段差异，禁止透传上游管理端口 |
| 上下文 | 上游精确 KV 块缓存、检查点、已存在的分词与会话复用 | 解决全长预锁页、单序列限制和融合算子差异，扩展有界 NVMe 冷层、分支与跨轮恢复 |
| 结构化输出与视觉 | 先评估现有语法约束、[XGrammar](https://github.com/mlc-ai/xgrammar)、上游视觉处理与官方图像和视频处理器 | 只补缺失的约束、视频时序和投影缓存。保留标识符、参数类型、媒体位置与时间信息 |
| 监控 | 复用引擎计数器、已有耗时统计与成熟折线图库 | 聚合脱敏、中文界面、权限隔离、Windows 本机操作和故障回滚 |

**已知需要验证的差距**

1. [上游协议说明](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/DETAILS.md)列出了 Chat Completions、Messages 和无状态 Responses。无法据此认定三套协议完整。特别要核对有状态续写、流中错误、强制工具选择和 Gemini 的两种生成接口。
2. [上游精确缓存说明](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md#exact-long-context-attention-cache-in-ram---kv-block-cache-and---kv-block-stage-above)限定了单序列、整段锁页和部分融合路径的数值差异。先验证相同数学路径，再扩展内存和并发。[BasinKV](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/BASINKV.md) 的近似筛块不进入默认路径。
3. [MFlashKV](https://github.com/MiniMax-AI/MFlashKV#build) 的 CUDA PureLRU 列出的最低 GPU 是 Hopper，CUDA 本地直读面向 Linux。4070 属于 Ada。优先复用现有 QSA 缓存目录与 Windows 文件 I/O，独立测试能满足条件的组件。禁止接管裸盘。

**方案取舍**。另一种可行方案是以 llama.cpp 为主干，移入专用异构调度和 QSA 缓存。它也能作为同格式对照，但需要先补更多 Windows MoE 专用能力。两者用相同模型、输入和质量门槛比较。如果 PolyStrata 在合法分发、可重复构建、数值一致性或实测速度上落后，复用同一个执行端口接入胜出的上游。产品运行期每次只激活一个目标引擎。

上游依赖记录仓库、完整提交、构建选项、许可证及通知、文件摘要、重放测试和本地差异。第三方代码保持自身目录结构。每个补丁标明复现输入、收益、回退开关和移除条件，升级时先跑原版，再决定是否重放补丁。模型权重独立管理，避免将大文件和机器配置编入产品源代码。

## 3. 进程与数据流

```text
OpenAI ─────┐
Anthropic ──┼── Windows 本地服务 ── 请求准入与会话 ── 受控子进程通道 ── 单个推理工作进程
Gemini ─────┘         │                    │                              │
                      │                    └── 官方编码与媒体准备           ├── CUDA 与 CPU
                      │                         └── 视觉执行器              └── RAM 与 NVMe
                      └── 已提交事件 ── 原协议的流或完整响应

引擎与服务 ── 有界指标队列 ── 脱敏只读快照 ── 内网中文面板
本机运维程序 ── 仅本机的 Windows 命名管道 ── 生命周期管理 ── 排空、切换或重启
```

- **一个组装根**。由 Windows 启动入口选择发布清单、模型配置、三套协议实现、执行器、计量与权限。外部引擎保留自身内部初始化。自有运行策略在此一次绑定，业务模块不从环境变量挑选依赖，也没有全局服务定位器。
- **服务进程**。首选复用上游 Python 服务组件和官方 Python SDK 类型。只处理协议、准入、媒体准备、会话引用和已提交输出。尽量复用成熟 HTTP、SSE、WebSocket 库。服务独立监听，不向其他模型 API 发请求。
- **推理进程**。首选上游 C++/CUDA 工作进程，沿用其[本地子进程通信方式](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/BACKENDS.md#how-a-backend-works)。算子、内存地址、流、栅栏、层调度全部留在此进程。1M 输入先测传输和解析成本，只有证据表明有必要才增加共享内存批量载荷。禁止逐专家跨进程调用。
- **视觉执行器**。优先复用可驻留的编码器。按显存预算在 CPU、GPU 间选经过差异测试的执行路径。模型能力可用与权重常驻显存分开决定。
- **故障隔离**。新实例启动先校验清单并运行小样本自检，通过后才接流量。8 GB 不假定可以并存两份模型。重载先排空、保留上个可用配置，失败则恢复原配置。已发出部分输出的请求明确结束为错误，禁止静默接续另一份采样。

## 4. 从变更原因推导目录

协议变化只影响对应协议，模型变化只影响模型包，性能策略变化跟随具体推理阶段。一个功能包拥有自己的用例、输入输出契约、测试和必要的适配器。下图是**规划目录**，确认后按第一条可运行链路逐步引入，不预建空模块。

```text
windows/
  launch/                 唯一组装根、运行清单、打包与进程启动
  machine/                DXGI、CPU Sets、内存、设备对齐及标定
  lifecycle/              本机管理、就绪、排空、重载、回滚
serving/
  openai/                 Chat、Responses、模型与状态资源
  anthropic/              Messages、计数、内容块事件
  gemini/                 GenerateContent、Interactions、模型与缓存资源
  generation/             准入、生成用例、输出事件、取消与背压
  conversations/          会话分支、资源 ID、可见性与保留期限
models/
  qwen4_35b_a3b/          发布清单、原生编码、能力、媒体、参考样本
inference/
  execute/                服务所需的引擎端口、能力协商、PolyStrata 适配器
  placement/              联合预算、驻留策略与资源租约
  prefill/                分块、批量专家聚合、流水与抢占点
  experts/                真实路由、可取消意图、CPU/GPU 分流
  context/                QSA 块、索引、GDN 检查点、精确前缀和三级存放
  decoding/               采样、语法、投机、验证与提交
  media/                  视觉任务、帧序、投影与复用
monitoring/
  observations/           指标汇总、事件脱敏、告警
  console/                只读中文面板与本机运维视图
verification/
  reference/              官方与社区高精度参考、llama.cpp 对照
  protocol/               三家 SDK 契约和实际 HTTP 事件重放
  workloads/              性能、质量、长上下文、故障与持续运行
upstream/                 上游版本清单、许可与必要的最小补丁
```

**依赖规则**。调用者定义所需的小接口，适配器依赖接口。三个协议包分别依赖生成用例，不能互相依赖。生成用例只认识模型能力、会话和执行端口。底层策略接收不可变的硬件测量与资源预算，不认识 HTTP、SDK、面板。监控读取事件，禁止读写引擎内部对象。引擎已有的功能直接复用，只有新增策略或差异才进入对应功能包。

**验证规则**。构建时检查导入和链接依赖，禁用跨协议引用、业务层直连 SDK 或 CUDA、远程监控依赖管理命令等边。各适配器必须通过同一组端口契约测试。高频计算以批次或计算图为边界绑定，避免逐标量、逐线程或逐专家的多态开销。

## 5. 评审边界

产品范围和已选基准按第 1 节执行。手册的历史数字保留为复现线索。现有上游源码已包含 CUDA Qwen4 的批量 KV 支持，验证这一实现优先于重写。新硬件以能力探测选择后端，不能只以显卡名称宣称兼容。

## 6. 当前实际架构图

- [当前运行架构图（HTML）](current-runtime.html)
- [当前运行架构图（Mermaid）](current-runtime.mmd)
- [精度与混合精度评估](../PRECISION_AND_MIXED_PRECISION.md)
- [实现、协议与研究依据核查](../ARCHITECTURE_AND_RESEARCH_AUDIT.md)
- [公开方案与迭代计划](../ITERATION_PLAN.md)
