# MoE-Turbo 实现核查与下一轮迭代依据

这份文档把公开协议、公开工程、论文启发、本项目代码和实机证据分开记录。它也说明当前哪些能力已经通过回归，哪些能力仍然只是候选方案。

## 结论先行

1. 三套对外协议采用公开标准路径。服务端使用官方 Python SDK 的类型与官方事件模型做校验和验收，HTTP、SSE、WebSocket 与资源存储由本地服务实现。没有把请求转发到 OpenAI、Anthropic 或 Google 云端。
2. 协议适配在当前锁定 SDK 版本和已覆盖的本地能力范围内可行。Provider 回环测试覆盖 OpenAI Chat/Responses、Anthropic Messages、Gemini GenerateContent/Interactions，并覆盖流式、工具调用、取消、断开、资源恢复和前缀复用。
3. “完整兼容”不能理解为复制云端所有产品。托管搜索、云端容器、外部 MCP、音频输出、图像生成、采样 logprobs 等超出本地 Qwen4 文本和视觉推理范围的功能会明确返回不支持，代码没有伪造结果。
4. 推理部分不是单纯协议包装。当前运行时复用锁定的 PolyStrata Qwen4 CUDA 引擎，并通过自有 ports/adapters、Windows 放置、专家调度、KV 分层、投机验证和观测模块扩展。MFlashKV、Fiddler、KTransformers、HybriMoE、DFlash2 等是公开资料和设计依据，当前 Windows 实现不是把 Linux 内核模块直接搬过来。
5. 当前硬门槛仍未全部通过。RTX 4070 Laptop 8 GB 正式十轮的冷 Prefill 均值为 3,469.66 tok/s，单请求 Decode 均值为 122.99 tok/s。Decode 距离 150 tok/s 仍差 27.01 tok/s。任何候选优化都必须继续用同一门禁复测。

## 协议适配核查

| 协议 | 公开依据 | 当前实现 | 已验证范围 | 当前边界 |
| --- | --- | --- | --- | --- |
| OpenAI | OpenAI OpenAPI、官方 `openai` SDK、Responses 流式事件规范 | `serving/openai/`，使用 SDK 参数类型校验，统一生成用例和事件事实来源 | Chat Completions、Responses、Conversations、工具和并行工具、结构化输出、流式、WebSocket、取消、断开恢复、Responses 事件重放 | 本地不提供云端 web search、音频输出、图像生成、采样 logprobs。多候选 Chat 请求按本地单序列能力拒绝。Responses 的 reasoning opaque replay 是本地 `strata.r1:` 扩展，不是 OpenAI 加密内容互操作 |
| Anthropic | 官方 `anthropic` SDK、Messages API 和事件流规范 | `serving/anthropic/`，使用官方 SDK 参数类型，生成结果转换为 `message_start`、内容块事件、`message_delta` 和 `message_stop` | Messages、count_tokens、thinking、工具、部分 JSON、图片、缓存控制、流式、取消、断开恢复和工具结果顺序 | 本地不提供托管容器、服务器 MCP、web search、PDF/document、redacted thinking 或 preserved-thinking signature。`anthropic-version` 必须存在，预算下限和拒绝项由本地校验，版本兼容由锁定 SDK 和回归套件约束 |
| Gemini | Google Gen AI SDK、GenerateContent API、Interactions API、官方服务定义 | `serving/gemini/`，使用 `google.genai.types` 做请求规范化，分别实现 GenerateContent 和 Interactions 资源生命周期 | `v1`/`v1beta` 模型入口、GenerateContent、streamGenerateContent、countTokens、CachedContent、Files、结构化输出、函数调用、Interactions、有状态续写、后台任务、流式、取消、断开恢复 | 本地只执行声明的函数工具，不代执行 Google Search 等托管工具。`VALIDATED` 工具模式、Gemini thought signatures、音频和 document 输入会明确拒绝，文本、图片和视频输入单独保留 |

### 证据层级

- `verification/provider/` 使用官方 SDK 连接本地 loopback HTTP 服务，不是只调用内部 Python 函数。
- 当前锁定 SDK 主版本为 `openai 3.76.1`、`anthropic 2.25.0`、`google-genai 3.12.0`，由 `uv.lock` 固定。
- 本轮协议回归结果为 **114 passed**。其中包含流式解析、工具参数跨分片、取消、断开、背景资源、终态重放和账户隔离。新增边界回归覆盖 Anthropic thinking 预算下限、Gemini `VALIDATED`、opaque signature、音频输入和文件名校验。
- Windows 实机还保留官方 SDK 冒烟和多轮前缀证据。它们证明了协议链路在真实引擎上可运行，但不能替代每次引擎变更后的全量协议回归。
- 现有服务用 `FastAPI`、`Starlette`、SSE、WebSocket 和官方 SDK 的公开类型。没有使用私有云端协议，也没有通过正则解析工具 JSON。
- Gemini resumable upload URL 是本地 900 秒 bearer capability。它不要求后续请求重复携带凭据，因此只能在受控内网传递，文档不能把它描述成跨服务长期凭据。
- Anthropic 当前只检查 `anthropic-version` 非空，未宣称任意日期版本完全兼容。OpenAI Responses 的本地 reasoning opaque replay 也不接受外部云端 ciphertext。

### 需要明确的协议承诺

项目应该把“协议兼容”表述为“已覆盖的公开本地子集兼容”，而不是宣称云产品全部兼容。对外文档应同时展示能力矩阵和明确拒绝项。这样客户端可以区分参数错误、本地能力不足、资源不足和引擎失败。

## 除协议以外采用了什么

### 公开工程和公开资料

| 范畴 | 采用内容 | 在项目中的位置 | 采用方式 |
| --- | --- | --- | --- |
| Qwen4 执行引擎 | PolyStrata Qwen4 Windows CUDA，MIT 许可，固定提交和输入摘要 | `upstream/polystrata.toml`、`upstream/prepare.py` | 作为可替换执行器。补丁逐项登记输入摘要，构建时校验，运行期由 `inference/execute/polystrata.py` 绑定 |
| 参考后端 | llama.cpp 锁定构建 | `upstream/llama.toml`、`inference/execute/llama/` | 作为独立对照和非 CUDA 回退，不与 PolyStrata 实验开关混用 |
| KV 设计 | MFlashKV/MSA2 的索引前瞻、GPU 热目录、分层冷存思想 | `inference/kv/anticipation/`、`inference/kv/cold/`、`inference/kv/spill/` | 只复用公开机制思想。Windows 使用有界文件、分层缓存和 IOCP 适配，没有移植 Linux 裸盘内核模块 |
| MoE 卸载和异构调度 | Fiddler、KTransformers、HybriMoE、LLM in a Flash 等论文中的搬运与计算重叠原则 | `inference/experts/`、`inference/prefill/`、`windows/machine/` | 形成专家租约、冷专家 CPU/GPU 分流、Doorbell、预取和尾延迟控制，真实路由仍由目标模型决定 |
| 块投机 | DFlash2 和拒绝采样公开机制 | `inference/speculation/`、PolyStrata adapter | 草稿只提出候选，目标模型逐 token 验证和提交，树形分支在没有逐 token 状态证据前保持关闭 |
| Windows I/O | Win32 Overlapped、IOCP、非缓冲直读、锁页和 WDDM 预算公开 API | `verification/ple/transfer/`、`inference/kv/cold/`、`windows/machine/` | 通过平台适配器和独立契约测试接入，不改变模型数学路径 |
| 数值与能力验证 | 官方 BF16、同版 Heretic BF16/FP16、量化 logits、状态和任务套件 | `verification/reference/`、`verification/ability/` | 参考模型与生产模型分开运行，单独报告模型差异、格式误差和引擎误差 |

### 本项目自有代码

- `windows/launch/composition.py` 是唯一组装根，负责把模型、执行器、媒体、协议、指标和生命周期绑定在一起。
- `serving/generation/` 定义协议无关的生成端口、事件、取消、工具约束和资源状态。
- `inference/placement/` 根据真实硬件、显存、主存带宽和上下文长度生成计划。
- `inference/experts/`、`inference/prefill/`、`inference/speculation/` 和 `inference/kv/` 是本项目围绕 Qwen4 的垂直切片。它们不是某一篇论文的完整实现，也不能因为存在开关就视为已经获得论文里的加速比。
- `upstream/patches/` 是针对固定 PolyStrata 提交的最小差异。每个补丁都需要输入摘要、回退开关、契约测试和真实负载 A/B 记录。

## 当前精度和性能事实

当前正式路径为 Heretic-v3 UD-Q4_K_XL 权重，Q4_K/Q6_K 专家混合，FP16 KV，GDN 状态 FP32，敏感归约 FP32，线性 DFlash2 逐 token 验证。

- 同一权重、同一 FP16 KV、同一驻留配置的 425 个全词表位置 Top-1 为 425/425，平均 KL 为 0。
- 与同版 Heretic BF16 的 425 个位置对照为 415/425，平均 KL 0.012552。
- 与同版 Heretic FP16 的对照为 417/425，平均 KL 0.011372。
- 这些结果说明后端固定配置没有观察到额外漂移，但不能把量化权重等同于 BF16 能力。代码、推理、工具调用和长上下文仍要按独立套件验收。

正式速度负载使用模型已加载、三轮热身、十轮独立 16,384 输入、1,024 输出、前缀复用为零。当前记录为冷 Prefill 3,469.66 tok/s，单请求 Decode 122.99 tok/s，草稿接受率约 72.57%，专家命中率约 72.80%。

## 研究材料如何进入迭代

研究手册中的论文不能直接替代实机证据。它们在本项目中分成三种用途。

1. 物理上解释瓶颈，例如 Fiddler 和 LLM in a Flash 解释为什么 8 KiB 激活搬到 CPU 有时比搬 1.6 MiB 权重更划算。
2. 提供可测的调度假设，例如 Router Lens、Pre-Attention Expert Prediction、Bevy Runahead 和 Ferry WARP 窗口。
3. 提供必须避免的错误，例如用近似筛块取代完整 KV、让预测路由改变最终路由、或用低精度 GDN 状态造成复读和长程漂移。

研究手册提到的 `PureLRU`、Linux 直读模块、特定论文加速比和旧仓库宣传数字均不能直接写成 MoE-Turbo 的成绩。只有同一 Windows 机器、同一模型、同一输入、同一质量门禁下的 A/B 结果才能进入 `docs/RESULTS.md` 的正式成绩。

## 下一轮优化顺序

### 阶段 A，先把 Decode 关键路径拆干净

正式十轮已经证明 Prefill 通过、Decode 未通过。下一轮先固定二进制和输入，补齐每个解码轮的 GPU、CPU、H2D、D2H、冷专家等待、`bell_add_kernel`、DFlash2 草稿和验证时间。先判断 27 tok/s 缺口主要来自冷专家拖尾、草稿验证开销还是显存访问，避免凭论文名称选算子。

### 阶段 B，移植旧方案中最可能有效且可回退的部分

1. **混合 DDR5 冷专家镜像**。旧方案的 `STRATA_POLY_MIRROR_PIN_GIB` 仍应作为独立候选移入当前端口。当前分支已有 `bulk_pin_mib` 和 Windows 锁页管理，但这不等于旧方案已经完整迁移。先做同一计划的 pin/unpin A/B，再检查显存、主存、输出和状态。
2. **BF16/FP16 `idx_pool`**。当前执行器只有在 `compact_index` 打开时才设置 `STRATA_POLY_IDX_POOL_FP16=1`。它应先通过 425 个位置的 top-k、路由、KV、GDN 和工具调用逐 token 对照，再测 16K Decode。Turing 只走 FP16，不能软件模拟 BF16。
3. **Wide MMA 与 Tensor Core DFlash2**。`align-wide-mma`、`align-uniform` 和相关公开内核已经有实验入口，但没有因为存在入口就进入默认计划。必须比较同一归约顺序、同一输出摘要和同一状态后再决定。
4. **MFlashKV 风格提前命中**。当前 Windows 三级 KV、分块、IOCP 和前瞻契约可以继续迭代。它的首要收益是 256K–1M 冷 KV 的容量和等待隐藏，不能假定它会改善 16K 冷 Decode。若 16K profile 证明 KV 不是关键路径，应把资源先放到冷专家和验证轮耗时。

### 阶段 C，能力门禁和多档硬件

每个候选都按同一顺序执行。先离线契约，再短实机 A/B，再逐 token 全词表和状态对照，最后才跑三热身加十轮正式门禁。候选必须分别在 6 GB、8 GB、12–16 GB 和 24–32 GB 的计划上记录适用性。不能为了达到速度而缩短上下文、改变路由、静默降低视觉能力或把错误预测当成命中。

## 目前不能宣称的事情

- Decode 已达到 150 tok/s。
- MFlashKV 的论文级 TPOT 或成本收益已经在 RTX 4070 上复现。
- 任意一项实验开关都能在所有普通 Windows 笔记本上获得正收益。
- UD-Q4_K_XL 与官方 BF16 能力几乎完全相同。
- 三套协议覆盖各家云端产品的所有托管工具和多媒体生成能力。

这份边界是为了让后续优化围绕真实目标继续推进，而不是把设计意图、公开论文数字和当前实测成绩混成一个结论。


进一步的公开方案核查和下一轮迭代顺序见 [ITERATION_PLAN.md](../ITERATION_PLAN.md)。
