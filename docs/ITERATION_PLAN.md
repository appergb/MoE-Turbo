# MoE-Turbo 公开方案核查与迭代计划

更新时间为 2026-12-26。本文只依据当前 `refactor` 工作区、研究手册、锁定的公开上游和已归档的 Windows 实测记录。没有读取旧分支、旧 tags 或旧项目目录。

## 结论

MoE-Turbo 不是把三套云端协议转发到云服务，也不是把论文标题直接当成性能成绩。当前产品由四类来源组成。

| 来源 | 当前采用内容 | 证据或位置 | 进入默认路径的条件 |
| --- | --- | --- | --- |
| 公开协议和官方 SDK | OpenAI、Anthropic、Gemini 的公开请求类型、流式事件和资源语义 | `serving/openai/`、`serving/anthropic/`、`serving/gemini/`、`verification/provider/` | 官方 SDK loopback 回归与本地引擎回环均通过 |
| 公开开源工程 | PolyStrata Qwen4 Windows CUDA，llama.cpp 对照后端 | `upstream/polystrata.toml`、`upstream/llama.toml`、`upstream/LICENSE.PolyStrata` | 固定 revision、输入摘要和补丁层校验通过 |
| 公开论文和开源设计 | MFlashKV/MSA2、Fiddler、KTransformers、HybriMoE、SP-MoE、DAOP、DFlash2 | `NEXT_GEN_OPTIMIZATION_RESEARCH.md`、`docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md` | 只形成可证伪的调度假设，必须通过同机同输入同精度 A/B |
| MoE-Turbo 自有实现 | Windows 端口、计划生成、专家租约、分层 KV、Doorbell、协议组合根、精度和能力门禁 | `windows/`、`inference/`、`serving/`、`verification/` | 代码审查、离线契约、Windows 原生构建和质量门禁 |

PolyStrata 是当前首选执行器，但依赖被隔离在执行端口之后。Windows 原生适配、专家调度、回退策略和证据门禁不是某篇论文的直接复制，也不应把论文中的加速比写成 MoE-Turbo 成绩。

## 协议适配核查

### OpenAI

当前覆盖 Chat Completions、Responses、Conversations、Responses WebSocket、流式输出、工具调用、结构化输出、取消、断开恢复和前缀资源。请求校验使用 `openai` 官方类型，事件由本地服务按公开事件语义生成。OpenAI Python SDK 连接本地 `base_url` 的回环套件已经通过。

本地明确拒绝云端托管能力，包括 web search、音频输出、图像生成和采样 logprobs。多候选 Chat 请求按单序列本地能力拒绝，不伪造候选结果。

### Anthropic

当前覆盖 Messages、count_tokens、thinking、工具调用、图片输入、缓存控制、流式事件、取消、断开恢复和工具结果顺序。`message_start`、内容块事件、`message_delta` 和 `message_stop` 的生成路径与官方 SDK 的事件模型对齐。thinking 预算下限按官方要求执行为 1024。当前本地引擎不能生成或校验 Anthropic preserved-thinking signature，因此带 signature 的历史块、redacted thinking、PDF/document 和托管工具会明确拒绝。

本地明确拒绝托管容器、服务器 MCP、web search 和超出本地视觉与文本执行能力的输出类型。`anthropic-version` 为必需请求元数据。

### Gemini

当前覆盖 GenerateContent、streamGenerateContent、countTokens、CachedContent、Files、结构化输出、函数调用和 Interactions 的有状态续写与后台流。请求规范化使用 `google.genai.types`，本地文件和缓存资源由本地资源存储管理。`VALIDATED` 工具模式、Gemini opaque thought signature、音频和 document 输入会明确拒绝，避免静默改变工具策略或错误转换 MIME。

本地函数工具只执行调用协议，不代执行 Google Search 等托管工具。音频和图像生成明确返回不支持。这样可以保证客户端看到真实能力边界，而不是得到格式正确但含义虚假的结果。

### 协议证据和边界

- 官方 SDK loopback 回归为 **114 passed**。
- 全量本地测试为 **1304 passed, 1 skipped**。跳过项依赖 Windows 原生 `MOE_LOGITS=ON` 构建，macOS 工作区不能替代该验证。
- 协议兼容的准确表述是“已覆盖的公开本地子集兼容”。不应宣称复制任意云产品的全部托管工具、多媒体生成和服务端策略。
- 协议通过不等于引擎能力通过。真实 Windows 引擎仍需单独验证流式、取消、工具调用、多轮前缀和视觉输入。

## 研究手册如何落到代码

| 研究方向 | 可复用的公开机制 | 当前实现 | 已知限制 |
| --- | --- | --- | --- |
| Fiddler、KTransformers、HybriMoE | 冷专家搬运与 CPU/GPU 计算重叠，按多重度做异构切分 | `inference/experts/`、`inference/placement/`、PolyStrata cold expert patches | 4070 上仍有明显 CPU Doorbell 等待，不能只增加线程 |
| SP-MoE、DAOP | 基于草稿或历史的专家预取，按截止时间调度并允许精确补齐 | 预取端口、冷专家预测、路由守恒和回退计数 | 正式十轮关闭 trace，尚未得到 issued/matched/wasted/late 的完整实测 |
| DFlash2 | 块草稿和目标模型拒绝采样，接受前缀后再提交状态 | `inference/speculation/`、PolyStrata DFlash2 adapter | 草稿接受率约 72.57%，目标验证仍是主要成本 |
| MFlashKV/MSA2 | GPU 热目录、锁页温层、NVMe 冷层、按稀疏索引提前读 | `inference/kv/anticipation/`、`inference/kv/cold/`、`inference/kv/spill/` | MFlashKV 的 Linux 裸盘模块不能直接移植到 Windows。当前优先级是 256K 到 1M 容量和等待隐藏，不是假定改善 16K Decode |
| QSA 和索引池 | 索引存储压缩和单遍评分 | `compact_index`、QSA patches、设备契约 | 只能改变存储格式，不能改变评分、Top-k、路由或状态 |
| Windows 平台 | WDDM 预算、锁页、Overlapped I/O、IOCP、CUDA Graph | `windows/machine/`、`inference/kv/cold/`、验证夹具 | 预算和驱动行为按机器变化，所有默认值要有回退 |

## 当前性能和精度事实

正式负载使用 RTX 4070 Laptop 8 GB、i9-13900HX、32 GB DDR5-5600、Heretic-v3 UD-Q4_K_XL、FP16 KV。模型先加载，热身三轮，再运行十次独立的 16,384 输入和 1,024 输出，前缀缓存清空。

- 冷 Prefill 均值为 **3,469.66 tok/s**，已通过 3,000。
- 单请求 Decode 均值为 **122.99 tok/s**，距离 150 仍差 **27.01 tok/s**。
- 十轮正式记录的 trace 事件为零。`expert_hit_rate=72.80%` 只表示驻留命中统计，不能解释为预取命中率。
- 草稿接受率约 **72.57%**。DFlash2 草稿不是唯一瓶颈。
- 诊断记录显示 192 个输出的目标验证约 27 到 29 ms，草稿轮约 2.1 ms。`bell_add_kernel` 在一组诊断中累计约 310 ms，CPU 回传等待占冷专家回传区间的大部分。内核累计时间存在重叠，不能直接相加作为端到端耗时。
- 同一最终二进制的 2K 短测中，`compact-index` 为 102.67 tok/s，但两次输出摘要都变化，已拒绝。`full-graph` 为 97.00 tok/s，基线为 97.09 tok/s，输出摘要相同，保留实验开关但没有稳定收益。详见 `verification/evidence/rtx4070-laptop/probe16-candidates.json`。 `window=4` 与 `window=8, adaptive` 的短测也出现输出摘要变化，`window=12` 被锁定引擎拒绝，详见 `verification/evidence/rtx4070-laptop/probe16-window-candidates.json`。 0 GiB 和 2 GiB 冷专家镜像预算短测也都改变输出摘要，2 GiB 的局部速度提升不能进入默认路径，详见 `verification/evidence/rtx4070-laptop/probe16-mirror-candidates.json`。

当前正式数值主线为 Q4_K/Q6_K 权重、FP16 KV、GDN FP32、敏感归约 FP32、线性 DFlash2 逐 token 验证。425 个位置的同权重同配置对照 Top-1 为 425/425，平均 KL 为 0。与同版 Heretic BF16 的对照为 415/425，平均 KL 为 0.012552。量化权重不能因此被表述为与官方 BF16 能力等价。

## 下一轮执行顺序

### P0，先把 Decode 拆成可归因计时

在关闭重遥测的正式二进制上保留轻量计数，按 token 或验证轮记录以下阶段。

- draft 计算和候选数
- target verify 墙钟和有效提交 token
- GPU 热专家
- CPU 冷专家准备、回传和 Doorbell wait
- H2D、D2H 和锁页等待
- QSA、KV、GDN 和 kernel launch
- prefetch issued、matched、wasted、late

正式门禁继续保持三次热身加十次独立请求。诊断记录只用于找瓶颈，不能替代门禁。

### P1，优先验证最可能改善 Decode 的三条路径

1. **目标验证小批专用内核**。以 DFlash2 window 4、8、12 和 BS1 到 8 为矩阵，比较 grouped GEMV/GEMM、dequant 融合、SwiGLU、down、residual 和 GR 写回。保留 FP32 累加和原始路由。
2. **CUDA Graph 与持久化解码**。先覆盖单请求固定 shape。路由由目标模型计算，动态数据写入预分配 ring buffer。验证取消、OOM 回退、地址变化和状态一致性。
3. **冷专家镜像和截止时间预取**。迁移连续 DDR5 镜像、热区锁页和 P/E 核分工。预取记录预计消费时间、传输时间、迟到和取消。高置信度提示只影响时序，预测错误必须按真实路由补齐。

### P2，混合精度只放在安全区域

可以优先测试以下候选。

- QSA `idx_pool` 的 BF16 存储，20 系回退 FP16。必须核对 Top-k、路由 ID、KV、GDN 和最终 token。
- 草稿头 Q4 或 Q8。目标模型仍完整验证全部合法词表。
- Q8_0 KV。目标是 256K 到 1M 容量和缓存重放，必须另测工具调用、长程召回和多轮状态。

以下部分保持高精度。

- GDN 循环状态和检查点
- router logits、Top-k 和最终归约
- 敏感累加与状态提交
- 目标模型的完整验证路径

### P3，MFlashKV 风格提前命中

继续推进 Windows 三级 KV，但将验收目标写成容量、读放大、命中、迟到、等待隐藏和前缀重放。只有 P0 profile 证明 KV 占据 16K Decode 主时间，才把它提升到 P1。任何稀疏索引预测都不能替换 Qwen4 的原生选择，也不能用摘要或截断代替 1,048,576 个位置。

## 每个候选的准入门禁

1. 离线契约测试覆盖格式、边界、异常、取消和资源回收。
2. Windows 原生构建通过，MSVC、CUDA、WDDM 和锁页回退路径均可编译。
3. 同一输入、同一权重、同一随机流下，逐 token 对照输出、路由、QSA、KV、GDN 和完整状态。
4. 预测失误、预取迟到和内存不足均回退到真实路由，不得跳专家。
5. 短实机 A/B 只在输出和状态一致后比较端到端速度。
6. 最后执行正式三热身加十轮门禁，并另报缓存重放、峰值、并发和长上下文。
7. 未通过者保持显式实验开关关闭，不能因局部内核变快而进入默认计划。

## 当前分支状态

当前 `refactor` 已推送到 `https://github.com/appergb/MoE-Turbo/tree/refactor`，`main` 未修改，也没有创建合并请求。本文和相关审计文档只记录可核实的当前状态，不把旧仓库宣传数字或论文加速比写成 MoE-Turbo 成绩。
