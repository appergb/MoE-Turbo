# 下一代 Windows 高性能本地推理框架：优化技术与前沿论文参考手册

> **用途**：本手册汇集我们在 **Windows + RTX 4070 Laptop 8GB + 32GB DDR5** 实测验证过的全部核心加速技术、开源引擎经验以及 **2024–2026 年 38+ 篇核心论文资料**（含 MiniMax MFlashKV / MSA2、MoE 专家预取与路由可预测性、异构 CPU-GPU 协同、块投机解码、KV 压缩与防死循环等）。
> 本手册供新框架架构设计与底层优化查阅，不构成死板的实现约束。

---

## 一、物理基线与硬件矩阵（Windows 全代际、全显存档位）

### 1. 已有实测基线（RTX 4070 Laptop 8GB + i9-13900HX 24C/32T + 32GB DDR5-5600）
- **Decode**：均值 `130–154 tok/s`，峰值 **`186.67 tok/s`**（相较常规本地部署 ~10–30 tok/s 提升数倍至十余倍；相较未优化同引擎基线 `71.38 tok/s` 提升 `2.16×`）；
- **Prefill**：16K 冷启动峰值 **`2,989 tok/s`**，32K/48K 稳持 ~`2,000 tok/s`，143.6K 超长上下文冷启动 `1,080 tok/s`；
- **1M 上下文**：完整 `1,048,576` 无损 `q8_0` KV，256K 实测 Decode `128.8 tok/s`、大海捞针 100% 召回；
- **Agent 前缀缓存**：多轮命中率 **`99.01%–99.80%`**，15.7K 历史热恢复 `192.4 ms`（提速 `17.7×`）；
- **多模态历史重放**：常驻视觉编码 + 双层 SHA-256 特征缓存，3 图重放 TTFT 从 `79.41 s` 降至 **`196 ms`（快 `405×`）**；
- **模型能力等价性**：对比官方 BF16，Code `top1=1.0000`（`KL=0.00072`），Tool `top1=0.9907`（`KL=0.01803`），HumanEval `12/12`，自主 Agent `32/32`。

### 2. RTX 20 系 → RTX 50 系硬件特征差异（Windows 适配重点）

| 显卡代际 | 架构 | 关键硬件差异 | 面向速度的关键适配点 |
| :--- | :---: | :--- | :--- |
| **RTX 20 系** | `sm_75` Turing | **无原生 BF16 TC**、无 `cp.async`、无 FP8/PDL；支持 FP16/INT8 TC、CUDA VMM | 激活、稀疏索引池（`idx_pool`）、草稿 Codebook 必须提供 **FP16 路径**（严禁软模拟 BF16）；量化点积走 `dp4a`/IMMA |
| **RTX 30 系** | `sm_86` Ampere | 原生 BF16 TC、`cp.async`、PCIe 4.0；无 FP8/FP4 | 启用 `cp.async` 掩盖访存；BF16 稀疏索引池 + Wide MMVQ |
| **RTX 40 系** | `sm_89` Ada | 原生 **FP8 TC**、大 L2（32–72 MB）、Ada 宽掩码 MMA | `sm_89` Wide Masked-MMA Decode 核 + FP8 Tensor Core + L2 驻留提示 |
| **RTX 50 系** | `sm_120` Blackwell | 原生 **NVFP4 / MXFP8 TC**、**PDL（内核链式发射）**、GDDR7、**PCIe 5.0** | KV 与低敏层原生 NVFP4；PDL 串联筛词/验证/草稿核；PCIe 5.0 显著提高高复用冷专家 DMA 收益 |

### 3. 6GB → 32GB 显存瓶颈相变与策略矩阵

| 显存档位 | 典型热专家常驻比例 | 第一物理瓶颈 | 核心优化组合 |
| :--- | :---: | :--- | :--- |
| **6 GB**（常配 16G RAM） | 0%–10% | 90%+ 冷专家回退 CPU/RAM，16G RAM 易触发 SSD 缺页 | HOBBIT 混合精度冷专家 + LLM in a Flash 捆绑直读 + RIVET 免草稿自投机 + GateRQ 门控 PLE + 压缩 KV（NVFP4 / K8V4 / TurboQuant） |
| **8 GB**（主力，16–32G RAM） | ~25%–30% | DFlash2 `n=6` 冷专家并集 CPU 拖尾 + WDDM 50% 锁页上限 | 混合锁页/可分页连续 DDR 镜像 + 层内确定性流水线（热 GPU + 高复用 DMA + 低复用 CPU Doorbell）+ DFlash2 + 双层 EN/CJK 筛词 + 16–64 步窗口热度刷新 + MFlashKV 风格三级 KV |
| **12–16 GB** | 50%–75% | 少量长尾 miss + 多并发 KV 竞争 | Pre-Attention Top-1/Top-2 同层预取（单流）或 Bevy Runahead 错层调度（并发 ≥2）+ 更大显存 KV 环 + KVTuner 分层 KV |
| **24–32 GB** | **100% 全驻 VRAM** | **无 MoE 卸载瓶颈**，转为纯显存带宽 + 超长 KV 容量 | 关闭 CPU Doorbell/镜像/自旋（零 CPU 浪费）；最大化 Batched DFlash2 / Omni-Tree；NVFP4 / TurboQuant 将 256K–1M KV 尽量全驻显存 |

---

## 二、专题一：MoE 专家预读取、提前命中与路由可预测性

> **核心思路**：在计算上一个专家或前一层/同层 Attention 时，提前准备并搬运下一个专家，让下一个专家尚未开始计算时就已经提前命中；**预取只改变延迟，绝不篡改精确路由，确保 `T=0` 100% 无损。**

### 1. 关键理论天花板与工程规律
- **《How Predictable Is Expert Routing in MoE Models?》**（2026-12，[arXiv:2612.13265](https://arxiv.org/abs/2612.13265)）
  - 18 模型实测（含与 Qwen4 同谱系的 Qwen3-Next-80B-A3B）：
    - **同 token 跨层 Router Lens（免训练）**：直接用第 $\ell$ 层隐状态乘第 $\ell+1$ 层 Router，免训练即命中 **77%–89%（均值 83%）**；
    - **跨时间步衰减与窗口救场**：1 步可预测天花板 $\rho(1)\approx 0.90\text{–}0.95$，64 步跌至 $\approx 0.17\text{–}0.30$；但 **16–64 token 窗口专家并集**天花板回升至 **0.89–0.95**，且高专家数模型单窗口仅触及 ~25% 专家；
    - **窗口驱逐收益**：16-step 窗口预测替换（附带“落后影子 LRU >5% 即回退”保护）在 25 GB/s 慢链路上省 **12%–14%** 解码时间（peak 20%）。

### 2. 四层递进的 MoE 预读取论文谱系

| 论文 / 项目 | 年份 / 会议 | 链接 | 核心机制与关键数据 | 适用场景与落地建议 |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Attention Expert Prediction** | 2025-11 arXiv (ETH) | [arXiv:2511.10676](https://arxiv.org/abs/2511.10676) | 用**同层进入 Attention/GDN 前的激活** + 轻量 2 层线性头（0.15ms）+ 排序损失预测本层专家，覆盖首层；Qwen3-30B-A3B 精确匹配 **94.69%**、**Top-1 99.55%** | 12–16G 档位极佳；8G 档位可用于同层 Attention/GDN 窗口提前搬运 Top-1/Top-2 未命中冷专家 |
| **SpecMoE (SP-MoE)** | 2026-12 arXiv | [arXiv:2510.10302](https://arxiv.org/abs/2510.10302) | 专为**投机解码 + MoE 卸载**设计：草稿-目标结构映射预取 + 解析 Cutoff-Layer 深度限制 + 层内重排执行；较现有投机卸载快 **1.20×–3.10×** | **8G + DFlash2 关键**：`n=6` 验证步中把被多个草稿 token 共同命中（`multiplicity >= 2`）的冷专家提前 DMA 搬上 GPU 分摊成本，其余走 CPU Doorbell |
| **Bevy** | 2026-11 arXiv (SNU+Yale) | [arXiv:2611.04794](https://arxiv.org/abs/2611.04794) | 揭示强缓存下盲目预取会因“剩余 miss 熵增”反噬性能；提出多并发 **Runahead 错层调度**（已命中请求先跑到下一层暴露 **100% 真实路由**并立刻拉取，零猜测浪费）；Qwen3.6-35B-A3B 30% 缓存下较最强预取快 **1.15–1.38×**，GPU/通信重叠率达 **77%** | 多并发（`parallel >= 2`）必用机制，直接替代猜测预取 |
| **Ferry** | 2026-12 arXiv (SJTU) | [arXiv:2612.14885](https://arxiv.org/abs/2612.14885) | 三件套：**LADL** 前瞻缓存 + **WARP** 在线计算/传输窗口测深截断 + **LCET** PCIe 无损指数压缩传输；Qwen3-30B-A3B 提速 **1.18–2.95×**；证实 WARP+LCET 超线性协同 | 必抄 **WARP 窗口测深思想**：按单层实测时间窗口限流预取数量，避免不可取消的 CUDA 异步拷贝堵死 DMA |
| **AdapMoE** | 2024 ICCAD | [arXiv:2408.10284](https://arxiv.org/abs/2408.10284) | 跨层多层前瞻（**Lookahead Cascade**：下一层已命中则自动前伸预取 $\ell+2/\ell+3$）+ 末层预测首层；较 Mixtral-Offloading 快 **1.35×** | 适合借鉴“命中即前伸”的轻量状态机 |
| **Fate** | 2026 WWW | [arXiv:2502.12224](https://arxiv.org/abs/2502.12224) | 零训练 Cross-Layer Gate 克隆到 CPU 并行算 + **浅层偏置缓存**（保护预测率低的浅层，总体命中推至 99.08%）+ 热度混合量化 | 借鉴浅层保护与零训练跨层门控 |
| **MoE-Infinity** | 2024/2025 | [arXiv:2401.14361](https://arxiv.org/abs/2401.14361) | 请求级稀疏激活矩阵（EAM/EAMC）局部工作集追踪 + 浅层保护衰减缓存（3.1–16.7× vs 朴素卸载） | 借鉴单请求局部工作集感知与浅层保护 |
| **ProMoE / FineMoE** | 2024 / 2026 EuroSys | [2410.22134](https://arxiv.org/abs/2410.22134) / [2502.05370](https://arxiv.org/abs/2502.05370) | 步长预取、语义+轨迹双相似度图谱与置信度动态阈值 $\delta_l$ + 异步 Pub-Sub | 仅适合放慢路径做会话/段落级预热，不可阻塞毫秒级逐层热循环 |
| **PSR (Prefetch-Steered Routing)** | 2026-10 arXiv | [arXiv:2610.34721](https://arxiv.org/abs/2610.34721) | 揭露“异步预取 + 缓存偏置路由”会破坏确定性与可复现性；且在 Qwen3.6-35B-A3B 实证 **精确路由 + 块投机解码快 2.1–2.9×** | **铁律**：预取绝不篡改精确路由 |
| **CommitMoE / Pre-gated MoE** | 2026 AAAI / 2024 ISCA | [aaai.39454](https://doi.org/10.1609/aaai.v40i27.39454) / [2308.12066](https://arxiv.org/abs/2308.12066) | CommitMoE 取消回退拷贝（有损风险）；Pre-gated 需训练期改权重 | 仅作理论对照；生产要求 FP16 级无损能力时禁用有损替代 |

---

## 三、专题二：KV 预读取（MiniMax MFlashKV / MSA2）与超长上下文优化

### 1. MiniMax MFlashKV / MSA2 核实要点（2026-12）
- **官方资料**：[MiniMax M4 Blog](https://www.minimax.io/blog/m4) · [MFlashKV Open-Source Blog](https://www.minimax.io/blog/mflashkv-open) · [GitHub (MIT)](https://github.com/MiniMax-AI/MFlashKV)
- **核心机制**：
  1. **不是外挂小模型预取**，而是稀疏注意力（MSA2）自带轻量索引器 + **两层前瞻索引预测（Two-Layer Lookahead Index Prediction）**，将索引计算与冷 KV 块加载完全隐藏在前置层计算后面；
  2. **PureLRU**：GPU 端可独立复用的 LRU Key 目录（`create_lru / seed_lru / access_lru / lru_view`），应用管理数据并处理 miss；
  3. **4 KiB 块粒度异步批量 NVMe 直读**：支持 CUDA Graph 重放，SSD-backed KV 在 TPOT 上与全 HBM 持平（中位 `14.2 ms/tok`），成本低 99.4%。
- **Qwen4 类架构的天然优势与 Windows 专属适配**：
  - 40 层里仅 **10 层 QSA 有 KV**，每两个 QSA 层之间隔着 **3 层 GDN + MoE 计算窗口**，前瞻掩盖窗口极其宽裕；
  - 单块（4-cell）大小 `q8_0 ≈ 4.35 KiB`、`nvfp4 ≈ 2.3 KiB`，天然契合 NVMe **4 KiB** 对齐；1M 的 BF16/FP16 `idx_pool` 仅 ~640 MiB 可 100% 常驻显存；
  - **Windows 替代路径**：MFlashKV 的 `mflashkv_target.ko` 仅限 Linux 独占裸盘（Windows 不可用）。Windows 下构建 **三级 KV（VRAM PureLRU 风格热块环 + 有界 Host Pinned RAM 温层 + NVMe 4 KiB 对齐冷层）**，用 Windows 原生 **`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`（IOCP）或 Win11 `IoRing`** 批量直读进 Pinned Staging Ring，再由独立 CUDA Stream H2D；
  - **无损预取闭环**：用“上一 token 时间局部性 + 两层前瞻索引预测”提前发异步读，真正进 QSA 层时仍以**精确 Indexer Top-k** 为准（命中零等待、miss 同步兜底），保证 **100% Bit-Exact**。
  - **收益边界**：≤256K 单会话时主要做 **Host RAM → VRAM** 预取重叠；到了 **1M 上下文 / 6–8G 显存 / 16–32G 内存 / 3–4 路并发 Agent** 时，NVMe 第三层 + 两层前瞻预取带来决定性容量与免重算收益。

### 2. 超长上下文 KV 压缩、稀疏检索与加速核心论文

| 论文 / 技术 | 年份 / 会议 | 链接 | 核心价值 |
| :--- | :--- | :--- | :--- |
| **TurboQuant + PolarQuant + QJL** | 2025–2026 ICLR/AAAI | [2504.19874](https://arxiv.org/abs/2504.19874) / [2502.02617](https://arxiv.org/abs/2502.02617) / [2406.03482](https://arxiv.org/abs/2406.03482) | 随机旋转 + 极坐标量化 + 1-bit QJL 无偏内积残差；**3.5-bit KV 绝对质量中性**，压缩 4.5–6×（24–32G 卡可把超长 KV 全塞显存） |
| **KIVI / KVQuant / KVTuner** | 2024–2025 ICML | [2402.02750](https://arxiv.org/abs/2402.02750) / [2401.18079](https://arxiv.org/abs/2401.18079) / [2502.04420](https://arxiv.org/abs/2502.04420) | K per-channel/Pre-RoPE、V per-token；KVTuner 证实 **K 比 V 更敏感**（催生 `--kv k8v4`：832 B/row，比 Q8 省 23.5% 且数学/推理近无损） |
| **GDN / NSA / MoBA** | 2025 ICLR / arXiv | [2412.06464](https://arxiv.org/abs/2412.06464) / [2502.11089](https://arxiv.org/abs/2502.11089) / [2502.13189](https://arxiv.org/abs/2502.13189) | 混合线性门控 Delta Rule（GDN）+ 硬件对齐块稀疏注意力原典 |
| **Quest / DuoAttention / ShadowKV / FreeKV / ParisKV** | 2024–2026 ICML/ICLR | [2410.10819](https://arxiv.org/abs/2410.10819) / [2410.21465](https://arxiv.org/abs/2410.21465) / [2505.13109](https://arxiv.org/abs/2505.13109) / [2602.07721](https://arxiv.org/abs/2602.07721) | 检索头 vs 流式头划分、低秩/UVA 按需取回 Host KV 与异步预取设计参考 |
| **单遍寄存器分块 QSA + BF16/FP16 `idx_pool`** | 本项目实测验证 | — | `block_scores_rg_kernel<6/8>` 减半 `idx_pool` 带宽；BF16（20 系用 FP16）压缩索引池至 256 B/block，1M 全驻显存；64 MiB Q8 Prefill Staging 提速超长 Prefill `1.96×` |

---

## 四、专题三：分层卸载、CPU-GPU 异构协同与 Windows WDDM 深度优化

### 1. 异构计算与分层存储核心论文

| 论文 / 项目 | 年份 / 会议 | 链接 | 核心思想与关键数据 |
| :--- | :--- | :--- | :--- |
| **Fiddler** | 2025 ICLR | [arXiv:2402.07033](https://arxiv.org/abs/2402.07033) | 奠定第一性原理：小 batch 搬 8 KiB 激活到 CPU 算冷专家，比经 PCIe 搬 1.65 MiB 权重快 8.2–22.5× |
| **KTransformers** | 2025 SOSP | [DOI:3764843](https://doi.org/10.1145/3731569.3764843) | CPU 向量化量化核 + CUDA Graph + 异步调度 + Expert Deferral，让 CPU/GPU 高度重叠 |
| **HybriMoE** | 2025 DAC | [arXiv:2504.05897](https://arxiv.org/abs/2504.05897) | 动态层内 CPU-GPU 负载均衡（按多重度与实时带宽 Roofline 切分冷专家给 DMA vs CPU），在 KTransformers 上再提速 **1.70×** |
| **LLM in a Flash** | 2024 ACL | [arXiv:2312.11514](https://arxiv.org/abs/2312.11514) | 6G/16G RAM 必看：Row-Column 连续捆绑（MoE 天然满足 `gate+up+down` 连续块）+ Direct I/O + 滑窗缓存，避免小块随机读（证伪“按共激活捆绑”） |
| **HOBBIT** | 2024-11 arXiv | [arXiv:2411.01433](https://arxiv.org/abs/2411.01433) | 混合精度冷专家卸载：router 尾部低权重未命中专家动态加载低比特（`IQ2/IQ3`）副本减少搬运，边缘端最高 **9.93×** |
| **PowerInfer / PowerInfer-2** | 2024 SOSP | [2312.12456](https://arxiv.org/abs/2312.12456) / [2406.06282](https://arxiv.org/abs/2406.06282) | 幂律冷热拆分与神经元簇细粒度闪存 I/O 流水线 |
| **DFloat11 / ANS Compression** | 2025 NeurIPS / 2026 ISCA | [2504.11651](https://arxiv.org/abs/2504.11651) / [2606.15789](https://arxiv.org/abs/2606.15789) | 无损熵编码（Huffman / Tile-level ANS）压缩高精权重 30%–2×+，GPU 在线解压比特一致 |

### 2. Windows 专属底层优化关键发现（实测 + 上游源码经验）
1. **WDDM 50% 锁页墙突破**：全量冷专家常驻连续可分页 DDR（消灭 SSD 缺页），仅对最热子集调用 `cudaHostRegister` 锁页，将 32GB Windows 上可用锁页 Host KV 配额从 `3.25 GiB` 提升至 `11.00 GiB`。
2. **WDDM 悬崖防护与队列唤醒（PolyStrata 最新 Windows 实测）**：
   - 分块提交探测自动学习 `wddm_cliff_cap_`，防止多进程 DXGI 预算腰斩；
   - 等待期间周期性在锁外调用 `cudaEventQuery`（`ev_wddm_kick_`）刷出 WDDM 延迟提交队列；
   - Prefill 期间用独立线程可取消的大块 `ReadFile`（如 8 MiB）提前把 $\ell+1$ 层冷专家叠在 $\ell$ 层 GPU 计算后面，算完用 `VirtualUnlock` 释放回 Windows Standby RAM（RTX 5060 8G 实测 16K Prefill 快 **`3.65×`**）。
3. **Windows 多 CPU 适配**：
   - Multi-ISA 动态派发：`AVX-512+VNNI`（Zen4/Zen5） > `AVX2+AVX-VNNI`（Intel 12–15 代） > `AVX2+FMA`（DDR4 老平台/Zen2-3）；
   - 通过 `GetLogicalProcessorInformationEx` 识别混合大小核，启用 **E-Core Tail Guard**（队列末尾最后若干任务专留 P 核）消除同步长尾；同构多 CCD CPU 按 L3 亲和绑核；
   - 开机 100ms 微基准实测真实 DDR4/DDR5、PCIe 3/4/5 与显存带宽，Roofline 自动求最优分流点 $N^*$。

---

## 五、专题四：块投机解码、敏感度量化、PLE 与防退化/防死循环

### 1. 投机解码与词表加速

| 论文 / 技术 | 年份 / 会议 | 链接 | 核心机制与实测收益 |
| :--- | :--- | :--- | :--- |
| **DFlash / DFlash2 / DFlare / DynaDFlash** | 2026 ICML / arXiv | [2602.06036](https://arxiv.org/abs/2602.06036) / [DFlash2](https://inco.ai/blog/dflash2) / [2606.02091](https://arxiv.org/abs/2606.02091) / [2611.19085](https://arxiv.org/abs/2611.19085) | 5 层块扩散并行草稿 + 目标特征注入 + 无损 Leviathan 拒绝采样（比 EAGLE-3 快 2.5×，DFlash2 再 +20%）；Batched DFlash2 支持 `c=2..8` 并发槽共享一次权重读（`c=2` 吞吐 `+72.7%`） |
| **RIVET** | 2027 AAAI | [arXiv:2612.01990](https://arxiv.org/abs/2612.01990) | **6G 显存备选**：免训练免外置草稿模型的 MoE 专家裁剪自投机（Qwen3-30B-A3B 1.40×–1.55×），省下 400–800 MiB 显存 |
| **2-bit Shortlist + 双层 EN/CJK 迟滞筛词** | 本项目实测验证 | — | 248K 词表先用无 Shuffle 2-bit 表粗筛，再对候选行做精确 `Q6_K`（UVA）重打分；英文仅扫 64K 省 73.6% GDDR6 流量，遇中文自动切 248K 全词表 + 64 步冷却；Top-128 稀疏采样 + 懒 XGrammar 回退 |

### 2. 数值保真（逼近官方 FP16）、PLE 与防死循环

| 论文 / 实证 | 年份 / 来源 | 链接 | 核心结论与必做防护 |
| :--- | :--- | :--- | :--- |
| **Lost in Rounding** + `sglang#26929` | 2026-11 arXiv / SGLang | [arXiv:2611.12127](https://arxiv.org/abs/2611.12127) | **核弹级坑**：GDN 循环状态/快照用 `bf16` RTN（仅 7-bit 尾数）会引发思考拉长与高达 7.9%–85% 复读死循环；改 **`FP32` / `FP16` RNE / `BF16 lowbias32` 随机舍入**即可零降速根治 |
| **LoopGuard** | 2026 EMNLP | [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1223/) | 揭示注意力驱逐会锁死复读；在线检测窄后缀锁定与熵坍缩并干预可降死循环率 **>90 pp** |
| **RCPD / Why Loop / ROM** | 2025–2026 arXiv | [2508.17627](https://arxiv.org/abs/2508.17627) / [2512.12895](https://arxiv.org/abs/2512.12895) / [2603.22016](https://arxiv.org/abs/2603.22016) | 监控 `</think>` 在稀疏 logits 中的排名突变，可选省 30%–44% 冗余思考 |
| **Attention Amnesia (QK-Restore)** | 2026 EMNLP | [arXiv:2606.11052](https://arxiv.org/abs/2606.11052) | 解释 CoT-SFT 损伤混合模型 256K+ 长距路由的根因（选型/微调无审查权重时的重要参考） |
| **Engram / GateRQ** + **S3-FIFO** | 2026 arXiv | [2601.07372](https://arxiv.org/abs/2601.07372) / [2610.35985](https://arxiv.org/abs/2610.35985) | PLE 条件记忆表按**门控权重**而非访问频次分级精度（高频词门控近 0，低频事实门控极大）；行缓存采用 **S3-FIFO（10% Small + 90% Main + Ghost Filter）** 抗顺序扫描并磁盘持久化预热 |
| **Super Weight / Unsloth Dynamic 2.0 / mHC** | 2024–2026 ICML | [2411.07191](https://arxiv.org/abs/2411.07191) / [2512.24880](https://arxiv.org/abs/2512.24880) | 保护超离群权重、共享专家、输出头、Dense 层与 Hyper-Connection（原生 `Q8_0`），是 Q4 级路由专家仍能逼近官方 FP16 智力的关键 |

---

## 六、专题五：可参考的开源引擎生态、Agent 前缀缓存与多模态优化

### 1. 可借鉴/可基于其深度改造的开源参考项目
- **`simplexai-labs/PolyStrata`**（[GitHub](https://github.com/simplexai-labs/PolyStrata)）：MoE 分级卸载、CUDA VMM、Doorbell、DFlash2、Batched DFlash2、WDDM 优化、`--kv k8v4`、Exact-prefix 思考链恢复的最佳同源参照。
- **`MiniMax-AI/MFlashKV`**（[GitHub](https://github.com/MiniMax-AI/MFlashKV)，MIT）：GPU 端 `PureLRU` 目录设计与 4 KiB 块级稀疏 KV 分级参考。
- **`llama.cpp` / `ik_llama.cpp`**：GGUF 格式规范、多代 CUDA/x86 量化点积核参考。
- **`SGLang` / `vLLM` / `XGrammar`**：RadixAttention 前缀树、结构化语法约束采样参考。
- **公开协议 SDK**：`openai` 官方 SDK（`Chat Completions` & `Responses` 类型）、`anthropic` 官方 SDK（`Messages` / `thinking` / `tool_use` 类型）、`LiteLLM` 等聚合生态。

### 2. Agent 99.8% 前缀缓存命中 & 多模态 405× 加速核心要点
- **前缀稳定性四板斧**：① 工具定义集合首次顺序锁定（防 MCP 动态乱序）；② 屏蔽客户端每轮变化的动态头（如计费/追踪 stamp）；③ 对话中段 system 消息原地归一化不改写头部；④ 精确 Token-ID 续写 + BPE 字节宽度边界记忆（确保无状态回传纯文本时还原出逐 token 完全一致的 BPE 序列）+ BLAKE2b 分段分词缓存。
- **多模态三板斧**：① 视觉编码器常驻进程（消除 ~900 MiB `mmproj` 冷加载）；② L1 内存 + L2 NVMe 磁盘 SHA-256 特征投影缓存；③ 超像素预算时保留最新图片 100% 原分辨率，仅对历史旧图做 32px patch 对齐的等比降采样（方案 B）以兼顾零报错与高缓存命中。

---

## 七、反模式与避坑铁律

| 反模式 | 为什么会翻车 | 正确做法 |
| :--- | :--- | :--- |
| **在 8G 强热缓存 + 单流 `n=1` 上盲目加低置信度异步预取** | 热专家已被缓存拦截，剩余 miss 高熵难猜，异步拷贝不可取消且破坏 CUDA Graph | 用层内确定性流水线 + WARP 窗口测深 + 仅高复用/高置信度预取；多并发走 Bevy Runahead |
| **GDN 循环状态 / 投机快照使用 `bf16` RTN** | 7-bit 尾数舍入偏置诱发长思考拖长与高达 7.9%–85% 精确复读死循环 | 使用 `FP32`、`FP16` RNE 或 `BF16` 随机舍入（SR） |
| **固定子词表（如前 96K）筛词** | 物理截断 Qwen4 位于 99K–151K 的 5.5 万汉字，重创中文投机接受率 | EN/CJK 双层迟滞筛词（英文 64K，遇中文切全词表 + 冷却） |
| **用注意力分数永久驱逐（H2O/SnapKV）替代完整 KV** | 大海捞针崩坏，且给复读 token 打高分导致**锁死并放大死循环** | 保留完整 KV（三级存储 + 无损/近无损压缩 + 精确 Indexer Top-k） |
| **按访问频次给 PLE 分配高精度** | 高频 n-gram 门控权重接近 0，低频事实门控极大，按频次分精度比随机还差 | 按门控权重分级（GateRQ）+ S3-FIFO 抗扫描缓存 |
| **无审查/量化时过度压缩敏感层（如 `IQ2_XXS` 全量压平）** | 代码、严格 Tool Calling 与长程推理智力明显滑坡，偏离官方 FP16 能力 | 路由专家压至 Q4 级，共享专家/输出头/Dense/HC 保持 Q6_K–Q8_0 高精度 |
| **在 Windows 上直接尝试移植 MFlashKV Linux 内核裸盘模块** | Windows 不支持且会破坏单盘系统分区 | 用 Windows 原生 Unbuffered Overlapped I/O / Win11 `IoRing` + 4 KiB 对齐文件池 |
