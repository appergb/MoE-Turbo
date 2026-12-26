# MoE-Turbo 实机验证记录

**阶段结论**　RTX 4070 Laptop 8 GB 上，最终 17A 二进制的十轮 16K 代码请求冷 Prefill 均值为 **3,469.66 tok/s**，单请求 Decode 均值为 **122.99 tok/s**。Prefill 通过，Decode 距 150 还差 **27.01 tok/s**。此前 15A 记录的算术均值为 123.37 tok/s，按总 token 除总秒数为 122.99 tok/s。跨权重对照仍有偏差，尚无法证明与 BF16 能力相同。此前 38 个真实源码文件上的 4 项任务在诊断模式下测得 2,595.21 和 92.14 tok/s，单独列报。

## 16A clean rebuild 复测

当前 `main` 合并后的源码在 Windows 11 RTX 4070 Laptop 8 GB 上完成了 MSVC 与 CUDA 12.8 原生重建。使用 Heretic-v3 UD-Q4_K_XL、FP16 KV、模型预加载、前缀清空、三次热身和十次独立 16,384 输入加 1,024 输出，正式结果为冷 Prefill **3,411.72 tok/s**，单请求 Decode **120.55 tok/s**，总量除总秒数为 **119.78 tok/s**。Decode 仍未达到 150 tok/s，默认路径保持未改。

同一重建下的候选筛选结果如下。所有候选都只改变调度或预读时序，未把输出变化当作速度收益。

| 候选 | Decode 均值 | Prefill 均值 | 结论 |
| --- | ---: | ---: | --- |
| 默认路径 | 120.55 | 3,411.72 | 当前基线 |
| `front-sector32`，去除 Q8 验证预算 | 119.95 | 3,372.38 | 输出摘要变化，拒绝 |
| 去除 Q8 验证预算控制组 | 118.58 | 3,363.71 | 输出摘要变化，拒绝 |
| `draft_vocabulary=en-cjk` | 111.88 | 3,420.89 | 退化，拒绝 |
| `draft_screen=false` | 114.46 | 3,434.23 | 退化，拒绝 |

其余 `bell_thread`、`early-bell-defer`、`projection-ctas-16`、worker spin、冷专家预取深度 2 和 5、草稿 Q8 量化候选均未超过基线。完整门禁记录保存在本地运行报告中，默认配置没有接入这些实验开关。




## 冷专家镜像预算候选筛选

同一最终二进制和 2K 短测比较当前 4 GiB 镜像与较小预算。

| 方案 | Decode 均值 | 输出摘要 | 结论 |
| --- | ---: | --- | --- |
| 4 GiB 基线 | 97.09 tok/s | 基准 | 对照 |
| 0 GiB | 94.46 tok/s | 两次均变化 | 拒绝 |
| 2 GiB | 106.10 tok/s | 两次均变化 | 拒绝 |

2 GiB 的局部速度提升伴随输出变化，说明该短测改变了驻留或交换时序。没有固定专家清单、交换顺序和完整状态证据前，镜像预算不进入默认路径。[逐项证据](../verification/evidence/rtx4070-laptop/probe16-mirror-candidates.json)

## DFlash2 窗口候选筛选

同一最终二进制、同一 2,048 输入 / 192 输出代码短测先筛选窗口。

| 方案 | Decode 均值 | 输出摘要 | 结论 |
| --- | ---: | --- | --- |
| `window=8` 基线 | 97.09 tok/s | 基准 | 对照 |
| `window=4` | 85.64 tok/s | 两次均变化 | 拒绝 |
| `window=8, adaptive` | 99.33 tok/s | 两次均变化 | 拒绝 |
| `window=12` | — | 引擎拒绝，锁定上限为 8 | 不支持 |

adaptive 的局部短测速度提升不能抵消输出差异，当前保留 `window=8` 的精确路径。[逐项证据](../verification/evidence/rtx4070-laptop/probe16-window-candidates.json)

## 最新短测候选筛选

在同一 Windows 二进制 `6b2116a01281…`、同一 Heretic-v3 权重、同一输入摘要和同一 2,048 输入 / 192 输出代码负载上，先做一次热身和两次测量。该轮只用于筛选候选，不能替代三热身加十轮正式门禁。

| 方案 | Decode 均值 | 输出状态 | 结论 |
| --- | ---: | --- | --- |
| 基线 | 97.09 tok/s | 基准 | 对照 |
| `compact-index` | 102.67 tok/s | 两次输出摘要均不同 | 拒绝，不能进入默认路径 |
| `full-graph` | 97.00 tok/s | 两次输出摘要均相同 | 保留实验开关，短测没有稳定收益 |

`compact-index` 的局部速度提升不能抵消输出差异。`full-graph` 在当前二进制上已经有图执行路径，短测与基线几乎相同，因此下一步应把资源放在 CPU 冷专家 Doorbell 等待与截止时间预取，而不是重复捕获已有 GPU 图。[逐项证据](../verification/evidence/rtx4070-laptop/probe16-candidates.json)

## 测试条件

- RTX 4070 Laptop GPU，驱动 621.47，显存报告 8,188 MiB。i9-13900HX，DDR5-5600 双内存条，系统报告 32,496 MiB，Kingston NV2。实测内存读取最高 53.36 GB/s。驱动报告的功率上限与推理中的实际功耗分开记录。
- 默认权重为 OS-Software Heretic-v3 UD-Q4_K_XL。Q4_K_Pure 属于独立的本地量化对照，固定分片摘要。首轮短测使用 Q8_0 KV，GDN 及检查点保留 FP32。后续测试按精度分列。新计划使用 FP16 KV，量化 KV 仍待能力验收。
- 复现材料放在[实测目录](../verification/evidence/rtx4070-laptop/)。压缩的 JSONL 解压后保留原始日志字节，包括配置、引擎和权重摘要、预热、测量、已提交词元、事件与汇总。[摘要清单](../verification/evidence/rtx4070-laptop/digests.json)按解压后的字节计算。

## 15B 的对照与淘汰结果

### 最终 16A 引擎正式门禁

[最终二进制的正式十轮记录](../verification/evidence/rtx4070-laptop/final16a-formal.jsonl.gz)使用 RTX 4070 Laptop 8 GB、i9-13900HX、32 GB DDR5、Heretic-v3 UD-Q4_K_XL、FP16 KV，模型预先加载，先热身三轮，再执行十次互不复用的 16,384 token 输入和 1,024 token 输出。输入摘要十个均不同，复用为零。冷 Prefill 均值 **3,460.73 tok/s**，加权 **3,460.72 tok/s**，已过 3,000。Decode 均值 **123.13 tok/s**，加权 **122.75 tok/s**，未过 150。验收程序返回失败，只因为 Decode 门槛未达到。

修复独立 CUDA `flag_order_test` 的 MSVC 原子读取兼容性后，完整 Windows 重建成功。新二进制摘要为 `6b2116a01281…`。[重建后的正式十轮记录](../verification/evidence/rtx4070-laptop/final17a-formal.jsonl.gz)在完全相同的三热身、十轮冷输入、零前缀复用条件下，冷 Prefill 均值 **3,469.66 tok/s**，Decode 均值 **122.99 tok/s**，输出摘要逐轮与 16A 相同。该复测仍只因 Decode 门槛未达到而失败。

短冒烟也在同一最终二进制上完成，16,384 token 输入和 64 token 输出正常结束。它只验证启动和输出链路，不替代十轮门禁。

[实机索引](../verification/evidence/rtx4070-laptop/coverage-15b.json)对应原生程序 `d8970f6c5461…`。Windows 主机测试 59/59、安装回退 12/12、CUDA 测试 26/26 通过。Q6_K 下投影改用显式单精度融合乘加后，上版失败的热专家按行压缩测试通过。[固定放置下的全词表对照](../verification/evidence/rtx4070-laptop/quality-15b-engine.json)在相同 UD-Q4_K_XL 权重、FP16 KV 和相同 425 个位置上，各项误差均为零。与官方及 Heretic 高精度权重的偏差另列。

九组冷前缀短测各预热三轮、测三轮。每轮新读 16,384 个输入，生成 1,024 个 token。各组全部六轮的输入摘要和输出 ID 都与 15A 对应轮次一致。以下是部分三轮均值，单位为 tok/s。

| 方案 | 冷 Prefill | 单请求 Decode |
| --- | ---: | ---: |
| [15B 对照](../verification/evidence/rtx4070-laptop/b15-control.jsonl.gz) | 3,471.68 | 124.38 |
| [按 32 字节间隔预读](../verification/evidence/rtx4070-laptop/b15-spacing32.jsonl.gz) | 3,465.78 | 124.55 |
| [按 64 字节间隔预读](../verification/evidence/rtx4070-laptop/b15-spacing64.jsonl.gz) | 3,457.68 | 124.26 |
| [冷专家成对执行](../verification/evidence/rtx4070-laptop/b15-cold-pairs.jsonl.gz) | 3,467.78 | 124.30 |
| [压紧活跃行](../verification/evidence/rtx4070-laptop/b15-active-rows.jsonl.gz) | 3,464.11 | 124.13 |

最好的短测与对照相差 0.17 tok/s，尚无稳定提速证据。正式成绩保留下面的十轮记录。

### 路由、状态与反例

[回归复算](../verification/evidence/test_prefetch_parity.py)覆盖 23 组状态对照，17 组通过，6 组失败。固定 1,024 个专家的 192 token 对照中，成对执行、活跃行压紧、三档预读间隔和两种传输配置均通过输出及六类末态核对。未锁页时全部回退，部分锁页时实测 2,057 次直传与 7,159 次中转。无投机的 16 token 短例中，640 份路由和 160 份 QSA 事件相同，但成对算子没有运行。

- [线性基线](../verification/evidence/rtx4070-laptop/v15b-inspect-lin.jsonl.gz)、[成对执行](../verification/evidence/rtx4070-laptop/v15b-inspect-pairs.jsonl.gz)和[压紧活跃行](../verification/evidence/rtx4070-laptop/v15b-inspect-hot.jsonl.gz)的分支记录逐字节一致。每份覆盖 16 窗、54 行、2,160 个路由及 540 个 QSA 摘要。两种算子均有实际执行计数。仅 32 个提交位置、窗宽 2 至 5 有该级证据，其余位置只对照输出及末态。
- [树形验证](../verification/evidence/rtx4070-laptop/v15b-inspect-tree.jsonl.gz)的第一个差异出现在位置 16,384 的第 3 层输出。该层的路由与权重仍相同，第 4 层才出现不同权重，第 11 层才出现不同专家 ID。位置 16,400 的下一 token 选择不同。此路径保持关闭。
- [显存仅审计](../verification/evidence/rtx4070-laptop/state-ram15b-original-ram15b-reclaim-audit.json)通过。实际回收选择区、工作区、两者的首个不同输出分别是第 2、8、8 个 token。统一到 4,010 MiB 与 2,009 个起始专家后，三者均在第 25 个 token 产生差异。初始数量相同仍需核对逐层放置和交换次序。这六个失败样本均保留，相关开关禁止进入正式验收。

### 树形与线性投机的计算顺序

[五对状态与分支记录](../verification/evidence/rtx4070-laptop/alignment-15b.json)使用同一份 16,384 token 输入、固定 1,024 个专家和 FP16 KV。每对生成结果和六类末态都相同。只对齐 CPU 行归约和卷积乘加时，位置 16,404 的 40 层摘要与选中的 token 23 都相同，但该 token 的分数位型为 `41dd3fa0` 和 `41dd3f9e`，相差 2 ULP。严格核对仍失败。

统一宽矩阵和 GR 分派后，Q8_0 的两种候选都在前 32 个提交位置逐层一致，其中 18 个位置走了分支。延长到 192 个输出后，每对有 150 个共同采到的位置，均一致。首次漏记发生在位置 16,453。旧记录对单 token 回退没有分层采样，且截在 64 个多行窗口，故两对完整比较均为 `INCONCLUSIVE`。这些对照只检验两侧同时使用相同运算配置的结果，不能证明该配置与原始逐 token 推理结果一致。保留原参数、未覆盖位置和分支证据供复算。

## 早通知与下一层 Q8 投影预取

[当前验收计划](../verification/workloads/rtx4070-laptop.json)使用 8 个线程块在等待 CPU 专家回传期间预读下一层 Q8 投影。4096 MiB 专家镜像，FP16 KV，16 个 CPU 线程。先预热三次，再连续测量十个独立输入。关闭诊断、并发和前缀复用。原生程序摘要以 `2d24e88911aa` 开头。

| 单请求指标 | 十轮均值 | 总 token 除以总秒数 | 单次峰值 | 硬门槛 |
| --- | ---: | ---: | ---: | ---: |
| 冷 Prefill | 3,464.16 | 3,464.16 | 3,471.04 | 3,000，已过 |
| Decode | 123.37 | 122.99 | 132.41 | 150，未过 |

单位均为 tok/s。[原始记录](../verification/evidence/rtx4070-laptop/cold15a-grid8.jsonl.gz)共读取 163,840 个新 token、生成 10,240 个。首词延迟 P50 为 4,810.42 ms，P95 为 4,831.20 ms。首末输出间均值为 123.26 tok/s。专家请求命中率 72.80%，草稿接受率 72.57%，前缀命中为零。[联合门槛](../verification/evidence/rtx4070-laptop/eval-cold15a-grid8.json)只在 Decode 一项失败。[逐请求配对](../verification/evidence/rtx4070-laptop/compare-grid15a.json)显示十轮输出 ID 与上版逐个相同，热身三轮也一致。相对上版 Decode 均值提高 2.53%。本轮二进制和计划均有变化。

同一程序上的三轮短测用于选方案。九组输入和输出 ID 全部一致。[对照](../verification/evidence/rtx4070-laptop/fast15-origin.jsonl.gz)为 120.55 tok/s，[只提前发通知](../verification/evidence/rtx4070-laptop/fast15-early.jsonl.gz)为 121.07，[单独用 4 个块预取](../verification/evidence/rtx4070-laptop/fast15-grid4.jsonl.gz)为 122.22，[提前通知加 8 个块](../verification/evidence/rtx4070-laptop/fast15-bell-grid8.jsonl.gz)为 124.15。单独调整 CPU 负载均衡与尾部任务未见稳定提高。短测结果不计入十轮均值。

[有投机窗口的对照](../verification/evidence/rtx4070-laptop/state-v15-linear-v15-grid8-bell.json)生成 192 个 token，输出与六类末态一致，提前通知和投影预取均有实际执行计数。[单行事件对照](../verification/evidence/rtx4070-laptop/state-ev15-base-ev15-grid8.json)生成 16 个 token，640 个路由事件和 160 个 QSA 事件均一致。该单行路径上早通知计数为零，只确认了投影预取路径的路由一致性。预读提示覆盖的字节数不能直接解释为缓存命中或显存传输量。

## 专家预读与投影预取的正确性

[15A 原生检查与状态索引](../verification/evidence/rtx4070-laptop/coverage-15a.json)记录了 Windows 的 55 项主机测试与 25 项 CUDA 测试。主机全部通过，CUDA 通过 24 项。以下结果限定在各自的程序、精度和放置方式内。

- [全词表对照](../verification/evidence/rtx4070-laptop/quality-15a-engine.json)使用同一份 Heretic-v3 UD-Q4_K_XL、FP16 KV 和 1,024 个固定驻留专家。和 `ud14_static_a` 比较，代码、推理、工具、中文四组各覆盖 88、118、110、109 个位置。425 个位置的 Top-1 均相同，最大绝对误差、KL、RMSE 和目标 token 的 NLL 差值均为零。BF16 与 FP16 的独立参考见下文。
- 同一 16,384 token 输入、192 token 生成，九组 CPU 任务分配、早通知、Q8 投影预取与固定基线输出及六类末态相同。此组使用投机窗口，未记录逐路由和 QSA 事件。可用[证据测试](../verification/evidence/test_prefetch_parity.py)核对各组的二进制摘要、输入、输出和计数。
- [未锁页的混合传输](../verification/evidence/rtx4070-laptop/state-v15-linear-v15-stream-experts.json)在第 18 个输出 token 首次偏离。40 层共 120 块均走中转，预取启用过，六类末态全部不同。不同输出会改变后续输入，不能从末态差异反推出首个出错层。
- 热专家压缩 CUDA 测试在第 2 组提前结束。对 Q4_K 门控和 Q6_K 下投影的单行全热样本，门控 4,608 个字节相同，下投影 16,384 个值中有 4,429 个不同，合并后 2,048 个值中有 613 个不同。保留失败样本，这两条实验路径均排除在正式验收外。

进一步在末个提示位置 16,383 起记录事件。[未锁页](../verification/evidence/rtx4070-laptop/state-ev15-base-ev15-stream.json)时 16 个输出完全相同，但首个路由差异出现在第 1 层，专家 ID 相同，权重位型不同。第 3 层已发现 QSA 事件差异。层编号从 0 开始。[部分锁页](../verification/evidence/rtx4070-laptop/state-ev15-pin-base-ev15-pin-stream.json)时，40 层共 304 个传输块，锁页直传 2,057 个专家、中转 7,159 个，八类检查一致。两种放置方式均与同样放置的基线配对。

按[独立检查员六项标准](TEAM.md#独立检查员)，CPU 负载均衡、尾部调度、早通知、Q8 投影各为 2、2、2、2、1、2 分，尚需整机验证。混合传输和热专家压缩各为 0、1、2、2、0、1 分。评分对应本批次，不替代正式测速。

## 从 Windows 启动器复测

[原生程序 2a7e5058ef0a… 的运行记录](../verification/evidence/rtx4070-laptop/cold14d-formal.jsonl.gz)与下面的合并优化使用相同参数，原计划保存在各自 JSONL 的首行。预热三轮后独立执行十次，读取 163,840 个新 token、输出 10,240 个，复用为零。关闭诊断。每轮输出限制为 1,024 个。

| 窗口 | 每轮平均 tok/s | 合计 token 除以总秒数 | 单轮峰值 tok/s |
| --- | ---: | ---: | ---: |
| 冷前缀 Prefill | 3,432.38 | 3,432.38 | 3,439.27 |
| 单请求 Decode | 120.33 | 119.95 | 129.03 |

[门槛报告](../verification/evidence/rtx4070-laptop/eval-cold14d-formal.json)仅因 Decode 不足而拒绝。首词延迟 P50 为 4,850.13 ms，P95 为 4,880.41 ms。Decode 中位数为 120.05 tok/s，首末 token 间观测均值为 120.22 tok/s。与上版[逐请求配对](../verification/evidence/rtx4070-laptop/compare-strict14d.json)后全部输出 ID 相同。两项均值比上版分别低约 0.8% 与 0.9%，单次复测不足以确定差异来源。

[Windows 测试记录](../verification/evidence/rtx4070-laptop/coverage-14d.json)包含 47 项主机测试、22 项设备测试和修复前的失败。冷块首批请求中仍在读取的块占用实际槽位，旧实现又将其计入下一波提示配额，导致两波只提交 45 次读取，预期 64 次。修正后在 Windows 连跑五次通过。[固定放置时的全词表对照](../verification/evidence/rtx4070-laptop/quality-14d-engine.json)在 425 个位置上与上一版量化程序完全一致，最大绝对误差与平均 KL 均为零。

## 固定策略，十轮冷前缀对照

两组均使用本机原生程序 `6435d745fc42…`、FP16 KV、DFlash2、16 个 CPU 线程与固定成本策略。每组加载后热身 3 次，另测 10 次。温度为零，单请求执行，每次独立读取 16,384 个输入 token 并提交 1,024 个输出 token。前缀复用为零，关闭诊断。工作负载为带仓库式上下文的 CSV 编程题，真实仓库任务另列。

| 运行记录 | 冷 Prefill 均值 | Decode 均值 | Decode 中位数 | 最低 / 最高 | 首词延迟中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [固定归还基线](../verification/evidence/rtx4070-laptop/strict14-before.jsonl.gz) | 3,194.16 | 119.54 | 119.19 | 107.77 / 127.21 | 5,200.66 ms |
| [合并优化](../verification/evidence/rtx4070-laptop/strict14-fixed.jsonl.gz) | 3,461.25 | 121.37 | 120.81 | 109.54 / 130.11 | 4,813.98 ms |

速度单位为 tok/s。合并优化启用 CPU 冷专家分批执行、并行归还、短行 GPU 专家核、反向收集、GDN 分片和 GR 预填充融合，完整计划保存在运行记录的首行。相对同一程序的基线，冷 Prefill 均值提高 8.36%，Decode 提高 1.53%。这是一组配置的综合结果，未将差值归给单个算子。按总量除以用时，优化组 Decode 为 121.00 tok/s，首末 token 间观测均值为 121.26 tok/s。

[逐请求对照](../verification/evidence/rtx4070-laptop/compare-strict14.json)保留了配置差异。两组计时输出的 10,240 个 ID 逐个相同，三轮热身输出也完全一致。[联合门槛](../verification/evidence/rtx4070-laptop/eval-strict14-fixed.json)仍失败。可按[复测命令](../README.md#在-4070-laptop-8-gb-上复测)生成新记录。

### 固定放置后的数值误差

使用独立的全词表导出程序，固定 1,024 个驻留专家、16 个线程，校验实际加载数量。每次对照覆盖同样的 425 个位置，候选为 Heretic-v3 UD-Q4_K_XL。下表的 ΔNLL 为候选减参考。

| 参考 | Top-1 相同 | 平均 KL | 最大 KL | 平均 ΔNLL |
| --- | ---: | ---: | ---: | ---: |
| [同一配置重新运行](../verification/evidence/rtx4070-laptop/quality-14-repeat.json) | 425/425 | 0 | 0 | 0 |
| [Heretic-v3 BF16](../verification/evidence/rtx4070-laptop/quality-14-heretic.json) | 415/425 | 0.012552 | 0.389337 | +0.000037 |
| [Heretic-v3 转 FP16](../verification/evidence/rtx4070-laptop/quality-14-h16.json) | 417/425 | 0.011372 | 0.341568 | −0.005049 |
| [官方 BF16](../verification/evidence/rtx4070-laptop/quality-14-official.json) | 417/425 | 0.019746 | 0.519913 | +0.040520 |
| [官方转 FP16](../verification/evidence/rtx4070-laptop/quality-14-o16.json) | 414/425 | 0.020898 | 0.678301 | +0.016893 |

同配置重跑的全词表最大绝对误差为零。四组跨后端对照均未达到零差异。参考和候选的前向批次、算子与量化格式不同，官方对照还包含 Heretic 修改的权重差异。此表用于追踪数值漂移，完整能力仍按代码、推理、工具调用和长程召回分项测试。

### 专家预测、预填充与分支验证

[设备测试和状态报告索引](../verification/evidence/rtx4070-laptop/coverage-14a.json)包含 41 项 Windows 合约及 20 项 CUDA 检查。初版测试误要求全驻留层存在冷专家预测，修订后分别检查全驻留和部分驻留，覆盖中断、跳过归还和累加器内容。

- [专家预取](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-lens-cpu.json)实际发出 10,946 个候选提示，7,772 个与后续路由相符，约 71.0%。这只衡量预测与路由的交集，不能证明数据已在 CPU 缓存内。192 个输出和检查的状态均与基线相同。
- [残差移出](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-spill.json)与[更小驻留窗口](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-deep.json)均通过 192 个输出与状态对照。需同时考虑额外的主机传输成本。
- [备选分支压力测试](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-br-stress.json)首次输出分歧在第 142 个 token。[探针](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-br-probe.json)与[保持批宽](../verification/evidence/rtx4070-laptop/state-v14-linear-v14-br-width.json)均在第 41 个 token 分歧。这些配置仅供诊断。

## 先前十轮冷前缀验收

[完整记录](../verification/evidence/rtx4070-laptop/strict12-code.jsonl.gz)使用同一原生程序 `8bb8abd9dd93…`、同一 FP16 KV 计划和 DFlash2。16 个 CPU 线程，前缀预算为零，每轮读取独立输入 16,384 个词元，生成 1,024 个。三轮热身单列。十轮共新读 163,840 个，提交 10,240 个，复用零个，均在输出上限结束。该任务按模板生成代码输入，不含自然结束的仓库题、重放和并发。

| 指标，单位 tok/s | 十轮均值 | 中位数 | 最低 | 最高 | 总词元数除以总用时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冷 Prefill | 3,200.30 | 3,203.04 | 3,168.81 | 3,216.78 | 3,200.24 |
| 单请求 Decode | 121.21 | 120.77 | 105.56 | 137.18 | 120.38 |
| [关闭诊断，冷 Prefill](../verification/evidence/rtx4070-laptop/strict12-clean.jsonl.gz) | 3,171.92 | 3,168.09 | 3,121.30 | 3,218.29 | 3,171.62 |
| [关闭诊断，单请求 Decode](../verification/evidence/rtx4070-laptop/strict12-clean.jsonl.gz) | 117.28 | 116.66 | 107.20 | 127.16 | 116.87 |

首末词元间观测均值为 121.10 tok/s，首词延迟 P50 为 5,188 ms、P95 为 5,239 ms。专家驻留命中率为 71.66%，草稿接受率为 67.59%。本轮开了事件诊断，未采集驱动当时执行的功率上限。冷 Prefill 通过，Decode 距 150 还差 28.79 tok/s。验收程序返回失败，速度结果不覆盖能力和长窗门槛。

关闭诊断一组首末词元间观测均值为 117.17 tok/s，首词延迟 P50 为 5,248 ms、P95 为 5,331 ms。报告记录启动前驱动执行的功率上限为 140 W。十个输入摘要均与开启诊断时相同，十个完整输出摘要全部不同。按顺序首次不同的输出位置为 12、2、12、40、18、131、1、2、1、17，从 1 开始计数。固定随机种子和贪婪生成无法证明该配置确定。两次执行都允许动态放置和自适应投机，期间设备可用显存和时间条件也可能不同。两份报告的成对确定性检查失败。

```powershell
.venv\Scripts\python -m verification.acceptance evaluate verification\evidence\rtx4070-laptop\strict12-code.jsonl.gz `
  --min-cold-input-tokens 16384 --target-input-length 16384 --min-output-tokens 1024 `
  --min-repeats 10 --min-warmup 3 --require-warmup --strict-cold-plan `
  --min-prefill-tps 3000 --min-decode-tps 150
```

### 检查诊断开关对固定执行的影响

单独重建上面第十号输入，固定驻留 1,024 个专家、关闭交换和草稿历史匹配、使用固定成本，并关闭模型权重的批量锁页。保持其余参数相同，仅切换诊断。[生成 1 个词元](../verification/evidence/rtx4070-laptop/state-stable12-fixed-stable12-fixed-log.json)和[生成 192 个词元](../verification/evidence/rtx4070-laptop/state-stable12-step-off-stable12-step-on.json)两组各自的输出、GDN、卷积、稀疏索引尾部、PLE、KV 与完整状态都一致。探针没有逐步记录投机分支的路由。固定 1,408 个专家的两次同类尝试因显存不足中止。该样本只能说明这组固定配置下未复现差异，无法解释十轮动态调度的所有分歧。

最短回答另有退出异常。开启[同步归还预填充缓冲](../verification/evidence/rtx4070-laptop/state-syncret12-a-syncret12-b.json)后，两次独立进程都正常退出，输出和状态一致。

### 预填充后的专家归还

修补引擎退出逻辑后，用探针 `68ebf0bb8d87…` 重建编号 10 的同一条输入。保留动态专家交换、历史匹配和投机。以下每次捕获均在独立进程中运行。

- 异步归还时，[生成 1 个词元](../verification/evidence/rtx4070-laptop/state-series-join13-b.json)的基准与四次重跑均正常退出且完整状态一致。[生成 16 个词元](../verification/evidence/rtx4070-laptop/state-series-join13-many.json)的三次输出相同，完整状态却有三个不同摘要。两次对比在第 16 层 GDN 中首次观测到差异，分区最大绝对误差约为 0.001902，见[第一次](../verification/evidence/rtx4070-laptop/delta-join13-many-001.json)和[第二次](../verification/evidence/rtx4070-laptop/delta-join13-many-002.json)。
- 仅增加 `sync-return`，[首个输出相同](../verification/evidence/rtx4070-laptop/state-join13-a-sync13-first.json)，第 25 层 GDN 分区最大绝对误差为 0.000679。第 27 层、位置 16,383 的首行不同键向量中，512 个 FP16 元素有 504 个数值不同，最大绝对误差为 0.05859375。延长到 16 个词元时，[第 12 个输出开始不同](../verification/evidence/rtx4070-laptop/delta-join13-sync16.json)，此后两边的状态已对应不同序列。
- [同步归还](../verification/evidence/rtx4070-laptop/state-series-sync13-retry.json)和[再关闭异步排序](../verification/evidence/rtx4070-laptop/state-series-sync13-twice.json)各运行三次。六次的词元和完整状态一致，[两组之间也逐字节一致](../verification/evidence/rtx4070-laptop/state-sync13-return-sync13-both.json)。这支持继续检查专家开始参与计算的时机。此次没有记录投机时每一行的路由，也未证明任意长度均能复现。

## 第一轮代码负载

每组一轮预热、两轮独立的 16,384 词元输入，每轮生成 512 个词元，温度为零。提示中包含程序生成的数据处理函数，要求写带测试的 CSV 解析器。模型已加载，前缀复用为零。这里的短测用于筛选配置。两次重复不足以验收稳定性，也不代表自然仓库任务的平均表现。

| 配置与原始数据 | 冷 Prefill 均值 | 单请求 Decode 均值 | 首末词元间观测速率均值 | 单次 Decode 峰值 |
| --- | ---: | ---: | ---: | ---: |
| [UD，分批聚合](../verification/evidence/rtx4070-laptop/initial-ud.jsonl.gz) | 3,299.61 | 95.72 | 95.55 | 103.56 |
| [UD，16 线程、动态显存、历史匹配 6](../verification/evidence/rtx4070-laptop/lookup6-ud.jsonl.gz) | 3,235.51 | 108.43 | 108.24 | 108.79 |
| [独立 Q4_K_Pure 对照](../verification/evidence/rtx4070-laptop/initial-pure.jsonl.gz) | 3,372.03 | 109.62 | 109.42 | 113.12 |

表内速度单位为 tok/s。同一行来自同一运行配置。每个样本的 Decode 分子仅含目标模型已提交的词元。首末观测分子为输出数减一。草稿提案、重放、并发吞吐、诊断内核时间均不能当作单请求成绩。动态放置和自适应投机仍可能使相同种子的输出不同，短测结果不能据此启用新默认项。

## 驻留策略与验证成本

同机、同一原生程序、同一轮[带宽校准](TRANSFER.md)。每组先预热一次，随后做两次 16,384 输入、512 输出的独立请求。使用 DFlash2、窗口 8、历史匹配参数 6、16 个 CPU 线程、并行 Doorbell 与 Q6_K 冷专家算子，模型已载入，全部测量请求前缀复用为零。投机接受率按已接受提案数除以提案总数。专家命中率按路由实际访问量加权。均值与峰值单位均为 tok/s。

| 运行记录 | KV | 冷 Prefill 均值 | Decode 均值 | 单次 Decode 峰值 | 专家命中 | 投机接受 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [按字节收益](../verification/evidence/rtx4070-laptop/dispatch-ud.jsonl.gz) | Q8_0 | 3199.78 | 98.39 | 100.13 | 69.32% | 61.13% |
| [按频次](../verification/evidence/rtx4070-laptop/frequency-ud.jsonl.gz) | Q8_0 | 3248.33 | 94.81 | 95.24 | 66.62% | 61.63% |
| [按搬运量](../verification/evidence/rtx4070-laptop/transfer-ud.jsonl.gz) | Q8_0 | 3263.61 | 96.31 | 96.14 | 70.73% | 60.96% |
| [各层平衡](../verification/evidence/rtx4070-laptop/balanced-ud.jsonl.gz) | Q8_0 | 3257.05 | 98.85 | 104.18 | 72.66% | 63.02% |
| [各层平衡，半衰期及每轮交换上限均为 32](../verification/evidence/rtx4070-laptop/balanced-aging.jsonl.gz) | Q8_0 | 3263.92 | 112.17 | 115.53 | 74.80% | 74.40% |
| [各层平衡](../verification/evidence/rtx4070-laptop/balanced-fp16.jsonl.gz) | FP16 | 3203.23 | 115.14 | 121.30 | 73.61% | 65.85% |

FP16 这一组从首个到末个输出的观测均值为 114.93 tok/s。按总输出除以总解码时间为 114.81 tok/s。两轮分别为 108.99 和 121.30 tok/s。按请求取算术均值的 Decode 门槛仍未通过。不同计划会改变后续生成，表中差异不能单独归因于某一项算子。

另取[独立的 192 词元诊断负载](../verification/evidence/rtx4070-laptop/profile-workload.jsonl.gz)，[CUPTI 汇总](../verification/evidence/rtx4070-laptop/profile-kernels.json)记录 GPU 内核时间并集 1,756.66 ms，未记录到内核执行的时段合计 442.76 ms。耗时最长的 Q8 张量核特化累计 318.7 ms，等待并合并冷专家的 `bell_add_kernel` 累计 310.2 ms。这些时段可与其他工作重叠，不能直接相加推算加速比。

## 真实源码、加载成本与多轮能力

### 冷专家与预填充缓冲

仍使用上述二进制。每组加载后热身一次，四次测量逐题使用同样的 38 个文件和输入摘要，合计新读 75,419 个词元。每题自然结束，最多生成 1,024 个。表中三项速度均为 tok/s。24,576 词元聚合窗口与 PLE 映射预读保持相同。

| 计划 | 锁页镜像 | 冷 Prefill | Decode | 首末词元间 | 答案 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [基线](../verification/evidence/rtx4070-laptop/natural12-ref.jsonl.gz) | 4 GiB | 2,570.77 | 90.84 | 90.62 | [4/4](../verification/evidence/rtx4070-laptop/natural12-ref.json.gz) |
| [同层与跨层预读](../verification/evidence/rtx4070-laptop/natural12-next.jsonl.gz) | 4 GiB | 2,595.21 | 92.14 | 91.91 | [4/4](../verification/evidence/rtx4070-laptop/natural12-next.json.gz) |
| [请求异步环，原镜像路径优先](../verification/evidence/rtx4070-laptop/natural12-ring-pin.jsonl.gz) | 4 GiB | 2,593.60 | 85.81 | 85.60 | [3/4](../verification/evidence/rtx4070-laptop/natural12-ring-pin.json.gz) |
| [无镜像基线](../verification/evidence/rtx4070-laptop/natural12-nopin.jsonl.gz) | 0 | 2,354.67 | 92.24 | 92.02 | [4/4](../verification/evidence/rtx4070-laptop/natural12-nopin.json.gz) |
| [无镜像异步环](../verification/evidence/rtx4070-laptop/natural12-ring.jsonl.gz) | 0 | 2,454.47 | 91.60 | 91.39 | [3/4](../verification/evidence/rtx4070-laptop/natural12-ring.json.gz) |

只累加四次测量的解码窗口，冷专家预测 26,535 次，其中 12,551 次与后续实际路由相符，匹配率 47.30%。余下 13,984 次失配，触发暂停预读 38 次。193,070,157,216 字节为预读指令提示涉及的字节数，未测量实际 DRAM 流量或 LLC 命中。两个请求异步环的计划分别在第三题和第四题生成无效 JSON。输出和专家驻留在动态调度下存在变化，不能把这些差异直接归因于预读。

[单题 CUPTI 诊断](../verification/evidence/rtx4070-laptop/profile12-code.jsonl.gz)读取 21,166 个新词元，提交 337 个。剔除一次热身后，[预填充计时](../verification/evidence/rtx4070-laptop/profile12-code-prefill.json)为 8,039 ms，GPU 内核时间并集 5,906 ms，门控残差归一化和专家加权合并分别累计 660 和 610 ms。[解码计时](../verification/evidence/rtx4070-laptop/profile12-code-decode.json)为 4,582 ms，GPU 内核时间并集 4,048 ms，`bell_add_kernel` 累计 1,837 ms。这一项包含等待 CPU 和读取、合并返回值。不同内核可能重叠，不能把各项累计时间直接相加。

### 固定语料复测

同一 Windows 二进制 `b41ac17802…`，同一份冻结的 38 个文件。每项配置预热后依次回答四个问题，每题运行一次，答案自然结束。各组测量轮共 75,419 个输入词元，全部为新读。每组的平均值按四次独立请求算。性能门槛仍需增加重复次数复验。模型就绪时间包含启动时的 PLE 权重页读取，独立热身不计入表中速率。

| 运行记录 | 聚合窗口 | 锁页镜像 | 就绪秒数 | 冷 Prefill | Decode | 首末词元间 | 单次峰值 | 问答 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [直接读盘](../verification/evidence/rtx4070-laptop/natural11-base.jsonl.gz) | 16,384 | 4 GiB | 9.38 | 918.20 | 98.62 | 98.38 | 105.17 | 4/4 |
| [映射](../verification/evidence/rtx4070-laptop/natural11-map.jsonl.gz) | 20,480 | 0 | 8.40 | 1,747.73 | 88.97 | 88.75 | 97.28 | 4/4 |
| [映射加预读](../verification/evidence/rtx4070-laptop/natural11-prime.jsonl.gz) | 20,480 | 0 | 22.18 | 2,269.63 | 85.39 | 85.21 | 96.34 | [3/4](../verification/evidence/rtx4070-laptop/natural11-prime.json.gz) |
| [映射加预读](../verification/evidence/rtx4070-laptop/natural11-wide.jsonl.gz) | 24,576 | 0 | 29.86 | 2,300.97 | 88.59 | 88.38 | 94.94 | 4/4 |
| [映射加预读](../verification/evidence/rtx4070-laptop/natural11-pin.jsonl.gz) | 24,576 | 4 GiB | 29.56 | 2,630.22 | 90.24 | 90.03 | 98.86 | [4/4](../verification/evidence/rtx4070-laptop/natural11-pin.json.gz) |

21,166 词元题在 16,384 窗口下累计主机至显卡传输约 38.6 GB，在最后一组约 19.5 GB。指标来自预填充事件之和。20,480 窗口加权重预读的第三题出现 JSON 语法错误，保留失败和全部计时。动态专家放置和投机窗口会改变执行路径，不能从这组回答推断问题来自预读。

单独在真实权重文件上校验 [32,768 行 PLE 读取](../verification/evidence/rtx4070-laptop/ple-read-11.json)，所有方式的输出摘要相同。四线程上游读取器用时 364.43 ms。单提交线程的 IOCP 测试在队列深度 32 时用时 1,189.86 ms，继续保留原读取器。该组数据只比较行读取。

### 初次语料测量

4 组任务读取互不重叠的项目文件，输入依次为 17,745、21,166、18,310 和 18,198 个词元。每个配置先执行一次独立的短预热，再单请求顺序执行四组任务各一次。两组完整运行的对应输入摘要一致，75,419 个输入词元全是新读，前缀复用为零。模型在答案完成时自然结束。两组均通过 4/4 个跨文件问答检查，输出序列有差异。

| 运行与计量日志 | 模型就绪耗时 | 冷 Prefill 均值 | Decode 均值 | 首末词元间均值 | 最快单次 Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PLE 直读、4 GiB 专家锁页、16,384 聚合](../verification/evidence/rtx4070-laptop/natural-corpus-v8.jsonl.gz) | 10.36 s | 897.73 | 95.00 | 94.77 | 102.47 |
| [PLE 映射并预读、取消专家锁页镜像、20,480 聚合](../verification/evidence/rtx4070-laptop/natural-standby-v8.jsonl.gz) | 16.69 s | 2,224.93 | 93.44 | 93.23 | 104.07 |

表内速率为 tok/s。第二组在请求到达前顺序读取完整的权重分片，未读取用户输入，额外的 10.43 s 已计入就绪时间。PLE 表有 160,003,584 行，每行 72 字节。直读组记录了 499,756 次 SSD 读取，等待共 53.03 s，含短预热。另有[只测第 1、3 项的映射对照](../verification/evidence/rtx4070-laptop/natural-mmap-v8.jsonl.gz)，未做额外预读，冷 Prefill 为 1,471.48 和 1,520.22 tok/s。多项参数与操作系统页缓存都可能影响结果。

此前合成任务中的数字函数和参数大量重复，加载过的权重行更容易命中。它和这里的跨文件题各自独立计量。以上源文件长度会随开发改变，比较不同程序版本时须核对语料和词元摘要。

[整套能力测试原始记录](../verification/evidence/rtx4070-laptop/ability-all-01.json.gz)关闭思考，温度为零，通过 8/11。两次重复告警对应代码中的单行注释分隔符。修正检测后只把独占一行、带注释前缀的短横线纳入原有的装饰符长度限制，正文、字符串、重复多行和长串告警仍保留。[原始输出重新评分](../verification/evidence/rtx4070-laptop/ability-rescore-01.json.gz)通过 9/11。两次独立复测不能并入这轮得分。

- [多轮缓存代码任务](../verification/evidence/rtx4070-laptop/ability-limit-02.json.gz)原先在 1,800 和 2,048 个词元处触及生成上限。将每轮输出上限提高到 4,096 后三轮均自然结束，通过静态检查。
- [中文推理复测](../verification/evidence/rtx4070-laptop/ability-think-03.json.gz)启用高强度思考。故障定位的四个字段全部正确，思考文本仍触发重复片段告警，整组按原规则记为 2/3。

## 逐位核对与误差

### RTX 4070 Laptop 上的算子微测

[18 项 CUDA 设备检查](../verification/evidence/rtx4070-laptop/device-13a.json)全部通过。生成设备测试时链接与原生程序 `2e9b3a5e13d1…` 同批构建的库。使用的是合成数据，CUDA 图可重复访问同一批设备内存。以下时间均不能直接换算为模型速度。

- CPU 已发布完成信号时，16,384 个浮点元素的合并中位耗时为原路径 26.368 µs、多线程块并行等待 15.744 µs、单独等待后并行合并 15.936 µs。另测了延迟信号、序列号回绕与尾部，结果一致。实际推理仍需计算 CPU 等待。
- 短行专家投影共测 15 个形状。Q4_K 门控与上投影搭配 Q6_K 下投影时，8 行投机批从 121.17 µs 降至 111.73 µs。Q5_K 组合相同批宽由 128.32 µs 降至 106.13 µs。
- 聚合写回测试中，21,166 行目标、3,500 行子批、3,256 个不同位置，不排序时反向访问的内核由 323.6 µs 降至 281.1 µs。排序后的单次内核时间不包含 CPU 排序成本。八种访问配置分别核对了有序和无序输入，另测 16 个连续子批的浮点归约顺序。
- 分条 GDN 在 1,024 行、32 个值头时，原路径和候选路径分别为 0.463 ms 与 0.453 ms。此项差异很小，暂不作为默认开启依据。

### CPU 冷专家与 GPU 等待

同一版引擎、固定 1,024 个驻留专家、固定成本、关闭历史匹配，预热一次后测一次 16,384 输入与 256 输出。七组的预热和测量输入、输出摘要分别一致。测量时专家命中 38.16%、草稿接受 63.56%，未复用前缀。该配置用于放大冷专家负载，与动态放置的十轮门槛分开报告。

| 运行配置 | 冷 Prefill 均值 (tok/s) | 单请求 Decode (tok/s) |
| --- | ---: | ---: |
| [原路径](../verification/evidence/rtx4070-laptop/ctrl13-bench.jsonl.gz) | 2,791.33 | 81.30 |
| [多线程块等待](../verification/evidence/rtx4070-laptop/ctrl13-bell-fan.jsonl.gz) | 2,788.01 | 82.41 |
| [单独等待后合并](../verification/evidence/rtx4070-laptop/ctrl13-bell-staged.jsonl.gz) | 2,773.19 | 82.43 |
| [CPU 分专家就绪](../verification/evidence/rtx4070-laptop/ctrl13-cold-wave.jsonl.gz) | 2,777.84 | 82.35 |
| [GPU 短行投影](../verification/evidence/rtx4070-laptop/ctrl13-short-rows.jsonl.gz) | 2,795.00 | 81.51 |
| [冷专家预取](../verification/evidence/rtx4070-laptop/ctrl13-cold-runahead.jsonl.gz) | 2,787.67 | 82.61 |

[独立诊断](../verification/evidence/rtx4070-laptop/ctrl13-bell-profile.jsonl.gz)包含热身。[7,837 次 CPU 和 GPU 配对调用](../verification/evidence/rtx4070-laptop/bell-profile-13.json)中，GPU 等待 CPU 发布结果 2,003.69 ms，读取与合并 87.57 ms。等待占这段回传时间的 95.81%。CPU 准备、门控和上投影、下投影分别为 46.40、1,666.83、1,096.84 ms。CPU 与 GPU 区间重叠，不能相加。去重后累计访问的逻辑权重为 185.93 GB，未测量物理内存流量。

切换到[动态放置诊断](../verification/evidence/rtx4070-laptop/tune13-profile.jsonl.gz)后，每题生成 512 个词元，一次热身和两次计时共 1,536 个输出。[20,351 次回传](../verification/evidence/rtx4070-laptop/bell-dynamic-13.json)中 GPU 等待 3,314.82 ms、读取与合并 280.15 ms。等待占回传时间 92.21%，同期三次请求的解码合计 17,382.7 ms。此百分比的分母仅是回传时间。

### 动态执行的短测偏差

同一程序各预热一次、测两次，16,384 输入与 512 输出。两条新输入与热身输入均按编号独立生成，历史匹配长 6。各行单位为 tok/s。

| 运行配置 | 冷 Prefill | 单请求 Decode |
| --- | ---: | ---: |
| [原配置，试验前](../verification/evidence/rtx4070-laptop/tune13-origin.jsonl.gz) | 2,953.56 | 100.25 |
| [短行、并行回传、反向聚合写回](../verification/evidence/rtx4070-laptop/tune13-short.jsonl.gz) | 3,162.33 | 93.34 |
| [再启用 CPU 分专家就绪](../verification/evidence/rtx4070-laptop/tune13-wave.jsonl.gz) | 3,172.31 | 108.65 |
| [以上组合加冷专家预取](../verification/evidence/rtx4070-laptop/tune13-wave-prefetch.jsonl.gz) | 3,176.98 | 89.55 |
| [短行、并行回传、反向写回、同步归还与同步排序](../verification/evidence/rtx4070-laptop/tune13-sync.jsonl.gz) | 3,078.46 | 105.95 |
| [同上，恢复异步排序](../verification/evidence/rtx4070-laptop/tune13-ret.jsonl.gz) | 3,100.19 | 101.82 |
| [原配置，试验后](../verification/evidence/rtx4070-laptop/tune13-reset.jsonl.gz) | 3,131.17 | 107.27 |

原配置两次运行的输入摘要相同，正式输出分别在第 12 和第 16 个词元开始分歧。没有候选同时复现首轮对照的两份输出，生成差异会改变后续专家访问和草稿接受率。不能按这组数字决定启用哪条路径。

### 固定异步归还的可见时机

测量时禁用前缀复用，固定成本估计，异步归还仍与解码重叠。在每个验证步骤的边界最多发布一批归还的专家。独立诊断中，598 个专家分成 10 批。两次进程的 [76 步驻留记录](../verification/evidence/rtx4070-laptop/residency-epoch13-log.json)在相同位置看到一致的集合和槽位。开启或关闭[诊断事件](../verification/evidence/rtx4070-laptop/state-epoch13-base-epoch13-log.json)、关闭[驻留跟踪](../verification/evidence/rtx4070-laptop/state-epoch13-base-epoch13-pure.json)后，192 个输出词元以及 GDN、卷积、QSA 索引尾部、PLE、KV 和原始末态都一致。该验证只覆盖这次输入和记录到的步骤。

另在正式程序上进行 1 次预热、2 次测量，每题 16,384 输入与 512 输出。末列核对两条测量请求各自的完整输出摘要。门槛测试需要更长的输出和更多轮次。

| 路径 | 冷 Prefill 均值 (tok/s) | 单流 Decode 均值 (tok/s) | 与第一组匹配 |
| --- | ---: | ---: | ---: |
| [固定成本与发布时机](../verification/evidence/rtx4070-laptop/fixed13-origin.jsonl.gz) | 3,200.03 | 98.39 | 对照 |
| [关闭诊断](../verification/evidence/rtx4070-laptop/fixed13-logless.jsonl.gz) | 3,184.02 | 98.59 | 2/2 |
| [同步归还](../verification/evidence/rtx4070-laptop/fixed13-sync.jsonl.gz) | 3,130.23 | 95.42 | 0/2 |
| [每步可发布两批](../verification/evidence/rtx4070-laptop/fixed13-twice.jsonl.gz) | 3,200.26 | 104.20 | 0/2 |
| [短行投影、并行回传、冷专家分批、逆序写回、分条 GDN 和 GR 融合](../verification/evidence/rtx4070-laptop/fixed13-combined.jsonl.gz) | 3,463.27 | 100.06 | 2/2 |
| [组合并固定线程](../verification/evidence/rtx4070-laptop/fixed13-workers.jsonl.gz) | 3,445.83 | 96.00 | 2/2 |
| [固定线程并调整尾部工作量](../verification/evidence/rtx4070-laptop/fixed13-tail.jsonl.gz) | 3,413.94 | 97.02 | 2/2 |
| [仅调整尾部工作量](../verification/evidence/rtx4070-laptop/fixed13-nopin-tail.jsonl.gz) | 3,455.71 | 100.31 | 2/2 |
| [组合加预读](../verification/evidence/rtx4070-laptop/fixed13-prefetch.jsonl.gz) | 3,454.98 | 100.24 | 2/2 |
| [再次运行对照](../verification/evidence/rtx4070-laptop/fixed13-again.jsonl.gz) | 3,204.77 | 99.04 | 2/2 |

[配对报告](../verification/evidence/rtx4070-laptop/compare-fixed13-combined.json)中，组合路径的预填充提高约 8.2%。解码提高约 1.7%，重复样本较少，尚不能据此确定长期收益。同步或增大发布批量都改变了输出，单独保留记录。

[设备和末态证据](../verification/evidence/rtx4070-laptop/coverage-13e.json)还包括以下边界。

- 19 项设备测试通过。1,024 行 GR 全链路微基准由 1.2611 ms 降至 0.9825 ms。关闭投机的 16K 输入与 16 输出对照中，六组候选均对齐 640 次路由、160 次稀疏选择和完整末态。
- 固定 1,408 个专家时，显存余量不足的保护逻辑拒绝了 811,597,824 字节的临时缓冲申请。较小的预填充窗口使任务可以执行。与能使用原窗口的配置进行对照时，[只减小剩余预算](../verification/evidence/rtx4070-laptop/state-spec13-linear-guard13-room.json)也能触发第 2 个输出词元不同。恢复预算后[完整末态重新对齐](../verification/evidence/rtx4070-laptop/state-spec13-linear-guard13-budget.json)。切换窗口会改变归约边界。
- 冷专家微基准覆盖[初筛](../verification/evidence/rtx4070-laptop/rw13-screen.json)、[线程数](../verification/evidence/rtx4070-laptop/rw13-threads.json)、[工作组](../verification/evidence/rtx4070-laptop/rw13-group.json)、[分块](../verification/evidence/rtx4070-laptop/rw13-chunk.json)和[算子](../verification/evidence/rtx4070-laptop/rw13-kernel.json)。37 个进程配置各测 24 个访问分布和两种缓存状态，共 1,776 次比较，逐位失配为零。使用真实 GGUF 权重和路由多重度，激活为合成数据，不能据此换算模型吞吐。

### 16K 同精度对照与路径覆盖

在探针 `68ebf0bb8d87…` 上，固定 1,024 个专家、关闭交换与历史匹配。[路径计数与完整对照索引](../verification/evidence/rtx4070-laptop/coverage-13a.json)保留 12 个实验。关闭投机，16,384 输入、16 输出的三组对照均逐字节一致，包括 640 次路由与 160 次 QSA。[分条 GDN](../verification/evidence/rtx4070-laptop/state-effect13-off-effect13-striped.json)命中 480 次，两种[流式写回](../verification/evidence/rtx4070-laptop/state-effect13-off-effect13-gather.json)与[排序后写回](../verification/evidence/rtx4070-laptop/state-effect13-off-effect13-gather-order.json)各命中 926 次。

打开线性 DFlash2，输出延至 192 个词元。短行投影、两种回传、CPU 分专家就绪、[冷专家预取](../verification/evidence/rtx4070-laptop/state-spec13-linear-spec13-cold-both.json)及[组合方案](../verification/evidence/rtx4070-laptop/state-spec13-linear-spec13-combined.json)均与线性对照词元、末态相同。本次没有逐行路由日志。预取中 9,749 次预测与后续访问匹配 6,424 次。此版本对两种回传及分专家就绪只记录了开关，尚无实际调用计数。

分叉验证保留失败。强制[诊断分叉](../verification/evidence/rtx4070-laptop/state-spec13-linear-spec13-branch-probe.json)的 72 轮都实走分支，备选命中 10 次，共 12 个词元，输出在第 41 个词元首次偏离线性对照。[压力配置](../verification/evidence/rtx4070-laptop/state-spec13-linear-spec13-branch-stress.json)实际分叉 3 次，未命中备选，首次分歧在第 86 个词元。[调参配置](../verification/evidence/rtx4070-laptop/state-spec13-linear-spec13-branch-tuned.json)同时启用自适应成本，实际分叉 1 次，首次分歧在第 41 个词元。三组都不计入门槛。

固定 1,408 个驻留专家，关闭动态交换，使用 FP16 KV。16,384 输入、16 输出时，[GDN 融合](../verification/evidence/rtx4070-laptop/state-effect12-off-effect12-gdn-prefill.json)、[无镜像异步环](../verification/evidence/rtx4070-laptop/state-effect12-off-effect12-aggregate-ring.json)、[冷专家预读](../verification/evidence/rtx4070-laptop/state-effect12-off-effect12-cold-runahead.json)均与对照逐字节一致，每对有 640 个路由、160 个 QSA 事件。GDN 融合实际执行 480 次，无回退。设备测试在 32 个值头、1,023 行时，原版和融合版的中位时间分别为 0.593 和 0.725 ms，保持默认关闭。

开启 DFlash2 并生成 192 个词元后，[冷专家预读](../verification/evidence/rtx4070-laptop/state-spec12-linear-spec12-cold-runahead.json)与对照输出及末态一致，跨层路由匹配 5,826 / 9,338。该次未记录逐步事件。[普通分支](../verification/evidence/rtx4070-laptop/state-spec12-linear-spec12-branch-verify.json)和[宽松门槛](../verification/evidence/rtx4070-laptop/state-spec12-linear-spec12-branch-stress.json)各有 74 轮，全部走线性验证，不能据此认定分支压缩正确。[执行计数](../verification/evidence/rtx4070-laptop/coverage-12.json)与状态摘要分开保存。

### 专家分块、分段预读与 Q8 投影

[11 项设备检查](../verification/evidence/rtx4070-laptop/device-11.json)在 SM89 上通过。测试覆盖加载器、保护区、CUDA 图重放和权重偏移 2 字节的分量读取。9 个专家微基准中分块内核耗时都更长，继续默认关闭。Q8 投影的 8 列 GDN 输入测试由 61.296 µs 降至 30.465 µs。图重放反复访问同一组权重，不能用它估计显存理论带宽或整机增速。

重新链接后，固定驻留 1,408 个专家，代码和中文各一条，均为 3,072 输入、256 输出。五组的输入、输出摘要和专家访问数一致。同一份二进制上 [基线](../verification/evidence/rtx4070-laptop/ctrl11-refb.jsonl.gz)、[分段预读](../verification/evidence/rtx4070-laptop/ctrl11-stripeb.jsonl.gz)、[Q8 投影](../verification/evidence/rtx4070-laptop/ctrl11-q8b.jsonl.gz)、[专家分块](../verification/evidence/rtx4070-laptop/ctrl11-q4.jsonl.gz)和[组合](../verification/evidence/rtx4070-laptop/ctrl11-joint.jsonl.gz)的 Decode 均值依次为 89.83、90.30、89.97、89.79、89.54 tok/s。小样本不足以确认稳定增益。

另用诊断程序比较组合开关。[关闭投机](../verification/evidence/rtx4070-laptop/state-route11-a-route11-b.json)时，24 个输出、960 次专家路由、240 次 QSA 选块、GDN、卷积和完整状态一致。[DFlash2 验证](../verification/evidence/rtx4070-laptop/state-draft11-a-draft11-b.json)的 128 个输出和最终状态一致，未采集逐行路由。

### 其他同精度对照

第二轮融合通知、空占位处理和冷专家工作线程组合与对照各固定驻留 1,408 个专家。[代码输入](../verification/evidence/rtx4070-laptop/state-handoff-code-ref-handoff-code-new.json)与[中文输入](../verification/evidence/rtx4070-laptop/state-handoff-zh-ref-handoff-zh-new.json)各为 3,072 个词元，关闭投机，各生成 16 个词元。逐例核对 640 次路由及 160 次稀疏选块，GDN、卷积、索引尾部、PLE、KV 和完整状态一致。[启用 DFlash2 的独立对照](../verification/evidence/rtx4070-laptop/state-handoff-draft-ref-handoff-draft-new.json)生成 64 个词元，输出和最终状态一致，未采集逐行路由。

另做同输入的 256 词元速度测试，[对照](../verification/evidence/rtx4070-laptop/ctrl8-ref.jsonl.gz)和[组合](../verification/evidence/rtx4070-laptop/ctrl8-team.jsonl.gz)单请求 Decode 均值分别为 90.63 与 90.68 tok/s。五个配置的输出词元摘要均逐题一致。未观察到稳定提速。换成动态驻留后，新一轮 12 个 16K 代码配置的[最高均值](../verification/evidence/rtx4070-laptop/speed8-handoff.jsonl.gz)为 107.39 tok/s，同组冷 Prefill 为 3,205.22 tok/s。

- [固定放置的冷专家基线](../verification/evidence/rtx4070-laptop/cpu-base.jsonl.gz)与[新算子](../verification/evidence/rtx4070-laptop/cpu-simd.jsonl.gz)都驻留 1,408 个专家，关闭动态交换，输入 3,072、输出 256，代码和中文各一条。两条输出摘要均一致。单请求均值由 80.63 提高到 83.30 tok/s。两轮负载各自仅重复一次。
- 固定驻留的第二轮中，[对照](../verification/evidence/rtx4070-laptop/stock-short.jsonl.gz)、[并行通知与 Q6_K](../verification/evidence/rtx4070-laptop/dispatch-short.jsonl.gz)、[再保留 8 个尾部任务](../verification/evidence/rtx4070-laptop/tail-short.jsonl.gz)的两个输出摘要逐项一致，Decode 均值分别为 84.30、85.96、86.72 tok/s。[动态词表](../verification/evidence/rtx4070-laptop/dynamic-short.jsonl.gz)的两条输出均有变化，留在显式实验路径。
- [专家预测开关的状态检查](../verification/evidence/rtx4070-laptop/state-prefetch.json)使用相同的 2,304 个输入和 12 个输出。序列化状态、GDN、卷积、QSA 索引尾部、PLE 及 KV 均逐字节相同。额外记录到 40 个路由事件和 10 个 QSA 事件。事件探针仅覆盖可观测的单行步骤，不能推断所有批量步骤均已核对。
- 与[窗口基线](../verification/evidence/rtx4070-laptop/window-base.jsonl.gz)对照，[校准窗口](../verification/evidence/rtx4070-laptop/window-calibrated.jsonl.gz)和[门控残差实验](../verification/evidence/rtx4070-laptop/window-gr-mma.jsonl.gz)改变了输出序列，均保留为显式实验项。

[完整词表对照](../verification/evidence/rtx4070-laptop/logits-5.json)使用 5 个不同提示的末位，逐行比对输入位置、词元摘要和 248,320 维词表。KL 方向从左侧参考分布到右侧候选分布。严格零误差比较未通过。这五个位置可暴露偏差，无法估算完整任务的正确率。

| 参考 | 候选 | 首选词元一致 | 平均 KL |
| --- | --- | ---: | ---: |
| 官方 BF16 | Heretic BF16 | 4/5 | 0.161347 |
| 官方 BF16 | 官方转 FP16 | 3/5 | 0.547776 |
| Heretic BF16 | Heretic 转 FP16 | 4/5 | 0.473053 |
| Heretic BF16 | UD 本地引擎 | 3/5 | 1.116199 |
| 官方 BF16 | UD 本地引擎 | 4/5 | 0.804637 |
| 官方转 FP16 | UD 本地引擎 | 4/5 | 0.740670 |
| Heretic 转 FP16 | UD 本地引擎 | 4/5 | 0.927475 |
| 相同 UD 权重的 llama.cpp CUDA | UD 本地引擎 | 5/5 | 0.150037 |

## 四组固定续写的逐位置对照

[425 个位置的完整记录](../verification/evidence/rtx4070-laptop/quality-bf16-model.json)来自两份独立发布的 BF16 权重。两边使用相同的 Transformers CPU 前向和冻结的[续写样本](CONTINUATIONS.md)，每一步都给到相同历史，比较全词表分布。下表仅描述权重版本差异。平均负对数似然变化取 Heretic 减官方，正数表示参考续写在 Heretic 下的概率较低。

| 任务 | 首选词元一致 | 平均 KL | 平均负对数似然变化 |
| --- | ---: | ---: | ---: |
| 代码 | 88/88 | 0.002753 | +0.001868 |
| 逻辑 | 112/118 | 0.011380 | +0.047558 |
| 工具 | 110/110 | 0.000239 | +0.008818 |
| 中文 | 105/109 | 0.022596 | +0.095954 |
| 合计 | 415/425 | 0.009587 | +0.040483 |

四组任务各只有一个完整样本，位置之间也有相关性。该实验揭示了量化前的差异，不能据此断定实际任务准确率。严格零误差比较失败，质量门槛未放宽。

[UD-Q4_K_XL 与 Q8_0 KV 的同套续写](../verification/evidence/rtx4070-laptop/quality-ud-q8.json)使用独立的 CUDA 全词表转储程序，每批最多 128 个位置，固定专家分布。对 Heretic BF16 的比较包含后端计算顺序与量化差异。对官方 BF16 的比较还包含模型版本差异。

| 任务 | 对 Heretic 的首选一致 | 对 Heretic 的平均 KL | 对官方的首选一致 | 对官方的平均 KL |
| --- | ---: | ---: | ---: | ---: |
| 代码 | 88/88 | 0.002970 | 88/88 | 0.004242 |
| 逻辑 | 113/118 | 0.014205 | 113/118 | 0.024370 |
| 工具 | 109/110 | 0.007009 | 109/110 | 0.006132 |
| 中文 | 103/109 | 0.034134 | 104/109 | 0.064761 |
| 合计 | 413/425 | 0.015127 | 414/425 | 0.025841 |

目标续写平均负对数似然相对 Heretic 上升 0.008376，相对官方上升 0.048859。中文样本相对官方上升 0.194198，值得优先复查。四组固定续写和前文五个提示末位的采样位置不同，两个实验分别报告。动态放置、投机回滚及自由生成需要独立检查。

### 同一套续写的其他精度与后端

平均负对数似然变化为候选减参考。每一行覆盖全部 425 个位置。模型转换、权重量化、KV 表示和后端算法的影响需要分开看。

| 参考 | 候选 | 首选一致 | 平均 KL | 平均负对数似然变化 |
| --- | --- | ---: | ---: | ---: |
| 官方 BF16 | [官方转 FP16](../verification/evidence/rtx4070-laptop/quality-o16.json) | 420 | 0.012919 | +0.023627 |
| Heretic BF16 | [Heretic 转 FP16](../verification/evidence/rtx4070-laptop/quality-h16.json) | 415 | 0.010142 | +0.005086 |
| 官方 BF16 | [UD，FP16 KV](../verification/evidence/rtx4070-laptop/quality-o16.json) | 418 | 0.022025 | +0.031779 |
| 官方转 FP16 | [UD，FP16 KV](../verification/evidence/rtx4070-laptop/quality-o16.json) | 415 | 0.019159 | +0.008152 |
| Heretic BF16 | [UD，FP16 KV](../verification/evidence/rtx4070-laptop/quality-ud-kv.json) | 418 | 0.013604 | −0.008704 |
| Heretic 转 FP16 | [UD，FP16 KV](../verification/evidence/rtx4070-laptop/quality-h16.json) | 418 | 0.010926 | −0.013790 |
| UD，FP16 KV | [同权重 Q8_0 KV](../verification/evidence/rtx4070-laptop/quality-ud-kv.json) | 420 | 0.005778 | +0.017080 |
| Heretic BF16 | [Q4_K_Pure，Q8_0 KV](../verification/evidence/rtx4070-laptop/quality-pure.json) | 413 | 0.016541 | +0.000456 |
| llama.cpp CUDA，UD | [PolyStrata CUDA，同权重同 Q8_0 KV](../verification/evidence/rtx4070-laptop/quality-llama.json) | 419 | 0.009273 | +0.005246 |

所有非同构对照都未通过严格零误差门槛。最后一行比较了逐词增量计算和分批预填充，含计算次序的差异。上述样本不足以证明代码正确率、推理能力或长上下文能力相当。

## KV 与长上下文

### 64K 预取候选实测

[复核脚本](../verification/evidence/test_kv_overlap.py)分别读取普通投机请求和单行状态报告。七组均使用相同的 65,408 新输入、FP16 KV、512 个固定驻留专家，显存块目录 2,048 项、主机温层 384 MiB、NVMe 冷层。模型保留稀疏选择权。每组各跑一次结构化召回，开启诊断，不纳入 16K 速度门槛。全都在输出 35 个 token 后自然结束，三个位置的答案正确，输出 ID 完全相同。

| 策略 | 已就绪 / 冷块需求 | 就绪占比 | 主机收集 ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| [原生对照](../verification/evidence/rtx4070-laptop/tier15-baseline.jsonl.gz) | 2,845 / 20,661 | 13.77% | 未计时 | 30.67 |
| [按需与小步预读](../verification/evidence/rtx4070-laptop/tier15-kv-exact.jsonl.gz) | 3,891 / 20,668 | 18.83% | 412.77 | 30.20 |
| [投影期间预读](../verification/evidence/rtx4070-laptop/tier15-kv-overlap.jsonl.gz) | 10,709 / 20,631 | 51.91% | 259.78 | 29.57 |
| [预占缓冲](../verification/evidence/rtx4070-laptop/tier15-kv-claim.jsonl.gz) | 4,318 / 20,665 | 20.90% | 419.65 | 30.48 |
| [预占并合并间隙](../verification/evidence/rtx4070-laptop/tier15-kv-claim-gaps.jsonl.gz) | 5,001 / 20,671 | 24.19% | 419.39 | 30.37 |
| [跨层前瞻](../verification/evidence/rtx4070-laptop/tier15-kv-anticipate.jsonl.gz) | 10,620 / 20,673 | 51.37% | 260.25 | 29.58 |
| [跨层前瞻并合并间隙](../verification/evidence/rtx4070-laptop/tier15-kv-gaps.jsonl.gz) | 11,768 / 20,680 | 56.91% | 248.60 | 29.62 |

上表“已就绪”只计需求到达前已完成、之后确实被使用的预读。计数覆盖程序全程。[最后一组](../verification/evidence/rtx4070-laptop/traffic-tier15-kv-gaps.json)中 11,510 块来自确切的投影或下一小步选择，256 块来自读取相邻区间时跨过的间隙，2 块来自空间预测，时间预测为零。这一组额外读取间隙 9,666,560 字节。另有 803 次预读到统计时尚未结算。上述收集时间仅包含取用区间，未包含更早的预读提交和侧流等待。未见端到端解码收益，实验继续默认关闭。单次冷 Prefill 在 563 到 708 tok/s 之间，首组受加载后内存和文件缓存状态影响的可能性未排除。

关闭投机再逐位置测量 24 个输出。七组各有 960 个路由事件和 240 个 QSA 事件，输出和八类检查全部一致。[前瞻模式](../verification/evidence/rtx4070-laptop/traffic-state-tier15-kv-anticipate.json)的就绪率达到 9,478 / 11,967，约 79.20%。该比例仅描述单行探针。不可将它作为普通投机请求的缓存命中率。

### FP16 三级缓存的长程召回

同一二进制，单槽，固定驻留 512 个专家。每个容量只测一题，保留 128 个回答位置，前缀复用为零。每题在 5%、50%、95% 放入三个校验码，JSON 约束只规定字段和结构。三组各生成 35 个词元，三处均准确。不能用三次单题结果推断其他长程问题的正确率。

| 上下文 | 新读词元 | 冷 Prefill (tok/s) | 单流 Decode (tok/s) | 整层预读准时 / 请求 | 冷块准时 / 提示 / 全部需求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [64K](../verification/evidence/rtx4070-laptop/tier13-recall-64k.jsonl.gz) | 65,408 | 542.22 | 30.03 | 54 / 60 | [3,427 / 3,602 / 23,413](../verification/evidence/rtx4070-laptop/traffic-tier13-recall-64k.json) |
| [128K](../verification/evidence/rtx4070-laptop/tier13-recall-128k.jsonl.gz) | 130,944 | 506.65 | 28.24 | 108 / 120 | [3,271 / 3,483 / 29,791](../verification/evidence/rtx4070-laptop/traffic-tier13-recall-128k.json) |
| [256K](../verification/evidence/rtx4070-laptop/tier13-recall-256k.jsonl.gz) | 262,016 | 521.09 | 25.66 | 189 / 240 | [3,150 / 3,378 / 36,002](../verification/evidence/rtx4070-laptop/traffic-tier13-recall-256k.json) |

冷块预读提示中准时完成的比例依次为 95.14%、93.91%、93.25%，覆盖全部冷块需求的比例分别为 14.64%、10.98%、8.75%。整层与冷块按各自的请求单位统计。三次测试使用的温层预算分别为 384、768、1,536 MiB，主机镜像的实测峰值分别为 528、880、1,584 MiB。镜像需多保留一组写入中的数据。默认权重在这一路径上每组包含 11 个槽位，FP16 每 8,192 行共占 176 MiB。另有整层暂存、IOCP 和重用缓存开销。

### 冷块预读取与实际等待

以下各组仅测一次，使用 65,536 窗口、65,408 个新输入、FP16 KV、384 MiB 温层、192 MiB 整层读取预算和 48 MiB 复用缓存。每组均自然生成相同的 35 个 token，正确返回三个位置的校验码。就绪率的分母是全部冷块需求，已提交但尚未完成的读取单列为等待合并。各行的记录与计数来自同一次进程。

| 调度与运行记录 | 提前就绪 / 总需求 | 就绪率 | 等待合并 | 冷 Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [原调度](../verification/evidence/rtx4070-laptop/tier14c-baseline.jsonl.gz) | [2,848 / 20,670](../verification/evidence/rtx4070-laptop/traffic-tier14c-baseline.json) | 13.78% | 1,060 | 706.48 | 31.36 |
| [下一批精确提示](../verification/evidence/rtx4070-laptop/tier14c-kv-exact.jsonl.gz) | [4,181 / 20,652](../verification/evidence/rtx4070-laptop/traffic-tier14c-kv-exact.json) | 20.25% | 1,178 | 714.43 | 31.92 |
| [投影前探测](../verification/evidence/rtx4070-laptop/tier14c-kv-overlap.jsonl.gz) | [11,335 / 20,648](../verification/evidence/rtx4070-laptop/traffic-tier14c-kv-overlap.json) | 54.90% | 1,310 | 709.52 | 29.53 |
| [增加预测](../verification/evidence/rtx4070-laptop/tier14c-kv-anticipate.jsonl.gz) | [10,409 / 20,647](../verification/evidence/rtx4070-laptop/traffic-tier14c-kv-anticipate.json) | 50.41% | 1,321 | 712.05 | 29.59 |
| [跨小间隙合并](../verification/evidence/rtx4070-laptop/tier14c-kv-gaps.jsonl.gz) | [11,397 / 20,649](../verification/evidence/rtx4070-laptop/traffic-tier14c-kv-gaps.json) | 55.19% | 3,150 | 710.61 | 30.10 |

重叠调度提升了就绪率，仍需支付额外探测和同步的成本。跨间隔合并将物理读取请求从 19,326 次减到 18,351 次，读取字节从 167,002,112 增加到 177,086,464。平衡取决于设备与请求形态，当前保留为实验选项。

另用诊断程序关闭投机，各生成 24 个 token。在[精确提示](../verification/evidence/rtx4070-laptop/state-state-tier14c-baseline-state-tier14c-kv-exact.json)、[重叠](../verification/evidence/rtx4070-laptop/state-state-tier14c-baseline-state-tier14c-kv-overlap.json)、[预测](../verification/evidence/rtx4070-laptop/state-state-tier14c-baseline-state-tier14c-kv-anticipate.json)和[间隙合并](../verification/evidence/rtx4070-laptop/state-state-tier14c-baseline-state-tier14c-kv-gaps.json)对照中，960 次路由、240 次原生稀疏选择、1,675,033,600 字节序列化 KV 与 66,173,960 字节原始末态均与原调度一致。这组短测只覆盖所选输入。

### 1M 窗口召回，FP16 KV 与 NVMe

[独立记录](../verification/evidence/rtx4070-laptop/tier14-recall-1m.jsonl.gz)在 1,048,576 的窗口中一次冷读 1,048,448 个 token，另外预留 128 个输出位置。三个校验码分别出现在输入的 5%、50% 和 95%。JSON 约束只规定字段，不含答案。模型自然结束，35 个输出 token 与下文 Q8_0 对照逐个相同，三个字段全部答对。[验收摘要](../verification/evidence/rtx4070-laptop/eval-tier14-recall-1m.json)仅确认单题记录有效，本次未使用 16K 速度门槛。

| 冷 Prefill | 单请求 Decode | 首末 token 间观测 | 首词延迟 | 复用 |
| ---: | ---: | ---: | ---: | ---: |
| 366.16 tok/s | 14.75 tok/s | 15.58 tok/s | 2,863.71 s | 0 |

[分层统计](../verification/evidence/rtx4070-laptop/traffic-tier14-recall-1m.json)覆盖整次进程。整层读取累计 768.56 GiB，960 次需求中 648 次提前完成。按块读取 301.24 MiB，3,349 个提示里 3,184 个准时，另 19 个仍需等待。提示准时率为 95.07%，占 43,242 个实际冷块请求的 **7.36%**。扣除温层复用的 4,829 个请求后，提前覆盖率为 8.29%。

[主机内存记录](../verification/evidence/rtx4070-laptop/ram-tier14-recall-1m.json)显示引擎触发 115 次映射回收，回收前报告的可用内存最低 653 MiB。以下[固定计划](../verification/workloads/rtx4070-1m-fp16.json)仅用于独占测试机复测。预算给温层 5,632 MiB，镜像峰值含正在写入的额外一组，达到 5,808 MiB。两种精度、两套放置方式的一道一致答案无法证明全程状态相同。

```powershell
.\MoE-Turbo.cmd stop
.\MoE-Turbo.cmd bench --plan verification\workloads\rtx4070-1m-fp16.json --tasks recall-object --lengths 1048448 --limit 128 --save-ids --name recall-fp16
```

### 1M 窗口召回，Q8_0 KV

[原始长程问答](../verification/evidence/rtx4070-laptop/recall-obj-1m-v12.jsonl.gz)在容量 1,048,576 的单请求实例上，新读 1,048,448 个词元，预留 128 个回答位置。模型自然生成 35 个词元后停止，未复用前缀。5%、50%、95% 三个位置的校验码全部正确，严格解析 JSON 对象通过。语法仅指定三个键和字符串类型，答案由模型填写。[任务构造和评分逻辑](../verification/workloads/recall.py)同时检查漏项、重复键和多余正文。

本轮为 Q8_0 KV、128 个固定 GPU 专家，关闭 NVMe 冷层和块预取。引擎预填充耗时 2,067.996 s，冷 Prefill 为 506.99 tok/s。Decode 为 10.74 tok/s，首末词元间观测为 11.12 tok/s，首词延迟 2,068.35 s。只有一题，不据此推断 FP16 KV 等价、其他长程任务的正确率或十轮速度。

```powershell
.venv\Scripts\python -m windows.launch bench --name recall-object-full `
  --context 1048576 --lengths 1048448 --tasks recall-object --limit 128 --save-ids `
  --threads 16 --draft dflash2 --draft-screen --window 8 --strategy forecast `
  --resident 128 --expert-swaps 0 --reserve-mib 1280 --host-floor-mib 6144 `
  --kv q8_0 --kv-blocks 2048 --kv-stage-above 0 --chunked-kv --no-kv-whole `
  --kv-read-rows 32768 --kv-ahead 0 --kv-warm-mib 0 --prefix-mib 0 `
  --ple-direct --pin-mib 0 --no-read-ahead --ple-prefetch --prompt-batch 1024 `
  --aggregate-tokens 16384 --aggregate-stages 3 --coalesce-staging `
  --cold-kernel all --cold-prefetch 3
```

### 完整位置边界

#### FP16 KV

[1,048,576 位置的冷前向记录](../verification/evidence/rtx4070-laptop/full-1m-fp16-15b.jsonl.gz)使用 15B、128 个固定 GPU 专家、32,768 行读取上限和 FP32 递推状态。容量、输入、新读三项均为 1,048,576，复用、生成和解码时长均为零。额外申请一个位置时被拒绝。引擎前向耗时 2,384.58 秒，439.73 tok/s，外部墙钟 2,384.74 秒。这一项只验满窗容量，长程生成与三处召回另测。

[引擎计数](../verification/evidence/rtx4070-laptop/full-1m-fp16-15b-traffic.json)中，540 次整层请求有 486 次提交预读，486 次都在需求时就绪。整层归档读 507,343,011,840 字节，稀疏块另读 7,102,464 字节，合计 472.51 GiB。单独发出的 40 条稀疏提示没有被消费。不能将整层预读的就绪比例解释为所有 KV 请求的命中率。

64 次采样中，显存使用最高 7,527 MiB，GPU 温度最高 55.18 °C。系统可用内存在 804,414 位置降至 396 MiB，共有 19 次低于 1 GiB。该内存配置仅用于边界复测。新建记录时更换名称。

```powershell
.\MoE-Turbo.cmd fill --plan verification\workloads\rtx4070-1m-fp16.json `
  --name full-1m-fp16-recheck --kv-warm-mib 3520 --kv-prefill-mib 3456 --kv-reuse-mib 64
```

#### Q8_0 KV

**1,048,576 个位置已完成一次冷前向。** [原始边界记录](../verification/evidence/rtx4070-laptop/full-1m-q8-v8b.jsonl.gz)使用 Heretic-v3 UD-Q4_K_XL、Q8_0 KV、FP32 递推状态、256 个固定 GPU 专家和 32,768 行读取上限。整窗位置逐个计算，输入、已读和容量都是 1,048,576，前缀复用和输出均为零。多申请一个输出位置被拒绝。引擎计时 1,609.146 s，墙钟 1,609.307 s，冷前向 651.63 tok/s。

这轮关闭磁盘 KV 和块预读，保留全部位置。64 个进度样本中显存最高 7,639 MiB，系统可用内存最低 256 MiB。系统反复回收映射页，桌面程序共存的余量很小。容量、答案质量和速度分别验收。整窗输入没有可用的输出位置，因此该结果不能用来证明 1M 召回正确、Q8_0 无损或单请求 Decode 达标。

复测使用如下命令。为避免覆盖旧记录，每次需要使用新名称。

```powershell
.venv\Scripts\python -m windows.launch fill --name full-1m-new-run `
  --context 1048576 --threads 16 --prompt-batch 1024 --prefix-mib 0 `
  --kv q8_0 --chunked-kv --kv-blocks 2048 --kv-stage-above 0 `
  --kv-warm-mib 0 --kv-ahead 0 --kv-read-rows 32768 --no-kv-whole `
  --reserve-mib 1280 --host-floor-mib 6144 --expert-swaps 0 --resident 256 `
  --draft dflash2 --draft-screen --window 8 --strategy forecast `
  --ple-direct --pin-mib 0 --no-read-ahead --ple-prefetch `
  --aggregate-tokens 16384 --aggregate-stages 3 --coalesce-staging `
  --cold-kernel all --cold-prefetch 3
```

[131,072 位置 Q8_0 冷前向](../verification/evidence/rtx4070-laptop/full-128k-q8-v8b.jsonl.gz)读满上下文，复用和生成均为零，耗时 131.80 s，994.47 tok/s，多申请一个位置被拒绝。[独立 32K 结构化召回](../verification/evidence/rtx4070-laptop/recall-obj-32k-v8b.jsonl.gz)读取 32,640 个新位置，生成 35 个词元，位于 5%、50%、95% 的三项标记准确，JSON 对象与期望一致。语法只约束键和字符串类型，不提供验证值。

固定驻留、关闭投机，每组使用相同的 19,456 个输入词元和 8 个输出词元。每一对都核对相同的 320 次单行路由和 80 次稀疏选块事件，并比较 GDN、卷积、索引尾部、PLE、KV 和完整状态字节。每次原生读取上限设为 8,192 行，输入按顺序完整处理。

| 同精度对照 | 提示块数 | 提前到位 | 读盘需求中的提前覆盖 | 镜像峰值 | 核对结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| [FP16 计数](../verification/evidence/rtx4070-laptop/traffic-fp16-ahead-03.json) | 7,859 | 7,569 | 36.25% | 480 MiB | [冷热一致](../verification/evidence/rtx4070-laptop/state-fp16-room-03-fp16-ahead-03.json) |
| [Q8_0 计数](../verification/evidence/rtx4070-laptop/traffic-q8-ahead-03.json) | 7,635 | 7,309 | 35.01% | 255 MiB | [冷热一致](../verification/evidence/rtx4070-laptop/state-q8-room-03-q8-ahead-03.json) |

提前覆盖的分母为冷块请求总数减去主机复用命中。已提交但仍需等待的提示单独统计为 `late_hint_joins`。镜像峰值计入备用序列、当前写入和环形缓存保护区，另有暂存区。温层参数是保留目标，不能作为总锁页内存上限。改变预留窗口前后的 [FP16](../verification/evidence/rtx4070-laptop/state-fp16-room-02-fp16-room-03.json) 与 [Q8_0](../verification/evidence/rtx4070-laptop/state-q8-room-02-q8-room-03.json) 对照也分别相同。

[32,768 位置 FP16 满窗前向](../verification/evidence/rtx4070-laptop/full-32k-v7.jsonl.gz)使用 192 MiB 温层目标，重新读取全部输入，复用和生成均为零，处理速度 467.11 tok/s。多申请一个输出位置被拒绝。[整次运行的计数](../verification/evidence/rtx4070-laptop/traffic-full-32k-v7.json)包含约 8.74 GB 设备读盘请求，说明小温层导致大量重读。完整输入、严格召回与解码速度分别验收。

- [接近满窗的独立召回](../verification/evidence/rtx4070-laptop/long-archive.jsonl.gz)读取 1,048,448 个新位置，实际生成 33 个词元，Prefill 480.53 tok/s，Decode 9.63 tok/s。5%、50%、95% 的三条标记都在答案中。额外 Markdown 围栏使严格 JSON 校验失败。还差 95 个位置才到 1,048,576，不能记为满窗通过。
- [首次 1,048,576 位置冷前向失败记录](../verification/evidence/rtx4070-laptop/full-1m-q8-v7-failed.jsonl.gz)启用 Q8_0 KV、每次最多预留 65,536 行、640 MiB 显存余量，不启用磁盘温层。最后一个进度点为 851,968，随后引擎返回 `expert staging: out of memory`。此处是观察到错误的阶段，单凭这条信息无法辨别异步 CUDA 失败的最初来源。部分运行不计为完整上下文成绩。
- 独立的 24,576 输入、96 输出测试中，[锁页内存充足](../verification/evidence/rtx4070-laptop/warm-q8.jsonl.gz)、[85 MiB 温层按需读盘](../verification/evidence/rtx4070-laptop/cold-demand.jsonl.gz)、[85 MiB 温层带提示](../verification/evidence/rtx4070-laptop/cold-hints.jsonl.gz)输出摘要相同。三者 Decode 分别为 63.05、44.93、43.61 tok/s。第三组的预取没有带来端到端收益。提示被使用不等于在需求发生前已经就绪。

### 整层 KV 提前读取

固定 1,408 个专家，关闭投机，输入 30,720 个新词元，生成 32 个词元。每项预热一次、正式测量一次。打开连续层预读时，前缀暂存预算为 128 MiB。对照继续使用原有稀疏块预读与复用。在相同精度内，两次运行的输出摘要和专家访问统计一致。

| 运行记录 | 冷 Prefill | Decode | 首末词元间 | 冷层读取字节，含预热 |
| --- | ---: | ---: | ---: | ---: |
| [FP16 按块](../verification/evidence/rtx4070-laptop/layers11-f16-direct.jsonl.gz) | 546.19 | 34.27 | 33.21 | [12,062,695,424](../verification/evidence/rtx4070-laptop/traffic-layers11-f16-direct.json) |
| [FP16 连续层](../verification/evidence/rtx4070-laptop/layers11-f16-read.jsonl.gz) | 817.11 | 34.36 | 33.29 | [1,146,249,216](../verification/evidence/rtx4070-laptop/traffic-layers11-f16-read.json) |
| [Q8_0 按块](../verification/evidence/rtx4070-laptop/layers11-q8-direct.jsonl.gz) | 809.50 | 36.90 | 35.75 | [1,104,457,728](../verification/evidence/rtx4070-laptop/traffic-layers11-q8-direct.json) |
| [Q8_0 连续层](../verification/evidence/rtx4070-laptop/layers11-q8-read.jsonl.gz) | 948.42 | 36.91 | 35.76 | [659,742,720](../verification/evidence/rtx4070-laptop/traffic-layers11-q8-read.json) |

两种精度各发起 36 次跨层读取，均提前完成，占全部 40 次层请求的 90%。总读取字节是引擎生命周期内的 `kv_layers.bytes + kv_cold.io_bytes`。FP16 冷层读取减少 90.50%，Q8_0 减少 40.27%。该计数不含其他模型权重、保存快照和操作系统的磁盘活动。这轮只测分层读盘，不能单独证明计算完全一致。

19,456 输入与 8 输出的诊断中，连续前缀分别读取了 [160 MiB FP16](../verification/evidence/rtx4070-laptop/traffic-f16scan11-d.json) 与 [85 MiB Q8_0](../verification/evidence/rtx4070-laptop/traffic-q8scan11-b.json)。每组请求 10 层，第一层按需读取，后续 9 层预读均在请求前完成。按已发预读算为 9/9，按全部请求算为 9/10。另有零散冷块读取，不能合并为全局命中率。

**FP16 同精度验收仍未通过。** [首次对照](../verification/evidence/rtx4070-laptop/state-f16scan11-a-f16scan11-b.json)的输出摘要相同，状态与事件却出现差异。首个 KV 不同字节在偏移 28,890,112，对应第 23 层、位置 1,077 的键向量，层和位置都从 0 计。最早的 GDN 状态差异在第 20 层。磁盘层在此位置尚未启用。使用相同计划的 [第一次复测](../verification/evidence/rtx4070-laptop/state-f16scan11-a-f16scan11-d.json)、[第二次复测](../verification/evidence/rtx4070-laptop/state-f16scan11-a-f16scan11-g.json)和[第三次复测](../verification/evidence/rtx4070-laptop/state-f16scan11-a-f16scan11-i.json)一致，根因仍待定位。[Q8_0 对照](../verification/evidence/rtx4070-laptop/state-q8scan11-a-q8scan11-b.json)通过，仅代表这一组同精度核对。

[八次独立进程复测](../verification/evidence/rtx4070-laptop/state-series-f16repeat12.json)继续使用 19,456 输入和 8 输出。以原始 4,096 MiB 温层记录为基准，改为 192 MiB 温层、128 MiB 连续预读、24 MiB 复用预算及 128 块预取。八次的词元、路由、选块与全部状态均匹配。复测程序与最初对照程序的二进制摘要不同，保留首次失败记录。

## API、工具和前缀

[FP16 服务配置](../verification/evidence/rtx4070-laptop/service-fp16.json)使用 32,768 位置、768 MiB 会话缓存、单实例。以下两次运行与 32K 满窗测试使用相同的原生程序，测试经官方 SDK 和回环 HTTP 完成。

- [工具与取消](../verification/evidence/rtx4070-laptop/agent-live-01.jsonl)共 12 项通过、0 项失败、3 项不适用。Chat、Responses、Messages、GenerateContent、Interactions 均完成两轮工具请求及结果回传。关闭输出流后，五条路径在 62–125 ms 内观测到实例空闲，并通过同一实例上的新请求。Responses 和 Interactions 另测了资源取消状态。
- [流式与长前缀](../verification/evidence/rtx4070-laptop/api5.jsonl)的 34 条记录均通过，其中含 16 条基本检查、3 个首轮、12 个后续回合和 3 条汇总。三组都使用同一个源码样本。每组后续四轮共 69,322 个输入词元，命中 69,206 个，复用率 99.83%。首个有效词元的延迟中位数分别为 OpenAI Chat 188.76 ms、Anthropic Messages 186.60 ms、Gemini GenerateContent 173.54 ms。该负载以较长的稳定前缀和很短的增量为主，不能外推到任意对话。
- [官方 SDK 首轮实机记录](../verification/evidence/rtx4070-laptop/sdk-smoke.jsonl)含 16 项冒烟测试。所覆盖的生成、流式、工具与媒体样例均通过。图片复播缓存命中 87/88，单次耗时从 2,406 ms 降至 204 ms。它不代表多轮 Agent 的平均命中率。

### 真实源码任务的 PLE 计划边界

[直读组](../verification/evidence/rtx4070-laptop/real15b-grid.jsonl.gz)和[映射预热组](../verification/evidence/rtx4070-laptop/real15b-ple.jsonl.gz)都完成了相同四道源码题，答案检查为 4/4。两份计划的 PLE 读取方式、聚合窗口和就绪阶段不同，不能作为只改变一个变量的速度对照。直读组四题平均 Prefill 804.31、Decode 100.86 tok/s。映射预热组四题平均 Prefill 2,595.05、Decode 93.31 tok/s。两组都未复用前缀，生成序列也不同。该记录保留为真实负载能力证据，不用于宣布 PLE 提速。

并行 PLE 行读取器已加入独立逐字节夹具。它覆盖 72、90、160 字节行宽、非整页偏移、乱序回收、重复页、短读、失败回退和多路缓存。ASan、UBSan、TSan 与 CMake 夹具均通过。Windows 真机仍需要用新的 ple-readers-2、ple-readers-4、ple-readers-8 计划做 A/B，默认保持关闭。
- [两个视觉程序的投影对照](../verification/evidence/rtx4070-laptop/vision-readers.json)覆盖图片、重复图片与正反时序视频，逐文件摘要一致，两个视频方向可区分。

## 复算

在项目根目录运行。第一个命令会报告当前 Decode 未达标，并返回退出码 1。第二个命令只核对冷专家算子的小样本差异。

```powershell
$e = "verification/evidence/rtx4070-laptop"
.venv\Scripts\python -m verification.acceptance evaluate "$e/balanced-fp16.jsonl.gz" --min-warmup 1 --min-repeats 2 --min-prefill-tps 3000 --min-decode-tps 150 --target-input-length 16384
.venv\Scripts\python -m verification.acceptance compare --baseline "$e/cpu-base.jsonl.gz" --candidate "$e/cpu-simd.jsonl.gz" --min-warmup 1 --min-repeats 1
```
