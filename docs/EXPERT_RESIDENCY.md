# 专家驻留轨迹离线分析（`verification.experts.residency`）

> **诚实性声明**：本工具及测试套件**不包含任何真实硬件实测推理速度（tok/s）或端到端延迟结论**。单元测试仅使用合成 `MTHOT` 轨迹验证解析、因果重放、与 C++ 语义一致性及性能；所有重放与预测结果均显式标注为反事实模型估算（`is_counterfactual: true`），与真实观测统计（`is_counterfactual: false`）严格隔离。

---

## 1. 数据来源与真实 C++ 行为映射

`MTHOT` 轨迹由 `inference/experts/residency/history.hpp` 经 `upstream/patches/dispatch.patch` 挂入 `.work/polystrata/engine/src/poly/engine.cpp` 输出：

```text
MTHOT <layer*256+expert>,<occurrences>,<resident0or1> ...
```

### 真实 C++ 关键语义（对应 `history.hpp`、`runtime.hpp` 与 `engine.cpp`）

1. **输出范围与隐私边界**：
   - 仅当 `MOE_TURBO_TRACE_HOT=1`、模型为 40 层 × 256 专家且 `uses[idx] > 0` 时，按 `idx = layer * 256 + expert` 严格递增顺序打印到 `stderr`。
   - **绝不包含、读取或保存**提示文本、词元 ID、路由 logits 或权重。本工具按原始字节流扫描，仅提取 `MTHOT` 载荷，立即丢弃非 `MTHOT` 日志行与 `stderr` 前缀；任何损坏、截断、越界、重复、乱序或行中交错的 `MTHOT` 记录都会直接拒绝（退出码 `2`），且错误信息只报告行号与字段序号，不回显无关文本。
2. **同步与异步计数**
   - [dispatch.patch](../upstream/patches/dispatch.patch) 在 `Engine::follow()` 和 `Engine::finish_fold_use()` 的计数消费点应用相同的追踪与评分。异步路径消费过的计数会清空，同步路径不会重复记录。
   - 每行反映自上次读取以来累积的路由使用量，包括被目标模型拒绝的投机行。计算解码速度时只统计实际提交的词元。
3. **重复折扣与指数衰减**：
   - 计分增量（`history.hpp:29-31`）：
     $$\text{credit}(\text{occ}, d) = \begin{cases}\text{occ}, & \text{occ} < 2 \text{ 或 } d = 0 \\ 1 + (\text{occ} - 1)\cdot \frac{100 - d}{100}, & \text{其他}\end{cases}$$
     对应 `MOE_TURBO_DUPLICATE_DISCOUNT`（`0..100`）。
   - 衰减因子（`engine.cpp:17466`）：`recent_[i] *= exp2(-written / swap_half)`，默认 `kSwapHalf = 128`，由 `MOE_TURBO_HALF`（`1..4096`）覆盖。
4. **交换选择规则（两种 C++ 排序器）**：
   - `cpp-async`（默认，映射 `Engine::rank_swaps_fast`，`engine.cpp:13762-13875`）：
     - 按 `L.trade`（槽位字节尺寸类别）分池，每轮最多选 `min(n_free, trades)` 对 `(in, out)`，默认 `kSwapTrades = 64`，由 `MOE_TURBO_TRADES`（`1..64`）覆盖；反事实重放额外允许 `trades=0` 表示填满后冻结的静态缓存基线（C++ 中静态驻留对应 `--expert-swaps 0`）。
     - **Phase 1（`cand`）**：非驻留且非在途专家 `recent >= 2.0`（`kSwapMin`），按 `(recent DESC, idx ASC)`；驻留受害者按 `(recent ASC, idx ASC)`；跨池贪心取最大 `in.recent - out.recent`，准入门槛 `in.recent >= 2.0 * out.recent + 2.0`。
     - **Phase 2（`once`）**：若 Phase 1 未用满配额，最多再补 `min(rem, 16)` 对（`kOnceCap = 16`），候选满足 `1.0 <= in.recent < 2.0`，受害者满足 `out.recent < 0.5` 且 `in.recent >= out.recent + 1.0`。
   - `cpp-sync`（映射 `STRATA_POLY_ASYNC_SWAP=0` 同步回退路径，`engine.cpp:17628-17676`）：仅执行 Phase 1，无 Phase 2 `once` 通道。
5. **换入延迟（`--swap-latency`）**：
   - `inflight`（默认，映射 `Engine::run()`）：在边界 `r -> r+1` 发起交换 `(in, out)` 时，`out` 立即脱离驻留（第 `r+1` 轮即冷），`in` 标记在途 `coming=1`，直到第 `r+2` 轮前经 `settle_swaps()` 落地驻留。
   - `immediate`：理想化 0 轮换入（第 `r+1` 轮即驻留），用于对比换入延迟造成的在途未命中损失。

---

## 2. 四类子命令与 CLI 参数

统一入口：`python -m verification.experts.residency <subcommand> <log_path> [options]`（纯标准库，无新增依赖）。

### 通用参数（全部子命令支持）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `log_path` | 必填 | 日志路径，只解析 `MTHOT` 行 |
| `--range START:END` | 全段 | 0-based 左闭右开 `MTHOT` 轮次切片（如 `100:600`、`100:`、`:500`） |
| `--warmup N` | `0` | 所选切片前 `N` 轮仅用于显式预热，不计入评估统计 |
| `--expert-mib FLOAT` | `1.6875` | 估算逻辑访存/搬运字节所用的统一单专家体积（MiB，来自 `docs/architecture/INFERENCE.md` 4.5-bit 模型推算，**非实测硬件带宽**） |
| `--top-k K` | `8` | 推断每轮行数（`total_occ / (40 * top_k)`）所用的每词元激活专家数 |
| `--buckets N` | `4` | 评估区间连续分桶数量（用于观察成本与命中率随轮次变化） |
| `--max-line-bytes B` | `16777216` | 单行最大原始字节限制（16 MiB） |
| `--json-out FILE` | 无 | 写出严格 JSON 报告（`allow_nan=False`） |
| `--print-json` | 关 | 在标准输出打印完整 JSON 而非文本摘要 |

### 2.1 `observe` — 真实观测轨迹统计（非反事实）

统计真实日志的：
- **加权命中率**（`Σhit_occ / Σtotal_occ` 及逐轮均值/P50/P95/min）与去重命中率、批内重复因子；
- **不同冷专家数**（每轮去重冷专家与冷出现次数分布）；
- **按层最慢冷专家压力**（每轮 `max_l distinct_cold[l]`、层间不均衡比 `max/mean`、全 40 层明细与最重 5 层）；
- **估算逻辑访存/搬运成本及时间变化**：去重冷读下界（`distinct_cold * expert_mib`）、按次冷读上界（`cold_occ * expert_mib`）、基于重访观察到的驻留切换下界（`0->1` 晋升与 `1->0` 驱逐，显式标注仅为下界）、分桶曲线与 `late_minus_early` 变化；
- **轮次形状分段**（按连续 `(active_layers, total_occ)` 列出分段，便于识别暖机/预填与 decode 行并设定 `--range` / `--warmup`）。

```bash
.venv/bin/python -m verification.experts.residency observe path/to/engine.stderr.log --buckets 4
.venv/bin/python -m verification.experts.residency observe path/to/engine.stderr.log --range 120:620 --warmup 20 --json-out observe.json
```

### 2.2 `replay` — 严格因果预算受限反事实重放

先用过去状态（严格 `< r`）评判第 `r` 轮，再更新 `recent_` 与发起交换（绝不偷看未来）。

专有参数：
- `--scope {global,per-layer}`（默认 `global`）：`global` 对应全层同槽位尺寸共享单一池（`n_trade=1`）；`per-layer` 对应 40 层等预算隔离（`n_trade=40`）。
- `--budget N` 或 `--per-layer-budget K`（二选一必填）：显式指定预算槽位数（`per-layer` 时 `--budget` 须为 40 的倍数）。
- `--half-life N`（`1..4096`，默认 `128`）、`--duplicate-discount D`（`0..100`，默认 `0`）、`--trades T`（`0..64`，默认 `64`）。
- `--ranker {cpp-async,cpp-sync}`（默认 `cpp-async`）。
- `--init-mode {empty-fill,cpp-no-prior,warmup-observed}`（默认 `empty-fill`；`warmup-observed` 强制要求 `--warmup >= 1`，仅使用预热段观测状态，不偷看评估段）。
- `--swap-latency {inflight,immediate}`（默认 `inflight`）。
- `--decay-units {inferred-rows,round,fixed}`（默认 `inferred-rows`；`fixed` 时需 `--written-per-round FLOAT`）。

```bash
.venv/bin/python -m verification.experts.residency replay path/to/engine.stderr.log \
  --range 0:1000 --warmup 100 \
  --scope global --budget 1408 \
  --half-life 128 --duplicate-discount 50 --trades 32 \
  --ranker cpp-async --init-mode empty-fill --swap-latency inflight
```

### 2.3 `sweep` — 等预算多参数反事实扫描

在**严格相同的预算、范围、预热、初始模式、排序器与换入延迟**下扫描半衰期、重复折扣和每轮交换上限，相对等预算基线输出增量（默认基线为网格中的 C++ 默认点 `128 / 0 / 64`，或通过 `--baseline-half-life` / `--baseline-discount` / `--baseline-trades` 指定）。真实观测仅作为独立参考区列出，不与反事实结果做跨预算差值比较。

```bash
.venv/bin/python -m verification.experts.residency sweep path/to/engine.stderr.log \
  --range 0:1000 --warmup 100 \
  --scope global --budget 1408 \
  --half-lives 32,64,128,256,512 \
  --discounts 0,50,100 \
  --trades-list 0,8,16,32,64 \
  --sort-by weighted-hit-rate \
  --json-out sweep.json
```

### 2.4 `predict` — 基于过去预测下一轮（全部失误按需补齐）

在第 `r` 轮开始前仅依据 `< r` 历史输出预算受限预测集 $P_r$；第 `r` 轮路由绝不跳过任何专家，所有未命中目标 $Y_r \setminus P_r$ 全部计入按需补齐（`repaired_miss`），所有误预测 $P_r \setminus Y_r$ 全部计入浪费流量（`wasted_pred`），严格满足守恒：
- `hit_distinct + repaired_miss_distinct == target_distinct`
- `predicted_distinct + repaired_miss_distinct == target_distinct + wasted_pred_distinct`

专有参数：
- `--scope {per-layer,global}`（默认 `per-layer`），`--budget N` 或 `--per-layer-budget K`（必填）。
- `--target {all-used,cold-prefetch}`（默认 `all-used`；`cold-prefetch` 仅按 `< r` 历史最后观测驻留位过滤候选，不偷看第 `r` 轮驻留位，并将误预测拆分为 `wasted_unused` 与 `wasted_already_resident`）。
- `--predictors CSV`（默认 `recency-ewma,last-round,frequency,markov`）。
- `--half-life`、`--duplicate-discount`、`--decay-units`、`--written-per-round`。

```bash
.venv/bin/python -m verification.experts.residency predict path/to/engine.stderr.log \
  --range 0:1000 --warmup 100 \
  --scope per-layer --per-layer-budget 8 \
  --target all-used \
  --predictors recency-ewma,last-round,frequency,markov
```

---

## 3. 明确假设与限制

1. **无法从 `MTHOT` 直接获知真实容量、初始驻留与 `prior_` 档案**：`MTHOT` 只打印本轮被选中的专家，未使用的驻留专家完全不可见。因此 `observe` 中的单轮最大驻留数与晋升/驱逐次数都是**严格下界**；`replay`/`sweep` 必须由调用方显式指定 `--budget` 与 `--init-mode`。
2. **无法从 `MTHOT` 直接获知真实批次与阶段标签**：单 token decode、投机验证窗口、小批预填及暖机请求均输出同格式 `MTHOT` 行。请先用 `observe` 查看 `segments` 分段，再手动指定 `--range` 与 `--warmup`。
3. **混合量化槽位类别差异**：`--scope global` 假设 40 层 `slot_bytes` 相同（`n_trade=1`，如 `q4-k-pure`）；`--scope per-layer` 将 40 层拆为等预算独立池（`n_trade=40`）。`ud-q4-k-xl` 等混合量化权重在 C++ 中按 `slot_bytes` 归类，与二者均有近似差异。
4. **逻辑字节估算不等价于实测速度**：`MiB/round` 仅是统一单专家体积乘以去重冷专家数或交换数；主机内存冷读与 PCIe H2D 换入走不同总线，真实端到端耗时还受 CPU/GPU 重叠、OS 页缓存、自适应宿主内存限流、PCIe 队列延迟与内核调度影响。本工具**不输出任何 tok/s 或延迟预测**。
5. **数值精度与在途模型简化**：Python 重放采用 `float64`（C++ `recent_` 为 `float32`），`inflight` 采用确定性 1 轮落地模型（映射 `Engine::run()` 内的 `settle_swaps()`），未模拟 `step()` 批处理异步未完成时的动态在途变化。

---

## 4. 运行测试与静态检查

```bash
.venv/bin/python -m pytest verification/experts/residency -v
.venv/bin/ruff check verification/experts/residency
```
