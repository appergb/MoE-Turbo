# 离线质量验证切片

离线对比器使用 Python 标准库，读取同一输入的 JSONL 或流式参考样本，分别核对模型、精度转换、量化和引擎的差异。准备与采集入口依次为 `prepare` 和 `capture`。前者可按锁文件下载参考权重，后者在本机运行模型。[多位置续写对照](../../docs/CONTINUATIONS.md)另有独立的数据清单与比较流程。没有数据、数据不完整、记录报错、词表不一致或输入摘要不一致时，结论只能是 `incomplete` 或 `fail`，不会得到 `pass`。

## 对照类别

`--compare KIND:REFERENCE:CANDIDATE` 的 `KIND` 用于把误差归因分开记录：

| KIND | 用途 | 典型对照 |
| --- | --- | --- |
| `model_difference` | 社区权重相对官方的模型能力差异 | 官方 BF16 → Heretic-v3 BF16 |
| `precision_conversion` | 类型转换差异 | 官方 BF16 → 官方权重转 FP16 |
| `quantization` | 量化权重、索引或 KV 量化误差 | 同版 Heretic-v3 BF16 → 量化参考 |
| `engine` | 同精度下的算子、位置、路由、采样等实现误差 | 相同量化参考 → 候选路径 |
| `combined` | 端到端累计偏差 | 最终候选 → 官方 BF16 / FP16 |

## 通用约定

- 输入是 UTF-8 JSONL，每行一个 JSON 对象；空行忽略。每个变体文件内部必须按键严格递增排序，工具用流式归并连接多个变体，不会把整份文件读入内存。
- `status` 缺省为 `ok`；可为 `ok`/`success`/`completed`，或 `error`/`failed`，或 `uncovered`/`unverified`/`skipped`/`missing`/`unsupported` 等。`error` 字段非空也视为错误记录。错误、未覆盖、缺失、非法记录都会阻止通过。
- 所有 `*_sha256` 字段必须是 64 位十六进制字符串；`input_sha256` 用于确认各变体确实在相同输入上比较。
- `--expected FILE` 提供排序且唯一的期望样本/任务 ID（每行一个，忽略空行和 `#` 注释）。任意期望 ID 没出现在任何变体里，都会计为缺失并阻止通过；这是独立于“某个变体漏记录”的另一层保护。
- 退出码：`0` = `pass`，`1` = `fail`（阈值或严格一致性失败），`2` = `incomplete`（缺数据、未覆盖、错误或非法记录、配置错误）。`--json-out FILE` 写出完整 JSON 报告；`--print-json` 直接打印 JSON。
- `--max-record-bytes N` 限制单行大小（默认 64 MiB），流式读取逐行有界；超长行记为 `oversized_record` 并阻止通过。
- 默认阈值是严格的（`logits` 默认各项为 0 / Top-1 一致率 1）。对量化/引擎等允许误差的对照，必须在运行前显式传入预先冻结的容差；工具不会自动放宽或声称通过。

## 1. `logits`：全词表 logits 对照

每行是一个输入位置上的完整词表 logits，按键 `(sample_id, position, layer)` 递增排序；`layer` 缺省按 `-1` 处理，若提供则须为非负整数。参考与候选必须具有相同的 `vocab_size` 与 `vocab_sha256`，并且每一行的 logits 长度必须等于 `vocab_size`。

```json
{"sample_id":"code-0001","position":12,"layer":39,
 "input_sha256":"<64hex>","vocab_size":248320,"vocab_sha256":"<64hex>",
 "logits":{"encoding":"base64","dtype":"float32","data":"<full-vocab little-endian bytes>"}}
```

- `logits` 也可以是长度恰为 `vocab_size` 的 JSON 数字数组；或 base64 对象，`dtype` 支持 `float16`/`float32`/`float64`（小端序），`data` 解码后的字节数必须恰好为 `vocab_size * item_size`，可选 `count` 必须等于 `vocab_size`。
- 任何截断或 Top-k 表示都会被拒绝：出现 `top_k`/`topk`/`top_logits`/`logits_top_k`、`truncated: true`、`full_vocab: false`、未知编码、数量/字节数不足或非有限值，都会记为非法记录；绝不会把 Top-k 分布当作完整词表计算 KL。
- 计算 `KL(reference || candidate) = Σ p_ref · (log p_ref − log p_cand)`：对完整词表做带最大值平移的 log-sum-exp 归一化，再对全部词表项求和，避免溢出、下溢及截断误差；同时报告 Top-1（并列取最小词表 ID）、平均/最大 KL、最大绝对 logprob 差。
- 每类对照独立报告 `first_top1_divergence`（首个 Top-1 不同位置）与 `first_logprob_divergence`（首个 `max_abs_logprob_diff` 超过配置容差的位置），包含 `sample_id`、`position`、`layer` 及两侧 token、概率与 KL。
- 行级状态问题（`missing`/`error`/`uncovered`/`invalid`）计入该对照的 coverage 并阻止通过；空对照或没有可比位置同样不会通过。

示例：

```bash
.venv/bin/python -m verification.reference logits \
  --variant official_bf16=/data/logits_official.jsonl \
  --variant heretic_bf16=/data/logits_heretic.jsonl \
  --variant official_fp16=/data/logits_fp16.jsonl \
  --variant candidate=/data/logits_candidate.jsonl \
  --compare model_difference:official_bf16:heretic_bf16 \
  --compare precision_conversion:official_bf16:official_fp16 \
  --compare engine:official_fp16:candidate \
  --expected /data/expected_samples.txt \
  --max-kl 0 --max-mean-kl 0 --min-top1-agreement 1 --max-logprob-diff 0 \
  --json-out /tmp/logits-report.json
```

## 2. `tokens`：温度 0 贪心词元与严格状态

每行一个样本，按 `sample_id` 递增排序：

```json
{"sample_id":"tool-0001","input_sha256":"<64hex>","vocab_size":248320,
 "vocab_sha256":"<64hex>","temperature":0,"tokens":[248068,123,248069,456,248046],
 "finish_reason":"stop","states":{"kv":"<digest>","gdn":{"step":7},"router":[1,2,3]}}
```

- `temperature` 必须显式等于 `0`（缺失、非零、字符串、`do_sample: true` 都是非法记录）；`tokens` 必须是非空非负整数数组；`finish_reason` 可选，若两侧不一致按严格失败处理。
- 逐词元精确比较并定位首个差异（值不同、参考先结束或候选先结束）；任何差异都会使结论为 `fail`。
- `states` 可选；一旦任一侧提供，就要求两侧同时提供且按严格 JSON 语义完全相等（对象键顺序无关，列表顺序与数值类型敏感）。`--require-states` 强制每个配对样本都必须提供状态，否则计入 `missing_state` 并阻止通过。
- 两侧 `input_sha256`、`vocab_size`、`vocab_sha256` 必须一致，否则该配对记为非法覆盖而不是通过。

```bash
.venv/bin/python -m verification.reference tokens \
  --variant reference=/data/tokens_heretic.jsonl \
  --variant candidate=/data/tokens_candidate.jsonl \
  --compare engine:reference:candidate \
  --require-states \
  --expected /data/expected_samples.txt \
  --json-out /tmp/tokens-report.json
```

## 3. `states`：严格状态摘要对照

每行一个样本/位置/层的状态，按键 `(sample_id, position, layer)` 递增排序；`position` 与 `layer` 可省略（按 `-1` 排序）。

```json
{"sample_id":"longctx-0001","position":1024,"layer":17,"input_sha256":"<64hex>",
 "states":{"kv":"<raw-byte-digest>","gdn":"<fp32-state-digest>",
           "router":{"ids":[3,9,12],"weights":[0.4,0.35,0.25]},
           "qsa":{"blocks":[1,7,8]}}}
```

- `states` 必须是非空对象；值按 `sort_keys` 规范化 JSON 后严格比较。键集合不同、任意值不同都会记录首个差异并使结论为 `fail`。
- `--require-state NAME`（可重复）要求指定状态类别在两侧都存在；缺少时计入 `missing_state` 并阻止通过。
- `input_sha256` 不一致记为非法配对，不参与测量。

```bash
.venv/bin/python -m verification.reference states \
  --variant reference=/data/states_heretic.jsonl \
  --variant candidate=/data/states_candidate.jsonl \
  --compare engine:reference:candidate \
  --require-state kv --require-state gdn --require-state router --require-state qsa \
  --expected /data/expected_samples.txt \
  --json-out /tmp/states-report.json
```

## 4. `tasks`：分领域配对任务成功率

每行一个任务结果，按 `task_id` 递增排序：

```json
{"task_id":"code-0001","domain":"code","success":true}
```

- `success` 必须是 JSON 布尔值；`ok` 记录缺少 `domain` 或 `success` 为其他类型都记为非法；`input_sha256` 可选，但只在一侧出现或两侧不同都记为非法配对；同一 `task_id` 在两侧的 `domain` 不同也记为非法。`status` 为 `error`/`uncovered` 的记录不会计入成功，并阻止该对照通过。
- 报告 `overall` 与按 `domain` 分层的 `paired_tasks`、参考/候选成功率、`reference_minus_candidate_pp`（配对成功率下降，百分点）、`ci95_upper_pp`、不一致对数与是否过阈值。
- 置信上界使用 Bonferroni 同时单侧 95% 的 Clopper–Pearson 界：对“参考成功而候选失败”和“参考失败而候选成功”两个不一致比例各取单侧 97.5% 界后相减。该界对配对相关性稳健且保守；即使观测下降为 0，小样本也会得到有限的上界，因此不会被误判为“已证明不超过阈值”。
- 默认 `--max-degradation-pp 1.0`（对应验收建议的 1 个百分点），要求 `overall` 和每个出现过的 `domain` 的上界都不超过阈值；可按预冻结方案改为其他值（如工具任务 0.5）。

```bash
.venv/bin/python -m verification.reference tasks \
  --variant reference=/data/tasks_reference.jsonl \
  --variant candidate=/data/tasks_candidate.jsonl \
  --compare quantization:reference:candidate \
  --max-degradation-pp 1.0 \
  --expected /data/expected_tasks.txt \
  --json-out /tmp/tasks-report.json
```

## 内存与数据完整性

- 所有子命令逐行流式读取，内存与变体数 × 单条记录大小 + 当前词表数组成正比，不随文件行数增长；`--max-record-bytes` 限制单条记录，`--issue-limit` 限制诊断样例数量（精确计数仍保留）。
- 变体文件缺失、排序错误、重复键、损坏 JSON、空输入、没有可比样本、未覆盖记录、`error` 记录、非法字段、输入/词表指纹不一致、配置中未定义的对照都会体现在报告中；调用方应只把退出码 `0` 且 `"coverage": {"complete": true}`、`"verdict": "pass"` 的报告当作通过。
- 报告只是对提供数据的测量与门禁结果，不包含任何模型能力结论；没有提供真实参考数据时，测试只验证工具逻辑，不代表模型质量。

## 本地测试

```bash
.venv/bin/python -m pytest verification/reference
.venv/bin/ruff check verification/reference
```

测试包含：数值稳定 KL 与平移/极端值检验、完整词表与 Top-k 拒绝、输入/词表/状态/缺失/错误/期望清单保护、流式有界读取与排序检查、温度 0 与严格状态、分领域配对统计与置信界，以及基于本地官方编码器资料的 `Qwen4Codec` / `Asset` 示例和边界回归测试。测试使用合成样本与官方分词资料，不包含真实模型的性能或质量实测数据。
