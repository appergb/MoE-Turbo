# 多位置 Teacher-Forcing Continuation 质量对照规范

完整对照来自 Windows 测试机上的固定续写，见[实测记录](RESULTS.md#四组固定续写的逐位置对照)。样本是公开的项目测试输入，报告不包含用户会话。离线单测的合成分布与真实模型输出分开保存。

## 1. 背景与误差归因分离

现有 `verification/reference/capture.py` 仅在 5 个短提示的最后一个提示位置抓取单行全词表 logits，适合作为首词快速回归，但无法暴露连续生成过程中的误差累积、代码语法/中文语义/多步逻辑/结构化工具参数续写上的分布漂移，以及真实下一词元负对数似然（NLL）退化。

本切片（`verification/reference/continuations/`）在不改动原有捕获与验收行为的前提下，提供多位置 teacher-forcing 续写对照能力，通过 `--compare KIND:REFERENCE:CANDIDATE` 严格分离五类归因：

| `KIND` | 隔离对象 | 合法配对要求 | 典型对照 |
| --- | --- | --- | --- |
| `model_difference` | 社区微调/去审查相对官方的权重差异 | 同 `precision`/`compute_dtype`/`kv_dtype`/`backend`，不同 `model_family`/`weights_sha256` | `official_bf16` → `heretic_bf16` |
| `precision_conversion` | 同权重精度转换误差（如 BF16 → FP16） | 同 `model_family`/`weights_sha256`/`backend`，不同 `precision`/`compute_dtype` | `official_bf16` → `official_fp16`；`heretic_bf16` → `heretic_fp16` |
| `quantization` | 同模型族下的权重/KV 量化误差 | 同 `model_family`（如均为 `heretic`）；跨后端时会主动提示混合了内核差异 | `heretic_bf16` → `candidate`（Heretic UD-Q4_K_XL / Q4_K_Pure） |
| `engine` | 同量化权重、同 KV 精度下的引擎/算子实现差异 | 同 `model_family`/`weights_sha256`/`precision`/`kv_dtype` | `llama-cuda` → `candidate`（同 GGUF、同 `--kv`） |
| `combined` | 端到端累计偏差 | 显式列出全部差异维度，不冒充单因素隔离 | `official_bf16` → `candidate` |

---

## 2. 冻结的四领域续写套件（`qwen4-35b-a3b-continuations-v1`）

套件冻结于 `verification/reference/continuations/suite.json`（`suite_sha256 = 308d120fa00c16cf5d7d2773da65827d1669c6a97cb7c80713fab3059eea56fe`），通过应用唯一组装根 `windows.launch.composition.Application.codec()` 使用官方已校验的 `Qwen4Codec`（`encoding_qwen4.py` + `tiktoken.model`，`vocab_size = 248320`，`reasoning_effort = "off"`）渲染并校验：

- **严格模板对齐**：每个样本由 `Qwen4ChatEncoder.render_tokens_and_labels(..., reasoning_effort="off", add_generation_prompt=False)` 渲染，验证非可训练前缀与 `codec.render(..., effort="off")` 逐词元一致，可训练续写以 `<|im_end|>`（`248046`）收尾，且可被 `codec.parse(...)` 无损解析回结构化内容/工具调用。
- **Teacher-Forcing 位置对齐**：记提示序列为 `prompt_ids`（长度 $P$），标准正确续写为 `target_ids`（长度 $K \in [24, 128]$），完整序列为 `full_ids = prompt_ids + target_ids`，送入模型前向的输入为 `input_ids = full_ids[:-1]`（长度 $L = P + K - 1$）：
  - 计分起始位置 `eval_from = P - 1`，计分位置数 `eval_count = K`，计分位置为 `[P - 1, P, ..., P + K - 2]`（即 `input_ids` 的最后 $K$ 个尾部位置）。
  - 位置 `pos = eval_from + i` 处模型已看到精确因果前缀 `input_ids[:pos + 1]`，其全词表 logits 预测真实下一词元 `target_ids[i]`。
  - 当 `i = 0` 时，前缀恰为 `prompt_ids`（与既有单位置提示捕获位置一致）。

| `sample_id` | 领域 | 正确性基准 | `eval_from` | 计分位置 `K` | 输入长度 `L` | 单变体 raw `.f32` 体积 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `code_merge_intervals` | `code` | Python 闭区间合并函数（AST 源码比对 + 边界/非变异单测校验） | 71 | 88 | 159 | 87,408,640 B (~83.4 MiB) |
| `logic_schedule_deduction` | `logic` | 四槽位约束演绎（全排列穷举验证唯一解 `1=A, 2=B, 3=D, 4=C`） | 119 | 118 | 237 | 117,207,040 B (~111.8 MiB) |
| `tool_rollout_plan` | `tool` | Qwen4 `<tool_call>` 嵌套对象/枚举/浮点/布尔/数组参数（`codec.parse` + JSON Schema 校验） | 394 | 110 | 504 | 109,260,800 B (~104.2 MiB) |
| `zh_cache_consistency` | `zh` | 16-token 页对齐 KV 缓存复用与因果失效三点中文计算结论 | 124 | 109 | 233 | 108,267,520 B (~103.3 MiB) |
| **合计** | 4 领域 | 4 项独立可验正确性续写 | — | **425** | — | **~402.6 MiB / 变体** |

---

## 3. 架构、低开销存储与防错设计

本切片按垂直切片 + 整洁架构（Ports & Adapters）组织于 `verification/reference/continuations/`：

- `domain/`：纯标准库领域层（`models.py`、`ports.py`、`metrics.py`、`provenance.py`、`verifier.py`），零文件/子进程/框架依赖，复用 `verification.reference.logits`、`verification.reference.streams` 与 `verification.reference.cli` 的校验、覆盖率和判定逻辑。
- `cases/`：冻结套件定义、正确性自检与 `.ids`/`inputs.jsonl`/`expected.txt` 物化服务。
- `adapters/`：`raw_store.py`（流式原始 float32 存储）、`jsonl_store.py`（只读兼容既有 `verification.reference` JSONL，复用 `validate_logits_record`）、`codec_adapter.py`、`backends.py`、`presenter.py`。
- `capture/`：只依赖抽象端口的捕获编排服务，支持 `--only`、断点 `--resume`（强制来源一致校验）和原子替换。
- `composition.py`：切片单一组装根，通过应用唯一组装根 `windows.launch.composition.Application` 完成编码器与 GGUF 权重校验/执行器构建，并复用 `verification.reference.prepare.verified` 与 `verification.reference.transformers_cpu.FrozenReference`。

### 避免落盘冗余、多 GB 常驻与“误把末行当全部位置”

1. **Transformers CPU（Windows 32 GB）单次前向多尾部读取**：
   - `verification/reference/transformers_cpu.py` 的 `FrozenReference.run(ids, logits_to_keep=1)` 做了最小向后兼容扩展：默认 `logits_to_keep=1` 与原行为完全一致；捕获续写时传入 `logits_to_keep=case.eval_count`，在原有模型原生前向与按层懒挂载机制下，单次前向只投影最后 $K$ 个位置的 `lm_head`，校验精确输出形状 `(1, K, vocab_size)` 与有限性后直接写出小端 float32 原始文件（每任务仅 ~100 MiB，4 个任务只需 4 次前向）。
2. **`poly_logits_dump`（CUDA）原始二进制直接落盘**：
   - 参考 `.work/polystrata/engine/src/poly/logits_dump.cpp`，若仅传 `--format raw` 且未指定 `--eval-from` / `--eval-count` / `--chunk-size`，程序会进入 `legacy_raw` 模式而只写最后 1 行。
   - `PolyLogitsDumpBackend` 强制显式传入 `--format raw --out <sample>.tmp.f32 --vocab <V> --eval-from <P-1> --eval-count <K> --chunk-size <C> --tail-skip 0 --defer-rank off`，清理继承的 `STRATA_*`/`MOE_TURBO_*` 并固定参考环境变量（`STRATA_FREEZE_EXPERTS=1`、`STRATA_POLY_MIRROR=0`、`STRATA_POLY_IDX_POOL_FP16=0`、`STRATA_POLY_CUDA_GDN_STATE_BF16=0`）。
   - 直接落盘为 `<variant_dir>/logits/<sample_id>.f32` + `<variant_dir>/manifest.json`，不复制 base64 JSONL 副本。
3. **严格字节数、位置、词表、哈希与完整性核验**：
   - 写入和读取均校验 `byte_size == eval_count * vocab_size * 4`；若 `eval_count > 1` 而文件仅 `vocab_size * 4` 字节，显式报错拦截（防止误把单行末位当作多位置）。
   - 比较引擎逐行流式读取（每变体每次仅驻留 1 行约 `0.95 MiB`），单趟同步校验 `raw_sha256`、逐元素有限性、`positions` 连续性、`vocab_size`/`vocab_sha256`、每位置前缀 `input_sha256`、整段 `sequence_sha256`、`target_token_ids` 与冻结套件覆盖率，杜绝多 GB 常驻。

---

## 4. 输出指标、可靠来源与不可比警告

每项对照均输出总体与分任务（`by_task`）指标：

- **全词表 KL**：稳定最大值平移 float64 计算 $\mathrm{KL}(p_{\text{ref}} \| p_{\text{cand}})$，报告 `mean`、`max` 及超限位置数（与 `verification.reference.logits.compare_full_logits` 数值一致）。
- **Top-1 一致率**：`matches`、`total`、`rate`（并列取最小词表 ID）及 `first_top1_divergence`。
- **RMSE**：同时报告原始全词表 logits `rmse`（逐位置均值 `mean`、全矩阵 `global_rms`、`max`）与平移不变的 `logprob_rmse`，以及 `max_abs_logit_diff`、`max_abs_logprob_diff`。
- **下一真实 token NLL 变化（`next_token_nll`）**：对每个计分位置的真实续写目标 $y$ 计算 $\mathrm{NLL}_{\text{ref}} = -\log p_{\text{ref}}(y)$、$\mathrm{NLL}_{\text{cand}} = -\log p_{\text{cand}}(y)$ 与有符号变化 $\Delta \mathrm{NLL} = \mathrm{NLL}_{\text{cand}} - \mathrm{NLL}_{\text{ref}}$（正值表示候选在真实续写词元上损失上升/概率下降），报告 `ref_mean`、`cand_mean`、`mean_delta_nll`、`mean_abs_delta_nll`、`max_positive_delta_nll`、`max_negative_delta_nll`、`ref_perplexity`、`cand_perplexity`、`perplexity_ratio` 及两侧 `target_top1_rate`。
- **数值差异最大位置（`max_divergence_positions`）**：分别定位 `by_kl`、`by_rmse`、`by_max_abs_logit_diff`（含最差词表 ID 与两侧 logit 值）、`by_max_abs_logprob_diff`、`by_abs_delta_nll` 与 `by_positive_delta_nll` 的精确 `(sample_id, domain, position, step_index, target_token_id)` 坐标。
- **可靠来源（`provenance`）**：记录 `model_family`、`repo`、`revision`、`weights_group`、`weights_sha256`、`weight_files`、`precision`、`compute_dtype`、`kv_dtype`、`backend`、`capture_mode`、`executable_sha256`、`suite_id`、`suite_sha256`、`encoder_sha256`、`template_encoder_sha256`、`vocab_size`、`vocab_sha256`、`reasoning_effort`、`runtime_flags`、`provenance_verified`、`synthetic`。
- **不可比警告（`incomparability_warnings`）**：自动识别并报告来源缺失（`missing_provenance`）、未验签（`unverified_provenance`）、合成夹具（`synthetic_fixture_data`）、套件或模板/词表不一致、归因混杂（如将官方 BF16 与 Heretic GGUF 误标为 `quantization`、将不同模型族误标为 `precision_conversion`、将不同权重或 KV 误标为 `engine`）、跨后端归因提示（`cross_backend_quantization_attribution`）、捕获模式差异（`capture_mode_difference`）、非参考运行标志（`non_reference_runtime_flags`）、单位置提示数据（`single_position_only`）以及缺少真实目标词元（`missing_targets_no_nll`）。传入 `--strict-comparability` 时，任意 `severity=error` 的不可比警告都会阻止通过。

退出码与 `verification.reference` 保持一致：`0` = `pass`，`1` = `fail`（超过配置阈值或严格不可比失败），`2` = `incomplete`（缺失/损坏/字节不符/哈希不符/截断/未覆盖/配置错误）。默认阈值为严格零容差；评估精度转换或量化变体时须显式传入预先冻结的容差。

---

## 5. 调用方法

### 5.1 校验与物化冻结套件（本机或 Windows）

```bash
# 校验 suite.json 完整性、4 项参考续写正确性以及与 .runtime/model/encoder 逐词元一致
.venv/bin/python -m verification.reference.continuations verify-suite

# 物化 .ids / inputs.jsonl / expected.txt / suite.json 到 .runtime/reference/continuations/cases
.venv/bin/python -m verification.reference.continuations prepare
```

### 5.2 Windows 实机捕获各变体

前提：已按既有流程通过 `python -m verification.reference.prepare official_bf16` / `heretic_bf16` 准备并校验参考 BF16 safetensors 分片，且 `.runtime/model/` 下的编码器与 GGUF 权重以及 `build/native/poly_logits_dump.exe` 已就绪。

```powershell
# 1) 官方 BF16 与官方 FP16（Transformers CPU 32GB 按层懒挂载，单次前向读尾部 K 位置）
.venv\Scripts\python.exe -m verification.reference.continuations capture official_bf16 --threads 8 --verify-codec
.venv\Scripts\python.exe -m verification.reference.continuations capture official_fp16 --threads 8

# 2) Heretic-v3 BF16 与 Heretic-v3 FP16
.venv\Scripts\python.exe -m verification.reference.continuations capture heretic_bf16 --threads 8
.venv\Scripts\python.exe -m verification.reference.continuations capture heretic_fp16 --threads 8

# 3) 本地 PolyStrata CUDA 量化候选（默认 UD-Q4_K_XL, --kv q8_0；可按需切换 --kv fp16 或 --quantization q4-k-pure）
.venv\Scripts\python.exe -m verification.reference.continuations capture candidate `
  --quantization ud-q4-k-xl --kv q8_0 --chunk-size 128 `
  --out .runtime/reference/continuations/candidate-ud-q4-k-xl-q8_0

# 4) 可选：相同 GGUF / KV 的独立 llama-cuda 引擎对照，首段一次送入，随后逐词输入冻结的真实续写
.venv\Scripts\python.exe -m verification.reference.continuations capture llama-cuda `
  --quantization ud-q4-k-xl --kv q8_0 `
  --out .runtime/reference/continuations/llama-cuda-ud-q4-k-xl-q8_0
```

中断后可加 `--resume` 断点续跑（会强制核对来源一致与已落盘 `.f32` 字节和 SHA-256），或用 `--only code_merge_intervals` 仅跑单个任务。

### 5.3 离线流式多变体对照（任意具备 `.venv` 的机器）

```bash
.venv/bin/python -m verification.reference.continuations compare \
  --variant official_bf16=.runtime/reference/continuations/official_bf16 \
  --variant official_fp16=.runtime/reference/continuations/official_fp16 \
  --variant heretic_bf16=.runtime/reference/continuations/heretic_bf16 \
  --variant heretic_fp16=.runtime/reference/continuations/heretic_fp16 \
  --variant candidate=.runtime/reference/continuations/candidate-ud-q4-k-xl-q8_0 \
  --compare model_difference:official_bf16:heretic_bf16 \
  --compare precision_conversion:official_bf16:official_fp16 \
  --compare precision_conversion:heretic_bf16:heretic_fp16 \
  --compare quantization:heretic_bf16:candidate \
  --compare combined:official_bf16:candidate \
  --json-out reports/continuations-compare.json
```

> 示例保留默认严格门槛并在报告中列出失败项。可加 `--strict-comparability` 核对来源与归因。发布验收使用测试前已冻结的容差（`--max-kl`、`--max-mean-kl`、`--min-top1-agreement`、`--max-logprob-diff`、`--max-rmse`、`--max-mean-delta-nll`、`--max-abs-delta-nll`）。

也支持直接读取既有 `verification.reference` 的 JSONL 文件（如公开小案例）做一致性核对；无来源清单且仅含单位置时会自动附加 `missing_provenance`、`single_position_only`、`missing_targets_no_nll` 警告，且在启用 `--suite` 时拒绝以单位置代替多位置通过。

### 5.4 本地单测与静态检查

```bash
.venv/bin/python -m pytest verification/reference verification/acceptance -v
.venv/bin/ruff check verification/reference verification/acceptance
```

---

## 6. 已验证范围

Windows 测试机上已用四份 CPU 参考、UD 的两种 KV 表示、Q4_K_Pure 对照和 llama.cpp CUDA 采集 425 个位置。每行含 248,320 个词元的全词表分数。原始浮点数组只保存在本地。压缩或移动数据时，先校验元数据、字节数和逐文件摘要。

- Transformers 使用官方或 Heretic 权重，分别以 BF16 和从 BF16 转换的 FP16 计算。对比官方与 Heretic 时应保持计算精度一致。转换后的 FP16 有独立误差。
- PolyStrata CUDA 用固定放置和至多 128 行的预填充分批。llama.cpp CUDA 先处理一次冷前缀，再按顺序增量送入已知词元。归约顺序可能不同，跨模式报告保留 `capture_mode_difference`。
- 这套测试比较固定历史下下一步的分布，能定位偏差来源。它不能单独验证自由生成质量、长程回忆、投机回滚或工具执行。当前没有足够证据给出能力等价的结论。
