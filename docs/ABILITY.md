# 真实工作负载能力验收指南（`verification.ability`）

> **说明**：本切片与配套单元测试**不包含任何真实 Windows GPU / 权重实测成绩**。本地 `pytest` 使用真实 `Qwen4Codec` 与真实仓库白名单源码验证语料、静态检查器、协议流转和 `verification.acceptance` 兼容性；涉及模型生成的单测全部采用显式标注 `synthetic=true` 的脚本化替身。Windows 端真实 Qwen4-35B-A3B Heretic-v3 运行由主流程在目标机上执行。

---

## 1. 定位与边界：与 `verification.reference`、`verification.acceptance` 的区分

| 切片 | 核心问题 | 典型对象 | 不可替代项 |
| --- | --- | --- | --- |
| `verification/reference` | 数值与严格一致性 | 官方 BF16 / Heretic BF16 / FP16 / 量化的全词表 logits KL、温度 0 贪心逐词元、KV/GDN/Router 状态摘要 | 不能用应用任务通过替代高精度 logits / 状态一致 |
| `verification/acceptance` | 速度与计量口径门禁 | 16K 冷前缀、1024 单请求 Decode、并发波次、回放复用率、确定性哈希与防隐性缓存命中 | 性能 JSONL 不代表模型答对真实任务 |
| **`verification/ability`**（本切片） | **真实应用工作负载能力验收** | 多轮代码修改、16k 真实仓库跨文件理解、中文逻辑推理、严格多参数工具调用与原生工具结果续写、重复与退化检测 | 能力通过不等于达到 3,000 / 150 tok/s 速度起步线 |

本切片在输出结构上**严格区分能力与速度**：
- 能力结论（`verdict`: `pass` / `fail` / `incomplete`，退出码 `0` / `1` / `2`）**仅由任务正确性、静态代码契约、工具 Schema 与续写正确性、以及防复读检查决定**；快但答错或复读必判 `fail`。
- 任务内附带的 `timing_non_gate` 显式标注 `"is_speed_gate": false`。
- `bench-corpus` 子命令将 4 个 16k 真实源码固定语料任务通过既有 `verification.workloads.run.timed()` 包装输出为 **100% 兼容 `verification.acceptance` 的标准 benchmark JSONL**，同时单独写出能力结论 JSON；速度门禁仍交由 `python -m verification.acceptance evaluate` 独立裁决。

---

## 2. 架构与复用约束

- **单一组装根**：本切片**不新建第二个组装根**，不直接实例化 `PolyStrata`、`Llama`、`LocalModel`、`Formats`、`Reader`、`Meters` 或 `ToolArguments`。
  - `run` 模式经由参数注入调用现有 `windows.launch.composition.Application.local()`，并用既有 `moe_turbo.model.Model` / `moe_turbo.chat.Chat` 驱动多轮对话与原生工具结果续写。
  - `bench-corpus` 模式经由 `Application.executor()`、`Application.codec()`、`Application.asset_digests()`、`Application.executable_digest()`，并直接调用 `verification.workloads.run.timed()`、`token_digest()`、`summarize()`。
- **绝不在主机直接执行模型生成代码**：多轮代码修改任务的评分全部在 `verification/ability/domain/static_verify.py` 内通过纯 `ast.parse` 语法树与结构检查完成，禁止且不调用 `exec`/`eval`/子进程执行模型代码，并静态拒绝模型代码中的 `eval`/`exec`/`compile`/`__import__`/`subprocess`/`ctypes`/`os.system` 等危险构造。
- **严格源码白名单与禁密防线**：`verification/ability/corpus/whitelist.py` 采用静态显式允许列表（仅 38 个当前新架构 Python 源文件），叠加硬拒绝规则与逐级符号链接阻断，严禁读取 `Windows.md`、`.runtime/`、`.work/`、`.git/`、`.env`、`accounts.json`、私钥头或任何非白名单路径。
- **严禁截断输入与混淆时序**：
  - 语料构建强制读取完整源文件并校验渲染词元数 `>= 16,384`；当 `len(ids) + limit > capacity` 时立即失败，绝不静默截断。
  - `bench-corpus` 中所有白名单文件读取、语料拼接和 Qwen4 分词全部发生在 `timed()` 之前，输出解码、复读检测与自动评分全部发生在 `timed()` 之后。

---

## 3. 任务套件总览（11 个任务，4 大维度）

| 维度（`domain`） | 任务 ID | 轮数 | 自动评分机制 |
| --- | --- | --- | --- |
| `multi_turn_code` | `mt_code_lru_ttl_cache` | 3 轮 | 增量重构 `BoundedCache` → 扩展 `pin`/`unpin`/`delete`/`CacheFullError` → 增加 `RLock` 全方法锁与脱敏 `stats()`；纯 AST 检查类/方法/属性/参数/异常/锁上下文/字典键及轮间实质变更 |
| `multi_turn_code` | `mt_code_jsonl_gate_refactor` | 3 轮 | 修复 `bool`-as-`int` / 非有限浮点 / 原地修改三处缺陷 → 扩展惰性生成器 `validate_stream` 与 `RecordTooLargeError` → 增加严格递增 `OutOfOrderError`；纯 AST 检查 `isinstance(..., bool)`、`isfinite`、`yield` 及异常继承 |
| `repo_cross_file`（**16k 自然代码语料**） | `code16k_serving_stack` | 1 轮 | 8 个白名单 `serving/*` 完整文件，跨文件核对 11 项异常映射/队列/分片/上限常量 + 链路摘要；兼容 `bench-corpus` |
| `repo_cross_file`（**16k 自然代码语料**） | `code16k_runtime_and_launch` | 1 轮 | 11 个白名单 `inference/*`、`models/*`、`moe_turbo/*`、`windows/launch/*` 完整文件，核对 11 项组装根/Plan/环境变量/编码契约；兼容 `bench-corpus` |
| `repo_cross_file`（**16k 自然代码语料**） | `code16k_acceptance_engine` | 1 轮 | 8 个白名单 `verification/workloads/*`、`verification/acceptance/*` 完整文件，核对 12 项退出码/容差/默认门禁/召回契约；兼容 `bench-corpus` |
| `repo_cross_file`（**16k 自然代码语料**） | `code16k_monitoring_and_windows_ops` | 1 轮 | 11 个白名单 `monitoring/*`、`windows/machine/*`、`windows/maintenance/*`、`windows/setup/*` 完整文件，核对 11 项只读隔离/采样/运维动作/驱动门槛；兼容 `bench-corpus` |
| `zh_reasoning` | `zh_logic_schedule_assignment` | 1 轮 | 5 人 × 5 模块 × 5 天多约束排班（单测已穷举 14,400 种组合证明唯一解） |
| `zh_reasoning` | `zh_logic_fault_diagnosis` | 1 轮 | 5 探针真假陈述故障定位 + 有向依赖传播（单测已穷举全部 32 种真值赋值证明唯一解，防止上游反向误传播） |
| `zh_reasoning` | `zh_logic_budget_invariant_math` | 1 轮 | 8 GiB 笔记本显存预算、热专家整除槽位与三轮前缀利用率精确推导 |
| `strict_tools` | `tool_strict_multi_param_plan_audit` | 2 轮 | 嵌套对象 + 枚举 + 整数 + 布尔 + 数组 + 干扰工具的强制单工具调用（`tool_choice="required"`, `parallel_tools=False`）→ 原生 `role="tool"` 结果续写（`content=None`, `tool_choice="auto"`, 禁止继续调工具） |
| `strict_tools` | `tool_strict_parallel_and_chained_synthesis` | 3 轮 | 并行双调用 `lookup_cohort_metric` → 原生工具结果续写并强制链式调用 `check_parity_gate`（正则校验 64 位十六进制 SHA-256）→ 原生续写因哈希不匹配拒绝发布（尽管候选更快） |

这 4 组任务合计读取 38 个互不重叠的完整项目文件。源码会随开发变化，实际输入长度以每次 `inspect-corpus` 和 `bench-corpus` 记录的词元数及语料摘要为准。每组须达到 16,384 个词元，禁止重复填充和静默截断。对比不同构建时需先确认对应语料摘要一致。各任务的标准答案由单元测试核对，逻辑题同时用穷举求解器验证。

跨版本复测可向 `inspect-corpus`、`run` 和 `bench-corpus` 传入 `--corpus-root .work\experiments\corpus-8`。该目录要按项目相对路径存放同一批白名单文件。此参数只改变语料读取位置，程序、权重和编码器仍使用当前安装目录。复测后还应逐项核对 `input_sha256`，防止模板或分词发生变化。

### 合理重复与退化检测（`domain/repetition.py`）

同时分析每轮的可见正文、思考内容（`reasoning`）、工具调用序列以及原始输出词元 ID（可用时），避免误伤正常 Python 缩进/锁模式或 JSON 键名，同时拦截：
1. 连续尾部周期循环（字符级与 token-ID 级）；
2. 非平凡长行（>= 16 字符）连续重复或 2–8 行代码块连续复制循环；
3. 高阶 8-gram（中英文混合分词）异常冗余度；
4. 异常单字符/标点长串（放行常规长度 Markdown 分隔线）；
5. 连续相同工具调用死循环，以及 `finish == "length"` 时全部预算耗尽在思考内而无可见输出。

---

## 4. 最短调用命令

### 4.1 离线检查任务列表与 16k 真实源码语料（无需 GPU / 权重）

```bash
.venv/bin/python -m verification.ability list
.venv/bin/python -m verification.ability inspect-corpus
```

### 4.2 Windows 目标机运行全部能力验收（复用唯一组装根）

```powershell
.venv\Scripts\python.exe -m verification.ability run `
  --suite all `
  --effort off `
  --json-out reports\ability-all.json
```

> 若需测试思考模式（`--effort high`），注意适当放宽 `--max-tokens`（例如 `--max-tokens 2048`）避免正常思考过程触发 `finish="length"`。若本机上游源码位于 `.work\polystrata` 而非 `.work\upstream\polystrata`，可通过 `--source .work\polystrata` 注入。

### 4.3 运行 16k 自然代码固定语料并导出兼容 `verification.acceptance` 的 JSONL

```powershell
# 1. 执行 4 组 16k 真实代码语料，分别输出标准 benchmark JSONL 与能力报告 JSON
.venv\Scripts\python.exe -m verification.ability bench-corpus `
  --context 32768 `
  --limit 1024 `
  --warmup 1 `
  --save-ids `
  --benchmark-jsonl reports\ability-code16k.jsonl `
  --json-out reports\ability-code16k-report.json

# 2. 用现有 verification.acceptance 独立审查速度与计量完整性（不混淆能力与速度）
.venv\Scripts\python.exe -m verification.acceptance evaluate `
  reports\ability-code16k.jsonl `
  --min-cold-input-tokens 16384 `
  --min-output-tokens 64 `
  --min-repeats 1 `
  --strict-cold-plan
```

### 4.4 离线复评已保存的观测记录（零引擎依赖）

```bash
.venv/bin/python -m verification.ability score reports/ability-all.json --print-json
```

---

## 5. 本地测试与静态检查

```bash
.venv/bin/python -m pytest verification/ability -v
.venv/bin/ruff check verification/ability
```

---

## 6. 已知限制与使用边界

1. **静态代码评分的边界**：为了严格遵守「绝不在主机直接执行模型生成代码」，`multi_turn_code` 采用静态 AST 结构、签名、异常、锁上下文、生成器与禁用调用检查，能够捕获缺失契约、语法错误、遗忘前轮实现和危险调用，但不能等价于运行单元测试覆盖所有运行时边界分支。
2. **自然 EOS 与 1024 固定长度速度门禁的分离**：4 个 `code16k_*` 任务期望模型输出结构化 JSON + 简要分析并自然结束（`finish="stop"`，通常约 120–300 tokens），因此其导出的 JSONL 适合用 `verification.acceptance` 检验 **16k 真实冷前缀 Prefill、无隐性缓存命中、确定性哈希与计时完整性**；而 `ACCEPTANCE.md` 规定的 **16,384 输入 / 1,024 输出 / 10 次重复** 起步线门禁，仍应通过 `windows/launch/__main__.py bench` 独立运行并验收。
3. **本切片覆盖文本、代码、中文推理与工具调用**：图片与视频多模态能力由现有 `verification/provider/live.py` 及后续独立多模态验证承接，不在本切片范围内。
4. **临时文件约定**：本切片正常运行不写入额外临时文件；若调试或外部脚本产生临时文件，只允许放在 `.work/ability-tmp/` 下。
