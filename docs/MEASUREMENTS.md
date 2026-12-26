# MoE-Turbo 性能与验收计量规范

真实报告及其摘要见[实机记录](RESULTS.md)。离线测试夹具有独立的合成标记，不参与硬件验收。

## 1. 指标分离与上游计数语义

基于当前 `refactor` 工程的 JSONL 报告格式（`windows/launch/__main__.py`、`verification/workloads/run.py`、`inference/execute/polystrata.py`）与上游 `.work/polystrata` 引擎计数语义（`engine/src/poly/main.cpp`、`engine/src/poly/conversations.hpp`、`terminal/serve/server.py`），验收工具将五类统计严格隔离，禁止互相替代或混算：

| 分区 | 准入条件 | 核心输出 | 禁止事项 |
| --- | --- | --- | --- |
| `cold_prefix`（真实冷前缀） | `phase == "measured"`、`concurrency == 1`、`reused == 0`、`read == prompt_tokens`、`prefill_ms > 0`、会话内 `input_sha256` 唯一且无 `pin_restore` / `request_done.reused > 0` | 按 `input_tokens` 与 `(case, input)` 分层的 `prefill_tps.repeat_mean`、`prefill_tps.total_tokens_per_s`（`Σread / Σprefill_s`）、任务等权 `balanced_prefill_tps_mean`、95% t 区间、`ttft_ms` P50/P95/P99 | 禁止包含 `reused > 0`、`replay`、`warmup` 或将缓存词元计入分子 |
| `single_decode`（单请求 Decode） | `phase == "measured"`、`concurrency == 1`、`decode_ms > 0`、`output_tokens >= min_output_tokens` | 同时输出 **重复均值** `decode_tps.repeat_mean`、**总 token / 总秒** `decode_tps.total_tokens_per_s`（`Σoutput_tokens / Σdecode_s`）、**总前向步 / 总秒** `decode_tps.total_steps_per_s`（`Σ(output_tokens - 1) / Σdecode_s`）、`observed_tps` 重复均值与总速率、95% t 区间、逐词间隔 `gap_ms` | 禁止混入并发吞吐、`replay`、`warmup`、短样本或默认混入 `length`/`stop` |
| `peak`（峰值） | 仅取有效样本的单次最大值，附带 `(source, line, case, input, run, index)` 溯源 | `cold_prefill_tps`、`single_decode_tps`、`single_observed_tps`、`replay_prefill_tps`、`concurrent_aggregate_decode_tps` | 强制标注 `not_for_baseline_gate: true`，**严禁**用于通过起步线门禁 |
| `replay`（回放） | `phase == "replay"` | 前缀复用率 `Σreused / Σprompt_tokens`、`reused` / `read` 总量、热恢复+尾段读取 `prefill_ms`、`ttft_ms`、回放 `decode_tps`（重复均值与总 token/总秒） | 禁止混入 `cold_prefix` 或 `single_decode` |
| `concurrent`（并发） | `plan.concurrency > 1`（或 `slots > 1` / `concurrent_group`），且具备波次内 `>= 2` 槽位与墙钟时间重叠证据 | 墙钟总吞吐 `aggregate_wall_decode_tps`（`Σoutput_tokens / Σwave_wall_s`）与单路 `per_request_decode_tps`、`ttft_ms`、`gap_ms` | 强制标注 `not_single_request: true`，禁止充当单请求速度，禁止用无重叠的串行 `--batch > 1` 充当并发结果 |

### 上游 `.work/polystrata` 关键计数口径

1. **`prompt_ms` 与 `decode_ms` 边界**（`engine/src/poly/main.cpp:1538,1939,1962,2197,3278,10034,10425`）：
   - `r.prompt_ms` 从 `kept.resume(...)` 之前开始计时，覆盖前缀恢复/裁剪、全部未缓存输入前向（含产出首 token logits 的末输入词元）直至 `demote_kv()`。因此非冷请求中 `prompt_ms` 包含缓存恢复开销。
   - `r.decode_ms` 在 Prefill 就绪后重新计时：第 1 个输出词元只做采样（无前向步），后续 `n - 1` 个输出词元执行 `n - 1` 个前向/验证步。上游 `once()` 用 `(produced - 1) / decode_ms`，而 `serve()` 和 `verification/workloads/run.py` 用 `produced / decode_ms`。为消除歧义，`verification.acceptance` **同时报告** `total_tokens_per_s`（`Σn / Σdecode_s`）、`total_steps_per_s`（`Σ(n - 1) / Σdecode_s`）以及 Python 侧首尾词元流式速率 `observed_tps`。
2. **`DONE` 专家计数口径**（`engine/src/poly/main.cpp:10063-10068`、`engine/src/poly/engine.hpp:470-472`）：
   - `hits = now.gpu_experts - before.gpu_experts`、`lookups = hits + (now.cpu_experts - before.cpu_experts)` 统计的是整次请求的累计专家命中，而非纯 Decode 命中；细粒度 `ahead_sent`/`ahead_used`/`swapped_experts`/`route_wait_ms`/`stage_wait_ms`/`cpu_ms`/`htod_bytes` 仅存在于 `TTRACE`（`phase == "trace"`）。
3. **前缀自动复用机制**（`engine/src/poly/conversations.hpp:244-270,5105-5135`）：
   - 开启 `--conversation-cache-mib` / `--shared-prefix-mib` / `--radix-prefix` 会自动钉住共享前缀；即使 `prefix_mib == 0`，活跃 GPU 槽位 `cur_` 仍可通过 `live_trim` 复用匹配前缀。
4. **并发 `BDONE` 与 `StrataEngine.last`**（`terminal/serve/server.py:3081,4800-4818,7715-7727`、`engine/src/poly/main.cpp:4733`）：
   - 上游 `StrataEngine.last` 在批处理模式按线程隔离，每次生成必须在同一工作线程读取结果；且 `BDONE` 不携带专家 `hits`/`lookups` 与 `prompt_read`/`reused`，在 `admission_pending` 路径还会把 `generated` 与 `decode_ms` 置为 `None`。

---

## 2. 拒绝规则、退出码与证据限度

退出码约定与 `verification/reference` 保持一致：

- `0`（`pass`）：所有完整性、同质性、确定性、路由不变量及已配置门禁全部通过，且重复次数满足 `--min-repeats`。
- `1`（`fail`）：存在任一硬拒绝项（`rejections` 非空）。
- `2`（`incomplete`）：缺少文件/配置/有效测量样本、重复次数不足（`insufficient_repeats`）、缺少门禁所需有效桶，或 CLI 参数错误。

### 硬拒绝清单（`verdict = "fail"`）

| 拒绝码 | 触发条件 |
| --- | --- |
| `short_sample` | `measured`/`replay` 样本 `output_tokens <= 1` 或 `< --min-output-tokens`（默认 64），或冷前缀 `prompt_tokens < --min-cold-input-tokens`（默认 256） |
| `stealth_cache_hit` | 冷前缀测量出现 `reused > 0`、`read != prompt_tokens`、`reused + read != prompt_tokens`、同会话重复 `input_sha256`、`prefill_tps` 与 `fresh / prefill_ms` 不一致、`ttft_ms + 2ms < prefill_ms`、纯冷会话出现 `trace.pin_restore` / `request_done.reused > 0`，或 `--strict-cold-plan` 下 `plan.prefix_mib > 0` |
| `failure_record` / `recall_failure` | 存在 `phase == "failure"`、行内 `error` 非空、`status` 为失败态、`finish` 不在 `{"length", "stop"}`、`summary.failed > 0`、或 `recall` 未通过全部位置/有序 JSON 校验 |
| `ignored_record` | 损坏 JSON、包含 `NaN`/`Infinity`、非对象行、超过 `--max-record-bytes`、未知或缺失 `phase`、孤立 `tokens` 行、或 `summary.runs` / `summary.<metric>.n` 与原始 `measured` 行数不一致（防止静默丢弃差样本） |
| `hardware_mismatch` / `model_mismatch` / `binary_mismatch` | 同组队列内混合不同静态硬件/驱动、模型/权重摘要或引擎二进制（同一静态机器上的易变 `free_mib`/`available_mib` 允许波动）；跨组 `compare` 同样强制同静态硬件与同模型 |
| `policy_mismatch` | 同组队列内混合不同 `plan`（策略、草稿、窗口、KV 精度、上下文、并发、预取、诊断开关等）或不同 `effort`，或单文件出现多个 `config` |
| `concurrency_violation` / `concurrency_mismatch` | `plan.concurrency > 1` 却无波次/槽位/时间重叠证据、波次内请求未真正重叠、`ready.slots != plan.concurrency`，或 `compare` 试图跨并发度比较 |
| `eos_mode_mixed` | 同一 `(case, input)` 桶内混用定长截断 `finish == "length"` 与自然结束 `finish == "stop"`（除非显式传 `--allow-eos-mix` 降级为限度提示） |
| `determinism_mismatch` | 相同 `(case, input_sha256, limit)` 在 `measured`/`replay` 或 `baseline`/`candidate` 间 `output_sha256` / `output_tokens` / `finish` 不一致，或 `phase == "tokens"` 重算 SHA-256 与样本行不符 |
| `routing_invariant_error` | 负计数、`expert_hits > expert_requests`、`accepted > offered`、`ahead_used > ahead_sent`、`host_correct > host_hints` |
| `threshold_not_met` | 配置 `--min-prefill-tps` / `--min-decode-tps` 时，**同一策略队列**的冷前缀或单请求 Decode 的任务平衡均值或总 token/总秒低于门槛（禁止用峰值/回放/并发顶替，禁止两项速度取自互斥策略） |

### 自动披露的证据限度（`evidence_limitations`）

即使退出码为 `0`，报告仍会显式披露所有适用限度，包括：`synthetic_fixture_data`、`missing_weights_digest`、`missing_draft_digest`、`sampling_not_recorded`、`missing_environment_telemetry`（缺少 `ACCEPTANCE.md` 要求的 GPU TGP、功耗档、实测内存带宽、PCIe 链路、NVMe 型号、温度、桌面显存占用）、`prefix_cache_enabled_during_cold_test`、`shared_tool_prefix_risk`、`below_replication_input_length`（< 16,384）、`below_replication_output_length`（< 1,024）、`not_1m_end_to_end_evidence`（< 1,048,576）、`decode_first_token_boundary`、`expert_counters_whole_request`、`diagnostic_trace_overhead`、`trace_ring_buffer_truncated`（`>= 4096` 上游 deque 上限）、`warmup_replay_ambiguity`、`batch_expert_counters_partial`、`missing_confidence_interval`（`n < 2`）以及 `performance_only_no_quality_gate`（性能报告不替代 `verification.reference` 的质量一致性检查）。

---

## 3. 使用命令（现有 `.venv`，零新增依赖）

### 3.1 评估单一策略队列（单文件或多文件同策略合并）

```bash
# 按 ACCEPTANCE.md 首个复现点标准评估（16K 冷输入、1024 输出、至少 10 次重复、起步线 3000 / 150）
.venv/bin/python -m verification.acceptance evaluate \
  reports/candidate-run1.jsonl reports/candidate-run2.jsonl \
  --min-cold-input-tokens 16384 \
  --min-output-tokens 1024 \
  --min-repeats 10 \
  --min-warmup 3 \
  --require-warmup \
  --strict-cold-plan \
  --target-input-length 16384 \
  --min-prefill-tps 3000 \
  --min-decode-tps 150 \
  --json-out /tmp/acceptance-eval.json
```

```bash
# 快速审查单份早期探索报告（显式放宽重复数，限度仍完整保留）
.venv/bin/python -m verification.acceptance evaluate \
  reports/smoke.jsonl \
  --min-repeats 1 \
  --min-output-tokens 64 \
  --print-json
```

### 3.2 同机同模型基线对照与确定性哈希/路由核对

```bash
.venv/bin/python -m verification.acceptance compare \
  --baseline reports/baseline.jsonl \
  --candidate reports/candidate.jsonl \
  --min-cold-input-tokens 16384 \
  --min-output-tokens 1024 \
  --min-repeats 10 \
  --min-prefill-tps 3000 \
  --min-decode-tps 150 \
  --json-out /tmp/acceptance-compare.json
```

### 3.3 运行合成夹具单元测试与静态检查

```bash
.venv/bin/python -m pytest verification/acceptance -v
.venv/bin/ruff check verification/acceptance
```

---

## 4. 采集边界

- 原生适配层按每个线程的本次结束记录核对输入、输出和前缀记账。计时缺失、非有限值或输入输出计数冲突都导致失败。已读行数加命中行数必须等于逻辑提示长度。
- 单请求计时从调用引擎开始。词元 ID、提示模板和语料在计时前准备，输出打分在计时后执行。记录首词和逐词间隔，分开列出引擎速率、首末输出观测值与请求墙钟。一次只产生一个词元时没有首末间隔。
- 并发任务使用同步起跑的独立请求、独立输入和各自的请求标识。每批导出跟踪事件，队列达到上限时视为证据不完整。批处理结束记录中的专家计数可能只覆盖准入阶段，不能据此估算完整答案的专家命中率。
- 测量默认清零前缀预算。手动计划沿用指定预算，仍按实际新读与命中数量判定是否冷输入。回放只跟随测量轮次，不能把预热重复计入。
- 一旦引擎抛出异常，保留失败行并中止这次运行。只包含进度或部分请求的文件不能证明通过。修复后使用新运行名收集完整报告。
- 锁定模型的分片摘要、词表、执行计划、引擎二进制及静态硬件信息。只记录能从当前设备取得的动态指标。驱动默认功率和最大允许功率不等于本次运行始终获得的功率。
- CUPTI、逐位状态导出、路由跟踪和完整输入边界测试有各自的验证用途。它们的速率不并入普通单请求数据。

### 冷输入、模型页与分层 KV

测量时分别记录进程启动、模型就绪、独立预热和正式请求的耗时。命中模型的只读权重页与复用历史提示是两类不同的访问。

| 计划字段 | 使用条件与测量影响 |
| --- | --- |
| `ple_warm_mib` | 映射模式的原生模型可以在就绪前顺序读入部分 PLE 权重。使用 `--no-ple-direct --ple-warm-mib 11264` 测试。它不使用测试提示，等待计入加载时间。默认 0。 |
| `aggregate_tokens` | 聚合窗口不足时可能发生第二次整层专家传输。比较 16,384、20,480、24,576 时保持语料、生成和前缀设置固定，另列显存峰值及传输字节。 |
| `kv_warm_mib` | 单序列、分块、FP16 或 Q8_0、`kv_stage_above=0` 可启用有界主机温层与磁盘冷层。0 关闭冷层。 |
| `kv_prefill_mib` | 冷层启用时，可给已封存的连续层前缀分配 0 到 4,096 MiB 的暂存预算。空间允许时同步消费一层并预读下一层。片段过小、预算不足或块不连续时按需读。默认 0。 |

命令行中字段的下划线换为连字符。检查 `kv_layers` 的请求、发起、提前完成、等待和浪费统计，并单独比较原生选块、最终 KV 和递推状态。仅有预读请求数不能证明实现了提前命中。

在 Windows 上，`calibrate`、`bench`、`check-api`、`fill`、实机能力评测、状态采集和本地重编译在本次前台任务内通过 [SetThreadExecutionState](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate) 请求系统保持唤醒，退出时恢复原线程状态。该操作允许屏幕熄灭，保留现有电源计划和用户主动休眠操作。

### 验证完整输入边界

`fill` 在模型已加载后把上下文全部用于输入，预先确认多产生一个词元会超出容量。在支持的 Windows 原生引擎上可按以下方式复测。

```powershell
.venv\Scripts\python -m windows.launch fill --name full-window --context 1048576 --kv fp16 --prefix-mib 0
.venv\Scripts\python -m verification.kv.spill.traffic .work\logs\full-window.log
```

第一条命令必须同时满足输入、实际读取、配置容量相等，复用和输出均为零。第二条命令只适用于启用预取或磁盘层的运行。输出里 `ready` 是实际需求到达之前已就绪的块，`used - ready` 是使用时仍需等待的块。命中率要写清分母。该检查不能替代首、中、尾检索和复杂长任务。

## 5. 分离预测、等待和回传

启动前通过 `nvidia-smi` 记录当时生效的 GPU 功率上限，单位 W。字段为 `gpu_tgp_w`，`gpu_tgp_source` 标明采集方法和时点。动态功耗策略可能调整该值，不能用它推算推理中的平均功耗。默认和最大功率上限单列，缺少当前值时不代填。字段含义参照 [NVIDIA System Management Interface 的 GPU Ceiling Power Limit](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。

- `routing.measured_windows` 只纳入逐窗口词元数能与单请求测量记录完整对齐的事件。用 `complete` 核对覆盖请求数。其 `cold_prefetch` 仅累加各窗口的增量。跨层专家预测匹配率以最终核对过的提名数为分母，不计入已驻留显存命中。预读提示涉及的字节数无法证明实际发生了 DRAM 读取。
- `routing.trace` 还含热身及其他类型的请求。请求汇总与窗口增量是同一工作的两种视图，不能相加。
- `--experiments bell-profile` 在诊断进程中分别测 GPU 等待应答、读回和加法以及主机准备、门控和下投影。用 `python -m verification.gpu.returns .work/logs/<名称>.log` 导出。汇总包含该进程内的热身。CPU 和 GPU 时间区间会重叠。GPU 计时来自设备的 [PTX 全局计时器](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-globaltimer-globaltimer-lo-globaltimer-hi)，只用于诊断。
- `--experiments bell-fan` 由多个线程块各自等待应答后处理互不重叠的片段。`bell-staged` 先在原流等待应答，随后用单独内核并行合并。两者保留序号检查、系统范围栅栏和一次 FP32 加法。设备检查项 `expert_return` 包括无作业、延迟应答、序号回绕、非整行宽度和图重放。
- `--experiments cold-wave` 在同一工作队列先发布门控和升维任务，再发布下投影任务。每个专家的生产者完成量化后以 release 写入就绪标记，消费者以 acquire 读取。按原专家顺序求和。与 `cold-team` 或 `bell-profile` 互斥。

`bell-profile`、`branch-probe`、完整专家轨迹、状态探针以及 CUPTI 版本会写入 `instrumentation`。验收程序拒绝将这些诊断数据作为速度达标证据。历史归档 `profile12-code.jsonl.gz` 采集时，语料工具尚未标注 CUPTI 版本。该文件只供设备计时关联查询。
