"""Real refactored-repository cross-file comprehension tasks with natural 16k code corpora.

All four tasks use completely file-disjoint, whole-file whitelisted slices of MoE-Turbo's
own refactored Python source code (~17k Qwen4 tokens each, zero repeated filler, zero
truncation, zero secret or private files). Each task is also eligible for standard
`verification.acceptance`-compatible benchmark JSONL export via `bench-corpus`.
"""

from __future__ import annotations

from ..corpus.builder import (
    CORPUS_ACCEPTANCE_ENGINE,
    CORPUS_MONITORING_AND_WINDOWS_OPS,
    CORPUS_RUNTIME_AND_LAUNCH,
    CORPUS_SERVING_STACK,
)
from ..domain.models import TaskSpec, TurnSpec

CODE16K_SERVING_STACK = TaskSpec(
    id="code16k_serving_stack",
    domain="repo_cross_file",
    title="16k 真实源码跨文件理解：Serving 生成用例、传输错误映射与资源流边界",
    description=(
        "Cross-file architectural trace across 8 whitelisted serving files (~17.2k tokens): "
        "traces CapacityError/Busy/InvalidAnswer from LocalModel/Resources to HTTP status codes, "
        "queue capacities, stop limits, and tool argument chunking."
    ),
    system_prompt=None,
    corpus=CORPUS_SERVING_STACK,
    benchmark_eligible=True,
    turns=(
        TurnSpec(
            turn_id="cross_file_audit",
            user_prompt=(
                "请跨文件核对上方 8 个真实模块的实现细节，只输出一个 ```json 代码块（键名与类型必须严格一致）：\n"
                "- `capacity_error_http_status` (int): `LocalModel.prepare` 抛出 `CapacityError` 后，`serving/transport/http.py` 的 `error()` 返回的 HTTP 状态码。\n"
                "- `capacity_error_openai_code` (str): `error()` 为 OpenAI 家族在 `CapacityError` 时写入错误体 `error.code` 的字符串。\n"
                "- `busy_http_status` (int): `Busy` 异常映射的 HTTP 状态码。\n"
                "- `invalid_answer_http_status` (int): `InvalidAnswer` 异常映射的 HTTP 状态码。\n"
                "- `default_output_limit_cap` (int): `LocalModel.prepare` 在 `request.limit is None` 时传入 `min(..., room)` 的整数上限。\n"
                "- `default_queue_size` (int): `LocalModel.__init__` 默认的 `queue_size`。\n"
                "- `bridge_queue_maxsize` (int): `serving/transport/http.py` 中 `bridge()` 创建 `asyncio.Queue` 时的 `maxsize`。\n"
                "- `default_store_max_bytes_mib` (int): `serving/resources/store.py` 中 `Resources.__init__` 默认 `max_bytes` 对应的 MiB 整数值。\n"
                "- `tool_args_chunk_size` (int): `serving/transport/operation.py` 中 `split_call()` 切分工具参数 JSON 的每片字符数。\n"
                "- `max_stop_sequences` (int): `serving/generation/constraints.py` 中 `stops()` 允许的最大停止序列数量。\n"
                "- `tool_order_cache_limit` (int): `serving/transport/operation.py` 中 `Provider.order_tools()` 缓存条目超过多少后淘汰最旧项。\n"
                "- `summary` (str): 用 2-4 句中文概述从 `Chat.create` 到 `LocalModel.prepare` 再到 `http.error` 的调用与错误映射链路。\n"
            ),
            max_tokens=1024,
            expected_json={
                "capacity_error_http_status": 400,
                "capacity_error_openai_code": "context_length_exceeded",
                "busy_http_status": 429,
                "invalid_answer_http_status": 502,
                "default_output_limit_cap": 8192,
                "default_queue_size": 32,
                "bridge_queue_maxsize": 16,
                "default_store_max_bytes_mib": 128,
                "tool_args_chunk_size": 128,
                "max_stop_sequences": 32,
                "tool_order_cache_limit": 256,
            },
            required_nonempty_str_fields=("summary",),
        ),
    ),
    tags=("core", "code16k", "repo_cross_file"),
)

CODE16K_RUNTIME_AND_LAUNCH = TaskSpec(
    id="code16k_runtime_and_launch",
    domain="repo_cross_file",
    title="16k 真实源码跨文件理解：唯一组装根、Plan 约束、Qwen4 编解码与执行器环境",
    description=(
        "Cross-file architectural trace across 11 whitelisted runtime/launch files (~17.1k tokens): "
        "verifies composition root delegation, native context limits, quantization asset mapping, "
        "PolyStrata env sanitization, credential constraints, and tool call ID formatting."
    ),
    system_prompt=None,
    corpus=CORPUS_RUNTIME_AND_LAUNCH,
    benchmark_eligible=True,
    turns=(
        TurnSpec(
            turn_id="cross_file_audit",
            user_prompt=(
                "请跨文件核对上方 11 个真实模块的实现细节，只输出一个 ```json 代码块（键名与类型必须严格一致）：\n"
                "- `composition_root_class` (str): `windows/launch/composition.py` 中被 `moe_turbo/loading.py` 调用的唯一组装根类名。\n"
                "- `composition_entry_method` (str): `moe_turbo/loading.py` 的 `load()` 调用该组装根的哪个方法获取 `(LocalModel, Formats)`。\n"
                "- `max_native_context` (int): `inference/placement/plan.py` 中 `Plan.__post_init__` 允许的最大上下文整数值。\n"
                "- `default_plan_context` (int): `Plan.context` 的默认值。\n"
                "- `q4_k_pure_weights_group` (str): 当 `Plan.quantization == \"q4-k-pure\"` 时，`Plan.weights` 返回的资产组名。\n"
                "- `gdn_bf16_env_value` (str): `inference/execute/polystrata.py` 的 `environment()` 为 `STRATA_POLY_CUDA_GDN_STATE_BF16` 强制设置的字符串值。\n"
                "- `min_api_key_length` (int): `windows/launch/serve.py` 的 `credentials()` 要求的本地 API Key 最小字符长度。\n"
                "- `graceful_shutdown_timeout_s` (int): `windows/launch/serve.py` 的 `listen()` 传给 `uvicorn.Config` 的 `timeout_graceful_shutdown` 整数值。\n"
                "- `tool_call_id_prefix` (str): `models/qwen4_35b_a3b/decode.py` 的 `AssistantDecoder._call` 为 `Action.id` 添加的前缀字符串。\n"
                "- `control_cache_maxsize` (int): `models/qwen4_35b_a3b/codec.py` 中 `Qwen4Codec.__init__` 对 `_encode_control` 使用的 `lru_cache(maxsize=...)` 值。\n"
                "- `env_stripped_prefixes` (list[str]): `inference/execute/polystrata.py` 的 `environment()` 从继承环境变量中剥离的两个大写前缀（按字母升序排列）。\n"
                "- `summary` (str): 用 2-4 句中文概述 `moe_turbo.load()` 如何经由唯一组装根创建 `Model` 并确保环境变量与精度路径受控。\n"
            ),
            max_tokens=1024,
            expected_json={
                "composition_root_class": "Application",
                "composition_entry_method": "local",
                "max_native_context": 1048576,
                "default_plan_context": 32768,
                "q4_k_pure_weights_group": "calibration",
                "gdn_bf16_env_value": "0",
                "min_api_key_length": 24,
                "graceful_shutdown_timeout_s": 20,
                "tool_call_id_prefix": "call_",
                "control_cache_maxsize": 256,
                "env_stripped_prefixes": ["MOE_TURBO_", "STRATA_"],
            },
            required_nonempty_str_fields=("summary",),
        ),
    ),
    tags=("core", "code16k", "repo_cross_file"),
)

CODE16K_ACCEPTANCE_ENGINE = TaskSpec(
    id="code16k_acceptance_engine",
    domain="repo_cross_file",
    title="16k 真实源码跨文件理解：工作负载计时与验收门禁不变量",
    description=(
        "Cross-file architectural trace across 8 whitelisted workloads/acceptance files (~17.2k tokens): "
        "verifies exit codes, trace deque cap, timing/rate tolerances, default CLI gates, "
        "static hardware identity fields, and deterministic recall markers."
    ),
    system_prompt=None,
    corpus=CORPUS_ACCEPTANCE_ENGINE,
    benchmark_eligible=True,
    turns=(
        TurnSpec(
            turn_id="cross_file_audit",
            user_prompt=(
                "请跨文件核对上方 8 个真实模块的实现细节，只输出一个 ```json 代码块（键名与类型必须严格一致）：\n"
                "- `exit_code_pass` (int): `EXIT_CODES[\"pass\"]`。\n"
                "- `exit_code_fail` (int): `EXIT_CODES[\"fail\"]`。\n"
                "- `exit_code_incomplete` (int): `EXIT_CODES[\"incomplete\"]`。\n"
                "- `upstream_trace_maxlen` (int): `UPSTREAM_TRACE_DEQUE_MAXLEN` 常量值（也是 `session.py` 检查 trace 积压的阈值）。\n"
                "- `ttft_prefill_tol_ms` (float): `policy.py` 中 `TTFT_PREFILL_TOL_MS` 的数值。\n"
                "- `rate_rel_tol` (float): `policy.py` 中 `RATE_REL_TOL` 的数值。\n"
                "- `default_min_output_tokens` (int): `AcceptanceOptions.min_output_tokens` 及 CLI `--min-output-tokens` 默认值。\n"
                "- `default_min_repeats` (int): `AcceptanceOptions.min_repeats` 默认值。\n"
                "- `default_min_warmup` (int): `AcceptanceOptions.min_warmup` 默认值。\n"
                "- `recall_positions_pct` (list[int]): `verification/workloads/recall.py` 中插入三条站点记录的百分比位置列表（按源码顺序）。\n"
                "- `recall_stations` (list[str]): `recall.py` 中三个站点名称（保持原始首字母大写与顺序）。\n"
                "- `static_hardware_field_count` (int): `STATIC_HARDWARE_FIELDS` 元组包含的字段个数。\n"
                "- `summary` (str): 用 2-4 句中文说明 `workloads/run.py` 的 `timed()` 与 `acceptance/domain/policy.py` 如何配合拦截隐性缓存命中与统计口径混淆。\n"
            ),
            max_tokens=1024,
            expected_json={
                "exit_code_pass": 0,
                "exit_code_fail": 1,
                "exit_code_incomplete": 2,
                "upstream_trace_maxlen": 4096,
                "ttft_prefill_tol_ms": 2.0,
                "rate_rel_tol": 0.001,
                "default_min_output_tokens": 64,
                "default_min_repeats": 10,
                "default_min_warmup": 3,
                "recall_positions_pct": [5, 50, 95],
                "recall_stations": ["Glacier", "Lagoon", "Summit"],
                "static_hardware_field_count": 9,
            },
            required_nonempty_str_fields=("summary",),
        ),
    ),
    tags=("core", "code16k", "repo_cross_file"),
)

CODE16K_MONITORING_AND_WINDOWS_OPS = TaskSpec(
    id="code16k_monitoring_and_windows_ops",
    domain="repo_cross_file",
    title="16k 真实源码跨文件理解：只读监控隔离、Windows 传感器与本机运维信箱",
    description=(
        "Cross-file architectural trace across 11 whitelisted monitoring/windows files (~17.5k tokens): "
        "verifies trace allowlist fields, read-only console middleware, maintenance mailbox actions, "
        "heartbeat staleness, sensor sampling cadence, driver floor, and bandwidth knee ratio."
    ),
    system_prompt=None,
    corpus=CORPUS_MONITORING_AND_WINDOWS_OPS,
    benchmark_eligible=True,
    turns=(
        TurnSpec(
            turn_id="cross_file_audit",
            user_prompt=(
                "请跨文件核对上方 11 个真实模块的实现细节，只输出一个 ```json 代码块（键名与类型必须严格一致）：\n"
                "- `trace_allowlist_fields` (list[str]): `monitoring/health/trace.py` 中 `TRACE_FIELDS` 允许透出的全部字段名（按源码顺序）。\n"
                "- `meters_history_seconds` (int): `monitoring/health/meters.py` 中 `HISTORY_SECONDS` 的值。\n"
                "- `sensors_sample_seconds` (float): `windows/machine/observe.py` 中 `SAMPLE_SECONDS` 的值。\n"
                "- `sensors_history_samples` (int): `windows/machine/observe.py` 中 `HISTORY_SAMPLES` 计算得到的整数值。\n"
                "- `console_allowed_http_methods` (list[str]): `monitoring/console/api.py` 中 `PrivateNetwork` 放行的 HTTP 方法（按字母升序排列）。\n"
                "- `console_non_allowed_method_status` (int): `PrivateNetwork` 对非放行 HTTP 方法返回的状态码。\n"
                "- `console_disallowed_ip_status` (int): `PrivateNetwork` 对不在白名单网段的来源 IP 返回的状态码。\n"
                "- `operator_actions` (list[str]): `windows/maintenance/operator.py` 中 `ACTIONS` 允许的全部运维动作名（按源码顺序）。\n"
                "- `operator_heartbeat_stale_s` (int): `operator.py` 的 `status()` 判定心跳有效的时间窗口秒数（`< ...`）。\n"
                "- `min_cuda_driver_major` (int): `windows/setup/selection.py` 中 `MIN_CUDA_DRIVER` 常量值。\n"
                "- `bandwidth_knee_ratio` (float): `windows/machine/measure.py` 的 `calibrate()` 选取带宽拐点 `knee` 时乘以 `best` 的比例系数。\n"
                "- `summary` (str): 用 2-4 句中文说明内网只读监控面（`PrivateNetwork`、`TRACE_FIELDS`）如何与 Windows 本机运维信箱（`Operator`）保持权限隔离。\n"
            ),
            max_tokens=1024,
            expected_json={
                "trace_allowlist_fields": [
                    "gpu_experts",
                    "cpu_experts",
                    "cpu_ms",
                    "route_wait_ms",
                    "stage_wait_ms",
                    "htod_bytes",
                ],
                "meters_history_seconds": 900,
                "sensors_sample_seconds": 2.0,
                "sensors_history_samples": 451,
                "console_allowed_http_methods": ["GET", "HEAD"],
                "console_non_allowed_method_status": 405,
                "console_disallowed_ip_status": 403,
                "operator_actions": [
                    "start",
                    "status",
                    "stop",
                    "drain",
                    "resume",
                    "reload",
                    "clear",
                    "benchmark",
                ],
                "operator_heartbeat_stale_s": 12,
                "min_cuda_driver_major": 580,
                "bandwidth_knee_ratio": 0.96,
            },
            required_nonempty_str_fields=("summary",),
        ),
    ),
    tags=("core", "code16k", "repo_cross_file"),
)

REPO_CROSS_FILE_TASKS: tuple[TaskSpec, ...] = (
    CODE16K_SERVING_STACK,
    CODE16K_RUNTIME_AND_LAUNCH,
    CODE16K_ACCEPTANCE_ENGINE,
    CODE16K_MONITORING_AND_WINDOWS_OPS,
)
