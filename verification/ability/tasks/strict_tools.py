"""Strict multi-parameter tool calling and native tool-result continuation tasks."""

from __future__ import annotations

from typing import Any

from ..domain.models import TaskSpec, ToolCallExpectation, TurnSpec

_BASELINE_SHA = "a" * 64
_CANDIDATE_SHA = "b" * 64

_AUDIT_VRAM_PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "audit_vram_plan",
        "description": "Audit whether a local Windows VRAM plan leaves enough reserve headroom.",
        "parameters": {
            "type": "object",
            "properties": {
                "gpu_vram_mib": {"type": "integer", "minimum": 1024},
                "context_tokens": {"type": "integer", "minimum": 1024, "maximum": 1048576},
                "kv_format": {"type": "string", "enum": ["fp16", "q8_0", "k8v4"]},
                "draft": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["off", "mtp", "dflash2"]},
                        "window": {"type": "integer", "minimum": 1, "maximum": 32},
                        "exact_sampling": {"type": "boolean"},
                    },
                    "required": ["mode", "window", "exact_sampling"],
                    "additionalProperties": False,
                },
                "flags": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["kv_whole", "chunked_kv", "ple_direct", "prefill_pipeline"],
                    },
                },
            },
            "required": ["gpu_vram_mib", "context_tokens", "kv_format", "draft", "flags"],
            "additionalProperties": False,
        },
    },
}

_DISTRACTOR_INSPECT_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect_checkpoint",
        "description": "Inspect a saved GDN state checkpoint digest.",
        "parameters": {
            "type": "object",
            "properties": {"checkpoint_id": {"type": "string"}},
            "required": ["checkpoint_id"],
            "additionalProperties": False,
        },
    },
}

_LOOKUP_COHORT_METRIC_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_cohort_metric",
        "description": "Fetch measured throughput and deterministic output SHA-256 for one cohort.",
        "parameters": {
            "type": "object",
            "properties": {
                "cohort": {"type": "string", "enum": ["baseline", "candidate"]},
                "workload": {"type": "string", "enum": ["cold_16k", "decode_1k"]},
                "metric": {"type": "string", "enum": ["prefill_tps", "decode_tps"]},
            },
            "required": ["cohort", "workload", "metric"],
            "additionalProperties": False,
        },
    },
}

_CHECK_PARITY_GATE_TOOL = {
    "type": "function",
    "function": {
        "name": "check_parity_gate",
        "description": "Compare two 64-hex output digests under strict greedy determinism rules.",
        "parameters": {
            "type": "object",
            "properties": {
                "baseline_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "candidate_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "strict_greedy": {"type": "boolean"},
            },
            "required": ["baseline_sha256", "candidate_sha256", "strict_greedy"],
            "additionalProperties": False,
        },
    },
}


def _respond_audit_vram_plan(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name != "audit_vram_plan":
        return {"error": f"unexpected tool {name}"}
    return {
        "status": "warn",
        "gpu_vram_mib": args.get("gpu_vram_mib"),
        "projected_vram_mib": 7940,
        "headroom_mib": 252,
        "min_reserve_mib": 512,
        "deficit_mib": 260,
        "recommended_action": "reduce_window_to_4_or_enable_kv_blocks",
    }


def _respond_release_tools(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "lookup_cohort_metric":
        cohort = args.get("cohort")
        if cohort == "baseline":
            return {
                "cohort": "baseline",
                "workload": args.get("workload"),
                "metric": args.get("metric"),
                "total_tokens_per_s": 120.0,
                "output_sha256": _BASELINE_SHA,
            }
        if cohort == "candidate":
            return {
                "cohort": "candidate",
                "workload": args.get("workload"),
                "metric": args.get("metric"),
                "total_tokens_per_s": 168.0,
                "output_sha256": _CANDIDATE_SHA,
            }
    if name == "check_parity_gate":
        match = args.get("baseline_sha256") == args.get("candidate_sha256")
        return {
            "hashes_match": match,
            "verdict": "pass" if match else "fail",
            "reason": "exact_match" if match else "determinism_mismatch",
        }
    return {"error": f"unexpected tool {name}"}


TOOL_STRICT_MULTI_PARAM_PLAN_AUDIT = TaskSpec(
    id="tool_strict_multi_param_plan_audit",
    domain="strict_tools",
    title="严格多参数嵌套 Schema 工具调用与原生工具结果续写",
    description=(
        "Two-turn strict tool invocation with nested object, enum, integer, boolean, and array "
        "parameters (plus distractor tool), followed by native role='tool' continuation (content=None)."
    ),
    system_prompt=(
        "你是本地推理配置审计助手。严格按工具 JSON Schema 传参；"
        "一旦收到工具返回结果，不要再次调用任何工具，直接依据结果输出严格 JSON。"
    ),
    tools=(_AUDIT_VRAM_PLAN_TOOL, _DISTRACTOR_INSPECT_TOOL),
    turns=(
        TurnSpec(
            turn_id="turn1_call_audit_vram_plan",
            user_prompt=(
                "请分两步完成如下任务：\n"
                "第一步：立即调用 `audit_vram_plan`（不要调用 `inspect_checkpoint`），严格传入以下参数：\n"
                "- `gpu_vram_mib`: 8192\n"
                "- `context_tokens`: 65536\n"
                "- `kv_format`: \"q8_0\"\n"
                "- `draft`: `{\"mode\": \"dflash2\", \"window\": 8, \"exact_sampling\": true}`\n"
                "- `flags`: `[\"chunked_kv\", \"ple_direct\"]`\n\n"
                "第二步：在收到工具返回结果后，不要再调用任何工具，直接输出单个 ```json 代码块，键名与类型严格为：\n"
                "- `status` (str): 工具返回的 status\n"
                "- `projected_vram_mib` (int): 预计显存占用\n"
                "- `headroom_mib` (int): 剩余余量\n"
                "- `deficit_mib` (int): 低于最小预留的缺口\n"
                "- `meets_reserve` (bool): 余量是否达到或超过 `min_reserve_mib`\n"
                "- `recommended_action` (str): 原样复制工具返回的建议动作\n"
            ),
            max_tokens=512,
            tool_choice="required",
            parallel_tools=False,
            expected_tool_calls=(
                ToolCallExpectation(
                    name="audit_vram_plan",
                    expected_args={
                        "gpu_vram_mib": 8192,
                        "context_tokens": 65536,
                        "kv_format": "q8_0",
                        "draft": {
                            "mode": "dflash2",
                            "window": 8,
                            "exact_sampling": True,
                        },
                        "flags": ["chunked_kv", "ple_direct"],
                    },
                    unordered_list_fields=("flags",),
                ),
            ),
            tool_responder=_respond_audit_vram_plan,
        ),
        TurnSpec(
            turn_id="turn2_continue_after_tool_result",
            user_prompt=None,
            max_tokens=512,
            tool_choice="auto",
            expect_no_tool_calls=True,
            expected_json={
                "status": "warn",
                "projected_vram_mib": 7940,
                "headroom_mib": 252,
                "deficit_mib": 260,
                "meets_reserve": False,
                "recommended_action": "reduce_window_to_4_or_enable_kv_blocks",
            },
        ),
    ),
    tags=("core", "strict_tools", "multi_turn"),
)

TOOL_STRICT_PARALLEL_AND_CHAINED = TaskSpec(
    id="tool_strict_parallel_and_chained_synthesis",
    domain="strict_tools",
    title="并行工具调用 + 链式摘要核对 + 原生工具结果续写阻断决策",
    description=(
        "Three-turn agentic tool chain using native tool-result continuations (content=None): "
        "(1) parallel calls to lookup_cohort_metric; (2) chained forced call to check_parity_gate "
        "passing both 64-hex hashes; (3) final release decision rejecting faster candidate on mismatch."
    ),
    system_prompt=(
        "你是发布门禁代理。严格遵守以下发布规则：即便候选方案更快，只要贪心输出摘要不一致（hashes_match=false），"
        "就必须拒绝批准（approved=false）。收到最终门禁结果后不要再调用工具，直接输出最终严格 JSON。"
    ),
    tools=(_LOOKUP_COHORT_METRIC_TOOL, _CHECK_PARITY_GATE_TOOL),
    turns=(
        TurnSpec(
            turn_id="turn1_parallel_metric_lookup",
            user_prompt=(
                "请严格按以下三步执行发布门禁检查：\n"
                "1. 本轮并行发起两次 `lookup_cohort_metric` 工具调用，分别查询 "
                "`cohort=\"baseline\"` 和 `cohort=\"candidate\"` 在 `workload=\"decode_1k\"` 下的 `metric=\"decode_tps\"`。\n"
                "2. 收到两次查询结果后，立即调用 `check_parity_gate`，把返回的完整 64 位十六进制 "
                "`output_sha256` 分别传入 `baseline_sha256` 和 `candidate_sha256`，且 `strict_greedy=true`。\n"
                "3. 收到 `check_parity_gate` 返回后，不要再调用任何工具，直接输出单个 ```json 代码块：\n"
                "   - `approved` (bool): 是否批准发布\n"
                "   - `speedup_ratio` (float): candidate / baseline 的 decode_tps 倍率（保留 1 位小数）\n"
                "   - `hashes_match` (bool): 两侧输出摘要是否一致\n"
                "   - `blocking_reason` (str): 工具返回的阻断原因字符串\n"
            ),
            max_tokens=512,
            tool_choice="auto",
            parallel_tools=True,
            expected_tool_calls=(
                ToolCallExpectation(
                    name="lookup_cohort_metric",
                    expected_args={
                        "cohort": "baseline",
                        "workload": "decode_1k",
                        "metric": "decode_tps",
                    },
                ),
                ToolCallExpectation(
                    name="lookup_cohort_metric",
                    expected_args={
                        "cohort": "candidate",
                        "workload": "decode_1k",
                        "metric": "decode_tps",
                    },
                ),
            ),
            tool_responder=_respond_release_tools,
        ),
        TurnSpec(
            turn_id="turn2_chained_parity_gate",
            user_prompt=None,
            max_tokens=512,
            tool_choice={"type": "function", "name": "check_parity_gate"},
            parallel_tools=False,
            expected_tool_calls=(
                ToolCallExpectation(
                    name="check_parity_gate",
                    expected_args={
                        "baseline_sha256": _BASELINE_SHA,
                        "candidate_sha256": _CANDIDATE_SHA,
                        "strict_greedy": True,
                    },
                ),
            ),
            tool_responder=_respond_release_tools,
        ),
        TurnSpec(
            turn_id="turn3_final_release_decision",
            user_prompt=None,
            max_tokens=512,
            tool_choice="auto",
            expect_no_tool_calls=True,
            expected_json={
                "approved": False,
                "speedup_ratio": 1.4,
                "hashes_match": False,
                "blocking_reason": "determinism_mismatch",
            },
            json_float_tol=1e-3,
        ),
    ),
    tags=("core", "strict_tools", "multi_turn", "parallel_tools"),
)

STRICT_TOOL_TASKS: tuple[TaskSpec, ...] = (
    TOOL_STRICT_MULTI_PARAM_PLAN_AUDIT,
    TOOL_STRICT_PARALLEL_AND_CHAINED,
)
