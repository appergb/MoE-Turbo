"""Deterministic four-domain benchmark definitions with verifiable reference continuations.

All prompts and reference continuations are self-contained public synthetic tasks
(no user conversations, no training data, no private inference logs).
"""

from __future__ import annotations

import ast
import inspect
import itertools
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CaseSpec:
    sample_id: str
    domain: str
    description: str
    user_prompt: str
    assistant_message: dict[str, Any]
    tools: tuple[dict[str, Any], ...] | None = None
    reasoning_effort: str = "off"


ROLLOUT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "region": {"type": "string", "enum": ["cn-shanghai", "us-west-2"]},
        "replicas": {"type": "integer", "minimum": 1},
        "canary": {
            "type": "object",
            "properties": {
                "percent": {"type": "integer", "minimum": 1, "maximum": 100},
                "max_error": {"type": "number", "minimum": 0, "maximum": 1},
                "rollback": {"type": "boolean"},
            },
            "required": ["percent", "max_error", "rollback"],
            "additionalProperties": False,
        },
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["service", "region", "replicas", "canary", "tags"],
    "additionalProperties": False,
}

ROLLOUT_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "schedule_rollout",
            "description": "Schedule a staged service rollout.",
            "parameters": ROLLOUT_TOOL_SCHEMA,
        },
    },
)

EXPECTED_TOOL_ARGUMENTS: dict[str, Any] = {
    "service": "billing-api",
    "region": "cn-shanghai",
    "replicas": 6,
    "canary": {"percent": 10, "max_error": 0.005, "rollback": True},
    "tags": ["v3", "canary"],
}

CASE_SPECS: tuple[CaseSpec, ...] = (
    CaseSpec(
        sample_id="code_merge_intervals",
        domain="code",
        description="Implement closed integer interval merging without input mutation.",
        user_prompt=(
            "Write a Python function `merge_intervals(intervals)` that merges overlapping "
            "or touching closed integer intervals `(start, end)` and returns them sorted by start. "
            "Return `[]` for empty input without mutating the input list. "
            "Output only the Python function."
        ),
        assistant_message={
            "role": "assistant",
            "content": (
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    merged = []\n"
                "    for start, end in sorted(intervals):\n"
                "        if not merged or start > merged[-1][1]:\n"
                "            merged.append((start, end))\n"
                "        else:\n"
                "            merged[-1] = (merged[-1][0], max(merged[-1][1], end))\n"
                "    return merged"
            ),
        },
    ),
    CaseSpec(
        sample_id="logic_schedule_deduction",
        domain="logic",
        description="Deduce unique four-slot job ordering from four constraints.",
        user_prompt=(
            "Four jobs A, B, C, D run in slots 1, 2, 3, 4 (one per slot).\n"
            "Rules: (1) A < B; (2) slot(C) = slot(D) + 1; (3) B != 4; (4) D != 1.\n"
            "Give concise numbered deduction steps and end with "
            "`Answer: 1=..., 2=..., 3=..., 4=...`."
        ),
        assistant_message={
            "role": "assistant",
            "content": (
                "1. Since C follows D directly and D != 1, (D, C) is (2, 3) or (3, 4).\n"
                "2. If (D, C) = (2, 3), A < B forces A = 1 and B = 4, violating B != 4.\n"
                "3. Thus (D, C) = (3, 4), and A < B gives A = 1, B = 2.\n"
                "Answer: 1=A, 2=B, 3=D, 4=C"
            ),
        },
    ),
    CaseSpec(
        sample_id="tool_rollout_plan",
        domain="tool",
        description="Emit structured tool call with nested object, enum, float, bool, and array.",
        user_prompt=(
            "Call `schedule_rollout` for service `billing-api`, region `cn-shanghai`, "
            "`replicas` 6, `canary` `{percent: 10, max_error: 0.005, rollback: true}`, "
            "and `tags` `[\"v3\", \"canary\"]`."
        ),
        assistant_message={
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "schedule_rollout",
                        "arguments": json.dumps(
                            EXPECTED_TOOL_ARGUMENTS,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        },
        tools=ROLLOUT_TOOLS,
    ),
    CaseSpec(
        sample_id="zh_cache_consistency",
        domain="zh",
        description="Explain page-aligned prefix cache reuse and causal invalidation in Chinese.",
        user_prompt=(
            "某离线推理系统每页缓存保存 16 个词元。当前请求有 50 个输入词元，"
            "前 32 个与历史完全一致，第 33 个发生变化。系统仅按完整页复用缓存。"
            "请用简洁中文分三点回答：1）可复用页数与词元数；2）需重算范围（从第 1 个起算）"
            "与数量；3）为何不能复用第 3 页。"
        ),
        assistant_message={
            "role": "assistant",
            "content": (
                "1. 可复用 2 个完整页，共 32 个词元。\n"
                "2. 需重算第 33 至第 50 个词元，共 18 个词元。\n"
                "3. 第 3 页包含第 33 至第 48 个词元，第 33 个词元改变后，"
                "因果注意力下其后的键值状态全部改变，故不能复用第 3 页。"
            ),
        },
    ),
)


def _reference_merge_intervals(intervals):
    if not intervals:
        return []
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def verify_reference_correctness() -> None:
    """Programmatically verify that every reference continuation is objectively correct."""
    by_id = {spec.sample_id: spec for spec in CASE_SPECS}

    # 1. Verify reference Python implementation matches AST and passes correctness checks.
    code_text = by_id["code_merge_intervals"].assistant_message["content"]
    ref_source = inspect.getsource(_reference_merge_intervals).replace(
        "def _reference_merge_intervals(", "def merge_intervals(", 1
    )
    assert ast.dump(ast.parse(code_text)) == ast.dump(ast.parse(ref_source))
    assert code_text == ref_source.rstrip()
    original = [(5, 7), (1, 3), (3, 4), (-2, -1), (2, 6)]
    snapshot = list(original)
    assert _reference_merge_intervals([]) == []
    assert _reference_merge_intervals([(4, 4)]) == [(4, 4)]
    assert _reference_merge_intervals(original) == [(-2, -1), (1, 7)]
    assert original == snapshot
    assert _reference_merge_intervals([(1, 10), (2, 4), (11, 12)]) == [(1, 10), (11, 12)]

    # 2. Verify unique deductive solution for logic_schedule_deduction.
    solutions = []
    for perm in itertools.permutations(("A", "B", "C", "D")):
        slot = {job: idx + 1 for idx, job in enumerate(perm)}
        if (
            slot["A"] < slot["B"]
            and slot["C"] == slot["D"] + 1
            and slot["B"] != 4
            and slot["D"] != 1
        ):
            solutions.append(perm)
    assert solutions == [("A", "B", "D", "C")]
    logic_answer = by_id["logic_schedule_deduction"].assistant_message["content"]
    assert logic_answer.endswith("Answer: 1=A, 2=B, 3=D, 4=C")

    # 3. Verify Chinese page-alignment arithmetic & conclusions for zh_cache_consistency.
    page_size, total_tokens, prefix_match = 16, 50, 32
    reusable_pages = prefix_match // page_size
    reusable_tokens = reusable_pages * page_size
    recompute_start = reusable_tokens + 1
    recompute_count = total_tokens - reusable_tokens
    page3_end = 3 * page_size
    zh_answer = by_id["zh_cache_consistency"].assistant_message["content"]
    assert (reusable_pages, reusable_tokens, recompute_start, recompute_count, page3_end) == (
        2,
        32,
        33,
        18,
        48,
    )
    assert "2 个完整页" in zh_answer and "32 个词元" in zh_answer
    assert "第 33 至第 50 个词元" in zh_answer and "18 个词元" in zh_answer
    assert "第 33 至第 48 个词元" in zh_answer

    # 4. Verify structured tool arguments match schema strictly.
    tool_calls = by_id["tool_rollout_plan"].assistant_message["tool_calls"]
    assert len(tool_calls) == 1
    fn = tool_calls[0]["function"]
    assert fn["name"] == "schedule_rollout"
    args = json.loads(fn["arguments"])
    assert args == EXPECTED_TOOL_ARGUMENTS
    _validate_rollout_args(args)


def _validate_rollout_args(args: dict[str, Any]) -> None:
    expected_keys = {"service", "region", "replicas", "canary", "tags"}
    if set(args) != expected_keys:
        raise AssertionError(f"Unexpected keys: {set(args)}")
    assert isinstance(args["service"], str) and args["service"] == "billing-api"
    assert args["region"] in ("cn-shanghai", "us-west-2")
    assert isinstance(args["replicas"], int) and not isinstance(args["replicas"], bool)
    assert args["replicas"] >= 1
    canary = args["canary"]
    assert isinstance(canary, dict) and set(canary) == {"percent", "max_error", "rollback"}
    assert isinstance(canary["percent"], int) and 1 <= canary["percent"] <= 100
    assert isinstance(canary["max_error"], (int, float)) and 0.0 <= canary["max_error"] <= 1.0
    assert isinstance(canary["rollback"], bool)
    assert isinstance(args["tags"], list) and all(isinstance(t, str) for t in args["tags"])
    try:
        import jsonschema

        jsonschema.validate(instance=args, schema=ROLLOUT_TOOL_SCHEMA)
    except ImportError:  # pragma: no cover
        pass
