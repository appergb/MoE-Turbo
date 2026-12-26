"""Check saved evidence before converting it into model observations."""

from __future__ import annotations

import math
from typing import Any

from ..domain.models import TaskSpec


def recording_error(
    raw: dict[str, Any], task: TaskSpec, index: int, metadata: dict[str, Any] | None
) -> str | None:
    for field in ("prompt_tokens", "output_tokens", "reasoning_tokens", "read", "reused"):
        if field in raw and (type(raw[field]) is not int or not 0 <= raw[field] <= 2**63 - 1):
            return f"Invalid token count in {field}"
    for field in ("wall_ms", "prefill_ms", "decode_ms"):
        ms = raw.get(field, 0)
        if type(ms) not in (float, int) or not 0 <= ms <= 2**63 - 1 or not math.isfinite(ms):
            return f"Invalid duration in {field}"
    prompt, reused = raw.get("prompt_tokens", 0), raw.get("reused", 0)
    if reused > prompt or ("read" in raw and raw["read"] + reused != prompt):
        return "Recorded prefix and fresh input counts do not cover the prompt"
    ids = raw.get("output_token_ids", ())
    if not isinstance(ids, (tuple, list)) or any(type(t) is not int or t < 0 for t in ids):
        return "Invalid recorded output token IDs"
    if ids and len(ids) != raw.get("output_tokens"):
        return "Recorded output count differs from the saved token sequence"
    if metadata and "max_tokens_by_task" in metadata:
        by_task = metadata["max_tokens_by_task"]
        limits = by_task.get(task.id) if isinstance(by_task, dict) else None
        if (
            not isinstance(limits, (list, tuple))
            or len(limits) != len(task.turns)
            or type(limits[index]) is not int
            or limits[index] < 1
            or "output_tokens" not in raw
            or raw["output_tokens"] > limits[index]
        ):
            return "Missing, invalid or exceeded generation budget"
    calls = raw.get("tool_calls", ())
    if not isinstance(calls, (list, tuple)):
        return "Tool calls must be an array"
    for call in calls:
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not call["name"].strip()
            or not isinstance(call.get("arguments", {}), dict)
            or ("id" in call and (not isinstance(call["id"], str) or not call["id"]))
        ):
            return "Malformed recorded tool call"
    return None
