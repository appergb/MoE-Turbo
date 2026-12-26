"""Measure committed tokens and cold input separately. No model or driver dependencies."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict
from statistics import fmean
from typing import Protocol

from serving.generation.ports import Codec, Completion, Executor, Generation


class PromptCodec(Codec, Protocol):
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]: ...


TASKS = {
    "recall": "Long-range retrieval",
    "recall-object": "Long-range retrieval with a constrained JSON object",
    "code": "Implement a robust streaming CSV parser with quoted fields, escapes and tests in Python. Return complete working code.",
    "zh": "用中文分析下列仓库里数据处理函数的复杂度和可能的边界情况，并实现一套完整的改进版本，包含示例和单元测试。",
    "reasoning": "Prove the correctness of a stable concurrent merge of ordered event streams with bounded memory. Discuss counterexamples and include pseudocode.",
    "tool": "Use the declared inspect_module function to inspect the first affected module before deciding what to change.",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_module",
            "description": "Inspect one source module with its dependencies.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }
]


def prompt(codec: PromptCodec, kind: str, length: int, trial: int, effort: str) -> list[int]:
    if kind == "recall-object":
        raise ValueError("Structured retrieval requires a format provider")
    if kind == "recall":
        from .recall import make

        return make(codec, length, trial, effort)
    tools = TOOLS if kind == "tool" else None
    messages = [{"role": "user", "content": f"Work item {trial:06d}.\n{TASKS[kind]}"}]
    if length == 0:
        return codec.render(messages, tools, effort)
    # Insert ordinary tokens, leaving the original template and generation suffix untouched.
    marker = "source_unit_marker"
    messages[0]["content"] = [
        {"type": "text", "text": f"Work item {trial:06d}. Source material:\n"},
        {"type": "text", "text": marker},
        {"type": "text", "text": "\n" + TASKS[kind]},
    ]
    ids = codec.render(messages, tools, effort)
    key = codec.tokenize_segment(marker)
    i = next(i for i in range(len(ids)) if ids[i : i + len(key)] == key)
    needed = length - len(ids) + len(key)
    if needed < 0:
        raise ValueError(f"Length {length} cannot hold this workload")
    body = []
    n = trial * 100000
    while len(body) < needed:
        lines = [
            f"def normalize_{j}(samples, offset={j % 253}):\n"
            f"    return [value * {j % 19 + 1} + offset for value in samples if value is not None]\n"
            for j in range(n, n + min(512, 1 + (needed - len(body)) // 32))
        ]
        body.extend(codec.tokenize_segment("\n".join(lines)))
        n += len(lines)
    return ids[:i] + body[:needed] + ids[i + len(key) :]


def token_digest(ids: list[int]) -> str:
    import array
    import sys

    values = array.array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values).hexdigest()


def timed(
    worker: Executor,
    ids: list[int],
    limit: int,
    sampling: dict,
    request_id: str | None = None,
    *,
    grammar: tuple | None = None,
) -> tuple[dict, list[int]]:
    request = Generation(ids, limit, sampling, request_id=request_id, grammar=grammar)
    output: list[int] = []
    clock = time.perf_counter_ns
    first = last = None
    final = None
    gaps = []
    start = clock()
    for event in worker.run(request):
        if final is not None:
            raise RuntimeError("Received data after the terminal event")
        if isinstance(event, Completion):
            final = event
            continue
        now = clock()
        if first is None:
            first = now
        if last is not None:
            gaps.append((now - last) / 1e6)
        output.append(event)
        last = now
    end = clock()
    if (
        final is None
        or not output
        or final.output_tokens != len(output)
        or final.prompt_tokens != len(ids)
        or len(output) > limit
    ):
        raise RuntimeError("Incomplete token stream")
    if not (
        0 <= final.reused <= len(ids)
        and final.read >= 0
        and 0 <= final.accepted <= final.offered
        and 0 <= final.expert_hits <= final.expert_requests
    ):
        raise RuntimeError("Inconsistent engine counters")
    if any(t < 0 or not math.isfinite(t) for t in (final.prefill_ms, final.decode_ms)):
        raise RuntimeError("Invalid duration")
    gaps.sort()

    def pct(p: float) -> float | None:
        return gaps[math.ceil(p * len(gaps)) - 1] if gaps else None

    n = len(output)
    if final.read + final.reused != len(ids):
        kind = "Cached" if final.reused else "Cold"
        raise RuntimeError(f"{kind} input accounting mismatch")
    if final.read and final.prefill_ms <= 0 or n > 1 and final.decode_ms <= 0:
        raise RuntimeError("Missing benchmark duration")
    fresh = final.read
    return {
        **asdict(final),
        "input_sha256": token_digest(ids),
        "output_sha256": token_digest(output),
        "limit": limit,
        "wall_ms": (end - start) / 1e6,
        "wall_start_ms": start / 1e6,
        "wall_end_ms": end / 1e6,
        "req_id": request_id,
        "ttft_ms": (first - start) / 1e6,
        "gap_p50_ms": pct(0.50),
        "gap_p95_ms": pct(0.95),
        "gap_p99_ms": pct(0.99),
        "prefill_tps": fresh * 1000 / final.prefill_ms if fresh and final.prefill_ms > 0 else None,
        "decode_tps": n * 1000 / final.decode_ms if final.decode_ms > 0 else None,
        "decode_steps_tps": (n - 1) * 1000 / final.decode_ms
        if n > 1 and final.decode_ms > 0
        else None,
        "observed_tps": (n - 1) * 1e9 / (last - first) if n > 1 and last > first else None,
    }, output


def summarize(samples: list[dict]) -> dict:
    measured = [s for s in samples if s.get("phase") == "measured"]
    result = {
        "runs": len(measured),
        "failed": sum("error" in s for s in measured),
        "unexpected_reuse": sum(s.get("reused", 0) > 0 for s in measured),
    }
    cold = [s for s in measured if s.get("reused") == 0 and "error" not in s]
    for key in ("decode_tps", "observed_tps", "prefill_tps", "ttft_ms"):
        values = [s[key] for s in cold if s.get(key) is not None]
        result[key] = {"n": len(values), "mean": fmean(values) if values else None}
    for phase, tokens, elapsed in (
        ("prefill_tps", "read", "prefill_ms"),
        ("decode_tps", "output_tokens", "decode_ms"),
    ):
        ms = math.fsum(s[elapsed] for s in cold)
        result[phase]["total_tokens_per_s"] = (
            sum(s[tokens] for s in cold) * 1000 / ms if ms else None
        )
    return result
