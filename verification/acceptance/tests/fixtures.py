"""Small synthetic JSONL fixture builders for unit and CLI testing.

All records generated here explicitly carry `synthetic: true` in config.
They test evaluator logic only and MUST NEVER be treated as real model or GPU evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..domain.statistics import token_digest


def sha_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def make_hardware(**overrides: Any) -> dict[str, Any]:
    hw: dict[str, Any] = {
        "name": "Synthetic-OS 26100",
        "gpu": "Synthetic GPU 8GB",
        "total_mib": 8192,
        "free_mib": 7400,
        "ram_mib": 32768,
        "available_mib": 24000,
        "physical_cores": 12,
        "logical_cores": 24,
        "driver": "560.00",
        "architecture": "8.9",
        "cpu": "Synthetic CPU",
    }
    hw.update(overrides)
    return hw


def make_plan(**overrides: Any) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "context": 32768,
        "draft": "mtp",
        "window": 4,
        "threads": 12,
        "concurrency": 1,
        "prompt_batch": 1024,
        "prefill_pipeline": True,
        "reserve_mib": 512,
        "kv": "q8_0",
        "kv_blocks": 0,
        "kv_stage_above": 1024,
        "ple_direct": False,
        "pin_mib": None,
        "prefix_mib": 0,
        "expert_swaps": 64,
        "strategy": "doorbell",
        "resident": None,
        "vram_pool": False,
        "kv_whole": False,
        "chunked_kv": False,
        "exact_sampling": True,
        "fixed_costs": True,
        "force_window": False,
        "draft_cut": "off",
        "diagnostic": False,
        "pin_workers": False,
        "compact_index": False,
        "draft_screen": False,
    }
    plan.update(overrides)
    return plan


def make_config(
    *,
    model: str = "synthetic/qwen4-fixture",
    binary: str | None = None,
    hardware: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
    effort: str = "off",
    seed: int = 42,
    **extra: Any,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "phase": "config",
        "model": model,
        "hardware": hardware if hardware is not None else make_hardware(),
        "plan": plan if plan is not None else make_plan(),
        "binary": binary or sha_label("synthetic-binary-v1"),
        "effort": effort,
        "seed": seed,
        "synthetic": True,
    }
    cfg.update(extra)
    return cfg


def make_ready(*, capacity: int = 32768, slots: int = 1, elapsed_s: float = 1.2) -> dict[str, Any]:
    return {"phase": "ready", "elapsed_s": elapsed_s, "capacity": capacity, "slots": slots}


def make_sample(
    *,
    phase: str = "measured",
    case: str = "code",
    run: int = 0,
    index: int = 1,
    input_tokens: int = 2048,
    output_tokens: int = 128,
    limit: int = 128,
    reused: int = 0,
    read: int | None = None,
    prefill_ms: float = 500.0,
    decode_ms: float = 800.0,
    finish: str = "length",
    accepted: int = 40,
    offered: int = 80,
    expert_hits: int = 900,
    expert_requests: int = 1000,
    input_label: str | None = None,
    output_ids: list[int] | None = None,
    output_label: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    actual_read = (input_tokens - reused) if read is None else read
    fresh = min(input_tokens - reused, actual_read)
    prefill_tps = (fresh * 1000.0 / prefill_ms) if fresh > 0 and prefill_ms > 0 else None
    decode_tps = (output_tokens * 1000.0 / decode_ms) if decode_ms > 0 else None
    observed_tps = (
        ((output_tokens - 1) * 1000.0 / (decode_ms * 1.02))
        if output_tokens > 1 and decode_ms > 0
        else None
    )
    in_sha = sha_label(input_label or f"in:{case}:{input_tokens}:{index}")
    if output_ids is not None:
        out_sha = token_digest(output_ids)
        output_tokens = len(output_ids)
        decode_tps = (output_tokens * 1000.0 / decode_ms) if decode_ms > 0 else None
    else:
        out_sha = sha_label(output_label or f"out:{case}:{input_tokens}:{index}")

    row: dict[str, Any] = {
        "phase": phase,
        "case": case,
        "run": run,
        "input": input_tokens,
        "index": index,
        "finish": finish,
        "prompt_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reused": reused,
        "read": actual_read,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "accepted": accepted,
        "offered": offered,
        "expert_hits": expert_hits,
        "expert_requests": expert_requests,
        "input_sha256": in_sha,
        "output_sha256": out_sha,
        "limit": limit,
        "wall_ms": prefill_ms + decode_ms + 5.0,
        "ttft_ms": prefill_ms + 3.0,
        "gap_p50_ms": 6.0,
        "gap_p95_ms": 9.0,
        "gap_p99_ms": 11.0,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "observed_tps": observed_tps,
    }
    row.update(overrides)
    return row


def write_jsonl(path: Path, records: list[dict[str, Any] | str]) -> Path:
    lines = [
        rec if isinstance(rec, str) else json.dumps(rec, ensure_ascii=False, allow_nan=False)
        for rec in records
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
