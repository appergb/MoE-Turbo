"""Break down measured decode windows only when the entire request is accounted for."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from ..domain.models import SampleRow, TraceEvent

DURATIONS = ("dur_ms", "draft_ms", "verify_ms", "commit_ms", "host_gap_ms", "cpu_ms")
COUNTS = ("steps", "tokens", "total_generated", "cpu_experts", "gpu_experts", "htod_bytes")
PREFETCH = {
    "issued": "runahead_issued",
    "matched": "runahead_hit",
    "wasted": "runahead_waste",
    "hint_bytes": "runahead_read_bytes",
    "breaker_trips": "runahead_trips",
}


def _complete(events: list[dict], tokens: int) -> bool:
    generated = 0
    for event in events:
        for key in DURATIONS:
            value = event.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                return False
        if any(type(event.get(k)) is not int or event[k] < 0 for k in COUNTS):
            return False
        if any(type(event.get(k, 0)) is not int or event.get(k, 0) < 0 for k in PREFETCH.values()):
            return False
        generated += event["tokens"]
        if event["total_generated"] != generated:
            return False
    return generated == tokens and sum(e["steps"] for e in events) > 0


def measured_windows(samples: Sequence[SampleRow], traces: Sequence[TraceEvent]) -> dict:
    groups = defaultdict(list)
    for event in traces:
        key = event.raw.get("req_id")
        if event.kind == "decode_window" and isinstance(key, str):
            groups[event.source, key].append(event.raw)
    results = []
    prefetch: Counter[str] = Counter()
    for row in samples:
        events = groups[row.source, f"measured-{row.index}"]
        if (
            row.phase != "measured"
            or row.concurrent_group
            or not _complete(events, row.output_tokens)
        ):
            continue
        steps = sum(event["steps"] for event in events)
        # Only window deltas belong here. request_done repeats the lifetime
        # totals for this request and also appears for warm-up and replay.
        for key, field in PREFETCH.items():
            prefetch[key] += sum(event.get(field, 0) for event in events)
        timings = {
            key: round(sum(float(event[key]) for event in events) / steps, 5) for key in DURATIONS
        }
        results.append(
            {
                "source": row.source,
                "index": row.index,
                "case": row.case,
                "input": row.input_tokens,
                "rounds": steps,
                "committed_tokens_per_round": round(row.output_tokens / steps, 5),
                "ms_per_round": timings,
                "cpu_experts_per_round": round(sum(e["cpu_experts"] for e in events) / steps, 4),
                "gpu_experts_per_round": round(sum(e["gpu_experts"] for e in events) / steps, 4),
                "htod_mib": round(sum(e["htod_bytes"] for e in events) / (1024**2), 3),
            }
        )
    resolved = prefetch["matched"] + prefetch["wasted"]
    return {
        "measured": len(samples),
        "complete": len(results),
        "cpu_ms_overlaps_verify": True,
        "cold_prefetch": {
            **{key: prefetch[key] for key in PREFETCH},
            "route_match_rate": round(prefetch["matched"] / resolved, 6) if resolved else None,
        },
        "requests": results,
    }
