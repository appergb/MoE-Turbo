"""Merge CUPTI per-kernel timings. Require matched complete single-request records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable


def aggregate(lines: Iterable[str], *, skip: int, phase: str = "decode") -> dict:
    if phase not in ("prefill", "decode"):
        raise ValueError("Unknown profiling phase")
    is_prefill = phase == "prefill"
    prefix = "MTPP\t" if is_prefill else "MTGPU\t"
    if skip < 0:
        raise ValueError("Warmup count must be nonnegative")
    requests = {}
    for line in lines:
        if not line.startswith(prefix):
            continue
        _, kind, request, *data = line.strip().split("\t")
        index = int(request)
        if kind == phase:
            if index != len(requests) + 1:
                raise ValueError("Non-contiguous CUPTI request stream")
            tokens, elapsed, busy, count, drops, missing, error = map(int, data)
            if (
                tokens < (1 if is_prefill else 2)
                or count < 1
                or not 0 < busy <= elapsed
                or drops
                or missing
                or error
            ):
                raise ValueError(f"Incomplete CUPTI capture at request {index}")
            requests[index] = {
                "tokens": tokens,
                "elapsed": elapsed,
                "busy": busy,
                "count": count,
                "rows": {},
            }
        elif kind == "kernel" and index in requests and index == len(requests):
            calls, nanos, longest, graphs, name = data
            n, t, peak, g = map(int, (calls, nanos, longest, graphs))
            rows = requests[index]["rows"]
            if not name or name in rows or n <= 0 or not 0 <= g <= n or not 0 <= peak <= t:
                raise ValueError("Invalid or duplicated kernel row")
            rows[name] = (n, t, peak, g)
        else:
            raise ValueError("Orphaned CUPTI timing")
    if len(requests) <= skip:
        raise ValueError("No measured profiles")
    totals = defaultdict(lambda: [0, 0, 0, 0])
    generated = duration = active = 0
    for index, item in requests.items():
        rows = item["rows"]
        if (
            sum(r[0] for r in rows.values()) != item["count"]
            or sum(r[1] for r in rows.values()) < item["busy"]
        ):
            raise ValueError("Truncated or invalid profile")
        if index <= skip:
            continue
        generated += item["tokens"]
        duration += item["elapsed"]
        active += item["busy"]
        for name, (calls, nanos, peak, graphs) in rows.items():
            entry = totals[name]
            entry[0] += calls
            entry[1] += nanos
            entry[2] = max(entry[2], peak)
            entry[3] += graphs
    results = []
    for name, (calls, nanos, peak, graphs) in sorted(totals.items(), key=lambda pair: -pair[1][1]):
        results.append(
            {
                "name": name,
                "calls": calls,
                "graph_calls": graphs,
                "kernel_ms": nanos / 1e6,
                "longest_us": peak / 1e3,
                "mean_us": nanos / (1e3 * calls),
                ("us_per_read_token" if is_prefill else "us_per_output_token"): nanos
                / (1e3 * generated),
            }
        )
    return {
        "diagnostic_only": True,
        "phase": phase,
        "warmups": skip,
        "requests": len(requests) - skip,
        ("new_input_tokens" if is_prefill else "committed_tokens"): generated,
        "elapsed_ms": duration / 1e6,
        "kernel_union_ms": active / 1e6,
        "no_kernel_ms": (duration - active) / 1e6,
        "kernels": results,
    }
