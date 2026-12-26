"""Account for single-request Qwen4 verification work, grouped by actual row count."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

# Each verified row goes through 40 MoE layers with top-8 routing.
_ROUTES_PER_ROW = 40 * 8
_TIMES = ("dur_ms", "draft_ms", "verify_ms", "commit_ms", "cpu_ms", "host_gap_ms")
_COUNTS = ("rows", "tokens", "cpu_experts", "gpu_experts", "htod_bytes", "swapped_experts")


def _validate(row: dict, identity: str) -> None:
    if row.get("mode") != "solo" or row.get("active_slots") != 1 or row.get("req_id") != identity:
        raise ValueError("Unexpected request or shared decode step")
    for field in _COUNTS:
        if type(row.get(field)) is not int or row[field] < 0:
            raise ValueError(f"Invalid counter {field}")
    for field in _TIMES:
        value = row.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid timing {field}")
    if not 0 < row["tokens"] <= row["rows"] or row["dur_ms"] == 0:
        raise ValueError("Incomplete verification step")
    if row["cpu_experts"] + row["gpu_experts"] != row["rows"] * _ROUTES_PER_ROW:
        raise ValueError("Missing or duplicated expert routes")


def _aggregate(steps: list[dict]) -> dict:
    stats = {k: sum(step[k] for step in steps) for k in (*_COUNTS, *_TIMES)}
    return {
        "steps": len(steps),
        **stats,
        "ms_per_step": stats["dur_ms"] / len(steps),
        "ms_per_forward_token": stats["dur_ms"] / stats["tokens"],
        "cpu_route_fraction": stats["cpu_experts"] / (stats["rows"] * _ROUTES_PER_ROW),
    }


def _check_windows(events: list[dict], identity: str, output_tokens: int) -> None:
    pending = []
    generated = 0
    for event in events:
        if event.get("kind") == "slow_step":
            _validate(event, identity)
            pending.append(event)
        if event.get("kind") != "decode_window":
            continue
        if event.get("req_id") != identity or event.get("steps") != len(pending):
            raise ValueError("Verification window is not tied to the same request and steps")
        for key in ("cpu_experts", "gpu_experts"):
            if event.get(key) != sum(step[key] for step in pending):
                raise ValueError("Window routes do not match its steps")
        # The engine accounts for the last sampled token on its final flush.
        count = sum(step["tokens"] for step in pending)
        if event.get("total_generated") == output_tokens:
            count += 1
        generated += count
        if count != event.get("tokens") or generated != event.get("total_generated"):
            raise ValueError("Window counts disagree with the committed prefix")
        pending.clear()
    if pending or generated != output_tokens:
        raise ValueError("Unfinished decode windows")


def _measured_steps(record: dict, events: list[dict]) -> list[dict]:
    identity = record.get("req_id")
    if not identity or record.get("reused") != 0 or record.get("read") != record.get("input"):
        raise ValueError("Expected a cold measured request with an ID")
    if record.get("finish") != "length" or record.get("limit") != record.get("output_tokens"):
        raise ValueError("Use a fixed-length run for verification accounting")
    steps = [r for r in events if r.get("kind") == "slow_step"]
    done = [r for r in events if r.get("kind") == "request_done"]
    if len(done) != 1 or done[0].get("req_id") != identity:
        raise ValueError("Missing or mismatched request completion")
    if (
        done[0].get("reused") != 0
        or done[0].get("prompt_read") != record["read"]
        or done[0].get("finish") != record["finish"]
    ):
        raise ValueError("Request completion does not match the measured cold input and finish")
    _check_windows(events, identity, record["output_tokens"])
    # The first sampled token follows the prefill logits. Only the remaining
    # generated positions have a matching verification forward step.
    if (
        not steps
        or sum(s["tokens"] for s in steps) + 1 != record["output_tokens"]
        or done[0].get("generated") != record["output_tokens"]
    ):
        raise ValueError("Trace does not cover every forward step")
    return steps


def summarize(records: Iterable[dict]) -> dict:
    """Report diagnostic intervals only. Concurrent CPU/GPU times overlap."""
    it = iter(records)
    config = next(it, {})
    plan = config.get("plan", {})
    if (
        config.get("phase") != "config"
        or not plan.get("trace_steps")
        or plan.get("concurrency") != 1
        or not str(config.get("model", "")).startswith("qwen4-35b-a3b")
    ):
        raise ValueError("Expected a single-request Qwen4 step profile")
    requests, traces = {}, {}
    for item in it:
        phase = item.get("phase")
        if phase in ("warmup", "measured"):
            index = item["index"]
            if index in requests:
                raise ValueError("Duplicate request index")
            requests[index] = item
        elif phase == "trace":
            index = item["after_index"]
            if index in traces or index not in requests:
                raise ValueError("Duplicate or orphan trace")
            traces[index] = item["events"]
        elif phase in ("failure", "replay") or (phase == "summary" and item.get("failed")):
            raise ValueError("Cannot combine failed requests or cache replay with cold timing")
    compared = []
    all_steps = []
    by_width = defaultdict(list)
    for index, record in requests.items():
        if record["phase"] != "measured":
            continue
        steps = _measured_steps(record, traces.get(index, []))
        all_steps.extend(steps)
        for step in steps:
            by_width[step["rows"]].append(step)
        compared.append(
            {
                "index": index,
                "input_sha256": record["input_sha256"],
                "output_sha256": record["output_sha256"],
                "generated": record["output_tokens"],
                "reported_decode_ms": record["decode_ms"],
                "startup_steps": _aggregate(steps[:10]),
            }
        )
    if not compared:
        raise ValueError("No measured requests")
    return {
        "scope": "measured_forward_steps_excluding_first_token",
        "diagnostic_only": True,
        "cpu_gpu_overlap": True,
        "binary": config["binary"],
        "requests": compared,
        "all": _aggregate(all_steps),
        "by_width": {str(n): _aggregate(by_width[n]) for n in sorted(by_width)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--json-out", type=Path)
    options = parser.parse_args()
    opener = gzip.open if options.input.suffix == ".gz" else open
    with opener(options.input, "rt", encoding="utf-8") as stream:
        result = summarize(map(json.loads, stream))
    if options.json_out:
        options.json_out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", "utf-8")
    print(json.dumps(result["all"], allow_nan=False))


if __name__ == "__main__":
    main()
