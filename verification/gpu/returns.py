"""Summarize one process's Doorbell timings. CPU and GPU intervals overlap."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

_FIELDS = {
    "bell_return": ("rows", "calls", "bytes", "wait_ns", "merge_ns", "longest_ns"),
    "bell_cpu": (
        "rows",
        "calls",
        "routes",
        "groups",
        "weight_bytes",
        "prep_ns",
        "gate_ns",
        "down_ns",
    ),
}


def _read(lines: Iterable[str]) -> dict:
    groups = {key: {} for key in _FIELDS}
    for line in lines:
        if not line.startswith("moe-turbo: bell_"):
            continue
        _, name, *words = line.split()
        if name not in _FIELDS:
            continue
        row = {}
        for word in words:
            key, _, value = word.partition("=")
            if key in row or not value.isascii() or not value.isdigit() or len(value) > 20:
                raise ValueError("Malformed or duplicate Doorbell field")
            row[key] = int(value)
        if set(row) != set(_FIELDS[name]):
            raise ValueError("Unexpected Doorbell counters")
        width, calls = row["rows"], row["calls"]
        if not 1 <= width <= 16 or not calls or width in groups[name]:
            raise ValueError("Missing or duplicate Doorbell bucket")
        if name == "bell_return":
            if row["bytes"] != calls * width * 2048 * 4:
                raise ValueError("Payload disagrees with Qwen4 row size")
            if not 0 < row["longest_ns"] <= row["wait_ns"] + row["merge_ns"]:
                raise ValueError("Invalid GPU timing interval")
        elif (
            not calls <= row["groups"] <= row["routes"] <= calls * width * 8
            or not row["weight_bytes"]
        ):
            raise ValueError("Invalid cold-expert multiplicity")
        groups[name][width] = row
    if not all(groups.values()):
        raise ValueError("Missing CPU or GPU return profile")
    if {k: v["calls"] for k, v in groups["bell_cpu"].items()} != {
        k: v["calls"] for k, v in groups["bell_return"].items()
    }:
        raise ValueError("CPU and GPU return call counts disagree by verification width")
    return groups


def summarize(lines: Iterable[str]) -> dict:
    groups = _read(lines)
    gpu = groups["bell_return"]
    cpu = groups["bell_cpu"]
    wait = sum(x["wait_ns"] for x in gpu.values())
    merge = sum(x["merge_ns"] for x in gpu.values())
    routes = sum(x["routes"] for x in cpu.values())
    unique = sum(x["groups"] for x in cpu.values())
    return {
        "diagnostic_only": True,
        "scope": "process_including_warmup",
        "cpu_gpu_overlap": True,
        "gpu_ack_wait_ms": wait / 1e6,
        "gpu_payload_merge_ms": merge / 1e6,
        "gpu_wait_fraction": wait / (wait + merge),
        "gpu_return_calls": sum(x["calls"] for x in gpu.values()),
        "cpu_dispatch_calls": sum(x["calls"] for x in cpu.values()),
        "cpu_routes_per_group": routes / unique,
        "cpu_logical_weight_bytes": sum(x["weight_bytes"] for x in cpu.values()),
        "cpu_stage_ms": {
            key: sum(x[key + "_ns"] for x in cpu.values()) / 1e6 for key in ("prep", "gate", "down")
        },
        "gpu_by_rows": [gpu[k] for k in sorted(gpu)],
        "cpu_by_rows": [cpu[k] for k in sorted(cpu)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as log:
        result = summarize(log)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_by_rows")}))


if __name__ == "__main__":
    main()
