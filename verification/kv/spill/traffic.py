"""Summarize the engine's final KV counters without exporting prompts or arbitrary log fields."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

_EXTENSIONS = {
    "kv_claim": ("early_calls", "probe_us", "submit_us"),
    "kv_anticipate": ("qkv_submitted", "qkv_budget_skips"),
}

_FIELDS = {
    "kv_read": ("rows", "batch", "context"),
    "kv_claim": ("calls", "projected", "copied", "wait_us", "gather_us", *_EXTENSIONS["kv_claim"]),
    "kv_ahead": ("exact", "forecast", "used_next", "misses"),
    "kv_decode_cache": (
        "leases",
        "peak",
        "slots",
        "fence_us",
        "probes",
        "hits",
        "stores",
        "evictions",
        "suppressed",
    ),
    "kv_pages": ("recycled", "hits", "allocs", "peak"),
    "kv_layer_reuse": ("calls", "views", "prefix", "mapped"),
    "kv_layers": (
        "requested",
        "issued",
        "ready",
        "joined",
        "wasted",
        "fallback",
        "peak",
        "reads",
        "bytes",
        "pipelined",
    ),
    "kv_cold": (
        "sealed",
        "restored",
        "reads",
        "demanded",
        "hints",
        "used",
        "ready",
        "joined",
        "io_bytes",
        "reused",
        "hint_reads",
        "overlapped",
        "block_bytes",
        "peak_live",
        "staging",
        "shared",
    ),
    "kv_anticipate": (
        "demanded",
        "reuse",
        "ready",
        "late_join",
        "on_demand",
        "issued",
        "wasted_evict",
        "wasted_inval",
        "cancelled",
        "io_ops",
        "io_bytes",
        "gap_bytes",
        "coalesced",
        "staging_peak",
        "inflight_peak",
        "hot_prot_hits",
        "hot_prot_saved",
        "gate_throttles",
        "exact_sub_ready",
        "exact_qkv_ready",
        "temporal_ready",
        "spatial_ready",
        "gap_ready",
        "shared",
        *_EXTENSIONS["kv_anticipate"],
    ),
}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _cold(row: dict[str, int]) -> dict:
    remaining = row["demanded"] - row["reused"]
    if not (
        row["ready"] <= row["used"] <= min(row["hints"], remaining)
        and row["overlapped"] <= row["hints"]
        and row["hint_reads"] <= min(row["reads"], row["hints"])
        and row.get("shared", 0) <= remaining - row["used"]
        and row["reads"] + row["joined"] + row.get("shared", 0)
        == remaining - row["used"] + row["hints"]
        and row["block_bytes"] in (4352, 8192)
        and row["io_bytes"] % 4096 == 0
        and row["io_bytes"] >= (row["reads"] + row["joined"]) * row["block_bytes"]
    ):
        raise ValueError("Inconsistent cold KV accounting")
    return {
        **row,
        "non_reused_demand": remaining,
        "late_hint_joins": row["used"] - row["ready"],
        "on_demand_blocks": remaining - row["used"],
        "ready_fraction_of_hints": _ratio(row["ready"], row["hints"]),
        "ready_fraction_of_non_reused_demand": _ratio(row["ready"], remaining),
        "ready_fraction_of_all_demand": _ratio(row["ready"], row["demanded"]),
    }


def _anticipation(row: dict[str, int], cold: dict) -> dict:
    """Cross-check both log lines, including hints still in flight at shutdown."""
    fields = {
        "demanded": "demanded",
        "reuse": "reused",
        "ready": "ready",
        "late_join": "late_hint_joins",
        "on_demand": "on_demand_blocks",
        "issued": "hints",
        "io_ops": "reads",
        "io_bytes": "io_bytes",
        "coalesced": "joined",
        "shared": "shared",
    }
    if any(row.get(a, 0) != cold.get(b, 0) for a, b in fields.items()):
        raise ValueError("Cold KV and anticipation counters disagree")
    if (
        "qkv_submitted" in row
        and not row["exact_qkv_ready"] <= row["qkv_submitted"] <= row["issued"]
    ):
        raise ValueError("Invalid early QKV submission count")
    if sum(row[k] for k in row if k.endswith("_ready")) != row["ready"]:
        raise ValueError("KV anticipation sources disagree with ready hits")
    retired = sum(
        row[k] for k in ("ready", "late_join", "wasted_evict", "wasted_inval", "cancelled")
    )
    if retired > row["issued"] or row["gap_bytes"] > row["io_bytes"] or row["inflight_peak"] > 64:
        raise ValueError("Inconsistent KV anticipation accounting")
    return {
        **row,
        "unresolved": row["issued"] - retired,
        "ready_fraction_of_all_demand": _ratio(row["ready"], row["demanded"]),
        "ready_fraction_of_hints": _ratio(row["ready"], row["issued"]),
    }


def _layers(row: dict[str, int]) -> dict:
    hits = row["ready"] + row["joined"]
    if (
        hits + row["wasted"] != row["issued"]
        or hits > row["requested"]
        or row.get("pipelined", 0) > row["reads"]
        or row["bytes"] % 4096
        or row["bytes"] not in (row["reads"] * 8912896, row["reads"] * 16777216)
    ):
        raise ValueError("Inconsistent cold layer accounting")
    return {
        **row,
        "ready_fraction_of_hints": _ratio(row["ready"], row["issued"]),
        "ready_fraction_of_requests": _ratio(row["ready"], row["requested"]),
    }


def summarize(lines: Iterable[str]) -> dict:
    """Counters span the entire engine lifetime, including any warmup."""
    report: dict[str, list] = {}
    for line in lines:
        if not line.startswith("moe-turbo: kv_"):
            continue
        _, kind, *fields = line.split()
        if kind == "kv_integrity":
            raise ValueError("Cold KV integrity check failed")
        if kind not in _FIELDS:
            continue
        row = {}
        for field in fields:
            key, _, raw = field.partition("=")
            if key not in _FIELDS[kind]:
                continue
            if not raw.isascii() or not raw.isdecimal() or key in row:
                raise ValueError("Expected one nonnegative integer per KV counter")
            row[key] = int(raw)
        missing = set(_FIELDS[kind]).difference(row)
        extension = _EXTENSIONS.get(kind, ())
        if missing.issuperset(extension):
            missing.difference_update(extension)
        if kind in ("kv_cold", "kv_anticipate"):
            missing.discard("shared")
        if missing and not (kind == "kv_layers" and missing == {"pipelined"}):
            raise ValueError(f"Incomplete {kind} counters")
        if kind == "kv_claim" and (not row["calls"] or row["projected"] > row["calls"]):
            raise ValueError("Invalid cold KV projection count")
        if kind == "kv_cold":
            row = _cold(row)
        elif kind == "kv_anticipate":
            if not report.get("kv_cold") or len(report["kv_cold"]) <= len(report.get(kind, [])):
                raise ValueError("KV anticipation report requires a corresponding cold archive")
            row = _anticipation(row, report["kv_cold"][-1])
        elif kind == "kv_pages":
            if not report.get("kv_anticipate") or len(report["kv_anticipate"]) <= len(
                report.get(kind, [])
            ):
                raise ValueError("KV pages require a corresponding anticipation report")
            ahead = report["kv_anticipate"][-1]
            if (
                row["recycled"] > ahead["ready"] + ahead["late_join"]
                or not row["allocs"]
                or ((row["recycled"] or row["hits"]) and not row["peak"])
                or row["hits"] + row["allocs"] < ahead["io_ops"]
                or row["peak"] > 8 << 20
                or row["peak"] % 4096
            ):
                raise ValueError("Inconsistent KV page accounting")
        elif kind == "kv_decode_cache":
            layers = report.get("kv_layers", [])
            archives = report.get("kv_cold", [])
            if min(len(layers), len(archives)) <= len(report.get(kind, [])):
                raise ValueError("KV decode cache requires layer and archive reports")
            cold = archives[-1]
            if (
                row["peak"] > layers[-1]["peak"]
                or row["slots"] * cold["block_bytes"] > row["peak"]
                or bool(row["leases"]) != bool(row["slots"])
                or (not row["leases"] and any(row.values()))
                or row["hits"] > cold["reused"]
                or not row["hits"] <= row["probes"] <= cold["demanded"]
                or row["stores"] > row["probes"] - row["hits"]
                or row["evictions"] > row["stores"]
            ):
                raise ValueError("Inconsistent KV decode cache counters")
        elif kind == "kv_layer_reuse":
            layers = report.get("kv_layers", [])
            if len(layers) <= len(report.get(kind, [])):
                raise ValueError("KV layer reuse requires a preceding layer report")
            if (
                row["views"] > row["calls"]
                or bool(row["views"]) != bool(row["prefix"])
                or bool(row["views"]) != bool(row["mapped"])
                or not row["prefix"] <= row["mapped"] <= layers[-1]["peak"]
                or row["prefix"] % 8912896
                and row["prefix"] % 16777216
            ):
                raise ValueError("Inconsistent retained KV layer counters")
        elif kind == "kv_layers":
            row = _layers(row)
        report.setdefault(kind, []).append(row)
    if not report.get("kv_cold") and not report.get("kv_ahead"):
        raise ValueError("No final KV metrics found")
    return {"scope": "engine_lifetime", **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as log:
        text = json.dumps(summarize(log), indent=2, allow_nan=False)
    if args.json_out:
        with args.json_out.open("x", encoding="utf-8") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    main()
