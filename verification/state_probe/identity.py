"""Tie debug snapshots to the actual workload, including the last sampled token."""

from __future__ import annotations

from pathlib import Path

from inference.verification.driver import parse_token_csv
from verification.workloads.run import token_digest

from .capture import CaptureError, strict_json_loads

MATCH = (
    "input",
    "input_sha256",
    "grammar_id",
    "limit",
    "model",
    "weights_sha256",
    "draft_sha256",
    "tokens",
    "output_sha256",
    "seed",
    "temperature",
)


def _read(folder: Path) -> tuple[dict, tuple[int, ...]]:
    item = strict_json_loads((folder / "run.json").read_text("utf-8"))
    if not isinstance(item, dict) or not isinstance(item.get("plan"), dict):
        raise CaptureError("Missing diagnostic execution plan")
    for name in ("weights_sha256", "binary"):
        value = item.get(name)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise CaptureError(f"Invalid {name}")
    if not isinstance(item.get("model"), str) or not item["model"]:
        raise CaptureError("Missing model identity")
    output = ()
    for filename, key, count in (
        ("input.ids", "input_sha256", "input"),
        ("stdout.txt", "output_sha256", "tokens"),
    ):
        ids = parse_token_csv((folder / filename).read_text("utf-8"))
        if (
            not ids
            or type(item.get(count)) is not int
            or len(ids) != item[count]
            or token_digest(list(ids)) != item.get(key)
        ):
            raise CaptureError(f"Token stream disagrees with {key}")
        if count == "tokens":
            output = ids
    if type(item.get("limit")) is not int or item["limit"] < item["tokens"]:
        raise CaptureError("Invalid diagnostic generation limit")
    return item, output


def compare_runs(reference: Path, candidate: Path) -> tuple[dict | None, list]:
    if not any((d / "run.json").exists() for d in (reference, candidate)):
        return None, []
    (a, output_a), (b, output_b) = _read(reference), _read(candidate)
    differences = [
        {"field": key, "reference": a.get(key), "candidate": b.get(key)}
        for key in MATCH
        if a.get(key) != b.get(key)
    ]
    if output_a != output_b:
        first = next(
            (i for i, pair in enumerate(zip(output_a, output_b), 1) if pair[0] != pair[1]),
            min(len(output_a), len(output_b)) + 1,
        )
        for change in differences:
            if change["field"] in ("tokens", "output_sha256"):
                change["first_different_output_token_1based"] = first
    changes = {
        key: [a["plan"].get(key), b["plan"].get(key)]
        for key in sorted(a["plan"].keys() | b["plan"].keys())
        if a["plan"].get(key) != b["plan"].get(key)
    }
    fields = (*MATCH, "binary", "matches_run")
    return {
        "reference": {k: a[k] for k in fields if k in a},
        "candidate": {k: b[k] for k in fields if k in b},
        "plan_changes": changes,
    }, differences
