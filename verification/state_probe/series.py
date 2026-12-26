"""Check every repeated native capture against the same immutable reference."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .compare import compare_directories


def run_series(
    reference: Path, count: int, capture: Callable[[int], Path], *, events: bool
) -> dict:
    if count < 1:
        raise ValueError("At least one repeated capture is required")
    required = ("gdn", "conv", "kv", "qsa_index_tail", "ple", "state_raw")
    if events:
        required += ("router", "qsa")
    trials = []
    baseline = None
    changes = None
    candidate_binary = None
    ref_hashes = None
    seen = {reference.resolve()}
    worst = 0
    for index in range(1, count + 1):
        folder = capture(index)
        if folder.resolve() in seen:
            raise ValueError("A comparison requires an independent capture")
        seen.add(folder.resolve())
        pair = compare_directories(reference, folder, required=required)
        identity = pair.get("workload")
        original = {
            item["name"]: item["reference_sha256"]
            for item in pair["categories"]
            if item.get("reference_sha256")
        }
        issue = None
        if not identity:
            issue = "missing_token_identity"
        elif baseline is None:
            baseline = identity["reference"]
            ref_hashes = original
            changes = identity["plan_changes"]
            candidate_binary = identity["candidate"]["binary"]
        elif (
            identity["reference"] != baseline
            or ref_hashes != original
            or identity["plan_changes"] != changes
            or identity["candidate"]["binary"] != candidate_binary
        ):
            issue = "execution_identity_changed"
        code = 2 if issue else pair["exit_code"]
        worst = max(worst, code)
        summary = {
            "trial": index,
            "verdict": "incomplete" if issue else pair["verdict"],
            "state": {
                item["name"]: item.get("candidate_sha256")
                for item in pair["categories"]
                if item.get("candidate_sha256")
            },
            "output_sha256": identity["candidate"]["output_sha256"] if identity else None,
        }
        if code:
            summary.update(
                issue=issue,
                first_mismatch=pair.get("first_mismatch"),
                differences={
                    item["name"]: item.get("first_mismatch")
                    for item in pair["categories"]
                    if item["status"] != "equal"
                },
            )
        trials.append(summary)
    return {
        "schema_version": 1,
        "command": "state-series",
        "reference": baseline,
        "reference_state": ref_hashes,
        "binary": candidate_binary,
        "plan_changes": changes,
        "required": list(required),
        "trials": trials,
        "matches": sum(row["verdict"] == "pass" for row in trials),
        "verdict": ("pass", "fail", "incomplete")[worst],
        "exit_code": worst,
    }
