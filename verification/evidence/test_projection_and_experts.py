"""Relate each scheduling result to the exact measured inputs and its diagnostics."""

import gzip
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).parent / "rtx4070-laptop"


def _read(name):
    return json.loads((DATA / f"{name}.json").read_text("utf-8"))


def _measured(name):
    with gzip.open(DATA / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        records = list(map(json.loads, f))
    config = records[0]
    assert config["binary"] == _read("coverage-14d")["native_exe_sha256"]
    assert config["plan"]["fixed_costs"] and not config["plan"]["prefix_mib"]
    assert len([r for r in records if r["phase"] == "warmup"]) == 3
    rows = [r for r in records if r["phase"] == "measured"]
    assert len(rows) == 3
    assert all(r["read"] == r["input"] == 16384 and r["reused"] == 0 for r in rows)
    assert all(r["output_tokens"] == 1024 and r["finish"] == "length" for r in rows)
    inputs = [(r["index"], r["input_sha256"], r["seed"]) for r in rows]
    tokens = [
        r["token_ids"] for r in records if r["phase"] == "tokens" and r["stage"] == "measured"
    ]
    assert len(tokens) == len(rows) and all(len(ids) == 1024 for ids in tokens)
    return inputs, tokens


def test_cpu_lookahead_and_projection_hints_preserve_the_short_control_outputs():
    controls = _measured("scan14c-origin")
    for label in ("nofan", "verify8", "verify16", "verify24", "loan-diag"):
        assert _measured(f"scan14c-{label}") == controls
    for label in ("plain", "lens", "hybrid", "lens-high", "previous"):
        assert _measured(f"trial14-{label}") == controls
    for label in ("pq8", "pq16", "pq24"):
        result = _read(f"state-v14c-linear-v14c-{label}")
        assert result["workload"]["candidate"]["tokens"] == 192
        assert result["verdict"] == "pass"
        assert {c["name"] for c in result["categories"] if c["status"] == "equal"} == {
            "gdn",
            "conv",
            "qsa_index_tail",
            "ple",
            "kv",
            "state_raw",
        }


def test_return_order_and_decay_can_change_generation_despite_fixed_routing_policy():
    expected, baseline = _measured("scan14c-origin")
    for label, first in (
        ("scan14c-loan16", [2, 2, 12]),
        ("scan14c-loan32", [2, 16, 67]),
        ("scan14c-loan64", [2, 27, 2]),
        ("trial14-half32", [2, 20, 12]),
        ("trial14-half64", [57, 16, 2]),
        ("trial14-half96", [2, 2, 12]),
    ):
        inputs, outputs = _measured(label)
        assert inputs == expected
        assert [
            next(i for i, (a, b) in enumerate(zip(x, y, strict=True), 1) if a != b)
            for x, y in zip(baseline, outputs, strict=True)
        ] == first
    for mode, first in (("loan-recent-16", 11), ("loan-recent", 2), ("loan-recent-64", 2)):
        report = _read(f"state-return14c-base-return14c-{mode}")
        assert report["verdict"] == "fail"
        assert report["first_mismatch"]["first_different_output_token_1based"] == first
    assert _read("state-return14c-base-return14c-loan-observe")["verdict"] == "pass"


def test_controlled_branch_trials_remain_excluded_from_speed_acceptance():
    for base, trial, token in (
        ("linear", "tree-original", 41),
        ("linear", "tree", 18),
        ("linear", "stress", 190),
        ("linear", "rowdot", 41),
        ("rowdot", "tree-rowdot", 18),
        ("linear", "uniform", 41),
        ("uniform", "stress-uniform", 41),
        ("linear", "conv", 85),
        ("conv", "tree-conv", 18),
        ("conv", "stress-conv", 192),
    ):
        report = _read(f"state-v14c-{base}-v14c-{trial}")
        assert report["verdict"] == "fail"
        assert report["first_mismatch"]["first_different_output_token_1based"] == token


def test_execution_counters_belong_to_the_measured_binary():
    entries = _read("dispatch14-activation")["entries"]
    assert len(entries) == 11
    for name, entry in entries.items():
        with gzip.open(DATA / f"{name}.jsonl.gz") as f:
            assert hashlib.sha256(f.read()).hexdigest() == entry["report_sha256"]
        assert entry["log_lines"] and all(
            line.startswith("moe-turbo: ") for line in entry["log_lines"]
        )
    for mib in (8, 16, 24):
        assert "device_ok=1 device_execs=65610" in entries[f"scan14c-verify{mib}"]["log_lines"][0]
