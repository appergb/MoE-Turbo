"""Bind release measurements to the real execution mode and the matching diagnostic run."""

import gzip
import json
from pathlib import Path

DATA = Path(__file__).parent / "rtx4070-laptop"


def _read(name):
    return json.loads((DATA / f"{name}.json").read_text("utf-8"))


def _run(name):
    with gzip.open(DATA / f"{name}.jsonl.gz", "rt", encoding="utf-8") as report:
        return list(map(json.loads, report))


def test_release_launcher_repeats_checked_workload_without_reuse():
    manifest = _read("coverage-14d")
    warm = _run("strict14-fixed")
    current = _run("cold14d-formal")
    assert current[0]["plan"] == warm[0]["plan"]
    assert current[0]["binary"] == manifest["native_exe_sha256"] != warm[0]["binary"]
    assert not current[0]["instrumentation"] and not current[0]["plan"]["diagnostic"]
    for records in (warm, current):
        rows = [row for row in records if row["phase"] in ("warmup", "measured")]
        assert len(rows) == 13 and sum(r["phase"] == "measured" for r in rows) == 10
        assert all(r["read"] == r["prompt_tokens"] == 16384 and not r["reused"] for r in rows)
        assert all(r["output_tokens"] == 1024 and r["finish"] == "length" for r in rows)
    assert [r for r in current if r["phase"] == "tokens"] == [
        r for r in warm if r["phase"] == "tokens"
    ]
    match = _read("compare-strict14d")["determinism"]
    assert match["matched_pairs"] == match["checked_pairs"] == 10
    eligible = _read("eval-cold14d-formal")
    assert eligible["verdict"] == "fail"
    assert [r["code"] for r in eligible["rejections"]] == ["threshold_not_met"]
    assert "decode" in eligible["rejections"][0]["message"]
    assert eligible["replay"]["runs"] == eligible["concurrent"]["runs"] == 0


def test_demand_and_future_hints_do_not_share_the_same_io_quota():
    manifest = _read("coverage-14d")
    assert manifest["host_before"]["failed"] == ["kv_archive_contract"]
    assert len(manifest["host"]["passed"]) == 47 and not manifest["host"]["failed"]
    assert len(manifest["gpu"]["passed"]) == 22 and not manifest["gpu"]["failed"]
    assert manifest["gpu"]["cold_probes"] == 240
    err = manifest["regression"]
    assert err["actual_cumulative_issued"] < err["expected_cumulative_issued"]
    assert err["after_fix_windows_runs"] == 5
    quality = _read("quality-14d-engine")
    (pair,) = quality["comparisons"]
    assert (
        quality["provenance"]["ud14d_static"]["executable_sha256"] == manifest["logits_exe_sha256"]
    )
    assert pair["top1_agreement"]["matches"] == pair["measured_positions"] == 425
    assert pair["max_abs_logit_diff"] == pair["kl"]["mean"] == 0


def test_cached_io_readiness_does_not_replace_positional_and_state_checks():
    manifest = _read("coverage-14d")
    outputs = []
    for mode, ready, demand in (
        ("baseline", 2848, 20670),
        ("kv-exact", 4181, 20652),
        ("kv-overlap", 11335, 20648),
        ("kv-anticipate", 10409, 20647),
        ("kv-gaps", 11397, 20649),
    ):
        name = f"tier14c-{mode}"
        records = _run(name)
        plan = records[0]["plan"]
        assert records[0]["binary"] == manifest["native_exe_sha256"]
        assert plan["kv"] == "fp16" and plan["context"] == 65536
        assert plan["experiments"] == ([] if mode == "baseline" else [mode])
        (row,) = [r for r in records if r["phase"] == "measured"]
        assert row["read"] == row["prompt_tokens"] == 65408 and row["reused"] == 0
        assert row["output_tokens"] == 35 and row["finish"] == "stop"
        assert row["recall"] == {"exact_object": True, "at_5_50_95": [True] * 3}
        (ids,) = [r["token_ids"] for r in records if r["phase"] == "tokens"]
        outputs.append((row["input_sha256"], row["grammar_id"], ids))
        (cold,) = _read(f"traffic-{name}")["kv_cold"]
        assert cold["ready"] == ready and cold["demanded"] == demand
        assert cold["ready_fraction_of_all_demand"] == ready / demand
        if mode == "baseline":
            continue
        audit = _read(f"state-state-tier14c-baseline-state-{name}")
        assert audit["verdict"] == "pass" and audit["first_mismatch"] is None
        assert len(audit["categories"]) == 8 and all(
            category["status"] == "equal" for category in audit["categories"]
        )
        for side in ("reference", "candidate"):
            capture = audit[side]
            workload = audit["workload"][side]
            assert workload["binary"] == manifest["probe_exe_sha256"]
            assert workload["grammar_id"] == row["grammar_id"] and workload["tokens"] == 24
            assert capture["events"] == {"router": 960, "qsa": 240}
            assert capture["rows_bytes"] == 1675033600 and capture["state_bytes"] == 66173960
            assert not capture["gdn_state_bf16"]
    assert all(run == outputs[0] for run in outputs)
