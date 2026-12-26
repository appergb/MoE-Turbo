"""Tests for cross-cohort comparison, determinism parity, and comparability guards."""

from __future__ import annotations

from pathlib import Path

from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.compare import compare_cohorts
from verification.acceptance.domain.models import AcceptanceOptions

from .fixtures import make_config, make_hardware, make_plan, make_ready, make_sample, write_jsonl

READER = JsonlReportReader()


def test_compare_same_hw_model_with_determinism_and_speedup(tmp_path: Path) -> None:
    base = write_jsonl(
        tmp_path / "base.jsonl",
        [
            make_config(plan=make_plan(strategy="baseline", draft="off", window=1)),
            make_ready(),
            make_sample(
                run=0, index=1, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=1000.0, decode_ms=1000.0, accepted=0, offered=0,
                expert_hits=500, expert_requests=1000,
                input_label="pair-1", output_label="exact-out-1",
            ),
            make_sample(
                run=1, index=2, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=1000.0, decode_ms=1000.0, accepted=0, offered=0,
                expert_hits=500, expert_requests=1000,
                input_label="pair-2", output_label="exact-out-2",
            ),
        ],
    )
    cand = write_jsonl(
        tmp_path / "cand.jsonl",
        [
            make_config(plan=make_plan(strategy="doorbell", draft="mtp", window=4)),
            make_ready(),
            make_sample(
                run=0, index=1, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=500.0, decode_ms=500.0, accepted=50, offered=80,
                expert_hits=850, expert_requests=1000,
                input_label="pair-1", output_label="exact-out-1",
            ),
            make_sample(
                run=1, index=2, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=500.0, decode_ms=500.0, accepted=50, offered=80,
                expert_hits=850, expert_requests=1000,
                input_label="pair-2", output_label="exact-out-2",
            ),
        ],
    )
    rep = compare_cohorts(
        [base],
        [cand],
        READER,
        AcceptanceOptions(min_repeats=2, min_prefill_tps=3000.0, min_decode_tps=150.0),
    )
    assert rep.verdict == "pass"
    assert rep.exit_code == 0
    assert rep.payload["determinism"]["checked_pairs"] == 2
    assert rep.payload["determinism"]["matched_pairs"] == 2
    assert rep.payload["speedups"]["cold_prefix"][0]["ratios"]["total_tokens_per_s"] == 2.0
    assert rep.payload["speedups"]["single_decode"][0]["ratios"]["total_tokens_per_s"] == 2.0
    assert rep.payload["routing_delta"]["single_decode"]["expert_hit_rate_delta"] == 0.35
    assert "strategy" in rep.payload["policy_diff"]["plan_diff"]


def test_compare_rejects_output_hash_mismatch_and_hardware_mismatch(tmp_path: Path) -> None:
    base = write_jsonl(
        tmp_path / "base.jsonl",
        [
            make_config(plan=make_plan(strategy="baseline", draft="off", window=1)),
            make_ready(),
            make_sample(run=0, index=1, input_label="p1", output_label="out-ref"),
        ],
    )
    cand_diff_out = write_jsonl(
        tmp_path / "cand_bad_hash.jsonl",
        [
            make_config(plan=make_plan(strategy="doorbell", draft="mtp", window=4)),
            make_ready(),
            make_sample(run=0, index=1, input_label="p1", output_label="out-diverged"),
        ],
    )
    r_hash = compare_cohorts([base], [cand_diff_out], READER, AcceptanceOptions(min_repeats=1))
    assert r_hash.verdict == "fail"
    assert any(r["code"] == "determinism_mismatch" for r in r_hash.payload["rejections"])

    cand_diff_hw = write_jsonl(
        tmp_path / "cand_bad_hw.jsonl",
        [
            make_config(
                hardware=make_hardware(gpu="Different GPU"),
                plan=make_plan(strategy="doorbell", draft="mtp", window=4),
            ),
            make_ready(),
            make_sample(run=0, index=1, input_label="p1", output_label="out-ref"),
        ],
    )
    r_hw = compare_cohorts([base], [cand_diff_hw], READER, AcceptanceOptions(min_repeats=1))
    assert r_hw.verdict == "fail"
    assert any(r["code"] == "hardware_mismatch" for r in r_hw.payload["rejections"])

    cand_diff_model = write_jsonl(
        tmp_path / "cand_bad_model.jsonl",
        [
            make_config(
                model="synthetic/other-weights",
                plan=make_plan(strategy="doorbell", draft="mtp", window=4),
            ),
            make_ready(),
            make_sample(run=0, index=1, input_label="p1", output_label="out-ref"),
        ],
    )
    r_mod = compare_cohorts([base], [cand_diff_model], READER, AcceptanceOptions(min_repeats=1))
    assert r_mod.verdict == "fail"
    assert any(r["code"] == "model_mismatch" for r in r_mod.payload["rejections"])

    cand_conc2 = write_jsonl(
        tmp_path / "cand_conc2.jsonl",
        [
            make_config(plan=make_plan(strategy="doorbell", concurrency=2)),
            make_ready(slots=2),
            make_sample(
                run=0, index=1, input_label="p1", output_label="out-ref",
                concurrency=2, slot=0, concurrent_group="g0", wall_start_ms=0.0, wall_end_ms=1000.0,
            ),
            make_sample(
                run=0, index=2, input_label="p2", output_label="out-ref2",
                concurrency=2, slot=1, concurrent_group="g0", wall_start_ms=10.0, wall_end_ms=1020.0,
            ),
        ],
    )
    r_conc = compare_cohorts([base], [cand_conc2], READER, AcceptanceOptions(min_repeats=1))
    assert r_conc.verdict == "fail"
    assert any(r["code"] == "concurrency_mismatch" for r in r_conc.payload["rejections"])
