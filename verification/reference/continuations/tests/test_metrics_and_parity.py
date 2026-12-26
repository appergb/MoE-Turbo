"""Tests for closed-form metrics, worst-position tracking, and consistency with reference logits."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from verification.reference.continuations.adapters.jsonl_store import ReferenceJsonlSource
from verification.reference.continuations.cases.service import (
    DEFAULT_SUITE_PATH,
    load_frozen_suite,
)
from verification.reference.continuations.domain.metrics import (
    MetricsBucket,
    compare_position_logits,
)
from verification.reference.continuations.domain.models import ContinuationThresholds
from verification.reference.continuations.domain.verifier import run_continuation_comparison
from verification.reference.logits import LogitThresholds, compare_full_logits, run_logits
from verification.reference.streams import ComparisonSpec

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CAPTURES_DIR = PROJECT_ROOT / ".work" / "captures"


def test_closed_form_kl_rmse_nll_delta_and_shift_invariance() -> None:
    ref = [0.0, 0.0]
    cand = [0.0, math.log(3.0)]
    metric = compare_position_logits(ref, cand, target_token_id=0, use_numpy=False)
    ref_legacy = compare_full_logits(ref, cand)

    assert metric.kl == pytest.approx(ref_legacy.kl, abs=1e-12)
    assert metric.kl == pytest.approx(0.5 * math.log(4.0 / 3.0), abs=1e-12)
    assert (metric.ref_top1, metric.cand_top1) == (0, 1)
    assert not metric.top1_match
    assert metric.max_abs_logprob_diff == pytest.approx(ref_legacy.max_abs_logprob_diff, abs=1e-12)
    assert metric.rmse == pytest.approx(math.sqrt((0.0 + math.log(3.0) ** 2) / 2.0), abs=1e-12)
    assert metric.max_abs_logit_diff == pytest.approx(math.log(3.0), abs=1e-12)
    assert metric.worst_logit_vocab_id == 1

    # Target token 0: ref_p = 1/2 (nll = ln 2), cand_p = 1/4 (nll = ln 4) -> delta_nll = +ln 2
    assert metric.ref_nll == pytest.approx(math.log(2.0), abs=1e-12)
    assert metric.cand_nll == pytest.approx(math.log(4.0), abs=1e-12)
    assert metric.delta_nll == pytest.approx(math.log(2.0), abs=1e-12)
    assert metric.ref_target_hit is True
    assert metric.cand_target_hit is False

    # Target token 1: candidate improves probability from 1/2 -> 3/4 -> negative delta_nll
    metric_t1 = compare_position_logits(ref, cand, target_token_id=1, use_numpy=False)
    assert metric_t1.delta_nll == pytest.approx(math.log(2.0 / 3.0), abs=1e-12)
    assert metric_t1.delta_nll is not None and metric_t1.delta_nll < 0.0

    # Shift invariance for KL, logprob RMSE, and NLL delta (while raw logit RMSE sees the shift).
    shifted = compare_position_logits(
        [v + 1e5 for v in ref],
        [v - 2e4 for v in cand],
        target_token_id=0,
        use_numpy=False,
    )
    assert shifted.kl == pytest.approx(metric.kl, rel=1e-7, abs=1e-7)
    assert shifted.logprob_rmse == pytest.approx(metric.logprob_rmse, rel=1e-7, abs=1e-7)
    assert shifted.delta_nll == pytest.approx(metric.delta_nll, rel=1e-7, abs=1e-7)
    assert shifted.rmse > 1e5

    # Extreme values and tie breaking.
    extreme = compare_position_logits([1000.0, -1000.0], [-1000.0, 1000.0], target_token_id=0)
    assert math.isfinite(extreme.kl)
    assert extreme.kl == pytest.approx(2000.0, abs=1e-9)
    assert extreme.delta_nll == pytest.approx(2000.0, abs=1e-9)

    tie = compare_position_logits([5.0, 5.0, 1.0], [1.0, 5.0, 5.0], target_token_id=0)
    assert (tie.ref_top1, tie.cand_top1) == (0, 1)


def test_metrics_bucket_tracks_distinct_worst_positions() -> None:
    thresholds = ContinuationThresholds(
        logits=LogitThresholds(
            max_kl=10.0, max_mean_kl=10.0, min_top1_agreement=0.0, max_abs_logprob_diff=10.0
        )
    )
    bucket = MetricsBucket()
    # Position 10: huge uniform shift -> worst raw RMSE & max_abs_logit_diff, zero KL/NLL delta.
    m_shift = compare_position_logits([2.0, 0.0, 0.0], [12.0, 10.0, 10.0], target_token_id=0)
    bucket.observe(
        sample_id="s1",
        domain="code",
        position=10,
        layer=-1,
        step_index=0,
        metric=m_shift,
        thresholds=thresholds,
    )
    # Position 11: high KL & high positive NLL degradation on target=0, small raw logit diff.
    m_kl = compare_position_logits([3.0, 0.0, 0.0], [0.0, 3.0, 0.0], target_token_id=0)
    bucket.observe(
        sample_id="s1",
        domain="code",
        position=11,
        layer=-1,
        step_index=1,
        metric=m_kl,
        thresholds=thresholds,
    )
    summary = bucket.summary()
    worst = summary["max_divergence_positions"]
    assert worst["by_rmse"]["position"] == 10
    assert worst["by_max_abs_logit_diff"]["position"] == 10
    assert worst["by_kl"]["position"] == 11
    assert worst["by_abs_delta_nll"]["position"] == 11
    assert worst["by_positive_delta_nll"]["position"] == 11
    assert summary["first_top1_divergence"]["position"] == 11
    assert summary["next_token_nll"]["positions"] == 2
    assert summary["next_token_nll"]["mean_delta_nll"] == pytest.approx(
        (m_shift.delta_nll + m_kl.delta_nll) / 2.0, abs=1e-12
    )


def test_public_captures_consistency_with_reference_logits_and_suite_guard() -> None:
    pairs = [
        ("precision_conversion", "official_bf16.jsonl", "official_fp16.jsonl"),
        ("engine", "llama-q8-02.jsonl", "native-q8-01.jsonl"),
    ]
    available = [
        (kind, CAPTURES_DIR / a, CAPTURES_DIR / b)
        for kind, a, b in pairs
        if (CAPTURES_DIR / a).is_file() and (CAPTURES_DIR / b).is_file()
    ]
    if not available:
        pytest.skip("public .work/captures small cases not present locally")

    loose_logits = LogitThresholds(
        max_kl=100.0, max_mean_kl=100.0, min_top1_agreement=0.0, max_abs_logprob_diff=100.0
    )
    loose_cont = ContinuationThresholds(logits=loose_logits)

    for kind, ref_path, cand_path in available:
        spec = ComparisonSpec(kind, "ref", "cand")
        legacy = run_logits({"ref": ref_path, "cand": cand_path}, [spec], thresholds=loose_logits)
        cont = run_continuation_comparison(
            {
                "ref": ReferenceJsonlSource("ref", ref_path),
                "cand": ReferenceJsonlSource("cand", cand_path),
            },
            [spec],
            thresholds=loose_cont,
        )
        assert cont["verdict"] == legacy["verdict"] == "pass"
        lc = legacy["comparisons"][0]
        cc = cont["comparisons"][0]
        assert cc["measured_positions"] == lc["measured_positions"] == 5
        assert cc["kl"]["mean"] == pytest.approx(lc["kl"]["mean"], rel=1e-12, abs=1e-12)
        assert cc["kl"]["max"] == pytest.approx(lc["kl"]["max"], rel=1e-12, abs=1e-12)
        assert cc["top1_agreement"] == lc["top1_agreement"]
        assert cc["max_abs_logprob_diff"] == pytest.approx(
            lc["max_abs_logprob_diff"], rel=1e-12, abs=1e-12
        )
        if lc["first_top1_divergence"] is None:
            assert cc["first_top1_divergence"] is None
        else:
            assert (
                cc["first_top1_divergence"]["sample_id"]
                == lc["first_top1_divergence"]["sample_id"]
            )
            assert (
                cc["first_top1_divergence"]["position"] == lc["first_top1_divergence"]["position"]
            )
        assert cc["rmse"]["mean"] is not None and cc["rmse"]["mean"] >= 0.0
        assert cc["next_token_nll"]["positions"] == 0
        warning_codes = {w["code"] for w in cc["incomparability_warnings"]}
        assert {"missing_provenance", "single_position_only", "missing_targets_no_nll"} <= (
            warning_codes
        )

    # Single-position prompt captures must NEVER pass when validated against the multi-position suite.
    first_kind, ref_path, cand_path = available[0]
    suite = load_frozen_suite(DEFAULT_SUITE_PATH)
    guarded = run_continuation_comparison(
        {
            "ref": ReferenceJsonlSource("ref", ref_path),
            "cand": ReferenceJsonlSource("cand", cand_path),
        },
        [ComparisonSpec(first_kind, "ref", "cand")],
        thresholds=loose_cont,
        suite=suite,
    )
    assert guarded["verdict"] == "incomplete"
    assert guarded["exit_code"] == 2
    assert guarded["suite"]["missing_positions_count"] == sum(c.eval_count for c in suite.cases)
