"""Domain tests for real observed MTHOT trace analysis."""

from __future__ import annotations

import pytest

from verification.experts.residency.observe import analyze_trace_observed

from .fixtures import build_trace_from_rounds


def test_observed_exact_metrics_slowest_layer_cost_and_transitions():
    # Small 4-layer x 8-expert synthetic trace for exact hand calculation.
    # Round 0 (warmup): layer 0 expert 0 is cold (res=0), expert 1 is resident (res=1).
    # Round 1 (eval):   layer 0: e0 occ=3 res=1 (0->1 promo!), e2 occ=2 res=0 (cold)
    #                   layer 1: e0 occ=1 res=0, e1 occ=1 res=0, e2 occ=1 res=0 (3 distinct cold -> slowest layer!)
    #                   layer 2: e0 occ=4 res=1
    #                   layer 3: e0 occ=1 res=1
    # Round 2 (eval):   layer 0: e0 occ=2 res=0 (1->0 demo!), e1 occ=2 res=1
    #                   layer 1: e0 occ=4 res=1 (0->1 promo!)
    #                   layer 2: e1 occ=2 res=0
    #                   layer 3: e0 occ=2 res=1
    rounds = [
        [(0, 1, 0), (1, 1, 1)],
        [(0, 3, 1), (2, 2, 0), (8, 1, 0), (9, 1, 0), (10, 1, 0), (16, 4, 1), (24, 1, 1)],
        [(0, 2, 0), (1, 2, 1), (8, 4, 1), (17, 2, 0), (24, 2, 1)],
    ]
    trace = build_trace_from_rounds(rounds, num_layers=4, experts_per_layer=8)
    report = analyze_trace_observed(
        trace,
        start=0,
        end=3,
        warmup=1,
        expert_mib=2.0,
        top_k=2,
        buckets=2,
    )

    assert report.warmup_rounds == 1
    assert report.evaluated_rounds == 2
    assert report.to_dict()["is_counterfactual"] is False

    # Round 1: total_occ = 3+2+1+1+1+4+1 = 13, hit_occ = 3+4+1 = 8, distinct_used = 7, distinct_hit = 3, distinct_cold = 4
    #          layer_cold = [1, 3, 0, 0] -> slowest_layer = 3, promo = 1 (idx 0: 0->1), demo = 0
    # Round 2: total_occ = 2+2+4+2+2 = 12, hit_occ = 2+4+2 = 8, distinct_used = 5, distinct_hit = 3, distinct_cold = 2
    #          layer_cold = [1, 0, 1, 0] -> slowest_layer = 1, promo = 1 (idx 8: 0->1), demo = 1 (idx 0: 1->0)
    assert report.pooled_weighted_hit_rate == pytest.approx(16 / 25)
    assert report.pooled_distinct_hit_rate == pytest.approx(6 / 12)
    assert report.distinct_cold.total == 6
    assert report.distinct_cold.mean == pytest.approx(3.0)
    assert report.slowest_layer_distinct_cold.mean == pytest.approx(2.0)
    assert report.slowest_layer_distinct_cold.max == 3.0

    # Estimated MiB with expert_mib=2.0:
    # unique cold MiB: round1=8.0, round2=4.0 -> mean=6.0, total=12.0
    # cold occ MiB: round1=5*2=10.0, round2=4*2=8.0 -> mean=9.0
    assert report.cold_read_unique_mib.mean == pytest.approx(6.0)
    assert report.cold_read_unique_mib.total == pytest.approx(12.0)
    assert report.cold_read_occ_mib.mean == pytest.approx(9.0)

    # Observed transitions LB (warmup primed idx 0=0 and idx 1=1):
    assert report.observed_promotions_lb.total == 2
    assert report.observed_demotions_lb.total == 1
    assert report.observed_promotion_transfer_lb_mib.mean == pytest.approx(2.0)

    # Capacity lower bound vs ever observed resident:
    # Single round max resident = 3 (both round 1 and round 2 had 3 resident experts)
    # Distinct ever resident across eval rounds: {0, 1, 8, 16, 24} = 5 (> single round max 3!)
    assert report.max_single_round_resident_lb == 3
    assert report.distinct_ever_observed_resident == 5

    # Temporal evolution: bucket 0 = round 1 (hit 8/13, cold 4), bucket 1 = round 2 (hit 8/12, cold 2)
    assert len(report.evolution.buckets) == 2
    assert report.evolution.late_minus_early_weighted_hit_rate == pytest.approx(8 / 12 - 8 / 13)
    assert report.evolution.late_minus_early_distinct_cold == pytest.approx(-2.0)
    assert report.evolution.late_minus_early_cold_read_unique_mib == pytest.approx(-4.0)


def test_observed_detects_contiguous_round_size_segments():
    # 2 prefill-like rounds (occ=16 per layer across 2 layers -> total 32, inferred 4 rows)
    # followed by 3 decode rounds (occ=4 per layer across 2 layers -> total 8, inferred 1 row)
    r_prefill = [(0, 8, 1), (1, 8, 0), (8, 8, 1), (9, 8, 0)]
    r_decode = [(0, 2, 1), (1, 2, 0), (8, 2, 1), (9, 2, 0)]
    trace = build_trace_from_rounds(
        [r_prefill, r_prefill, r_decode, r_decode, r_decode],
        num_layers=2,
        experts_per_layer=8,
    )
    report = analyze_trace_observed(trace, top_k=4)
    assert len(report.segments) == 2
    assert report.segments[0].start_round == 0
    assert report.segments[0].end_round == 2
    assert report.segments[0].inferred_rows == pytest.approx(4.0)
    assert report.segments[0].uniform_top_k_layers is True
    assert report.segments[1].start_round == 2
    assert report.segments[1].end_round == 5
    assert report.segments[1].inferred_rows == pytest.approx(1.0)

    codes = {item["code"] for item in report.assumptions_and_limitations.items}
    assert "mixed_round_sizes_in_eval_window" in codes

    # Manually selecting only the decode stretch [2:5) removes mixed-size warning
    decode_only = analyze_trace_observed(trace, start=2, end=5, top_k=4)
    decode_codes = {item["code"] for item in decode_only.assumptions_and_limitations.items}
    assert "mixed_round_sizes_in_eval_window" not in decode_codes


def test_observed_rejects_invalid_window_and_params():
    trace = build_trace_from_rounds([[(0, 1, 1)], [(0, 1, 1)]], num_layers=2, experts_per_layer=8)
    with pytest.raises(ValueError, match="warmup"):
        analyze_trace_observed(trace, warmup=2)
    with pytest.raises(ValueError, match="invalid round range"):
        analyze_trace_observed(trace, start=1, end=1)
    with pytest.raises(ValueError, match="expert_mib"):
        analyze_trace_observed(trace, expert_mib=0.0)
