"""Domain, causality, and complete miss-repair tests for next-round prediction."""

from __future__ import annotations

import random

import pytest

from verification.experts.residency.domain.models import PredictConfig
from verification.experts.residency.predict import evaluate_prediction
from verification.experts.residency.predict.service import _markov_layer

from .fixtures import (
    build_trace_from_rounds,
    make_markov_cycle_rounds,
    make_synthetic_workload_rounds,
)


def test_cutoff_ties_preserve_full_markov_ranking():
    rng = random.Random(41435)
    base = 256
    for count in (0, 1, 8, 64, 256):
        for k in (1, 8, 32, 256):
            for levels in (1, 3, 16, 256):
                ids = rng.sample(range(256), count)
                weights = [rng.randrange(levels) + 1.0 for _ in range(256)]
                scores = [float(rng.randrange(4)) for _ in range(2 * base)]
                keys = [(weights[e], scores[base + e], -e) for e in ids]
                reference = {-key[2] for key in sorted(keys, reverse=True)[:k]}
                assert set(_markov_layer(ids, weights, scores, base, k)) == reference


@pytest.mark.parametrize("scope", ["per-layer", "global"])
@pytest.mark.parametrize("target", ["all-used", "cold-prefetch"])
def test_prediction_strict_conservation_and_full_miss_repair(scope: str, target: str):
    rounds = make_synthetic_workload_rounds(
        35,
        seed=21,
        num_layers=4,
        experts_per_layer=32,
        top_k=4,
        rows_per_round=2,
        hot_set_size=10,
        shift_at=18,
    )
    trace = build_trace_from_rounds(rounds, num_layers=4, experts_per_layer=32)
    cfg = PredictConfig(
        scope=scope,  # type: ignore[arg-type]
        total_budget=16,  # 4 per layer
        target=target,  # type: ignore[arg-type]
        predictors=("recency-ewma", "last-round", "frequency", "markov"),
        half_life=32,
        duplicate_discount=25,
        warmup=5,
        expert_mib=2.0,
        top_k=4,
    )
    report = evaluate_prediction(trace, cfg)
    assert report.to_dict()["is_counterfactual"] is True
    assert report.to_dict()["observed_reference"]["is_counterfactual"] is False
    assert len(report.results) == 4

    for res in report.results:
        # Conservation: every target expert is either hit or repaired (0 skipped)
        assert res.hit_distinct.total + res.repaired_miss_distinct.total == pytest.approx(
            res.target_distinct.total
        )
        # Conservation: every predicted expert is either hit or wasted
        assert res.hit_distinct.total + res.wasted_pred_distinct.total == pytest.approx(
            res.predicted_distinct.total
        )
        # Wasted split matches total wasted
        assert res.wasted_unused_total + res.wasted_already_resident_total == int(
            res.wasted_pred_distinct.total
        )
        # Gross traffic with repair = (target + wasted) * expert_mib
        expected_gross = (res.target_distinct.total + res.wasted_pred_distinct.total) * 2.0
        assert res.gross_with_repair_mib.total == pytest.approx(expected_gross)
        # Budget never exceeded on any round
        assert res.predicted_distinct.max <= 16


def test_prediction_strict_causality_no_future_peeking():
    base_rounds = make_synthetic_workload_rounds(
        24, seed=5, num_layers=4, experts_per_layer=32, top_k=4
    )
    mutated_rounds = list(base_rounds[:12]) + make_synthetic_workload_rounds(
        12, seed=777, num_layers=4, experts_per_layer=32, top_k=4
    )
    t_base = build_trace_from_rounds(base_rounds, num_layers=4, experts_per_layer=32)
    t_mut = build_trace_from_rounds(mutated_rounds, num_layers=4, experts_per_layer=32)

    for target in ("all-used", "cold-prefetch"):
        cfg = PredictConfig(
            scope="per-layer",
            total_budget=16,
            target=target,  # type: ignore[arg-type]
            predictors=("recency-ewma", "last-round", "frequency", "markov"),
            start=0,
            end=12,
            warmup=3,
            top_k=4,
        )
        r1 = evaluate_prediction(t_base, cfg)
        r2 = evaluate_prediction(t_mut, cfg)
        assert r1.results == r2.results


def test_cold_start_round_zero_predicts_empty_and_repairs_all():
    rounds = [[(0, 2, 0), (1, 1, 1), (8, 3, 0)]]
    trace = build_trace_from_rounds(rounds, num_layers=2, experts_per_layer=8)
    cfg = PredictConfig(
        scope="per-layer",
        total_budget=4,
        target="all-used",
        predictors=("recency-ewma", "last-round", "frequency", "markov"),
        warmup=0,
        top_k=2,
    )
    report = evaluate_prediction(trace, cfg)
    for res in report.results:
        assert res.predicted_distinct.total == 0
        assert res.hit_distinct.total == 0
        assert res.repaired_miss_distinct.total == 3
        assert res.repaired_miss_occurrences.total == 6


def test_markov_beats_last_round_on_deterministic_cycle():
    rounds = make_markov_cycle_rounds(
        30, num_layers=2, experts_per_layer=32, cycle_len=3, top_k=4
    )
    trace = build_trace_from_rounds(rounds, num_layers=2, experts_per_layer=32)
    cfg = PredictConfig(
        scope="per-layer",
        total_budget=8,  # exact 4 per layer
        target="all-used",
        predictors=("last-round", "markov"),
        warmup=6,
        top_k=4,
    )
    report = evaluate_prediction(trace, cfg)
    by_name = {r.predictor: r for r in report.results}
    assert by_name["last-round"].pooled_weighted_recall == pytest.approx(0.0)
    assert by_name["markov"].pooled_weighted_recall == pytest.approx(1.0)
    assert by_name["markov"].repaired_miss_distinct.total == 0


def test_cold_prefetch_uses_causal_last_seen_resident_and_accounts_already_resident_waste():
    # 1 layer x 8 experts:
    # Round 0 (warmup): e0 is cold (res=0), e1 is resident (res=1).
    # Round 1 (eval):   e0 flipped to resident (res=1)! e1 flipped to cold (res=0)!
    # Strictly causal last-round cold-prefetch:
    #   - From round 0, last_seen[e0]=0 (eligible) and last_seen[e1]=1 (excluded!).
    #   - So predictor predicts {e0}, misses cold target {e1} (repaired!), and e0 is counted
    #     as wasted_already_resident (1)!
    rounds = [
        [(0, 2, 0), (1, 2, 1)],
        [(0, 2, 1), (1, 2, 0)],
    ]
    trace = build_trace_from_rounds(rounds, num_layers=1, experts_per_layer=8)
    cfg = PredictConfig(
        scope="per-layer",
        total_budget=1,
        target="cold-prefetch",
        predictors=("last-round",),
        warmup=1,
        top_k=2,
    )
    report = evaluate_prediction(trace, cfg)
    res = report.results[0]
    assert res.target_distinct.total == 1  # e1
    assert res.predicted_distinct.total == 1  # e0
    assert res.hit_distinct.total == 0
    assert res.repaired_miss_distinct.total == 1  # e1 repaired
    assert res.wasted_pred_distinct.total == 1
    assert res.wasted_already_resident_total == 1
    assert res.wasted_unused_total == 0


@pytest.mark.parametrize("scope", ["per-layer", "global"])
@pytest.mark.parametrize("target", ["all-used", "cold-prefetch"])
@pytest.mark.parametrize("predictor", ["recency-ewma", "frequency"])
def test_incremental_topk_matches_full_scan_reference_including_renorm(
    scope: str,
    target: str,
    predictor: str,
):
    from verification.experts.residency.domain.policy import (
        credit,
        decay_factor,
        round_written_units,
    )

    # half_life=1 over 400 rounds triggers renormalization and frequent eligibility flips.
    rounds = make_synthetic_workload_rounds(
        400,
        seed=55,
        num_layers=4,
        experts_per_layer=32,
        top_k=4,
        rows_per_round=2,
        hot_set_size=12,
        shift_at=180,
    )
    trace = build_trace_from_rounds(rounds, num_layers=4, experts_per_layer=32)
    cfg = PredictConfig(
        scope=scope,  # type: ignore[arg-type]
        total_budget=16,
        target=target,  # type: ignore[arg-type]
        predictors=(predictor,),  # type: ignore[arg-type]
        half_life=1,
        duplicate_discount=50,
        decay_units="round",
        warmup=10,
        top_k=4,
    )
    fast = evaluate_prediction(trace, cfg).results[0]

    # Brute-force full-scan reference
    num_layers, epl = 4, 32
    total_experts = num_layers * epl
    recent = [0.0] * total_experts
    freq = [0] * total_experts
    last_seen = [2] * total_experts
    cold_only = target == "cold-prefetch"
    k_per_layer = 4
    hit_distinct_total = 0
    repaired_total = 0
    wasted_total = 0

    for r in range(400):
        lo, hi = trace.offsets[r], trace.offsets[r + 1]
        if r >= 10:
            scores = freq if predictor == "frequency" else recent
            if scope == "per-layer":
                pred: set[int] = set()
                for layer in range(num_layers):
                    base = layer * epl
                    cands = [
                        (float(scores[i]), -i)
                        for i in range(base, base + epl)
                        if scores[i] > 0 and (not cold_only or last_seen[i] != 1)
                    ]
                    cands.sort(reverse=True)
                    pred.update(-neg_i for _, neg_i in cands[:k_per_layer])
            else:
                cands = [
                    (float(scores[i]), -i)
                    for i in range(total_experts)
                    if scores[i] > 0 and (not cold_only or last_seen[i] != 1)
                ]
                cands.sort(reverse=True)
                pred = {-neg_i for _, neg_i in cands[:16]}

            r_hit = 0
            r_rep = 0
            for p in range(lo, hi):
                idx = trace.indices[p]
                is_target = (trace.residents[p] == 0) if cold_only else True
                if is_target:
                    if idx in pred:
                        r_hit += 1
                    else:
                        r_rep += 1
            hit_distinct_total += r_hit
            repaired_total += r_rep
            wasted_total += len(pred) - r_hit

        tot_occ = 0
        for p in range(lo, hi):
            idx = trace.indices[p]
            occ = trace.occurrences[p]
            tot_occ += occ
            recent[idx] += credit(occ, 50)
            freq[idx] += occ
            if cold_only:
                last_seen[idx] = trace.residents[p]
        keep = decay_factor(
            round_written_units(tot_occ, decay_units="round", num_layers=4, top_k=4), 1
        )
        recent = [0.0 if x * keep < 1e-30 else x * keep for x in recent]

    assert int(fast.hit_distinct.total) == hit_distinct_total
    assert int(fast.repaired_miss_distinct.total) == repaired_total
    assert int(fast.wasted_pred_distinct.total) == wasted_total

