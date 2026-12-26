"""Domain, C++ parity, causality, and equal-budget sweep tests for replay."""

from __future__ import annotations

import pytest

from verification.experts.residency.domain.models import PolicyConfig, ReplayConfig, TraceData
from verification.experts.residency.domain.policy import credit, decay_factor, round_written_units
from verification.experts.residency.replay import (
    rank_swaps_reference,
    run_replay,
    run_sweep,
    simulate_replay,
)

from .fixtures import build_trace_from_rounds, make_synthetic_workload_rounds


def _brute_force_cpp_reference(
    trace: TraceData,
    config: ReplayConfig,
) -> tuple[list[int], list[int], list[list[tuple[int, int]]], int, int]:
    """Dead-simple direct brute-force translation of engine.cpp for parity verification."""
    num_layers = trace.num_layers
    epl = trace.experts_per_layer
    total_experts = trace.total_experts
    slice_start, eval_start, slice_end = trace.resolve_window(
        start=config.start, end=config.end, warmup=config.warmup
    )
    if config.scope == "global":
        n_trade = 1
        class_of_layer = [0] * num_layers
        free_slots = [config.total_budget]
    else:
        n_trade = num_layers
        class_of_layer = list(range(num_layers))
        free_slots = [config.total_budget // num_layers] * num_layers

    recent = [0.0] * total_experts
    resident = bytearray(total_experts)
    coming = bytearray(total_experts)
    in_flight: list[int] = []

    pol = config.policy
    enable_once = pol.ranker == "cpp-async"
    inflight_mode = config.swap_latency == "inflight"

    if config.init_mode == "cpp-no-prior":
        for e in range(epl):
            for layer in range(num_layers):
                c = class_of_layer[layer]
                if free_slots[c] > 0:
                    resident[layer * epl + e] = 1
                    free_slots[c] -= 1
        loop_start = slice_start
    elif config.init_mode == "warmup-observed":
        last_obs_res = bytearray([2]) * total_experts
        last_obs_round = [-1] * total_experts
        for r in range(slice_start, eval_start):
            lo, hi = trace.offsets[r], trace.offsets[r + 1]
            tot = 0
            for p in range(lo, hi):
                idx = trace.indices[p]
                occ = trace.occurrences[p]
                tot += occ
                last_obs_res[idx] = trace.residents[p]
                last_obs_round[idx] = r
                recent[idx] += credit(occ, pol.duplicate_discount)
            w = round_written_units(
                tot,
                decay_units=config.decay_units,
                written_per_round=config.written_per_round,
                num_layers=num_layers,
                top_k=config.top_k,
            )
            keep = decay_factor(w, pol.half_life)
            recent = [x * keep for x in recent]
        for c in range(n_trade):
            seeded = [
                i
                for i in range(total_experts)
                if class_of_layer[i // epl] == c and last_obs_res[i] == 1
            ]
            if len(seeded) > free_slots[c]:
                seeded.sort(key=lambda i: (-last_obs_round[i], -recent[i], i))
                seeded = seeded[: free_slots[c]]
            for i in seeded:
                resident[i] = 1
                free_slots[c] -= 1
        loop_start = eval_start
    else:
        loop_start = slice_start

    eval_hit_occ: list[int] = []
    eval_distinct_cold: list[int] = []
    round_swaps: list[list[tuple[int, int]]] = []
    p1_total = 0
    p2_total = 0

    for r in range(loop_start, slice_end):
        lo, hi = trace.offsets[r], trace.offsets[r + 1]
        is_eval = r >= eval_start
        tot = 0
        h_occ = 0
        d_cold = 0
        cold_for_fill: list[int] = []
        for p in range(lo, hi):
            idx = trace.indices[p]
            occ = trace.occurrences[p]
            tot += occ
            if resident[idx]:
                h_occ += occ
            else:
                d_cold += 1
                if not coming[idx]:
                    cold_for_fill.append(idx)
        if is_eval:
            eval_hit_occ.append(h_occ)
            eval_distinct_cold.append(d_cold)

        for p in range(lo, hi):
            recent[trace.indices[p]] += credit(trace.occurrences[p], pol.duplicate_discount)

        for in_idx in in_flight:
            coming[in_idx] = 0
            resident[in_idx] = 1
        in_flight.clear()

        w = round_written_units(
            tot,
            decay_units=config.decay_units,
            written_per_round=config.written_per_round,
            num_layers=num_layers,
            top_k=config.top_k,
        )
        keep = decay_factor(w, pol.half_life)
        recent = [x * keep for x in recent]

        if sum(free_slots) > 0 and cold_for_fill:
            for c in range(n_trade):
                if free_slots[c] <= 0:
                    continue
                items = [i for i in cold_for_fill if class_of_layer[i // epl] == c]
                items.sort(key=lambda i: (-recent[i], i))
                for i in items[: free_slots[c]]:
                    resident[i] = 1
                    free_slots[c] -= 1

        pairs, p1, p2 = rank_swaps_reference(
            recent,
            resident,
            coming,
            class_of_layer,
            n_trade,
            pol.trades_per_round,
            num_layers=num_layers,
            experts_per_layer=epl,
            enable_once_pass=enable_once,
        )
        round_swaps.append(pairs)
        if is_eval:
            p1_total += p1
            p2_total += p2
        for in_idx, out_idx in pairs:
            resident[out_idx] = 0
            if inflight_mode:
                coming[in_idx] = 1
                in_flight.append(in_idx)
            else:
                resident[in_idx] = 1

    return eval_hit_occ, eval_distinct_cold, round_swaps, p1_total, p2_total


@pytest.mark.parametrize("scope", ["global", "per-layer"])
@pytest.mark.parametrize("ranker", ["cpp-async", "cpp-sync"])
@pytest.mark.parametrize("swap_latency", ["inflight", "immediate"])
@pytest.mark.parametrize("init_mode", ["empty-fill", "cpp-no-prior", "warmup-observed"])
def test_fast_simulator_matches_cpp_reference_bit_for_bit(
    scope: str,
    ranker: str,
    swap_latency: str,
    init_mode: str,
):
    rounds = make_synthetic_workload_rounds(
        45,
        seed=17,
        num_layers=4,
        experts_per_layer=32,
        top_k=4,
        rows_per_round=2,
        hot_set_size=10,
        shift_at=22,
    )
    trace = build_trace_from_rounds(rounds, num_layers=4, experts_per_layer=32)
    cfg = ReplayConfig(
        scope=scope,  # type: ignore[arg-type]
        total_budget=24,  # 6 per layer
        policy=PolicyConfig(
            half_life=16,
            duplicate_discount=50,
            trades_per_round=6,
            ranker=ranker,  # type: ignore[arg-type]
        ),
        init_mode=init_mode,  # type: ignore[arg-type]
        swap_latency=swap_latency,  # type: ignore[arg-type]
        decay_units="inferred-rows",
        warmup=8,
        top_k=4,
    )

    fast_swaps: list[list[tuple[int, int]]] = []
    sim = simulate_replay(trace, cfg, record_round_swaps=fast_swaps)
    ref_hits, ref_cold, ref_swaps, ref_p1, ref_p2 = _brute_force_cpp_reference(trace, cfg)

    assert fast_swaps == ref_swaps
    assert sim.metrics.phase1_swaps_total == ref_p1
    assert sim.metrics.phase2_once_swaps_total == ref_p2
    assert int(sim.metrics.distinct_cold.total) == sum(ref_cold)
    total_occ = sum(
        trace.occurrences[p]
        for r in range(8, 45)
        for p in range(trace.offsets[r], trace.offsets[r + 1])
    )
    assert sim.metrics.pooled_weighted_hit_rate == pytest.approx(sum(ref_hits) / total_occ)


def test_fast_simulator_matches_reference_across_renormalization_and_phase2_once():
    # half_life=1 with 450 rounds pushes scale_mult past 1e100, exercising renormalization
    # AND Phase 2 once pass when victims decay below 0.5 while candidates with occ>=2 sit in
    # [1.0, 2.0) after keep=0.5 decay (e.g. credit=2..3 -> decayed 1.0..1.5).
    rounds = make_synthetic_workload_rounds(
        450,
        seed=99,
        num_layers=4,
        experts_per_layer=32,
        top_k=4,
        rows_per_round=3,
        hot_set_size=14,
        shift_at=200,
    )
    trace = build_trace_from_rounds(rounds, num_layers=4, experts_per_layer=32)
    cfg = ReplayConfig(
        scope="global",
        total_budget=20,
        policy=PolicyConfig(
            half_life=1,
            duplicate_discount=0,
            trades_per_round=8,
            ranker="cpp-async",
        ),
        init_mode="cpp-no-prior",
        swap_latency="inflight",
        decay_units="round",
        warmup=10,
        top_k=4,
    )
    fast_swaps: list[list[tuple[int, int]]] = []
    sim = simulate_replay(trace, cfg, record_round_swaps=fast_swaps)
    ref_hits, ref_cold, ref_swaps, ref_p1, ref_p2 = _brute_force_cpp_reference(trace, cfg)

    assert fast_swaps == ref_swaps
    assert sim.metrics.phase1_swaps_total == ref_p1
    assert sim.metrics.phase2_once_swaps_total == ref_p2
    assert int(sim.metrics.distinct_cold.total) == sum(ref_cold)
    total_occ = sum(
        trace.occurrences[p]
        for r in range(10, 450)
        for p in range(trace.offsets[r], trace.offsets[r + 1])
    )
    assert sim.metrics.pooled_weighted_hit_rate == pytest.approx(sum(ref_hits) / total_occ)
    assert sim.metrics.phase2_once_swaps_total > 0


def test_phase2_once_activates_even_when_cand_in_2_to_3_fails_phase1():
    # Direct unit test of subtle C++ engine.cpp:13834 vs 13860 edge case:
    # Victim recent=0.4 (<0.5). Phase 1 threshold = 2*0.4 + 2.0 = 2.8.
    # Candidate A has recent=2.5 (>=2.0 -> cand, fails Phase 1 since 2.5 < 2.8).
    # Candidate B has recent=1.8 (1.0<=r<2.0 -> once, passes Phase 2 since 0.4<0.5 and 1.8>=1.4).
    recent = [0.0] * 16
    resident = bytearray(16)
    coming = bytearray(16)
    resident[0] = 1
    recent[0] = 0.4
    recent[1] = 2.5  # cand, fails Phase 1
    recent[2] = 1.8  # once, passes Phase 2

    pairs_async, p1, p2 = rank_swaps_reference(
        recent,
        resident,
        coming,
        [0, 0],
        1,
        4,
        num_layers=2,
        experts_per_layer=8,
        enable_once_pass=True,
    )
    assert pairs_async == [(2, 0)]
    assert (p1, p2) == (0, 1)

    # cpp-sync disables Phase 2 once pass
    pairs_sync, p1_s, p2_s = rank_swaps_reference(
        recent,
        resident,
        coming,
        [0, 0],
        1,
        4,
        num_layers=2,
        experts_per_layer=8,
        enable_once_pass=False,
    )
    assert pairs_sync == []
    assert (p1_s, p2_s) == (0, 0)


def test_replay_strict_causality_no_future_peeking():
    # Mutating rounds [15..30) must not change replay on [0..15) at all.
    base_rounds = make_synthetic_workload_rounds(
        30, seed=7, num_layers=4, experts_per_layer=32, top_k=4, rows_per_round=1
    )
    mutated_rounds = list(base_rounds[:15]) + make_synthetic_workload_rounds(
        15, seed=999, num_layers=4, experts_per_layer=32, top_k=4, rows_per_round=1
    )
    t_base = build_trace_from_rounds(base_rounds, num_layers=4, experts_per_layer=32)
    t_mut = build_trace_from_rounds(mutated_rounds, num_layers=4, experts_per_layer=32)

    for init_mode in ("empty-fill", "cpp-no-prior", "warmup-observed"):
        cfg = ReplayConfig(
            scope="global",
            total_budget=16,
            policy=PolicyConfig(half_life=32, duplicate_discount=25, trades_per_round=4),
            init_mode=init_mode,  # type: ignore[arg-type]
            start=0,
            end=15,
            warmup=5,
            top_k=4,
        )
        r1 = run_replay(t_base, cfg)
        r2 = run_replay(t_mut, cfg)
        assert r1.counterfactual == r2.counterfactual


def test_inflight_vs_immediate_swap_latency_semantics():
    # 1 layer x 8 experts, budget=1, init=cpp-no-prior -> expert 0 resident (recent=0).
    # Round 0: uses cold expert 5 with occ=4 -> after round 0, swap (in=5, out=0) is dispatched.
    # Round 1: uses expert 5 again!
    #   - Under inflight: expert 5 is still coming (in-flight cold miss!), resident only in Round 2.
    #   - Under immediate: expert 5 is already resident in Round 1 (hit!).
    # Round 2: uses expert 5 again -> HIT under both!
    rounds = [
        [(5, 4, 0)],
        [(5, 4, 0)],
        [(5, 4, 0)],
    ]
    trace = build_trace_from_rounds(rounds, num_layers=1, experts_per_layer=8)

    cfg_inf = ReplayConfig(
        scope="global",
        total_budget=1,
        policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=1),
        init_mode="cpp-no-prior",
        swap_latency="inflight",
        decay_units="round",
        top_k=1,
    )
    cfg_imm = ReplayConfig(
        scope="global",
        total_budget=1,
        policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=1),
        init_mode="cpp-no-prior",
        swap_latency="immediate",
        decay_units="round",
        top_k=1,
    )
    r_inf = run_replay(trace, cfg_inf).counterfactual
    r_imm = run_replay(trace, cfg_imm).counterfactual

    assert r_inf.in_flight_cold_hits_distinct == 1
    assert r_inf.in_flight_cold_hits_occ == 4
    assert r_inf.distinct_cold.total == 2  # rounds 0 and 1 cold; round 2 hit
    assert r_imm.in_flight_cold_hits_distinct == 0
    assert r_imm.distinct_cold.total == 1  # only round 0 cold; rounds 1 and 2 hit


def test_duplicate_discount_changes_credit_and_protects_steady_experts():
    assert credit(1, 100) == 1.0
    assert credit(5, 0) == 5.0
    assert credit(5, 50) == pytest.approx(3.0)
    assert credit(5, 100) == pytest.approx(1.0)

    # 1 layer x 8 experts, budget=1, init=empty-fill.
    # Round 0 (warmup): expert 0 used (fills the 1 slot, recent ~1).
    # Round 1 (eval): expert 0 used once (recent ~2), expert 1 bursts with occ=8 in one round!
    #   - With discount=0: expert 1 gets credit=8 >= 2*2 + 2 -> evicts expert 0!
    #   - With discount=100: expert 1 gets credit=1.0 (< 2.0, victim recent > 0.5) -> expert 0 stays!
    # Round 2..5 (eval): expert 0 is used steadily -> discount=100 beats discount=0!
    rounds = [
        [(0, 1, 1)],
        [(0, 1, 1), (1, 8, 0)],
        [(0, 1, 1)],
        [(0, 1, 1)],
        [(0, 1, 1)],
        [(0, 1, 1)],
    ]
    trace = build_trace_from_rounds(rounds, num_layers=1, experts_per_layer=8)
    base = ReplayConfig(
        scope="global",
        total_budget=1,
        policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=1),
        init_mode="empty-fill",
        swap_latency="immediate",
        decay_units="round",
        warmup=1,
        top_k=1,
    )
    sweep = run_sweep(
        trace,
        base,
        half_lives=[128],
        discounts=[0, 100],
        trades_list=[0, 1],
        baseline_policy=PolicyConfig(half_life=128, duplicate_discount=0, trades_per_round=1),
    )
    by_key = {(e.metrics.policy.duplicate_discount, e.metrics.policy.trades_per_round): e for e in sweep.entries}
    assert by_key[(0, 1)].is_baseline is True
    assert by_key[(0, 1)].delta_vs_baseline_weighted_hit_rate == pytest.approx(0.0)
    assert by_key[(100, 1)].metrics.pooled_weighted_hit_rate > by_key[(0, 1)].metrics.pooled_weighted_hit_rate
    assert by_key[(100, 1)].delta_vs_baseline_weighted_hit_rate > 0.0
    # Static trades=0 performs zero swaps during eval
    assert by_key[(0, 0)].metrics.swaps_per_round.total == 0
    assert sweep.to_dict()["is_counterfactual"] is True
    assert sweep.to_dict()["observed_reference"]["is_counterfactual"] is False


def test_warmup_observed_requires_positive_warmup():
    trace = build_trace_from_rounds([[(0, 1, 1)], [(0, 1, 1)]], num_layers=1, experts_per_layer=8)
    cfg = ReplayConfig(scope="global", total_budget=1, init_mode="warmup-observed", warmup=0, top_k=1)
    with pytest.raises(ValueError, match="warmup >= 1"):
        run_replay(trace, cfg)
