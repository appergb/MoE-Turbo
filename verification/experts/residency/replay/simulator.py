"""Fast strictly-causal C++ residency replay simulator.

Exact semantics mapped from ``inference/experts/residency/history.hpp`` and
``.work/polystrata/engine/src/poly/engine.cpp`` (``Engine::follow`` & ``Engine::rank_swaps_fast``):
- Causal order: round ``r`` is evaluated strictly against the resident set determined by
  rounds ``< r`` (plus explicit initial state); only afterward are round ``r``'s counts folded
  into ``recent``, in-flight swaps retired, ``recent`` decayed by ``exp2(-written / half_life)``,
  and up to ``trades_per_round`` swaps selected.
- Uses lazy-scaled scores (``recent[i] = scaled[i] / scale_mult``) and per-class lazy heaps
  for victims (min-heap) and non-resident candidates (max-heap), avoiding O(10240) per-round
  scans while remaining bit-exact with the direct ``rank_swaps_reference`` implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from ..domain.metrics import (
    distribution_summary,
    evolution_summary,
    summarize_layer_stats,
)
from ..domain.models import ReplayConfig, ReplayMetrics, TraceData
from ..domain.policy import (
    CPP_ONCE_CAP,
    CPP_ONCE_MARGIN,
    CPP_ONCE_MAX_VICTIM,
    CPP_ONCE_MIN_CAND,
    CPP_SWAP_MIN,
    credit,
    decay_factor,
    round_written_units,
)

_RENORM_SCALE_LIMIT = 1e100
_TINY_FLUSH = 1e-30


@dataclass(frozen=True)
class SimulationOutput:
    """Internal result bundle from ``simulate_replay``."""

    metrics: ReplayMetrics
    warmup_observed_truncated: bool
    cache_still_filling_in_eval: bool
    in_flight_at_end: int


def rank_swaps_reference(
    recent: Sequence[float],
    resident: Sequence[int] | bytearray,
    coming: Sequence[int] | bytearray,
    class_of_layer: Sequence[int],
    n_trade: int,
    n_free: int,
    *,
    num_layers: int,
    experts_per_layer: int,
    enable_once_pass: bool,
) -> tuple[list[tuple[int, int]], int, int]:
    """Direct line-by-line reference translation of ``Engine::rank_swaps_fast`` / legacy sync.

    Returns ``(pairs, phase1_count, phase2_once_count)`` where each pair is ``(in_idx, out_idx)``.
    Used by tests to prove exact parity with the fast lazy-heap simulator.
    """
    if n_free <= 0 or n_trade <= 0:
        return [], 0, 0

    cand: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    vict: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    once: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]

    for il in range(num_layers):
        c = class_of_layer[il]
        if c < 0 or c >= n_trade:
            continue
        base = il * experts_per_layer
        vc = vict[c]
        cc = cand[c]
        oc = once[c]
        for e in range(experts_per_layer):
            idx = base + e
            r = recent[idx]
            if resident[idx]:
                vc.append((r, idx))
            elif not coming[idx]:
                if r >= CPP_SWAP_MIN:
                    cc.append((r, idx))
                elif enable_once_pass and r >= CPP_ONCE_MIN_CAND:
                    oc.append((r, idx))

    for c in range(n_trade):
        cand[c].sort(key=lambda item: (-item[0], item[1]))
        vict[c].sort(key=lambda item: (item[0], item[1]))
        if enable_once_pass and once[c]:
            once[c].sort(key=lambda item: (-item[0], item[1]))

    pairs: list[tuple[int, int]] = []
    cand_at = [0] * n_trade
    vict_at = [0] * n_trade

    # Phase 1: cand (r >= 2.0) vs vict, requiring in.recent >= 2 * out.recent + 2.0
    for _ in range(n_free):
        best_c = -1
        best_gain = 0.0
        for c in range(n_trade):
            ci = cand_at[c]
            vi = vict_at[c]
            if ci >= len(cand[c]) or vi >= len(vict[c]):
                continue
            in_r, _ = cand[c][ci]
            out_r, _ = vict[c][vi]
            if in_r < 2.0 * out_r + CPP_SWAP_MIN:
                continue
            gain = in_r - out_r
            if best_c < 0 or gain > best_gain:
                best_c = c
                best_gain = gain
        if best_c < 0:
            break
        _, in_idx = cand[best_c][cand_at[best_c]]
        _, out_idx = vict[best_c][vict_at[best_c]]
        cand_at[best_c] += 1
        vict_at[best_c] += 1
        pairs.append((in_idx, out_idx))

    phase1_count = len(pairs)
    phase2_count = 0

    # Phase 2 (rank_swaps_fast only): once (1.0 <= r < 2.0) vs vict with r < 0.5 and gain >= 1.0
    if enable_once_pass and len(pairs) < n_free:
        once_room = min(n_free - len(pairs), CPP_ONCE_CAP)
        once_at = [0] * n_trade
        for _ in range(once_room):
            best_c = -1
            best_gain = 0.0
            for c in range(n_trade):
                oi = once_at[c]
                vi = vict_at[c]
                if oi >= len(once[c]) or vi >= len(vict[c]):
                    continue
                in_r, _ = once[c][oi]
                out_r, _ = vict[c][vi]
                if not (out_r < CPP_ONCE_MAX_VICTIM) or in_r < out_r + CPP_ONCE_MARGIN:
                    continue
                gain = in_r - out_r
                if best_c < 0 or gain > best_gain:
                    best_c = c
                    best_gain = gain
            if best_c < 0:
                break
            _, in_idx = once[best_c][once_at[best_c]]
            _, out_idx = vict[best_c][vict_at[best_c]]
            once_at[best_c] += 1
            vict_at[best_c] += 1
            pairs.append((in_idx, out_idx))
            phase2_count += 1

    return pairs, phase1_count, phase2_count


def _renormalize(
    scaled: list[float],
    scale_mult: float,
    resident: bytearray,
    coming: bytearray,
    class_of_layer: list[int],
    epl: int,
    n_trade: int,
) -> tuple[float, list[list[tuple[float, int]]], list[list[tuple[float, int]]]]:
    inv = 1.0 / scale_mult
    vict_heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    cand_heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    for idx, val in enumerate(scaled):
        if val != 0.0:
            nv = val * inv
            if nv < _TINY_FLUSH:
                nv = 0.0
            scaled[idx] = nv
        else:
            nv = 0.0
        c = class_of_layer[idx // epl]
        if resident[idx]:
            vict_heaps[c].append((nv, idx))
        elif not coming[idx] and nv >= CPP_ONCE_MIN_CAND:
            cand_heaps[c].append((-nv, idx))
    for c in range(n_trade):
        heapify(vict_heaps[c])
        heapify(cand_heaps[c])
    return 1.0, vict_heaps, cand_heaps


def _pop_victim(
    heap: list[tuple[float, int]],
    resident: bytearray,
    scaled: list[float],
) -> tuple[float, int] | None:
    while heap:
        val, idx = heappop(heap)
        if not resident[idx]:
            continue
        cur = scaled[idx]
        if val != cur:
            heappush(heap, (cur, idx))
            continue
        return cur, idx
    return None


def _pop_candidate_ge(
    heap: list[tuple[float, int]],
    min_scaled: float,
    floor_scaled: float,
    resident: bytearray,
    coming: bytearray,
    scaled: list[float],
    seen: set[int],
) -> tuple[float, int] | None:
    while heap:
        neg_val, idx = heappop(heap)
        val = -neg_val
        if val < floor_scaled:
            heap.clear()
            return None
        if val < min_scaled:
            heappush(heap, (neg_val, idx))
            return None
        if resident[idx] or coming[idx] or val != scaled[idx] or idx in seen:
            continue
        seen.add(idx)
        return val, idx
    return None


def _select_swaps_fast(
    *,
    n_trade: int,
    n_free: int,
    enable_once_pass: bool,
    scale_mult: float,
    scaled: list[float],
    resident: bytearray,
    coming: bytearray,
    vict_heaps: list[list[tuple[float, int]]],
    cand_heaps: list[list[tuple[float, int]]],
) -> tuple[list[tuple[int, int]], int, int]:
    """Select exact C++ swap pairs using per-class lazy heaps."""
    if n_free <= 0 or n_trade <= 0:
        return [], 0, 0

    inv_scale = 1.0 / scale_mult
    cand_min_scaled = CPP_SWAP_MIN * scale_mult
    once_min_scaled = CPP_ONCE_MIN_CAND * scale_mult

    cur_vict: list[tuple[float, int] | None] = [None] * n_trade
    cur_cand: list[tuple[float, int] | None] = [None] * n_trade
    put_back_cand: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    seen_per_class: list[set[int]] = [set() for _ in range(n_trade)]
    active_p1: list[int] = []

    for c in range(n_trade):
        ch = cand_heaps[c]
        if not ch:
            continue
        if -ch[0][0] < once_min_scaled:
            ch.clear()
            continue
        if -ch[0][0] >= cand_min_scaled:
            top_c = _pop_candidate_ge(
                ch, cand_min_scaled, once_min_scaled, resident, coming, scaled, seen_per_class[c]
            )
            if top_c is not None:
                top_v = _pop_victim(vict_heaps[c], resident, scaled)
                if top_v is not None:
                    cur_cand[c] = top_c
                    cur_vict[c] = top_v
                    active_p1.append(c)
                else:
                    put_back_cand[c].append(top_c)

    pairs: list[tuple[int, int]] = []

    # Phase 1: greedy across trade classes
    if active_p1:
        for _ in range(n_free):
            best_c = -1
            best_gain = 0.0
            for c in active_p1:
                cc = cur_cand[c]
                vv = cur_vict[c]
                if cc is None or vv is None:
                    continue
                in_r = cc[0] * inv_scale
                out_r = vv[0] * inv_scale
                if in_r < 2.0 * out_r + CPP_SWAP_MIN:
                    continue
                gain = in_r - out_r
                if best_c < 0 or gain > best_gain:
                    best_c = c
                    best_gain = gain
            if best_c < 0:
                break
            in_item = cur_cand[best_c]
            out_item = cur_vict[best_c]
            assert in_item is not None and out_item is not None
            pairs.append((in_item[1], out_item[1]))
            cur_cand[best_c] = _pop_candidate_ge(
                cand_heaps[best_c],
                cand_min_scaled,
                once_min_scaled,
                resident,
                coming,
                scaled,
                seen_per_class[best_c],
            )
            cur_vict[best_c] = _pop_victim(vict_heaps[best_c], resident, scaled)

        for c in active_p1:
            if cur_cand[c] is not None:
                put_back_cand[c].append(cur_cand[c])
                cur_cand[c] = None

    phase1_count = len(pairs)
    phase2_count = 0

    # Phase 2 (cpp-async only): once pass (1.0 <= r < 2.0) against victims with r < 0.5
    if enable_once_pass and len(pairs) < n_free:
        once_room = min(n_free - len(pairs), CPP_ONCE_CAP)
        cur_once: list[tuple[float, int] | None] = [None] * n_trade
        active_p2: list[int] = []

        for c in range(n_trade):
            ch = cand_heaps[c]
            if not ch:
                continue
            if -ch[0][0] < once_min_scaled:
                ch.clear()
                continue
            vv = cur_vict[c]
            if vv is None:
                vv = _pop_victim(vict_heaps[c], resident, scaled)
                cur_vict[c] = vv
            if vv is None or not (vv[0] * inv_scale < CPP_ONCE_MAX_VICTIM):
                continue
            # Drain any leftover >= 2.0 candidates (they failed Phase 1) into put_back_cand[c]
            seen_c = seen_per_class[c]
            pb_c = put_back_cand[c]
            while True:
                item = _pop_candidate_ge(
                    ch, once_min_scaled, once_min_scaled, resident, coming, scaled, seen_c
                )
                if item is None:
                    break
                if item[0] >= cand_min_scaled:
                    pb_c.append(item)
                    continue
                cur_once[c] = item
                active_p2.append(c)
                break

        if active_p2:
            for _ in range(once_room):
                best_c = -1
                best_gain = 0.0
                for c in active_p2:
                    oc = cur_once[c]
                    vv = cur_vict[c]
                    if oc is None or vv is None:
                        continue
                    out_r = vv[0] * inv_scale
                    if not (out_r < CPP_ONCE_MAX_VICTIM):
                        continue
                    in_r = oc[0] * inv_scale
                    if in_r < out_r + CPP_ONCE_MARGIN:
                        continue
                    gain = in_r - out_r
                    if best_c < 0 or gain > best_gain:
                        best_c = c
                        best_gain = gain
                if best_c < 0:
                    break
                in_item = cur_once[best_c]
                out_item = cur_vict[best_c]
                assert in_item is not None and out_item is not None
                pairs.append((in_item[1], out_item[1]))
                phase2_count += 1
                cur_vict[best_c] = _pop_victim(vict_heaps[best_c], resident, scaled)
                # Next once candidate in best_c (all >= 2.0 were already drained for best_c)
                cur_once[best_c] = _pop_candidate_ge(
                    cand_heaps[best_c],
                    once_min_scaled,
                    once_min_scaled,
                    resident,
                    coming,
                    scaled,
                    seen_per_class[best_c],
                )

            for c in active_p2:
                if cur_once[c] is not None:
                    put_back_cand[c].append(cur_once[c])

    # Restore all inspected but unselected entries to heaps.
    for c in range(n_trade):
        vv = cur_vict[c]
        if vv is not None:
            heappush(vict_heaps[c], vv)
        pb = put_back_cand[c]
        if pb:
            ch = cand_heaps[c]
            for val, idx in pb:
                heappush(ch, (-val, idx))

    return pairs, phase1_count, phase2_count


def simulate_replay(
    trace: TraceData,
    config: ReplayConfig,
    *,
    record_round_swaps: list[list[tuple[int, int]]] | None = None,
) -> SimulationOutput:
    """Run strictly causal counterfactual residency replay under ``config``."""
    num_layers = trace.num_layers
    epl = trace.experts_per_layer
    total_experts = trace.total_experts
    config.validate(num_layers=num_layers, experts_per_layer=epl)

    slice_start, eval_start, slice_end = trace.resolve_window(
        start=config.start, end=config.end, warmup=config.warmup
    )
    evaluated_rounds = slice_end - eval_start

    if config.scope == "global":
        n_trade = 1
        class_of_layer = [0] * num_layers
        class_budget = [config.total_budget]
    else:
        n_trade = num_layers
        class_of_layer = list(range(num_layers))
        per_l = config.total_budget // num_layers
        class_budget = [per_l] * num_layers

    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    obs_residents = trace.residents

    policy = config.policy
    half_life = policy.half_life
    discount = policy.duplicate_discount
    trades_cap = policy.trades_per_round
    enable_once = policy.ranker == "cpp-async"
    inflight_mode = config.swap_latency == "inflight"

    scaled = [0.0] * total_experts
    scale_mult = 1.0
    resident = bytearray(total_experts)
    coming = bytearray(total_experts)
    in_flight: list[int] = []
    free_slots = list(class_budget)
    total_free_slots = config.total_budget
    vict_heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]
    cand_heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_trade)]

    warmup_observed_truncated = False
    empty_fills_warmup_total = 0

    # --- Initial residency setup (strictly zero future peeking) ---
    if config.init_mode == "cpp-no-prior":
        # Exact engine.cpp:12525 zero-prior order: (expert ASC, layer ASC)
        for e in range(epl):
            if total_free_slots == 0:
                break
            for layer in range(num_layers):
                c = class_of_layer[layer]
                if free_slots[c] > 0:
                    idx = layer * epl + e
                    resident[idx] = 1
                    free_slots[c] -= 1
                    total_free_slots -= 1
                    heappush(vict_heaps[c], (0.0, idx))
        loop_start = slice_start
    elif config.init_mode == "warmup-observed":
        # Observe ONLY warmup rounds [slice_start, eval_start); never peek into eval rounds.
        last_obs_res = bytearray([2]) * total_experts
        last_obs_round = [-1] * total_experts
        for r in range(slice_start, eval_start):
            lo = offsets[r]
            hi = offsets[r + 1]
            r_total_occ = 0
            for p in range(lo, hi):
                idx = indices[p]
                occ = occurrences[p]
                r_total_occ += occ
                last_obs_res[idx] = obs_residents[p]
                last_obs_round[idx] = r
                scaled[idx] += credit(occ, discount) * scale_mult
            written = round_written_units(
                r_total_occ,
                decay_units=config.decay_units,
                written_per_round=config.written_per_round,
                num_layers=num_layers,
                top_k=config.top_k,
            )
            scale_mult /= decay_factor(written, half_life)
            if scale_mult > _RENORM_SCALE_LIMIT:
                inv = 1.0 / scale_mult
                for i in range(total_experts):
                    v = scaled[i] * inv
                    scaled[i] = 0.0 if v < _TINY_FLUSH else v
                scale_mult = 1.0

        by_class_seeded: list[list[int]] = [[] for _ in range(n_trade)]
        for idx in range(total_experts):
            if last_obs_res[idx] == 1:
                by_class_seeded[class_of_layer[idx // epl]].append(idx)
        for c in range(n_trade):
            seeded = by_class_seeded[c]
            cap_c = free_slots[c]
            if len(seeded) > cap_c:
                warmup_observed_truncated = True
                seeded.sort(key=lambda i: (-last_obs_round[i], -scaled[i], i))
                seeded = seeded[:cap_c]
            for idx in seeded:
                resident[idx] = 1
                free_slots[c] -= 1
                total_free_slots -= 1
                heappush(vict_heaps[c], (scaled[idx], idx))
        for idx in range(total_experts):
            if not resident[idx] and scaled[idx] >= scale_mult:
                heappush(cand_heaps[class_of_layer[idx // epl]], (-scaled[idx], idx))
        loop_start = eval_start
    else:
        # empty-fill: starts empty, fills free slots causally on misses
        loop_start = slice_start

    # --- Per-round metric accumulators (evaluated window ONLY) ---
    round_total_occ: list[int] = []
    round_hit_occ: list[int] = []
    round_whr: list[float] = []
    round_distinct_cold: list[int] = []
    round_cold_occ: list[int] = []
    round_max_layer_cold: list[int] = []
    round_max_layer_cold_occ: list[int] = []
    round_swaps: list[int] = []
    round_empty_fills: list[int] = []
    round_cold_read_unique_mib: list[float] = []
    round_cold_read_occ_mib: list[float] = []
    round_swap_h2d_mib: list[float] = []
    round_empty_fill_mib: list[float] = []
    round_combined_mib: list[float] = []
    round_total_transfer_count: list[int] = []
    imbalance_ratios: list[float] = []

    layer_total_occ = [0] * num_layers
    layer_hit_occ = [0] * num_layers
    layer_distinct_used_total = [0] * num_layers
    layer_distinct_hit_total = [0] * num_layers
    layer_cold_per_round: list[list[int]] = [[] for _ in range(num_layers)]
    layer_cold_occ_total = [0] * num_layers
    layer_max_cold_occ = [0] * num_layers
    layer_max_single_round_res = [0] * num_layers
    ever_res = bytearray(total_experts)

    pooled_total_occ = 0
    pooled_hit_occ = 0
    pooled_distinct_used = 0
    pooled_distinct_hit = 0
    phase1_swaps_total = 0
    phase2_once_swaps_total = 0
    empty_fills_eval_total = 0
    in_flight_cold_hits_distinct = 0
    in_flight_cold_hits_occ = 0

    expert_mib = config.expert_mib

    for r in range(loop_start, slice_end):
        lo = offsets[r]
        hi = offsets[r + 1]
        is_eval = r >= eval_start

        # 1. STRICTLY CAUSAL SCORING OF ROUND r (before any update from round r)
        r_total_occ = 0
        if is_eval:
            r_hit_occ = 0
            r_distinct_used = hi - lo
            r_distinct_hit = 0
            l_cold = [0] * num_layers
            l_cold_occ = [0] * num_layers
            l_res = [0] * num_layers

            for p in range(lo, hi):
                idx = indices[p]
                occ = occurrences[p]
                layer = idx // epl
                r_total_occ += occ
                layer_total_occ[layer] += occ
                layer_distinct_used_total[layer] += 1
                if resident[idx]:
                    r_hit_occ += occ
                    r_distinct_hit += 1
                    layer_hit_occ[layer] += occ
                    layer_distinct_hit_total[layer] += 1
                    l_res[layer] += 1
                    ever_res[idx] = 1
                else:
                    l_cold[layer] += 1
                    l_cold_occ[layer] += occ
                    if coming[idx]:
                        in_flight_cold_hits_distinct += 1
                        in_flight_cold_hits_occ += occ

            r_distinct_cold = r_distinct_used - r_distinct_hit
            r_cold_occ = r_total_occ - r_hit_occ
            pooled_total_occ += r_total_occ
            pooled_hit_occ += r_hit_occ
            pooled_distinct_used += r_distinct_used
            pooled_distinct_hit += r_distinct_hit

            max_l_cold = 0
            max_l_cold_occ = 0
            for layer in range(num_layers):
                lc = l_cold[layer]
                lco = l_cold_occ[layer]
                lr = l_res[layer]
                layer_cold_per_round[layer].append(lc)
                layer_cold_occ_total[layer] += lco
                layer_max_cold_occ[layer] = max(layer_max_cold_occ[layer], lco)
                layer_max_single_round_res[layer] = max(layer_max_single_round_res[layer], lr)
                max_l_cold = max(max_l_cold, lc)
                max_l_cold_occ = max(max_l_cold_occ, lco)

            if r_distinct_cold > 0:
                imbalance_ratios.append(max_l_cold / (r_distinct_cold / num_layers))

            round_total_occ.append(r_total_occ)
            round_hit_occ.append(r_hit_occ)
            round_whr.append((r_hit_occ / r_total_occ) if r_total_occ > 0 else 0.0)
            round_distinct_cold.append(r_distinct_cold)
            round_cold_occ.append(r_cold_occ)
            round_max_layer_cold.append(max_l_cold)
            round_max_layer_cold_occ.append(max_l_cold_occ)
            round_cold_read_unique_mib.append(r_distinct_cold * expert_mib)
            round_cold_read_occ_mib.append(r_cold_occ * expert_mib)
        else:
            for p in range(lo, hi):
                r_total_occ += occurrences[p]

        # 2. CAUSAL STATE TRANSITION r -> r + 1
        written = round_written_units(
            r_total_occ,
            decay_units=config.decay_units,
            written_per_round=config.written_per_round,
            num_layers=num_layers,
            top_k=config.top_k,
        )
        keep = decay_factor(written, half_life)
        next_scale_mult = scale_mult / keep

        # 2a. Fold uses_r into scaled recent scores (before decay, matching Engine::follow)
        cold_for_fill: list[int] | None = [] if total_free_slots > 0 else None
        for p in range(lo, hi):
            idx = indices[p]
            occ = occurrences[p]
            new_s = scaled[idx] + credit(occ, discount) * scale_mult
            scaled[idx] = new_s
            if not resident[idx] and not coming[idx]:
                if cold_for_fill is not None:
                    cold_for_fill.append(idx)
                if new_s >= next_scale_mult:
                    heappush(cand_heaps[class_of_layer[idx // epl]], (-new_s, idx))

        # 2b. Retire previous in-flight swaps (matching Engine::settle_swaps)
        if in_flight:
            for in_idx in in_flight:
                coming[in_idx] = 0
                resident[in_idx] = 1
                c = class_of_layer[in_idx // epl]
                heappush(vict_heaps[c], (scaled[in_idx], in_idx))
            in_flight.clear()

        # 2c. Apply decay (O(1) via scale_mult)
        scale_mult = next_scale_mult
        if scale_mult > _RENORM_SCALE_LIMIT:
            scale_mult, vict_heaps, cand_heaps = _renormalize(
                scaled, scale_mult, resident, coming, class_of_layer, epl, n_trade
            )

        # 2d. Fill remaining empty slots causally (empty-fill / partial warmup-observed)
        r_empty_fills = 0
        if total_free_slots > 0 and cold_for_fill:
            if n_trade == 1:
                cold_for_fill.sort(key=lambda i: (-scaled[i], i))
                take = min(free_slots[0], len(cold_for_fill))
                for idx in cold_for_fill[:take]:
                    resident[idx] = 1
                    heappush(vict_heaps[0], (scaled[idx], idx))
                free_slots[0] -= take
                total_free_slots -= take
                r_empty_fills = take
            else:
                by_c: dict[int, list[int]] = {}
                for idx in cold_for_fill:
                    c = class_of_layer[idx // epl]
                    if free_slots[c] > 0:
                        by_c.setdefault(c, []).append(idx)
                for c, items in by_c.items():
                    items.sort(key=lambda i: (-scaled[i], i))
                    take = min(free_slots[c], len(items))
                    vh = vict_heaps[c]
                    for idx in items[:take]:
                        resident[idx] = 1
                        heappush(vh, (scaled[idx], idx))
                    free_slots[c] -= take
                    total_free_slots -= take
                    r_empty_fills += take

        if is_eval:
            empty_fills_eval_total += r_empty_fills
        else:
            empty_fills_warmup_total += r_empty_fills

        # 2e. Select up to trades_per_round C++ swaps (exact cpp-async or cpp-sync)
        if trades_cap > 0:
            pairs, p1_cnt, p2_cnt = _select_swaps_fast(
                n_trade=n_trade,
                n_free=trades_cap,
                enable_once_pass=enable_once,
                scale_mult=scale_mult,
                scaled=scaled,
                resident=resident,
                coming=coming,
                vict_heaps=vict_heaps,
                cand_heaps=cand_heaps,
            )
        else:
            pairs, p1_cnt, p2_cnt = [], 0, 0

        if record_round_swaps is not None:
            record_round_swaps.append(pairs)

        # 2f. Dispatch selected swaps (evict out immediately; in arrives next round or now)
        for in_idx, out_idx in pairs:
            resident[out_idx] = 0
            out_s = scaled[out_idx]
            if out_s >= scale_mult:
                heappush(cand_heaps[class_of_layer[out_idx // epl]], (-out_s, out_idx))
            if inflight_mode:
                coming[in_idx] = 1
                in_flight.append(in_idx)
            else:
                resident[in_idx] = 1
                heappush(vict_heaps[class_of_layer[in_idx // epl]], (scaled[in_idx], in_idx))

        if is_eval:
            sw_cnt = len(pairs)
            phase1_swaps_total += p1_cnt
            phase2_once_swaps_total += p2_cnt
            round_swaps.append(sw_cnt)
            round_empty_fills.append(r_empty_fills)
            xfer_cnt = sw_cnt + r_empty_fills
            round_total_transfer_count.append(xfer_cnt)
            swap_mib = sw_cnt * expert_mib
            fill_mib = r_empty_fills * expert_mib
            round_swap_h2d_mib.append(swap_mib)
            round_empty_fill_mib.append(fill_mib)
            round_combined_mib.append(round_cold_read_unique_mib[-1] + swap_mib + fill_mib)

    layer_ever_res = [
        sum(ever_res[layer * epl : (layer + 1) * epl]) for layer in range(num_layers)
    ]
    layers = summarize_layer_stats(
        num_layers=num_layers,
        layer_total_occ=layer_total_occ,
        layer_hit_occ=layer_hit_occ,
        layer_distinct_used_total=layer_distinct_used_total,
        layer_distinct_hit_total=layer_distinct_hit_total,
        layer_cold_per_round=layer_cold_per_round,
        layer_cold_occ_total=layer_cold_occ_total,
        layer_max_cold_occ=layer_max_cold_occ,
        layer_max_single_round_res=layer_max_single_round_res,
        layer_ever_resident_counts=layer_ever_res,
        evaluated_rounds=evaluated_rounds,
    )
    worst_layer = min(
        layers, key=lambda x: (-x.mean_distinct_cold, -x.max_distinct_cold, x.layer)
    ).layer

    evolution = evolution_summary(
        eval_start=eval_start,
        eval_end=slice_end,
        num_buckets=config.buckets,
        round_total_occ=round_total_occ,
        round_hit_occ=round_hit_occ,
        round_distinct_cold=round_distinct_cold,
        round_max_layer_cold=round_max_layer_cold,
        round_transfer_count=round_total_transfer_count,
        expert_mib=expert_mib,
    )

    metrics = ReplayMetrics(
        policy=policy,
        pooled_weighted_hit_rate=(
            (pooled_hit_occ / pooled_total_occ) if pooled_total_occ > 0 else 0.0
        ),
        pooled_distinct_hit_rate=(
            (pooled_distinct_hit / pooled_distinct_used) if pooled_distinct_used > 0 else 0.0
        ),
        weighted_hit_rate=distribution_summary(round_whr),
        distinct_cold=distribution_summary(round_distinct_cold),
        cold_occurrences=distribution_summary(round_cold_occ),
        slowest_layer_distinct_cold=distribution_summary(round_max_layer_cold),
        slowest_layer_cold_occurrences=distribution_summary(round_max_layer_cold_occ),
        mean_layer_imbalance_ratio=(
            (sum(imbalance_ratios) / len(imbalance_ratios)) if imbalance_ratios else 0.0
        ),
        swaps_per_round=distribution_summary(round_swaps),
        phase1_swaps_total=phase1_swaps_total,
        phase2_once_swaps_total=phase2_once_swaps_total,
        empty_fills_eval_total=empty_fills_eval_total,
        empty_fills_warmup_total=empty_fills_warmup_total,
        in_flight_cold_hits_distinct=in_flight_cold_hits_distinct,
        in_flight_cold_hits_occ=in_flight_cold_hits_occ,
        cold_read_unique_mib=distribution_summary(round_cold_read_unique_mib),
        cold_read_occ_mib=distribution_summary(round_cold_read_occ_mib),
        swap_h2d_mib=distribution_summary(round_swap_h2d_mib),
        empty_fill_h2d_mib=distribution_summary(round_empty_fill_mib),
        combined_logical_mib=distribution_summary(round_combined_mib),
        final_resident_count=sum(resident) + len(in_flight),
        worst_layer_by_mean_cold=worst_layer,
        layers=layers,
        evolution=evolution,
    )
    return SimulationOutput(
        metrics=metrics,
        warmup_observed_truncated=warmup_observed_truncated,
        cache_still_filling_in_eval=empty_fills_eval_total > 0,
        in_flight_at_end=len(in_flight),
    )
