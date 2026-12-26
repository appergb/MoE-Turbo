"""Strictly causal next-round expert prediction with 100% miss repair accounting.

Design invariants:
- Strictly causal: round ``r``'s prediction set ``P_r`` is formed using ONLY rounds ``< r``.
- Complete miss repair: no expert is ever skipped. Every missed target expert in
  ``Y_r \\ P_r`` is accounted as repaired on demand, and every false-positive prediction
  in ``P_r \\ Y_r`` is accounted as wasted prediction/prefetch traffic.
- In ``target == "cold-prefetch"``, eligibility excludes only experts whose *last observed*
  state in rounds ``< r`` was ``resident == 1`` (never peeking at round ``r``'s resident bit).
- Fast incremental top-K maintenance keeps ``recency-ewma`` and ``frequency`` O(entries log K)
  instead of rescanning all 10,240 experts per round, while producing bit-exact top-K sets.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from heapq import heapify, heappop, heappush, heapreplace, nlargest
from pathlib import Path

import __main__

from ..domain.metrics import compute_round_stats, distribution_summary, evolution_summary
from ..domain.models import (
    Assumptions,
    PredictConfig,
    PredictorKind,
    PredictorResult,
    PredictReport,
    TraceData,
)
from ..domain.policy import credit, decay_factor, round_written_units
from ..domain.ports import TraceReader
from ..observe import summarize_observed_reference

_RENORM_SCALE_LIMIT = 1e100
_TINY_FLUSH = 1e-30


class _IncrementalTopK:
    """Exact incremental top-K maintainer for monotonically non-decreasing scores.

    Scores may only increase between renormalizations; eligibility may flip when
    ``cold_only`` is active (triggering a targeted rebuild only if a current top-K
    member becomes ineligible).
    """

    __slots__ = ("_dirty", "_heap", "_in_top", "_k")

    def __init__(self, k: int) -> None:
        self._k = k
        self._heap: list[tuple[float, int]] = []  # min-heap of (score, -idx)
        self._in_top: set[int] = set()
        self._dirty = False

    @property
    def dirty(self) -> bool:
        return self._dirty

    def mark_dirty(self) -> None:
        self._dirty = True

    def members(self) -> set[int]:
        return self._in_top

    def on_ineligible(self, idx: int) -> None:
        if idx in self._in_top:
            self._in_top.discard(idx)
            self._dirty = True

    def on_score_update(self, idx: int, new_score: float, scores: list[float]) -> None:
        if self._dirty or new_score <= 0.0:
            return
        if idx in self._in_top:
            # Score strictly increased -> stays in top-K; old smaller entry in min-heap
            # will be lazily refreshed if it ever reaches the root.
            return
        if len(self._in_top) < self._k:
            self._in_top.add(idx)
            heappush(self._heap, (new_score, -idx))
            return

        heap = self._heap
        in_top = self._in_top
        while heap:
            val, neg_i = heap[0]
            top_i = -neg_i
            if top_i not in in_top:
                heappop(heap)
                continue
            cur = scores[top_i]
            if val != cur:
                heapreplace(heap, (cur, neg_i))
                continue
            if new_score > cur or (new_score == cur and idx < top_i):
                in_top.remove(top_i)
                in_top.add(idx)
                heapreplace(heap, (new_score, -idx))
            return

    def rebuild(
        self,
        candidates: list[int],
        scores: list[float],
        *,
        cold_only: bool,
        last_seen_res: bytearray,
    ) -> None:
        if cold_only:
            cands = [
                (scores[i], -i) for i in candidates if scores[i] > 0.0 and last_seen_res[i] != 1
            ]
        else:
            cands = [(scores[i], -i) for i in candidates if scores[i] > 0.0]

        if len(cands) <= self._k:
            chosen = cands
        else:
            chosen = nlargest(self._k, cands)
        heapify(chosen)
        self._heap = chosen
        self._in_top = {-neg_i for _, neg_i in chosen}
        self._dirty = False


def _select_top_per_layer(
    scores_by_layer: list[list[tuple[float, ...]]],
    k_per_layer: int,
) -> set[int]:
    chosen: set[int] = set()
    for items in scores_by_layer:
        if not items:
            continue
        if len(items) <= k_per_layer:
            for item in items:
                chosen.add(-int(item[-1]))
        else:
            for item in nlargest(k_per_layer, items):
                chosen.add(-int(item[-1]))
    return chosen


def _select_top_global(
    items: list[tuple[float, ...]],
    k_global: int,
) -> set[int]:
    if not items:
        return set()
    if len(items) <= k_global:
        return {-int(item[-1]) for item in items}
    return {-int(item[-1]) for item in nlargest(k_global, items)}


def _markov_layer(
    candidates: list[int], weights: list[float], scores: list[float], base: int, k: int
) -> list[int]:
    if len(candidates) <= k:
        return candidates
    # Secondary keys affect membership only for ties across the cutoff.
    candidates.sort(key=weights.__getitem__, reverse=True)
    edge = weights[candidates[k]]
    if edge != weights[candidates[k - 1]]:
        return candidates[:k]
    start, end = k - 1, k + 1
    while start and weights[candidates[start - 1]] == edge:
        start -= 1
    while end < len(candidates) and weights[candidates[end]] == edge:
        end += 1
    tied = candidates[start:end]
    tied.sort(key=lambda e: (scores[base + e], -e), reverse=True)
    return candidates[:start] + tied[: k - start]


def _run_single_predictor(
    trace: TraceData,
    config: PredictConfig,
    predictor: PredictorKind,
    *,
    slice_start: int,
    eval_start: int,
    slice_end: int,
) -> PredictorResult:
    num_layers = trace.num_layers
    epl = trace.experts_per_layer
    total_experts = trace.total_experts
    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    obs_residents = trace.residents

    per_layer_scope = config.scope == "per-layer"
    k_per_layer = config.total_budget // num_layers if per_layer_scope else 0
    k_global = config.total_budget
    cold_only = config.target == "cold-prefetch"
    expert_mib = config.expert_mib
    half_life = config.half_life
    discount = config.duplicate_discount
    top_k = config.top_k

    # Strictly causal state (updated ONLY after round r is scored)
    scaled = [0.0] * total_experts
    scale_mult = 1.0
    use_freq = predictor == "frequency"
    freq = [0.0] * total_experts if use_freq else []
    use_incremental = predictor in ("recency-ewma", "frequency")
    score_vec = freq if use_freq else scaled

    seen_flag = bytearray(total_experts)
    seen_by_layer: list[list[int]] = [[] for _ in range(num_layers)]
    seen_all: list[int] = []
    last_seen_res = bytearray([2]) * total_experts  # 2=unseen, 0=cold, 1=resident
    last_round = predictor == "last-round"
    prev_entries: list[tuple[int, int]] = []  # (idx, occ) from round r - 1
    fits_budget = False

    # Incremental top-K structures for recency-ewma / frequency
    layer_topks: list[_IncrementalTopK] = (
        [_IncrementalTopK(k_per_layer) for _ in range(num_layers)]
        if (use_incremental and per_layer_scope)
        else []
    )
    global_topk: _IncrementalTopK | None = (
        _IncrementalTopK(k_global) if (use_incremental and not per_layer_scope) else None
    )

    # Bounded recency-weighted sparse transition table for Markov predictor
    use_markov = predictor == "markov"
    markov_keep = max(16, (2 * k_per_layer) if per_layer_scope else 24)
    markov_prune_at = markov_keep * 2
    trans: list[dict[int, float]] = [{} for _ in range(total_experts)] if use_markov else []
    prev_top_by_layer: list[list[int]] = [[] for _ in range(num_layers)] if use_markov else []

    prev_predicted: set[int] = set()

    # Metric accumulators (evaluated window ONLY)
    round_target_distinct: list[int] = []
    round_target_occ: list[int] = []
    round_predicted_distinct: list[int] = []
    round_hit_distinct: list[int] = []
    round_hit_occ: list[int] = []
    round_repaired_distinct: list[int] = []
    round_repaired_occ: list[int] = []
    round_wasted_distinct: list[int] = []
    round_max_layer_repaired: list[int] = []
    round_repaired_mib: list[float] = []
    round_predicted_mib: list[float] = []
    round_wasted_mib: list[float] = []
    round_gross_mib: list[float] = []
    round_stateful_delta_count: list[int] = []
    round_stateful_delta_mib: list[float] = []

    pooled_target_occ = 0
    pooled_hit_occ = 0
    pooled_target_distinct = 0
    pooled_hit_distinct = 0
    pooled_predicted_distinct = 0
    wasted_unused_total = 0
    wasted_already_resident_total = 0

    for r in range(slice_start, slice_end):
        lo = offsets[r]
        hi = offsets[r + 1]
        is_eval = r >= eval_start

        # 1. PREDICT ROUND r STRICTLY FROM ROUNDS < r
        need_pred = is_eval or (r == eval_start - 1)
        if need_pred:
            if use_incremental:
                if per_layer_scope:
                    predicted: set[int] = set()
                    for layer in range(num_layers):
                        tk = layer_topks[layer]
                        if tk.dirty:
                            tk.rebuild(
                                seen_by_layer[layer],
                                score_vec,
                                cold_only=cold_only,
                                last_seen_res=last_seen_res,
                            )
                        predicted.update(tk.members())
                else:
                    assert global_topk is not None
                    if global_topk.dirty:
                        global_topk.rebuild(
                            seen_all,
                            score_vec,
                            cold_only=cold_only,
                            last_seen_res=last_seen_res,
                        )
                    predicted = set(global_topk.members())

            elif predictor == "last-round":
                if not prev_entries:
                    predicted = set()
                elif fits_budget:
                    predicted = {idx for idx, _ in prev_entries}
                elif per_layer_scope:
                    per_l_cands: list[list[tuple[float, ...]]] = [[] for _ in range(num_layers)]
                    for idx, p_occ in prev_entries:
                        if cold_only and last_seen_res[idx] == 1:
                            continue
                        per_l_cands[idx // epl].append((float(p_occ), scaled[idx], -idx))
                    predicted = _select_top_per_layer(per_l_cands, k_per_layer)
                else:
                    g_cands: list[tuple[float, ...]] = [
                        (float(p_occ), scaled[idx], -idx)
                        for idx, p_occ in prev_entries
                        if not cold_only or last_seen_res[idx] != 1
                    ]
                    predicted = _select_top_global(g_cands, k_global)

            else:  # markov
                predicted = set()
                g_cands = []
                for layer, srcs in enumerate(prev_top_by_layer):
                    if not srcs:
                        continue
                    # Expert IDs are local to one layer. A short dense scratch vector
                    # avoids repeated dict lookups on the sparse transition edges.
                    weights = [0.0] * epl
                    touched = []
                    for src_idx in srcs:
                        for dst_e, w in trans[src_idx].items():
                            if not weights[dst_e]:
                                touched.append(dst_e)
                            weights[dst_e] += w
                    base = layer * epl
                    if cold_only:
                        touched = [e for e in touched if last_seen_res[base + e] != 1]
                    if per_layer_scope:
                        for e in _markov_layer(touched, weights, scaled, base, k_per_layer):
                            predicted.add(base + e)
                    else:
                        g_cands.extend((weights[e], scaled[base + e], -(base + e)) for e in touched)
                if not per_layer_scope:
                    predicted = _select_top_global(g_cands, k_global)
        else:
            predicted = set()

        # 2. SCORE ROUND r AND REPAIR 100% OF MISSES
        r_total_occ = 0
        if is_eval:
            r_target_distinct = 0
            r_target_occ = 0
            r_hit_distinct = 0
            r_hit_occ = 0
            r_repaired_distinct = 0
            r_repaired_occ = 0
            r_wasted_already_res = 0
            layer_repaired = [0] * num_layers

            for p in range(lo, hi):
                idx = indices[p]
                occ = occurrences[p]
                obs_res = obs_residents[p]
                r_total_occ += occ

                is_target = (obs_res == 0) if cold_only else True
                if is_target:
                    r_target_distinct += 1
                    r_target_occ += occ
                    if idx in predicted:
                        r_hit_distinct += 1
                        r_hit_occ += occ
                    else:
                        r_repaired_distinct += 1
                        r_repaired_occ += occ
                        layer_repaired[idx // epl] += 1
                elif idx in predicted:
                    r_wasted_already_res += 1

            r_pred_distinct = len(predicted)
            r_wasted_distinct = r_pred_distinct - r_hit_distinct
            r_wasted_unused = r_wasted_distinct - r_wasted_already_res
            r_delta = len(predicted - prev_predicted)

            pooled_target_occ += r_target_occ
            pooled_hit_occ += r_hit_occ
            pooled_target_distinct += r_target_distinct
            pooled_hit_distinct += r_hit_distinct
            pooled_predicted_distinct += r_pred_distinct
            wasted_unused_total += r_wasted_unused
            wasted_already_resident_total += r_wasted_already_res

            round_target_distinct.append(r_target_distinct)
            round_target_occ.append(r_target_occ)
            round_predicted_distinct.append(r_pred_distinct)
            round_hit_distinct.append(r_hit_distinct)
            round_hit_occ.append(r_hit_occ)
            round_repaired_distinct.append(r_repaired_distinct)
            round_repaired_occ.append(r_repaired_occ)
            round_wasted_distinct.append(r_wasted_distinct)
            round_max_layer_repaired.append(max(layer_repaired))
            round_repaired_mib.append(r_repaired_distinct * expert_mib)
            round_predicted_mib.append(r_pred_distinct * expert_mib)
            round_wasted_mib.append(r_wasted_distinct * expert_mib)
            round_gross_mib.append((r_pred_distinct + r_repaired_distinct) * expert_mib)
            round_stateful_delta_count.append(r_delta)
            round_stateful_delta_mib.append(r_delta * expert_mib)
        else:
            for p in range(lo, hi):
                r_total_occ += occurrences[p]

        if need_pred:
            prev_predicted = predicted

        # 3. UPDATE PREDICTOR STATE STRICTLY AFTER ROUND r
        new_prev_entries: list[tuple[int, int]] = []
        last_counts = [0] * num_layers if last_round and per_layer_scope else []
        round_by_layer: list[list[tuple[int, int]]] = (
            [[] for _ in range(num_layers)] if use_markov else []
        )

        for p in range(lo, hi):
            idx = indices[p]
            occ = occurrences[p]
            obs_res = obs_residents[p]
            layer = idx // epl
            c_val = credit(occ, discount)
            new_scaled = scaled[idx] + c_val * scale_mult
            scaled[idx] = new_scaled

            if use_freq:
                new_score = freq[idx] + float(occ)
                freq[idx] = new_score
            else:
                new_score = new_scaled

            if use_incremental and not seen_flag[idx]:
                seen_flag[idx] = 1
                seen_by_layer[layer].append(idx)
                if not per_layer_scope:
                    seen_all.append(idx)

            if cold_only:
                last_seen_res[idx] = obs_res

            if use_incremental:
                tk = layer_topks[layer] if per_layer_scope else global_topk
                assert tk is not None
                if cold_only and obs_res == 1:
                    tk.on_ineligible(idx)
                else:
                    tk.on_score_update(idx, new_score, score_vec)

            if last_round and (not cold_only or not obs_res):
                new_prev_entries.append((idx, occ))
                if per_layer_scope:
                    last_counts[layer] += 1

            if use_markov:
                e = idx % epl
                round_by_layer[layer].append((e, occ))
                srcs = prev_top_by_layer[layer]
                if srcs:
                    delta = c_val * scale_mult
                    for src_idx in srcs:
                        td = trans[src_idx]
                        td[e] = td.get(e, 0.0) + delta
                        if len(td) > markov_prune_at:
                            # Stable ordering keeps equal scores in their original
                            # insertion order, including at the pruning boundary.
                            keep = sorted(td, key=td.__getitem__, reverse=True)[:markov_keep]
                            trans[src_idx] = {dst: td[dst] for dst in keep}

        if last_round:
            prev_entries = new_prev_entries
            fits_budget = (
                max(last_counts) <= k_per_layer
                if per_layer_scope
                else len(prev_entries) <= k_global
            )

        if use_markov:
            for layer in range(num_layers):
                entries_l = round_by_layer[layer]
                if not entries_l:
                    prev_top_by_layer[layer] = []
                else:
                    base = layer * epl
                    if len(entries_l) <= top_k:
                        prev_top_by_layer[layer] = [base + e for e, _ in entries_l]
                    else:
                        top_items = nlargest(top_k, ((o, -e) for e, o in entries_l))
                        prev_top_by_layer[layer] = [base + (-neg_e) for _, neg_e in top_items]

        written = round_written_units(
            r_total_occ,
            decay_units=config.decay_units,
            written_per_round=config.written_per_round,
            num_layers=num_layers,
            top_k=top_k,
        )
        scale_mult /= decay_factor(written, half_life)
        if scale_mult > _RENORM_SCALE_LIMIT:
            inv = 1.0 / scale_mult
            for i in range(total_experts):
                v = scaled[i] * inv
                scaled[i] = 0.0 if v < _TINY_FLUSH else v
            if predictor == "recency-ewma":
                if per_layer_scope:
                    for tk in layer_topks:
                        tk.mark_dirty()
                elif global_topk is not None:
                    global_topk.mark_dirty()
            if use_markov:
                for td in trans:
                    if not td:
                        continue
                    dead = []
                    for k_e, w in td.items():
                        nw = w * inv
                        if nw < _TINY_FLUSH:
                            dead.append(k_e)
                        else:
                            td[k_e] = nw
                    for k_e in dead:
                        del td[k_e]
            scale_mult = 1.0

    evolution = evolution_summary(
        eval_start=eval_start,
        eval_end=slice_end,
        num_buckets=config.buckets,
        round_total_occ=round_target_occ,
        round_hit_occ=round_hit_occ,
        round_distinct_cold=round_repaired_distinct,
        round_max_layer_cold=round_max_layer_repaired,
        round_transfer_count=round_stateful_delta_count,
        expert_mib=expert_mib,
    )

    return PredictorResult(
        predictor=predictor,
        pooled_weighted_recall=(
            (pooled_hit_occ / pooled_target_occ) if pooled_target_occ > 0 else 0.0
        ),
        pooled_distinct_recall=(
            (pooled_hit_distinct / pooled_target_distinct) if pooled_target_distinct > 0 else 0.0
        ),
        pooled_precision=(
            (pooled_hit_distinct / pooled_predicted_distinct)
            if pooled_predicted_distinct > 0
            else 0.0
        ),
        target_distinct=distribution_summary(round_target_distinct),
        predicted_distinct=distribution_summary(round_predicted_distinct),
        hit_distinct=distribution_summary(round_hit_distinct),
        repaired_miss_distinct=distribution_summary(round_repaired_distinct),
        repaired_miss_occurrences=distribution_summary(round_repaired_occ),
        wasted_pred_distinct=distribution_summary(round_wasted_distinct),
        wasted_unused_total=wasted_unused_total,
        wasted_already_resident_total=wasted_already_resident_total,
        slowest_layer_repaired_miss=distribution_summary(round_max_layer_repaired),
        repaired_miss_mib=distribution_summary(round_repaired_mib),
        predicted_transfer_mib=distribution_summary(round_predicted_mib),
        wasted_pred_mib=distribution_summary(round_wasted_mib),
        gross_with_repair_mib=distribution_summary(round_gross_mib),
        stateful_delta_mib=distribution_summary(round_stateful_delta_mib),
        evolution=evolution,
    )


def _predictors(
    trace: TraceData, config: PredictConfig, start: int, first: int, end: int
) -> tuple[PredictorResult, ...]:
    run = partial(
        _run_single_predictor, trace, config, slice_start=start, eval_start=first, slice_end=end
    )
    names = config.predictors
    entries = trace.offsets[end] - trace.offsets[start]
    if (
        "markov" not in names
        or len(names) < 2
        or entries < 500_000
        or entries * 2 < len(trace.indices)
        or (os.cpu_count() or 1) < 2
        or multiprocessing.parent_process() is not None
        or not Path(getattr(__main__, "__file__", "") or "").is_file()
    ):
        return tuple(map(run, names))

    # Keep each history sequential. A single helper processes all the cheaper
    # predictors from one copy of the trace while the parent runs Markov.
    smaller = [p for p in names if p != "markov"]
    results: dict[PredictorKind, PredictorResult] = {}
    try:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pending = pool.submit(_collect_predictions, run, smaller)
            results["markov"] = run("markov")
            results.update(pending.result())
    except (BrokenProcessPool, OSError):
        for name in names:
            if name not in results:
                results[name] = run(name)
    return tuple(results[name] for name in names)


def _collect_predictions(run, names: list[PredictorKind]) -> dict[PredictorKind, PredictorResult]:
    return {name: run(name) for name in names}


def evaluate_prediction(trace: TraceData, config: PredictConfig) -> PredictReport:
    """Evaluate strictly causal next-round predictors with complete miss repair."""
    config.validate(num_layers=trace.num_layers, experts_per_layer=trace.experts_per_layer)
    slice_start, eval_start, slice_end = trace.resolve_window(
        start=config.start, end=config.end, warmup=config.warmup
    )
    eval_segments, eval_non_uniform = compute_round_stats(
        trace, start=eval_start, end=slice_end, top_k=config.top_k
    )
    obs_ref = summarize_observed_reference(
        trace,
        slice_start=slice_start,
        eval_start=eval_start,
        eval_end=slice_end,
        expert_mib=config.expert_mib,
    )
    results = _predictors(trace, config, slice_start, eval_start, slice_end)

    limitations: list[dict[str, str]] = [
        {
            "code": "counterfactual_prediction_not_measured_speed",
            "detail": (
                "Next-round prediction metrics are counterfactual offline evaluations, not real "
                "inference timings or tok/s gains."
            ),
        },
        {
            "code": "causal_full_miss_repair",
            "detail": (
                "Predictions for round r use ONLY rounds < r. Every prediction miss is repaired "
                "on demand (0 skipped experts), so gross traffic equals "
                "(target_distinct + wasted_pred_distinct) * expert_mib."
            ),
        },
        {
            "code": "estimated_logical_bytes_only",
            "detail": (
                f"Byte costs multiply distinct counts by uniform expert_mib={config.expert_mib}; "
                "real prefetch overlap depends on bus contention, PCIe latency, and scheduling."
            ),
        },
    ]
    if config.target == "cold-prefetch":
        limitations.append(
            {
                "code": "cold_prefetch_uses_stale_last_observed_residency",
                "detail": (
                    "In target='cold-prefetch', candidate filtering relies strictly on each "
                    "expert's last observed resident bit from rounds < r (to avoid peeking at "
                    "round r). Background swaps on idle experts are unobserved in MTHOT and may "
                    "cause already-resident wasted prefetches."
                ),
            }
        )
    if "markov" in config.predictors:
        limitations.append(
            {
                "code": "markov_bounded_sparse_transitions",
                "detail": (
                    f"The online Markov predictor conditions on up to top_k={config.top_k} "
                    "highest-occurrence experts per layer from round r-1 within the same layer "
                    "and retains bounded top transitions per source for O(top_k * fanout) speed "
                    "on long traces."
                ),
            }
        )
    if len(eval_segments) > 1:
        limitations.append(
            {
                "code": "mixed_round_sizes_in_eval_window",
                "detail": (
                    "Evaluated window spans multiple round-size segments; use --range / --warmup "
                    "if you want decode-only next-round prediction."
                ),
            }
        )
    if eval_non_uniform:
        limitations.append(
            {
                "code": "non_uniform_layer_counts",
                "detail": (
                    f"Some rounds do not have uniform per-layer counts divisible by "
                    f"top_k={config.top_k}; inferred_rows decay units are approximate."
                ),
            }
        )

    return PredictReport(
        metadata=trace.metadata,
        config=config,
        selected_start=slice_start,
        eval_start=eval_start,
        selected_end=slice_end,
        evaluated_rounds=slice_end - eval_start,
        observed_reference=obs_ref,
        results=results,
        assumptions_and_limitations=Assumptions(tuple(limitations)),
    )


def evaluate_prediction_file(
    path: Path,
    reader: TraceReader,
    config: PredictConfig,
    *,
    max_line_bytes: int = 16 * 1024 * 1024,
) -> PredictReport:
    """Read an MTHOT log via ``TraceReader`` and run causal next-round prediction."""
    trace = reader.read(path, max_line_bytes=max_line_bytes)
    return evaluate_prediction(trace, config)
