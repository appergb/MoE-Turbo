"""Pure statistical, per-layer pressure, and temporal evolution calculations."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .models import (
    DistributionStats,
    EvolutionBucket,
    EvolutionSummary,
    LayerObservedSummary,
    RoundSegment,
    TraceData,
)
from .policy import DEFAULT_TOP_K, inferred_rows_for_round


def _percentile_nearest_rank(sorted_values: Sequence[float], p: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    rank = max(1, min(n, math.ceil((p / 100.0) * n)))
    return float(sorted_values[rank - 1])


def distribution_summary(values: Sequence[float | int]) -> DistributionStats:
    """Compute exact distribution summary (mean, min, P50/P95/P99, max, total)."""
    n = len(values)
    if n == 0:
        return DistributionStats(
            count=0, total=0.0, mean=0.0, min=0.0, p50=0.0, p95=0.0, p99=0.0, max=0.0
        )
    ordered = sorted(float(v) for v in values)
    total = float(math.fsum(ordered))
    return DistributionStats(
        count=n,
        total=total,
        mean=total / n,
        min=ordered[0],
        p50=_percentile_nearest_rank(ordered, 50.0),
        p95=_percentile_nearest_rank(ordered, 95.0),
        p99=_percentile_nearest_rank(ordered, 99.0),
        max=ordered[-1],
    )


def compute_bucket_ranges(
    eval_start: int,
    eval_end: int,
    num_buckets: int,
) -> list[tuple[int, int]]:
    """Partition ``[eval_start, eval_end)`` into up to ``num_buckets`` contiguous ranges."""
    length = eval_end - eval_start
    if length <= 0:
        return []
    k = max(1, min(num_buckets, length))
    ranges: list[tuple[int, int]] = []
    base = length // k
    rem = length % k
    cursor = eval_start
    for i in range(k):
        size = base + (1 if i < rem else 0)
        ranges.append((cursor, cursor + size))
        cursor += size
    return ranges


def evolution_summary(
    *,
    eval_start: int,
    eval_end: int,
    num_buckets: int,
    round_total_occ: Sequence[int],
    round_hit_occ: Sequence[int],
    round_distinct_cold: Sequence[int],
    round_max_layer_cold: Sequence[int],
    round_transfer_count: Sequence[int],
    expert_mib: float,
) -> EvolutionSummary:
    """Compute contiguous temporal buckets and second-half minus first-half deltas."""
    n = eval_end - eval_start
    ranges = compute_bucket_ranges(eval_start, eval_end, num_buckets)
    buckets: list[EvolutionBucket] = []
    for idx, (bs, be) in enumerate(ranges):
        lo = bs - eval_start
        hi = be - eval_start
        cnt = hi - lo
        occ_sum = sum(round_total_occ[lo:hi])
        hit_sum = sum(round_hit_occ[lo:hi])
        cold_sum = sum(round_distinct_cold[lo:hi])
        max_layer_sum = sum(round_max_layer_cold[lo:hi])
        xfer_sum = sum(round_transfer_count[lo:hi])
        mean_cold = cold_sum / cnt
        mean_xfer = xfer_sum / cnt
        buckets.append(
            EvolutionBucket(
                bucket_index=idx,
                start_round=bs,
                end_round=be,
                rounds=cnt,
                weighted_hit_rate=(hit_sum / occ_sum) if occ_sum > 0 else 0.0,
                mean_distinct_cold=mean_cold,
                mean_max_layer_distinct_cold=max_layer_sum / cnt,
                mean_cold_read_unique_mib=mean_cold * expert_mib,
                mean_transfer_mib=mean_xfer * expert_mib,
                mean_transfer_count=mean_xfer,
            )
        )

    if n < 2:
        return EvolutionSummary(
            buckets=tuple(buckets),
            late_minus_early_weighted_hit_rate=None,
            late_minus_early_distinct_cold=None,
            late_minus_early_max_layer_cold=None,
            late_minus_early_cold_read_unique_mib=None,
            late_minus_early_transfer_mib=None,
        )

    mid = n // 2
    early_occ = sum(round_total_occ[:mid])
    early_hit = sum(round_hit_occ[:mid])
    late_occ = sum(round_total_occ[mid:])
    late_hit = sum(round_hit_occ[mid:])
    early_whr = (early_hit / early_occ) if early_occ > 0 else 0.0
    late_whr = (late_hit / late_occ) if late_occ > 0 else 0.0

    early_cold = sum(round_distinct_cold[:mid]) / mid
    late_cold = sum(round_distinct_cold[mid:]) / (n - mid)

    early_max_l = sum(round_max_layer_cold[:mid]) / mid
    late_max_l = sum(round_max_layer_cold[mid:]) / (n - mid)

    early_xfer = (sum(round_transfer_count[:mid]) / mid) * expert_mib
    late_xfer = (sum(round_transfer_count[mid:]) / (n - mid)) * expert_mib

    return EvolutionSummary(
        buckets=tuple(buckets),
        late_minus_early_weighted_hit_rate=late_whr - early_whr,
        late_minus_early_distinct_cold=late_cold - early_cold,
        late_minus_early_max_layer_cold=late_max_l - early_max_l,
        late_minus_early_cold_read_unique_mib=(late_cold - early_cold) * expert_mib,
        late_minus_early_transfer_mib=late_xfer - early_xfer,
    )


def summarize_layer_stats(
    *,
    num_layers: int,
    layer_total_occ: Sequence[int],
    layer_hit_occ: Sequence[int],
    layer_distinct_used_total: Sequence[int],
    layer_distinct_hit_total: Sequence[int],
    layer_cold_per_round: Sequence[Sequence[int]],
    layer_cold_occ_total: Sequence[int],
    layer_max_cold_occ: Sequence[int],
    layer_max_single_round_res: Sequence[int],
    layer_ever_resident_counts: Sequence[int],
    evaluated_rounds: int,
) -> tuple[LayerObservedSummary, ...]:
    """Build per-layer residency & cold-pressure summaries."""
    out: list[LayerObservedSummary] = []
    denom_rounds = max(1, evaluated_rounds)
    for layer in range(num_layers):
        t_occ = layer_total_occ[layer]
        h_occ = layer_hit_occ[layer]
        d_used = layer_distinct_used_total[layer]
        d_hit = layer_distinct_hit_total[layer]
        cold_series = layer_cold_per_round[layer]
        cold_dist = distribution_summary(cold_series)
        out.append(
            LayerObservedSummary(
                layer=layer,
                weighted_hit_rate=(h_occ / t_occ) if t_occ > 0 else 0.0,
                distinct_hit_rate=(d_hit / d_used) if d_used > 0 else 0.0,
                mean_distinct_used=d_used / denom_rounds,
                mean_distinct_cold=cold_dist.mean,
                p95_distinct_cold=cold_dist.p95,
                max_distinct_cold=int(cold_dist.max),
                mean_cold_occurrences=layer_cold_occ_total[layer] / denom_rounds,
                max_cold_occurrences=int(layer_max_cold_occ[layer]),
                max_single_round_resident_lb=int(layer_max_single_round_res[layer]),
                distinct_ever_resident=int(layer_ever_resident_counts[layer]),
            )
        )
    return tuple(out)


def compute_round_stats(
    trace: TraceData,
    *,
    start: int,
    end: int,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[tuple[RoundSegment, ...], bool]:
    """Summarize contiguous round shapes ``(active_layers, total_occ)`` and uniformity."""
    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    num_layers = trace.num_layers
    experts_per_layer = trace.experts_per_layer

    segments: list[RoundSegment] = []
    any_non_uniform = False

    cur_start = start
    cur_sig: tuple[int, int, bool] | None = None

    for r in range(start, end):
        lo = offsets[r]
        hi = offsets[r + 1]
        layer_occ = [0] * num_layers
        total_occ = 0
        for p in range(lo, hi):
            idx = indices[p]
            occ = occurrences[p]
            layer_occ[idx // experts_per_layer] += occ
            total_occ += occ

        active_layers = 0
        first_occ = layer_occ[0]
        uniform = first_occ > 0 and (first_occ % top_k == 0)
        for occ_l in layer_occ:
            if occ_l > 0:
                active_layers += 1
            if occ_l != first_occ:
                uniform = False
        if not uniform or active_layers != num_layers:
            any_non_uniform = True

        sig = (active_layers, total_occ, uniform)
        if cur_sig is None:
            cur_sig = sig
            cur_start = r
        elif sig != cur_sig:
            a_l, t_o, u_f = cur_sig
            segments.append(
                RoundSegment(
                    start_round=cur_start,
                    end_round=r,
                    rounds=r - cur_start,
                    active_layers=a_l,
                    total_occurrences=t_o,
                    inferred_rows=inferred_rows_for_round(
                        t_o, num_layers=num_layers, top_k=top_k
                    ),
                    uniform_top_k_layers=u_f,
                )
            )
            cur_sig = sig
            cur_start = r

    if cur_sig is not None:
        a_l, t_o, u_f = cur_sig
        segments.append(
            RoundSegment(
                start_round=cur_start,
                end_round=end,
                rounds=end - cur_start,
                active_layers=a_l,
                total_occurrences=t_o,
                inferred_rows=inferred_rows_for_round(t_o, num_layers=num_layers, top_k=top_k),
                uniform_top_k_layers=u_f,
            )
        )

    return tuple(segments), any_non_uniform
