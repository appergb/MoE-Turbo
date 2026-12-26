"""Real observed MTHOT residency analysis (strictly non-counterfactual)."""

from __future__ import annotations

import math
from pathlib import Path

from ..domain.metrics import (
    compute_round_stats,
    distribution_summary,
    evolution_summary,
    summarize_layer_stats,
)
from ..domain.models import (
    Assumptions,
    ObservedReferenceSummary,
    ObservedReport,
    TraceData,
)
from ..domain.policy import DEFAULT_EXPERT_MIB, DEFAULT_TOP_K
from ..domain.ports import TraceReader


def summarize_observed_reference(
    trace: TraceData,
    *,
    slice_start: int,
    eval_start: int,
    eval_end: int,
    expert_mib: float,
) -> ObservedReferenceSummary:
    """Compute compact real-observed metrics on ``[eval_start, eval_end)``."""
    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    residents = trace.residents
    num_layers = trace.num_layers
    epl = trace.experts_per_layer
    total_experts = trace.total_experts

    last_seen = bytearray([2]) * total_experts
    for r in range(slice_start, eval_start):
        lo = offsets[r]
        hi = offsets[r + 1]
        for p in range(lo, hi):
            last_seen[indices[p]] = residents[p]

    ever_res = bytearray(total_experts)
    total_occ = 0
    hit_occ = 0
    distinct_cold_total = 0
    max_layer_cold_total = 0
    promo_total = 0
    max_single_round_res = 0
    evaluated_rounds = eval_end - eval_start

    for r in range(eval_start, eval_end):
        lo = offsets[r]
        hi = offsets[r + 1]
        layer_cold = [0] * num_layers
        round_hit_distinct = 0
        for p in range(lo, hi):
            idx = indices[p]
            occ = occurrences[p]
            res = residents[p]
            total_occ += occ
            if res:
                hit_occ += occ
                round_hit_distinct += 1
                ever_res[idx] = 1
            else:
                distinct_cold_total += 1
                layer_cold[idx // epl] += 1
            prev = last_seen[idx]
            if prev == 0 and res == 1:
                promo_total += 1
            last_seen[idx] = res
        max_single_round_res = max(max_single_round_res, round_hit_distinct)
        max_layer_cold_total += max(layer_cold)

    mean_cold = distinct_cold_total / evaluated_rounds
    return ObservedReferenceSummary(
        pooled_weighted_hit_rate=(hit_occ / total_occ) if total_occ > 0 else 0.0,
        mean_distinct_cold=mean_cold,
        mean_max_layer_distinct_cold=max_layer_cold_total / evaluated_rounds,
        mean_cold_read_unique_mib=mean_cold * expert_mib,
        mean_observed_promotions_lb=promo_total / evaluated_rounds,
        max_single_round_resident_lb=max_single_round_res,
        distinct_ever_observed_resident=sum(ever_res),
    )


def analyze_trace_observed(
    trace: TraceData,
    *,
    start: int | None = None,
    end: int | None = None,
    warmup: int = 0,
    expert_mib: float = DEFAULT_EXPERT_MIB,
    top_k: int = DEFAULT_TOP_K,
    buckets: int = 4,
) -> ObservedReport:
    """Analyze real observed MTHOT residency without any counterfactual simulation."""
    if not math.isfinite(expert_mib) or expert_mib <= 0.0:
        raise ValueError(f"expert_mib must be finite and positive, got {expert_mib}")
    if top_k < 1 or top_k > trace.experts_per_layer:
        raise ValueError(f"top_k must be in 1..{trace.experts_per_layer}, got {top_k}")
    if buckets < 1 or buckets > 64:
        raise ValueError(f"buckets must be in 1..64, got {buckets}")

    slice_start, eval_start, slice_end = trace.resolve_window(
        start=start, end=end, warmup=warmup
    )
    evaluated_rounds = slice_end - eval_start

    segments, any_non_uniform = compute_round_stats(
        trace, start=slice_start, end=slice_end, top_k=top_k
    )
    eval_segments, eval_non_uniform = compute_round_stats(
        trace, start=eval_start, end=slice_end, top_k=top_k
    )

    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    residents = trace.residents
    num_layers = trace.num_layers
    epl = trace.experts_per_layer
    total_experts = trace.total_experts

    last_seen = bytearray([2]) * total_experts
    for r in range(slice_start, eval_start):
        lo = offsets[r]
        hi = offsets[r + 1]
        for p in range(lo, hi):
            last_seen[indices[p]] = residents[p]

    ever_res = bytearray(total_experts)
    round_total_occ: list[int] = []
    round_hit_occ: list[int] = []
    round_whr: list[float] = []
    round_distinct_used: list[int] = []
    round_distinct_cold: list[int] = []
    round_cold_occ: list[int] = []
    round_max_layer_cold: list[int] = []
    round_max_layer_cold_occ: list[int] = []
    round_cold_read_unique_mib: list[float] = []
    round_cold_read_occ_mib: list[float] = []
    round_promotions_lb: list[int] = []
    round_demotions_lb: list[int] = []
    round_promo_mib: list[float] = []
    imbalance_ratios: list[float] = []

    layer_total_occ = [0] * num_layers
    layer_hit_occ = [0] * num_layers
    layer_distinct_used_total = [0] * num_layers
    layer_distinct_hit_total = [0] * num_layers
    layer_cold_per_round: list[list[int]] = [[] for _ in range(num_layers)]
    layer_cold_occ_total = [0] * num_layers
    layer_max_cold_occ = [0] * num_layers
    layer_max_single_round_res = [0] * num_layers

    pooled_total_occ = 0
    pooled_hit_occ = 0
    pooled_distinct_used = 0
    pooled_distinct_hit = 0
    max_single_round_res = 0

    for r in range(eval_start, slice_end):
        lo = offsets[r]
        hi = offsets[r + 1]

        r_total_occ = 0
        r_hit_occ = 0
        r_distinct_used = hi - lo
        r_distinct_hit = 0
        r_promo = 0
        r_demo = 0

        l_cold = [0] * num_layers
        l_cold_occ = [0] * num_layers
        l_res = [0] * num_layers

        for p in range(lo, hi):
            idx = indices[p]
            occ = occurrences[p]
            res = residents[p]
            layer = idx // epl

            r_total_occ += occ
            layer_total_occ[layer] += occ
            layer_distinct_used_total[layer] += 1

            if res:
                r_hit_occ += occ
                r_distinct_hit += 1
                layer_hit_occ[layer] += occ
                layer_distinct_hit_total[layer] += 1
                l_res[layer] += 1
                ever_res[idx] = 1
            else:
                l_cold[layer] += 1
                l_cold_occ[layer] += occ

            prev = last_seen[idx]
            if prev == 0 and res == 1:
                r_promo += 1
            elif prev == 1 and res == 0:
                r_demo += 1
            last_seen[idx] = res

        r_distinct_cold = r_distinct_used - r_distinct_hit
        r_cold_occ = r_total_occ - r_hit_occ
        pooled_total_occ += r_total_occ
        pooled_hit_occ += r_hit_occ
        pooled_distinct_used += r_distinct_used
        pooled_distinct_hit += r_distinct_hit

        max_single_round_res = max(max_single_round_res, r_distinct_hit)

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
        round_distinct_used.append(r_distinct_used)
        round_distinct_cold.append(r_distinct_cold)
        round_cold_occ.append(r_cold_occ)
        round_max_layer_cold.append(max_l_cold)
        round_max_layer_cold_occ.append(max_l_cold_occ)
        round_cold_read_unique_mib.append(r_distinct_cold * expert_mib)
        round_cold_read_occ_mib.append(r_cold_occ * expert_mib)
        round_promotions_lb.append(r_promo)
        round_demotions_lb.append(r_demo)
        round_promo_mib.append(r_promo * expert_mib)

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
    heaviest_layers = tuple(
        item.layer
        for item in sorted(
            layers, key=lambda x: (-x.mean_distinct_cold, -x.max_distinct_cold, x.layer)
        )[:5]
    )

    evolution = evolution_summary(
        eval_start=eval_start,
        eval_end=slice_end,
        num_buckets=buckets,
        round_total_occ=round_total_occ,
        round_hit_occ=round_hit_occ,
        round_distinct_cold=round_distinct_cold,
        round_max_layer_cold=round_max_layer_cold,
        round_transfer_count=round_promotions_lb,
        expert_mib=expert_mib,
    )

    limitations: list[dict[str, str]] = [
        {
            "code": "unobserved_unused_experts",
            "detail": (
                "MTHOT logs only experts with uses[idx] > 0; unused resident experts, true cache "
                "capacity, initial residency, and swaps on idle experts are unobserved. "
                "Promotion/demotion counts and single-round resident counts are lower bounds only."
            ),
        },
        {
            "code": "no_phase_or_batch_tags",
            "detail": (
                "MTHOT lines carry no warmup, prefill, speculative verify, or batch-size tags. "
                "Use --range and --warmup with the reported round-shape segments to isolate phases."
            ),
        },
        {
            "code": "estimated_logical_bytes_only",
            "detail": (
                f"MiB figures multiply expert counts by assumed uniform expert_mib={expert_mib}. "
                "They do not measure real mixed-quant tensor sizes, OS/L3 caching, PCIe overhead, "
                "or tok/s inference speed."
            ),
        },
        {
            "code": "cpp_observe_hook_location",
            "detail": (
                "The synchronous and asynchronous consumers each report accumulated use counters "
                "once. These batches can include speculative rows and do not identify which tokens "
                "the target ultimately committed."
            ),
        },
    ]
    if len(eval_segments) > 1:
        limitations.append(
            {
                "code": "mixed_round_sizes_in_eval_window",
                "detail": (
                    f"Evaluated window [{eval_start}:{slice_end}) spans {len(eval_segments)} "
                    "distinct round-size segments (likely mixed decode/speculative/prefill widths)."
                ),
            }
        )
    if eval_non_uniform or any_non_uniform:
        limitations.append(
            {
                "code": "non_uniform_layer_counts",
                "detail": (
                    "Some rounds do not have identical per-layer occurrence totals divisible by "
                    f"top_k={top_k}; inferred_rows is approximate."
                ),
            }
        )
    if trace.metadata.prefixed_mthot_lines > 0:
        limitations.append(
            {
                "code": "stderr_prefixed_mthot_lines",
                "detail": (
                    f"{trace.metadata.prefixed_mthot_lines} MTHOT lines carried a non-MTHOT "
                    "stderr prefix that was discarded without saving."
                ),
            }
        )

    return ObservedReport(
        metadata=trace.metadata,
        selected_start=slice_start,
        eval_start=eval_start,
        selected_end=slice_end,
        warmup_rounds=warmup,
        evaluated_rounds=evaluated_rounds,
        expert_mib=expert_mib,
        top_k=top_k,
        segments=segments,
        pooled_weighted_hit_rate=(
            (pooled_hit_occ / pooled_total_occ) if pooled_total_occ > 0 else 0.0
        ),
        pooled_distinct_hit_rate=(
            (pooled_distinct_hit / pooled_distinct_used) if pooled_distinct_used > 0 else 0.0
        ),
        mean_duplicate_factor=(
            (pooled_total_occ / pooled_distinct_used) if pooled_distinct_used > 0 else 0.0
        ),
        weighted_hit_rate=distribution_summary(round_whr),
        distinct_used=distribution_summary(round_distinct_used),
        distinct_cold=distribution_summary(round_distinct_cold),
        cold_occurrences=distribution_summary(round_cold_occ),
        slowest_layer_distinct_cold=distribution_summary(round_max_layer_cold),
        slowest_layer_cold_occurrences=distribution_summary(round_max_layer_cold_occ),
        mean_layer_imbalance_ratio=(
            (sum(imbalance_ratios) / len(imbalance_ratios)) if imbalance_ratios else 0.0
        ),
        cold_read_unique_mib=distribution_summary(round_cold_read_unique_mib),
        cold_read_occ_mib=distribution_summary(round_cold_read_occ_mib),
        observed_promotions_lb=distribution_summary(round_promotions_lb),
        observed_demotions_lb=distribution_summary(round_demotions_lb),
        observed_promotion_transfer_lb_mib=distribution_summary(round_promo_mib),
        max_single_round_resident_lb=max_single_round_res,
        distinct_ever_observed_resident=sum(ever_res),
        layers=layers,
        heaviest_layers=heaviest_layers,
        evolution=evolution,
        assumptions_and_limitations=Assumptions(tuple(limitations)),
    )


def analyze_observed_file(
    path: Path,
    reader: TraceReader,
    *,
    max_line_bytes: int = 16 * 1024 * 1024,
    start: int | None = None,
    end: int | None = None,
    warmup: int = 0,
    expert_mib: float = DEFAULT_EXPERT_MIB,
    top_k: int = DEFAULT_TOP_K,
    buckets: int = 4,
) -> ObservedReport:
    """Load an MTHOT trace through ``TraceReader`` and run observed analysis."""
    trace = reader.read(path, max_line_bytes=max_line_bytes)
    return analyze_trace_observed(
        trace,
        start=start,
        end=end,
        warmup=warmup,
        expert_mib=expert_mib,
        top_k=top_k,
        buckets=buckets,
    )
