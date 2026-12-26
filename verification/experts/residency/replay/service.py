"""Use-case services for single-policy replay and equal-budget counterfactual sweep."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..domain.metrics import compute_round_stats
from ..domain.models import (
    Assumptions,
    PolicyConfig,
    ReplayConfig,
    ReplayReport,
    SweepEntry,
    SweepReport,
    TraceData,
)
from ..domain.policy import CPP_DEFAULT_HALF_LIFE, CPP_DEFAULT_TRADES
from ..domain.ports import TraceReader
from ..observe import summarize_observed_reference
from .simulator import simulate_replay

VALID_SWEEP_SORT_KEYS = (
    "weighted-hit-rate",
    "distinct-cold",
    "slowest-layer-cold",
    "combined-mib",
)


def _build_replay_assumptions(
    config: ReplayConfig,
    *,
    non_uniform_layers: bool,
    mixed_segments: bool,
    warmup_observed_truncated: bool,
    cache_still_filling_in_eval: bool,
    has_static_trades_zero: bool,
) -> Assumptions:
    items: list[dict[str, str]] = [
        {
            "code": "counterfactual_model_not_measured_speed",
            "detail": (
                "Replay metrics are strictly counterfactual cache simulations, not real hardware "
                "measurements. No tok/s, latency ms, or real bus bandwidth is claimed."
            ),
        },
        {
            "code": "causal_no_future_peeking",
            "detail": (
                "Round r is scored strictly against residency determined by rounds < r and the "
                "explicit initial state; routing picks are never modified by residency."
            ),
        },
        {
            "code": "unknown_true_initial_residency_and_capacity",
            "detail": (
                f"MTHOT does not expose true VRAM slot capacity or initial residency; simulation "
                f"assumes scope={config.scope}, total_budget={config.total_budget}, "
                f"init_mode={config.init_mode}, and prior_=0 (no startup profile)."
            ),
        },
        {
            "code": "scope_trade_class_assumption",
            "detail": (
                "scope='global' assumes uniform slot_bytes across all 40 layers (n_trade=1, e.g. "
                "q4-k-pure); scope='per-layer' isolates 40 equal-budget layers (n_trade=40). "
                "Mixed-quant models (e.g. ud-q4-k-xl) group layers by slot_bytes in C++."
            ),
        },
        {
            "code": "decay_written_units_assumption",
            "detail": (
                f"MTHOT omits the written token argument passed to Engine::follow(written); "
                f"decay uses decay_units={config.decay_units}"
                + (
                    f" (written_per_round={config.written_per_round})"
                    if config.decay_units == "fixed"
                    else f" (top_k={config.top_k})"
                )
                + ". Python simulation uses float64 whereas C++ recent_ uses float32."
            ),
        },
        {
            "code": "swap_latency_assumption",
            "detail": (
                "swap_latency='inflight' models Engine::run() deterministic 1-round arrival "
                "(evicted slot becomes cold immediately; incoming expert lands before round r+2). "
                "swap_latency='immediate' is an idealized 0-round swap upper bound. Real wall-clock "
                "PCIe transfer timing and adaptive RAM throttling are unobserved."
                if config.swap_latency == "inflight"
                else (
                    "swap_latency='immediate' assumes swaps land before the very next round "
                    "(idealized 0-round arrival; stricter C++ Engine::run() uses 1-round inflight)."
                )
            ),
        },
    ]
    if has_static_trades_zero:
        items.append(
            {
                "code": "static_trades_zero_semantics",
                "detail": (
                    "trades_per_round=0 models a frozen/static cache baseline once filled "
                    "(in C++, MOE_TURBO_TRADES=0 falls back to default 64; static cache uses "
                    "--expert-swaps 0)."
                ),
            }
        )
    if warmup_observed_truncated:
        items.append(
            {
                "code": "warmup_observed_resident_truncated_to_budget",
                "detail": (
                    "Experts observed resident during warmup exceeded the requested budget; "
                    "initial state kept the most recently observed / highest-recent subset up to budget."
                ),
            }
        )
    if cache_still_filling_in_eval:
        items.append(
            {
                "code": "cache_still_filling_during_eval",
                "detail": (
                    "Empty budget slots were still filling during the evaluated window "
                    "(counted separately as empty_fills_eval_total); increase --warmup to evaluate "
                    "steady-state swaps only."
                ),
            }
        )
    if mixed_segments:
        items.append(
            {
                "code": "mixed_round_sizes_in_eval_window",
                "detail": (
                    "Evaluated window contains multiple distinct round sizes; use --range / "
                    "--warmup to isolate decode vs speculative/prefill stretches if needed."
                ),
            }
        )
    if non_uniform_layers:
        items.append(
            {
                "code": "non_uniform_layer_counts_inferred_written_approximate",
                "detail": (
                    f"Some rounds lack uniform per-layer counts divisible by top_k={config.top_k}; "
                    "inferred_rows decay units are approximate."
                ),
            }
        )
    return Assumptions(tuple(items))


def run_replay(trace: TraceData, config: ReplayConfig) -> ReplayReport:
    """Run a single strictly causal counterfactual replay on an already-loaded trace."""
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
    sim = simulate_replay(trace, config)
    assumptions = _build_replay_assumptions(
        config,
        non_uniform_layers=eval_non_uniform,
        mixed_segments=len(eval_segments) > 1,
        warmup_observed_truncated=sim.warmup_observed_truncated,
        cache_still_filling_in_eval=sim.cache_still_filling_in_eval,
        has_static_trades_zero=config.policy.trades_per_round == 0,
    )
    return ReplayReport(
        metadata=trace.metadata,
        config=config,
        selected_start=slice_start,
        eval_start=eval_start,
        selected_end=slice_end,
        evaluated_rounds=slice_end - eval_start,
        observed_reference=obs_ref,
        counterfactual=sim.metrics,
        assumptions_and_limitations=assumptions,
    )


def run_replay_file(
    path: Path,
    reader: TraceReader,
    config: ReplayConfig,
    *,
    max_line_bytes: int = 16 * 1024 * 1024,
) -> ReplayReport:
    """Read an MTHOT log via ``TraceReader`` and run counterfactual replay."""
    trace = reader.read(path, max_line_bytes=max_line_bytes)
    return run_replay(trace, config)


def run_sweep(
    trace: TraceData,
    base_config: ReplayConfig,
    *,
    half_lives: Sequence[int],
    discounts: Sequence[int],
    trades_list: Sequence[int],
    baseline_policy: PolicyConfig | None = None,
    sort_by: str = "weighted-hit-rate",
) -> SweepReport:
    """Run an equal-budget grid sweep over half-life, duplicate discount, and trades."""
    if sort_by not in VALID_SWEEP_SORT_KEYS:
        raise ValueError(f"sort_by must be one of {VALID_SWEEP_SORT_KEYS}, got {sort_by!r}")
    if not half_lives or not discounts or not trades_list:
        raise ValueError("half_lives, discounts, and trades_list must all be non-empty")

    base_config.validate(num_layers=trace.num_layers, experts_per_layer=trace.experts_per_layer)
    slice_start, eval_start, slice_end = trace.resolve_window(
        start=base_config.start, end=base_config.end, warmup=base_config.warmup
    )
    eval_segments, eval_non_uniform = compute_round_stats(
        trace, start=eval_start, end=slice_end, top_k=base_config.top_k
    )

    unique_policies: list[PolicyConfig] = []
    seen_policies: set[PolicyConfig] = set()
    ranker = base_config.policy.ranker
    for half in half_lives:
        for disc in discounts:
            for trd in trades_list:
                pol = PolicyConfig(
                    half_life=half,
                    duplicate_discount=disc,
                    trades_per_round=trd,
                    ranker=ranker,
                )
                pol.validate()
                if pol not in seen_policies:
                    seen_policies.add(pol)
                    unique_policies.append(pol)

    if baseline_policy is not None:
        baseline_policy.validate()
        chosen_baseline = PolicyConfig(
            half_life=baseline_policy.half_life,
            duplicate_discount=baseline_policy.duplicate_discount,
            trades_per_round=baseline_policy.trades_per_round,
            ranker=ranker,
        )
        if chosen_baseline not in seen_policies:
            seen_policies.add(chosen_baseline)
            unique_policies.insert(0, chosen_baseline)
    else:
        cpp_default = PolicyConfig(
            half_life=CPP_DEFAULT_HALF_LIFE,
            duplicate_discount=0,
            trades_per_round=CPP_DEFAULT_TRADES,
            ranker=ranker,
        )
        chosen_baseline = cpp_default if cpp_default in seen_policies else unique_policies[0]

    obs_ref = summarize_observed_reference(
        trace,
        slice_start=slice_start,
        eval_start=eval_start,
        eval_end=slice_end,
        expert_mib=base_config.expert_mib,
    )

    metrics_list = []
    any_truncated = False
    any_filling = False
    for pol in unique_policies:
        cfg = replace(base_config, policy=pol)
        sim = simulate_replay(trace, cfg)
        any_truncated = any_truncated or sim.warmup_observed_truncated
        any_filling = any_filling or sim.cache_still_filling_in_eval
        metrics_list.append(sim.metrics)

    baseline_metrics = next(m for m in metrics_list if m.policy == chosen_baseline)

    entries: list[SweepEntry] = []
    for m in metrics_list:
        entries.append(
            SweepEntry(
                metrics=m,
                delta_vs_baseline_weighted_hit_rate=(
                    m.pooled_weighted_hit_rate - baseline_metrics.pooled_weighted_hit_rate
                ),
                delta_vs_baseline_mean_distinct_cold=(
                    m.distinct_cold.mean - baseline_metrics.distinct_cold.mean
                ),
                delta_vs_baseline_mean_max_layer_cold=(
                    m.slowest_layer_distinct_cold.mean
                    - baseline_metrics.slowest_layer_distinct_cold.mean
                ),
                delta_vs_baseline_mean_cold_read_mib=(
                    m.cold_read_unique_mib.mean - baseline_metrics.cold_read_unique_mib.mean
                ),
                delta_vs_baseline_mean_swap_h2d_mib=(
                    m.swap_h2d_mib.mean - baseline_metrics.swap_h2d_mib.mean
                ),
                delta_vs_baseline_mean_combined_mib=(
                    m.combined_logical_mib.mean - baseline_metrics.combined_logical_mib.mean
                ),
                is_baseline=(m.policy == chosen_baseline),
            )
        )

    if sort_by == "weighted-hit-rate":
        entries.sort(
            key=lambda e: (
                -e.metrics.pooled_weighted_hit_rate,
                e.metrics.distinct_cold.mean,
                e.metrics.swaps_per_round.mean,
                e.metrics.policy.half_life,
                e.metrics.policy.duplicate_discount,
                e.metrics.policy.trades_per_round,
            )
        )
    elif sort_by == "distinct-cold":
        entries.sort(
            key=lambda e: (
                e.metrics.distinct_cold.mean,
                -e.metrics.pooled_weighted_hit_rate,
                e.metrics.swaps_per_round.mean,
            )
        )
    elif sort_by == "slowest-layer-cold":
        entries.sort(
            key=lambda e: (
                e.metrics.slowest_layer_distinct_cold.mean,
                e.metrics.distinct_cold.mean,
                -e.metrics.pooled_weighted_hit_rate,
            )
        )
    else:  # combined-mib
        entries.sort(
            key=lambda e: (
                e.metrics.combined_logical_mib.mean,
                e.metrics.distinct_cold.mean,
                -e.metrics.pooled_weighted_hit_rate,
            )
        )

    assumptions = _build_replay_assumptions(
        base_config,
        non_uniform_layers=eval_non_uniform,
        mixed_segments=len(eval_segments) > 1,
        warmup_observed_truncated=any_truncated,
        cache_still_filling_in_eval=any_filling,
        has_static_trades_zero=any(p.trades_per_round == 0 for p in unique_policies),
    )
    return SweepReport(
        metadata=trace.metadata,
        base_config=base_config,
        selected_start=slice_start,
        eval_start=eval_start,
        selected_end=slice_end,
        evaluated_rounds=slice_end - eval_start,
        sort_by=sort_by,
        baseline_policy=chosen_baseline,
        observed_reference=obs_ref,
        entries=tuple(entries),
        assumptions_and_limitations=assumptions,
    )


def run_sweep_file(
    path: Path,
    reader: TraceReader,
    base_config: ReplayConfig,
    *,
    half_lives: Sequence[int],
    discounts: Sequence[int],
    trades_list: Sequence[int],
    baseline_policy: PolicyConfig | None = None,
    sort_by: str = "weighted-hit-rate",
    max_line_bytes: int = 16 * 1024 * 1024,
) -> SweepReport:
    """Read an MTHOT log via ``TraceReader`` and run equal-budget counterfactual sweep."""
    trace = reader.read(path, max_line_bytes=max_line_bytes)
    return run_sweep(
        trace,
        base_config,
        half_lives=half_lives,
        discounts=discounts,
        trades_list=trades_list,
        baseline_policy=baseline_policy,
        sort_by=sort_by,
    )
