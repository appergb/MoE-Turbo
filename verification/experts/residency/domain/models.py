"""Domain models for expert residency trace analysis."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from typing import Any, Literal

from .policy import (
    CPP_DEFAULT_HALF_LIFE,
    CPP_DEFAULT_TRADES,
    CPP_MAX_DISCOUNT,
    CPP_MAX_HALF_LIFE,
    CPP_MAX_TRADES,
    CPP_MIN_DISCOUNT,
    CPP_MIN_HALF_LIFE,
    CPP_MIN_TRADES,
    DEFAULT_EXPERT_MIB,
    DEFAULT_TOP_K,
    EXPERTS_PER_LAYER,
    NUM_LAYERS,
    TOTAL_EXPERTS,
)

ScopeMode = Literal["global", "per-layer"]
RankerMode = Literal["cpp-async", "cpp-sync"]
SwapLatencyMode = Literal["inflight", "immediate"]
InitMode = Literal["empty-fill", "cpp-no-prior", "warmup-observed"]
DecayUnits = Literal["inferred-rows", "round", "fixed"]
PredictTarget = Literal["all-used", "cold-prefetch"]
PredictorKind = Literal["recency-ewma", "last-round", "frequency", "markov"]


class CorruptTraceError(ValueError):
    """Raised when an MTHOT log contains malformed, interleaved, or invalid records."""


@dataclass(frozen=True)
class ParseMetadata:
    """Structural metadata about parsed MTHOT records (never stores non-MTHOT text)."""

    source_name: str
    total_lines_read: int
    mthot_rounds: int
    prefixed_mthot_lines: int
    ignored_non_mthot_lines: int
    total_entries: int
    trace_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "total_lines_read": self.total_lines_read,
            "mthot_rounds": self.mthot_rounds,
            "prefixed_mthot_lines": self.prefixed_mthot_lines,
            "ignored_non_mthot_lines": self.ignored_non_mthot_lines,
            "total_entries": self.total_entries,
            "trace_sha256": self.trace_sha256,
        }


@dataclass(frozen=True)
class TraceData:
    """Compact CSR representation of parsed MTHOT rounds for fast long-trace analysis.

    Round ``r`` occupies slice ``offsets[r]:offsets[r + 1]`` in ``indices``,
    ``occurrences``, and ``residents``. No non-MTHOT text is ever stored.
    """

    offsets: array  # 'I' (uint32), length num_rounds + 1
    indices: array  # 'H' (uint16), values in 0..10239 (layer * 256 + expert)
    occurrences: array  # 'I' (uint32), values >= 1
    residents: array  # 'B' (uint8), values in {0, 1}
    line_numbers: array  # 'I' (uint32), 1-based log line number per round
    metadata: ParseMetadata
    num_layers: int = NUM_LAYERS
    experts_per_layer: int = EXPERTS_PER_LAYER

    @property
    def num_rounds(self) -> int:
        return max(0, len(self.offsets) - 1)

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.experts_per_layer

    def resolve_window(
        self,
        *,
        start: int | None = None,
        end: int | None = None,
        warmup: int = 0,
    ) -> tuple[int, int, int]:
        """Validate and return ``(slice_start, eval_start, slice_end)``."""
        n = self.num_rounds
        s = 0 if start is None else start
        e = n if end is None else end
        if s < 0 or e < 0 or s > n or e > n or s >= e:
            raise ValueError(
                f"invalid round range [{s}:{e}) for trace with {n} MTHOT rounds"
            )
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        eval_start = s + warmup
        if eval_start >= e:
            raise ValueError(
                f"warmup={warmup} leaves no evaluated rounds in selected range [{s}:{e})"
            )
        return s, eval_start, e


@dataclass(frozen=True)
class PolicyConfig:
    """C++ swap/history ranking hyperparameters mapped to history.hpp / engine.cpp."""

    half_life: int = CPP_DEFAULT_HALF_LIFE
    duplicate_discount: int = 0
    trades_per_round: int = CPP_DEFAULT_TRADES
    ranker: RankerMode = "cpp-async"

    def validate(self) -> None:
        if not (CPP_MIN_HALF_LIFE <= self.half_life <= CPP_MAX_HALF_LIFE):
            raise ValueError(
                f"half_life must be in {CPP_MIN_HALF_LIFE}..{CPP_MAX_HALF_LIFE}, got {self.half_life}"
            )
        if not (CPP_MIN_DISCOUNT <= self.duplicate_discount <= CPP_MAX_DISCOUNT):
            raise ValueError(
                f"duplicate_discount must be in {CPP_MIN_DISCOUNT}..{CPP_MAX_DISCOUNT}, "
                f"got {self.duplicate_discount}"
            )
        if not (CPP_MIN_TRADES <= self.trades_per_round <= CPP_MAX_TRADES):
            raise ValueError(
                f"trades_per_round must be in {CPP_MIN_TRADES}..{CPP_MAX_TRADES}, "
                f"got {self.trades_per_round}"
            )
        if self.ranker not in ("cpp-async", "cpp-sync"):
            raise ValueError(f"unsupported ranker: {self.ranker!r}")

    def label(self) -> str:
        return (
            f"half={self.half_life},disc={self.duplicate_discount},"
            f"trades={self.trades_per_round},{self.ranker}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_life": self.half_life,
            "duplicate_discount": self.duplicate_discount,
            "trades_per_round": self.trades_per_round,
            "ranker": self.ranker,
        }


@dataclass(frozen=True)
class ReplayConfig:
    """Explicit budget, causality, and C++ model configuration for counterfactual replay."""

    scope: ScopeMode
    total_budget: int
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    init_mode: InitMode = "empty-fill"
    swap_latency: SwapLatencyMode = "inflight"
    decay_units: DecayUnits = "inferred-rows"
    written_per_round: float | None = None
    start: int | None = None
    end: int | None = None
    warmup: int = 0
    expert_mib: float = DEFAULT_EXPERT_MIB
    top_k: int = DEFAULT_TOP_K
    buckets: int = 4

    def validate(
        self,
        *,
        num_layers: int = NUM_LAYERS,
        experts_per_layer: int = EXPERTS_PER_LAYER,
    ) -> None:
        self.policy.validate()
        total_experts = num_layers * experts_per_layer
        if self.scope not in ("global", "per-layer"):
            raise ValueError(f"unsupported scope: {self.scope!r}")
        if not (1 <= self.total_budget < total_experts):
            raise ValueError(
                f"total_budget must be in 1..{total_experts - 1}, got {self.total_budget}"
            )
        if self.scope == "per-layer" and self.total_budget % num_layers != 0:
            raise ValueError(
                f"per-layer scope requires total_budget divisible by {num_layers}, "
                f"got {self.total_budget}"
            )
        if self.init_mode not in ("empty-fill", "cpp-no-prior", "warmup-observed"):
            raise ValueError(f"unsupported init_mode: {self.init_mode!r}")
        if self.init_mode == "warmup-observed" and self.warmup < 1:
            raise ValueError(
                "init_mode='warmup-observed' requires warmup >= 1 to avoid peeking into eval rounds"
            )
        if self.swap_latency not in ("inflight", "immediate"):
            raise ValueError(f"unsupported swap_latency: {self.swap_latency!r}")
        if self.decay_units not in ("inferred-rows", "round", "fixed"):
            raise ValueError(f"unsupported decay_units: {self.decay_units!r}")
        if self.decay_units == "fixed" and (
            self.written_per_round is None
            or not math.isfinite(self.written_per_round)
            or self.written_per_round <= 0.0
        ):
            raise ValueError("decay_units='fixed' requires finite positive written_per_round")
        if not math.isfinite(self.expert_mib) or self.expert_mib <= 0.0:
            raise ValueError(f"expert_mib must be finite and positive, got {self.expert_mib}")
        if self.top_k < 1 or self.top_k > experts_per_layer:
            raise ValueError(f"top_k must be in 1..{experts_per_layer}, got {self.top_k}")
        if self.buckets < 1 or self.buckets > 64:
            raise ValueError(f"buckets must be in 1..64, got {self.buckets}")

    def per_layer_budget(self, num_layers: int = NUM_LAYERS) -> int | None:
        if self.scope == "per-layer":
            return self.total_budget // num_layers
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "total_budget": self.total_budget,
            "per_layer_budget": self.per_layer_budget(),
            "policy": self.policy.to_dict(),
            "init_mode": self.init_mode,
            "swap_latency": self.swap_latency,
            "decay_units": self.decay_units,
            "written_per_round": self.written_per_round,
            "warmup": self.warmup,
            "expert_mib": self.expert_mib,
            "top_k": self.top_k,
            "buckets": self.buckets,
        }


@dataclass(frozen=True)
class PredictConfig:
    """Configuration for strictly causal next-round prediction with full miss repair."""

    scope: ScopeMode
    total_budget: int
    target: PredictTarget = "all-used"
    predictors: tuple[PredictorKind, ...] = (
        "recency-ewma",
        "last-round",
        "frequency",
        "markov",
    )
    half_life: int = CPP_DEFAULT_HALF_LIFE
    duplicate_discount: int = 0
    decay_units: DecayUnits = "inferred-rows"
    written_per_round: float | None = None
    start: int | None = None
    end: int | None = None
    warmup: int = 0
    expert_mib: float = DEFAULT_EXPERT_MIB
    top_k: int = DEFAULT_TOP_K
    buckets: int = 4

    def validate(
        self,
        *,
        num_layers: int = NUM_LAYERS,
        experts_per_layer: int = EXPERTS_PER_LAYER,
    ) -> None:
        total_experts = num_layers * experts_per_layer
        if self.scope not in ("global", "per-layer"):
            raise ValueError(f"unsupported scope: {self.scope!r}")
        if not (1 <= self.total_budget <= total_experts):
            raise ValueError(
                f"total_budget must be in 1..{total_experts}, got {self.total_budget}"
            )
        if self.scope == "per-layer" and self.total_budget % num_layers != 0:
            raise ValueError(
                f"per-layer scope requires total_budget divisible by {num_layers}, "
                f"got {self.total_budget}"
            )
        if self.target not in ("all-used", "cold-prefetch"):
            raise ValueError(f"unsupported predict target: {self.target!r}")
        if not self.predictors:
            raise ValueError("at least one predictor must be specified")
        valid_preds = {"recency-ewma", "last-round", "frequency", "markov"}
        seen: set[str] = set()
        for pred in self.predictors:
            if pred not in valid_preds:
                raise ValueError(f"unsupported predictor: {pred!r}")
            if pred in seen:
                raise ValueError(f"duplicate predictor: {pred!r}")
            seen.add(pred)
        if not (CPP_MIN_HALF_LIFE <= self.half_life <= CPP_MAX_HALF_LIFE):
            raise ValueError(f"half_life must be in {CPP_MIN_HALF_LIFE}..{CPP_MAX_HALF_LIFE}")
        if not (CPP_MIN_DISCOUNT <= self.duplicate_discount <= CPP_MAX_DISCOUNT):
            raise ValueError(
                f"duplicate_discount must be in {CPP_MIN_DISCOUNT}..{CPP_MAX_DISCOUNT}"
            )
        if self.decay_units not in ("inferred-rows", "round", "fixed"):
            raise ValueError(f"unsupported decay_units: {self.decay_units!r}")
        if self.decay_units == "fixed" and (
            self.written_per_round is None
            or not math.isfinite(self.written_per_round)
            or self.written_per_round <= 0.0
        ):
            raise ValueError("decay_units='fixed' requires finite positive written_per_round")
        if not math.isfinite(self.expert_mib) or self.expert_mib <= 0.0:
            raise ValueError(f"expert_mib must be finite and positive, got {self.expert_mib}")
        if self.top_k < 1 or self.top_k > experts_per_layer:
            raise ValueError(f"top_k must be in 1..{experts_per_layer}")
        if self.buckets < 1 or self.buckets > 64:
            raise ValueError("buckets must be in 1..64")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "total_budget": self.total_budget,
            "per_layer_budget": self.total_budget // NUM_LAYERS
            if self.scope == "per-layer"
            else None,
            "target": self.target,
            "predictors": list(self.predictors),
            "half_life": self.half_life,
            "duplicate_discount": self.duplicate_discount,
            "decay_units": self.decay_units,
            "written_per_round": self.written_per_round,
            "warmup": self.warmup,
            "expert_mib": self.expert_mib,
            "top_k": self.top_k,
            "buckets": self.buckets,
        }


@dataclass(frozen=True)
class DistributionStats:
    """Summary statistics over per-round values."""

    count: int
    total: float
    mean: float
    min: float
    p50: float
    p95: float
    p99: float
    max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total": self.total,
            "mean": self.mean,
            "min": self.min,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "max": self.max,
        }


@dataclass(frozen=True)
class RoundSegment:
    """Contiguous run of MTHOT rounds sharing the same active-layer count and total occurrences."""

    start_round: int
    end_round: int  # exclusive
    rounds: int
    active_layers: int
    total_occurrences: int
    inferred_rows: float
    uniform_top_k_layers: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_round": self.start_round,
            "end_round": self.end_round,
            "rounds": self.rounds,
            "active_layers": self.active_layers,
            "total_occurrences": self.total_occurrences,
            "inferred_rows": self.inferred_rows,
            "uniform_top_k_layers": self.uniform_top_k_layers,
        }


@dataclass(frozen=True)
class LayerObservedSummary:
    """Per-layer residency and cold-expert pressure summary."""

    layer: int
    weighted_hit_rate: float
    distinct_hit_rate: float
    mean_distinct_used: float
    mean_distinct_cold: float
    p95_distinct_cold: float
    max_distinct_cold: int
    mean_cold_occurrences: float
    max_cold_occurrences: int
    max_single_round_resident_lb: int
    distinct_ever_resident: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "weighted_hit_rate": self.weighted_hit_rate,
            "distinct_hit_rate": self.distinct_hit_rate,
            "mean_distinct_used": self.mean_distinct_used,
            "mean_distinct_cold": self.mean_distinct_cold,
            "p95_distinct_cold": self.p95_distinct_cold,
            "max_distinct_cold": self.max_distinct_cold,
            "mean_cold_occurrences": self.mean_cold_occurrences,
            "max_cold_occurrences": self.max_cold_occurrences,
            "max_single_round_resident_lb": self.max_single_round_resident_lb,
            "distinct_ever_resident": self.distinct_ever_resident,
        }


@dataclass(frozen=True)
class EvolutionBucket:
    """Metrics aggregated over one contiguous time bucket of evaluated rounds."""

    bucket_index: int
    start_round: int
    end_round: int  # exclusive
    rounds: int
    weighted_hit_rate: float
    mean_distinct_cold: float
    mean_max_layer_distinct_cold: float
    mean_cold_read_unique_mib: float
    mean_transfer_mib: float
    mean_transfer_count: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_index": self.bucket_index,
            "start_round": self.start_round,
            "end_round": self.end_round,
            "rounds": self.rounds,
            "weighted_hit_rate": self.weighted_hit_rate,
            "mean_distinct_cold": self.mean_distinct_cold,
            "mean_max_layer_distinct_cold": self.mean_max_layer_distinct_cold,
            "mean_cold_read_unique_mib": self.mean_cold_read_unique_mib,
            "mean_transfer_mib": self.mean_transfer_mib,
            "mean_transfer_count": self.mean_transfer_count,
        }


@dataclass(frozen=True)
class EvolutionSummary:
    """Temporal evolution buckets and late-minus-early deltas (second half minus first half)."""

    buckets: tuple[EvolutionBucket, ...]
    late_minus_early_weighted_hit_rate: float | None
    late_minus_early_distinct_cold: float | None
    late_minus_early_max_layer_cold: float | None
    late_minus_early_cold_read_unique_mib: float | None
    late_minus_early_transfer_mib: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "buckets": [b.to_dict() for b in self.buckets],
            "late_minus_early": {
                "weighted_hit_rate": self.late_minus_early_weighted_hit_rate,
                "mean_distinct_cold": self.late_minus_early_distinct_cold,
                "mean_max_layer_distinct_cold": self.late_minus_early_max_layer_cold,
                "mean_cold_read_unique_mib": self.late_minus_early_cold_read_unique_mib,
                "mean_transfer_mib": self.late_minus_early_transfer_mib,
            },
        }


@dataclass(frozen=True)
class Assumptions:
    """Explicit assumptions and limitations attached to every report."""

    items: tuple[dict[str, str], ...]

    def to_list(self) -> list[dict[str, str]]:
        return list(self.items)


@dataclass(frozen=True)
class ObservedReport:
    """Strictly real observed trace analysis (no counterfactual model, no tok/s claims)."""

    metadata: ParseMetadata
    selected_start: int
    eval_start: int
    selected_end: int
    warmup_rounds: int
    evaluated_rounds: int
    expert_mib: float
    top_k: int
    segments: tuple[RoundSegment, ...]
    pooled_weighted_hit_rate: float
    pooled_distinct_hit_rate: float
    mean_duplicate_factor: float
    weighted_hit_rate: DistributionStats
    distinct_used: DistributionStats
    distinct_cold: DistributionStats
    cold_occurrences: DistributionStats
    slowest_layer_distinct_cold: DistributionStats
    slowest_layer_cold_occurrences: DistributionStats
    mean_layer_imbalance_ratio: float
    cold_read_unique_mib: DistributionStats
    cold_read_occ_mib: DistributionStats
    observed_promotions_lb: DistributionStats
    observed_demotions_lb: DistributionStats
    observed_promotion_transfer_lb_mib: DistributionStats
    max_single_round_resident_lb: int
    distinct_ever_observed_resident: int
    layers: tuple[LayerObservedSummary, ...]
    heaviest_layers: tuple[int, ...]
    evolution: EvolutionSummary
    assumptions_and_limitations: Assumptions

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "observed_trace",
            "is_counterfactual": False,
            "metadata": self.metadata.to_dict(),
            "window": {
                "selected_start": self.selected_start,
                "eval_start": self.eval_start,
                "selected_end": self.selected_end,
                "warmup_rounds": self.warmup_rounds,
                "evaluated_rounds": self.evaluated_rounds,
            },
            "parameters": {
                "expert_mib": self.expert_mib,
                "top_k": self.top_k,
                "num_layers": NUM_LAYERS,
                "experts_per_layer": EXPERTS_PER_LAYER,
                "total_experts": TOTAL_EXPERTS,
            },
            "segments": [s.to_dict() for s in self.segments],
            "metrics": {
                "pooled_weighted_hit_rate": self.pooled_weighted_hit_rate,
                "pooled_distinct_hit_rate": self.pooled_distinct_hit_rate,
                "mean_duplicate_factor": self.mean_duplicate_factor,
                "weighted_hit_rate": self.weighted_hit_rate.to_dict(),
                "distinct_used": self.distinct_used.to_dict(),
                "distinct_cold": self.distinct_cold.to_dict(),
                "cold_occurrences": self.cold_occurrences.to_dict(),
                "slowest_layer_distinct_cold": self.slowest_layer_distinct_cold.to_dict(),
                "slowest_layer_cold_occurrences": self.slowest_layer_cold_occurrences.to_dict(),
                "mean_layer_imbalance_ratio": self.mean_layer_imbalance_ratio,
            },
            "estimated_cost_mib": {
                "model_note": (
                    "Logical byte estimates only (expert count * expert_mib); "
                    "not measured hardware bandwidth or inference speed."
                ),
                "cold_read_unique_mib": self.cold_read_unique_mib.to_dict(),
                "cold_read_occ_mib": self.cold_read_occ_mib.to_dict(),
                "observed_promotions_lb": self.observed_promotions_lb.to_dict(),
                "observed_demotions_lb": self.observed_demotions_lb.to_dict(),
                "observed_promotion_transfer_lb_mib": (
                    self.observed_promotion_transfer_lb_mib.to_dict()
                ),
            },
            "observed_capacity_bounds": {
                "max_single_round_resident_lb": self.max_single_round_resident_lb,
                "distinct_ever_observed_resident": self.distinct_ever_observed_resident,
            },
            "heaviest_layers": list(self.heaviest_layers),
            "layers": [layer.to_dict() for layer in self.layers],
            "evolution": self.evolution.to_dict(),
            "assumptions_and_limitations": self.assumptions_and_limitations.to_list(),
        }


@dataclass(frozen=True)
class ReplayMetrics:
    """Counterfactual metrics produced by strictly causal budgeted replay."""

    policy: PolicyConfig
    pooled_weighted_hit_rate: float
    pooled_distinct_hit_rate: float
    weighted_hit_rate: DistributionStats
    distinct_cold: DistributionStats
    cold_occurrences: DistributionStats
    slowest_layer_distinct_cold: DistributionStats
    slowest_layer_cold_occurrences: DistributionStats
    mean_layer_imbalance_ratio: float
    swaps_per_round: DistributionStats
    phase1_swaps_total: int
    phase2_once_swaps_total: int
    empty_fills_eval_total: int
    empty_fills_warmup_total: int
    in_flight_cold_hits_distinct: int
    in_flight_cold_hits_occ: int
    cold_read_unique_mib: DistributionStats
    cold_read_occ_mib: DistributionStats
    swap_h2d_mib: DistributionStats
    empty_fill_h2d_mib: DistributionStats
    combined_logical_mib: DistributionStats
    final_resident_count: int
    worst_layer_by_mean_cold: int
    layers: tuple[LayerObservedSummary, ...]
    evolution: EvolutionSummary

    def to_dict(self, *, include_layers: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "policy": self.policy.to_dict(),
            "pooled_weighted_hit_rate": self.pooled_weighted_hit_rate,
            "pooled_distinct_hit_rate": self.pooled_distinct_hit_rate,
            "weighted_hit_rate": self.weighted_hit_rate.to_dict(),
            "distinct_cold": self.distinct_cold.to_dict(),
            "cold_occurrences": self.cold_occurrences.to_dict(),
            "slowest_layer_distinct_cold": self.slowest_layer_distinct_cold.to_dict(),
            "slowest_layer_cold_occurrences": self.slowest_layer_cold_occurrences.to_dict(),
            "mean_layer_imbalance_ratio": self.mean_layer_imbalance_ratio,
            "swaps": {
                "per_round": self.swaps_per_round.to_dict(),
                "phase1_cand_total": self.phase1_swaps_total,
                "phase2_once_total": self.phase2_once_swaps_total,
                "empty_fills_warmup_total": self.empty_fills_warmup_total,
                "empty_fills_eval_total": self.empty_fills_eval_total,
                "in_flight_cold_hits_distinct": self.in_flight_cold_hits_distinct,
                "in_flight_cold_hits_occ": self.in_flight_cold_hits_occ,
                "final_resident_count": self.final_resident_count,
            },
            "estimated_cost_mib": {
                "model_note": (
                    "Counterfactual logical byte estimates only; "
                    "host-RAM cold reads and PCIe H2D swap transfers use distinct buses."
                ),
                "cold_read_unique_mib": self.cold_read_unique_mib.to_dict(),
                "cold_read_occ_mib": self.cold_read_occ_mib.to_dict(),
                "swap_h2d_mib": self.swap_h2d_mib.to_dict(),
                "empty_fill_h2d_mib": self.empty_fill_h2d_mib.to_dict(),
                "combined_logical_mib": self.combined_logical_mib.to_dict(),
            },
            "worst_layer_by_mean_cold": self.worst_layer_by_mean_cold,
            "evolution": self.evolution.to_dict(),
        }
        if include_layers:
            payload["layers"] = [layer.to_dict() for layer in self.layers]
        return payload


@dataclass(frozen=True)
class ObservedReferenceSummary:
    """Compact real-observed reference block kept strictly separate from counterfactual models."""

    pooled_weighted_hit_rate: float
    mean_distinct_cold: float
    mean_max_layer_distinct_cold: float
    mean_cold_read_unique_mib: float
    mean_observed_promotions_lb: float
    max_single_round_resident_lb: int
    distinct_ever_observed_resident: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_counterfactual": False,
            "comparison_warning": (
                "Real observed trace came from the live engine with unobserved initial residency, "
                "true capacity, slot size classes, and async PCIe timing; do not treat "
                "counterfactual minus observed as an equal-budget speedup."
            ),
            "pooled_weighted_hit_rate": self.pooled_weighted_hit_rate,
            "mean_distinct_cold": self.mean_distinct_cold,
            "mean_max_layer_distinct_cold": self.mean_max_layer_distinct_cold,
            "mean_cold_read_unique_mib": self.mean_cold_read_unique_mib,
            "mean_observed_promotions_lb": self.mean_observed_promotions_lb,
            "max_single_round_resident_lb": self.max_single_round_resident_lb,
            "distinct_ever_observed_resident": self.distinct_ever_observed_resident,
        }


@dataclass(frozen=True)
class ReplayReport:
    """Single-policy causal counterfactual replay report."""

    metadata: ParseMetadata
    config: ReplayConfig
    selected_start: int
    eval_start: int
    selected_end: int
    evaluated_rounds: int
    observed_reference: ObservedReferenceSummary
    counterfactual: ReplayMetrics
    assumptions_and_limitations: Assumptions

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "counterfactual_replay",
            "is_counterfactual": True,
            "metadata": self.metadata.to_dict(),
            "window": {
                "selected_start": self.selected_start,
                "eval_start": self.eval_start,
                "selected_end": self.selected_end,
                "warmup_rounds": self.config.warmup,
                "evaluated_rounds": self.evaluated_rounds,
            },
            "config": self.config.to_dict(),
            "observed_reference": self.observed_reference.to_dict(),
            "counterfactual": self.counterfactual.to_dict(include_layers=True),
            "assumptions_and_limitations": self.assumptions_and_limitations.to_list(),
        }


@dataclass(frozen=True)
class SweepEntry:
    """One policy point inside an equal-budget counterfactual sweep."""

    metrics: ReplayMetrics
    delta_vs_baseline_weighted_hit_rate: float
    delta_vs_baseline_mean_distinct_cold: float
    delta_vs_baseline_mean_max_layer_cold: float
    delta_vs_baseline_mean_cold_read_mib: float
    delta_vs_baseline_mean_swap_h2d_mib: float
    delta_vs_baseline_mean_combined_mib: float
    is_baseline: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_baseline": self.is_baseline,
            "policy": self.metrics.policy.to_dict(),
            "summary": {
                "pooled_weighted_hit_rate": self.metrics.pooled_weighted_hit_rate,
                "pooled_distinct_hit_rate": self.metrics.pooled_distinct_hit_rate,
                "mean_distinct_cold": self.metrics.distinct_cold.mean,
                "p95_distinct_cold": self.metrics.distinct_cold.p95,
                "mean_max_layer_distinct_cold": self.metrics.slowest_layer_distinct_cold.mean,
                "p95_max_layer_distinct_cold": self.metrics.slowest_layer_distinct_cold.p95,
                "mean_swaps_per_round": self.metrics.swaps_per_round.mean,
                "phase1_cand_swaps_total": self.metrics.phase1_swaps_total,
                "phase2_once_swaps_total": self.metrics.phase2_once_swaps_total,
                "in_flight_cold_hits_distinct": self.metrics.in_flight_cold_hits_distinct,
                "mean_cold_read_unique_mib": self.metrics.cold_read_unique_mib.mean,
                "mean_swap_h2d_mib": self.metrics.swap_h2d_mib.mean,
                "mean_combined_logical_mib": self.metrics.combined_logical_mib.mean,
            },
            "delta_vs_equal_budget_baseline": {
                "weighted_hit_rate": self.delta_vs_baseline_weighted_hit_rate,
                "mean_distinct_cold": self.delta_vs_baseline_mean_distinct_cold,
                "mean_max_layer_distinct_cold": self.delta_vs_baseline_mean_max_layer_cold,
                "mean_cold_read_unique_mib": self.delta_vs_baseline_mean_cold_read_mib,
                "mean_swap_h2d_mib": self.delta_vs_baseline_mean_swap_h2d_mib,
                "mean_combined_logical_mib": self.delta_vs_baseline_mean_combined_mib,
            },
            "evolution": self.metrics.evolution.to_dict(),
        }


@dataclass(frozen=True)
class SweepReport:
    """Equal-budget counterfactual grid sweep across half-life, discount, and trades."""

    metadata: ParseMetadata
    base_config: ReplayConfig
    selected_start: int
    eval_start: int
    selected_end: int
    evaluated_rounds: int
    sort_by: str
    baseline_policy: PolicyConfig
    observed_reference: ObservedReferenceSummary
    entries: tuple[SweepEntry, ...]
    assumptions_and_limitations: Assumptions

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "counterfactual_sweep",
            "is_counterfactual": True,
            "metadata": self.metadata.to_dict(),
            "window": {
                "selected_start": self.selected_start,
                "eval_start": self.eval_start,
                "selected_end": self.selected_end,
                "warmup_rounds": self.base_config.warmup,
                "evaluated_rounds": self.evaluated_rounds,
            },
            "shared_budget_config": {
                "scope": self.base_config.scope,
                "total_budget": self.base_config.total_budget,
                "per_layer_budget": self.base_config.per_layer_budget(),
                "ranker": self.base_config.policy.ranker,
                "init_mode": self.base_config.init_mode,
                "swap_latency": self.base_config.swap_latency,
                "decay_units": self.base_config.decay_units,
                "written_per_round": self.base_config.written_per_round,
                "expert_mib": self.base_config.expert_mib,
                "top_k": self.base_config.top_k,
                "sort_by": self.sort_by,
                "baseline_policy": self.baseline_policy.to_dict(),
            },
            "observed_reference": self.observed_reference.to_dict(),
            "entries": [e.to_dict() for e in self.entries],
            "assumptions_and_limitations": self.assumptions_and_limitations.to_list(),
        }


@dataclass(frozen=True)
class PredictorResult:
    """Causal next-round prediction result with 100% miss repair accounting."""

    predictor: PredictorKind
    pooled_weighted_recall: float
    pooled_distinct_recall: float
    pooled_precision: float
    target_distinct: DistributionStats
    predicted_distinct: DistributionStats
    hit_distinct: DistributionStats
    repaired_miss_distinct: DistributionStats
    repaired_miss_occurrences: DistributionStats
    wasted_pred_distinct: DistributionStats
    wasted_unused_total: int
    wasted_already_resident_total: int
    slowest_layer_repaired_miss: DistributionStats
    repaired_miss_mib: DistributionStats
    predicted_transfer_mib: DistributionStats
    wasted_pred_mib: DistributionStats
    gross_with_repair_mib: DistributionStats
    stateful_delta_mib: DistributionStats
    evolution: EvolutionSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor": self.predictor,
            "pooled_weighted_recall": self.pooled_weighted_recall,
            "pooled_distinct_recall": self.pooled_distinct_recall,
            "pooled_precision": self.pooled_precision,
            "counts_per_round": {
                "target_distinct": self.target_distinct.to_dict(),
                "predicted_distinct": self.predicted_distinct.to_dict(),
                "hit_distinct": self.hit_distinct.to_dict(),
                "repaired_miss_distinct": self.repaired_miss_distinct.to_dict(),
                "repaired_miss_occurrences": self.repaired_miss_occurrences.to_dict(),
                "wasted_pred_distinct": self.wasted_pred_distinct.to_dict(),
                "wasted_unused_total": self.wasted_unused_total,
                "wasted_already_resident_total": self.wasted_already_resident_total,
                "slowest_layer_repaired_miss": self.slowest_layer_repaired_miss.to_dict(),
            },
            "estimated_cost_mib": {
                "model_note": (
                    "All prediction misses are repaired on demand (0 skipped experts). "
                    "Gross traffic with repair = (predicted + repaired_miss) * expert_mib = "
                    "(target + wasted_pred) * expert_mib."
                ),
                "repaired_miss_mib": self.repaired_miss_mib.to_dict(),
                "predicted_transfer_mib": self.predicted_transfer_mib.to_dict(),
                "wasted_pred_mib": self.wasted_pred_mib.to_dict(),
                "gross_with_repair_mib": self.gross_with_repair_mib.to_dict(),
                "stateful_delta_mib": self.stateful_delta_mib.to_dict(),
            },
            "evolution": self.evolution.to_dict(),
        }


@dataclass(frozen=True)
class PredictReport:
    """Strictly causal next-round prediction report with complete miss repair."""

    metadata: ParseMetadata
    config: PredictConfig
    selected_start: int
    eval_start: int
    selected_end: int
    evaluated_rounds: int
    observed_reference: ObservedReferenceSummary
    results: tuple[PredictorResult, ...]
    assumptions_and_limitations: Assumptions

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "counterfactual_prediction",
            "is_counterfactual": True,
            "metadata": self.metadata.to_dict(),
            "window": {
                "selected_start": self.selected_start,
                "eval_start": self.eval_start,
                "selected_end": self.selected_end,
                "warmup_rounds": self.config.warmup,
                "evaluated_rounds": self.evaluated_rounds,
            },
            "config": self.config.to_dict(),
            "observed_reference": self.observed_reference.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "assumptions_and_limitations": self.assumptions_and_limitations.to_list(),
        }
