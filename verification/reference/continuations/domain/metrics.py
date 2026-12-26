"""Exact full-vocabulary continuation metrics: KL, Top-1, RMSE, NLL delta, worst positions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .models import ContinuationThresholds, PositionMetric

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib-only environments (e.g. macOS .venv)
    _np = None


def _compare_position_python(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    target_token_id: int | None = None,
) -> PositionMetric:
    n = len(reference)
    if n == 0 or n != len(candidate):
        raise ValueError("reference and candidate logits must be non-empty and equal length")
    if target_token_id is not None and (
        isinstance(target_token_id, bool)
        or not isinstance(target_token_id, int)
        or not 0 <= target_token_id < n
    ):
        raise ValueError(f"target_token_id {target_token_id!r} out of bounds for vocab_size {n}")

    isfinite = math.isfinite
    exp = math.exp

    ref_max = float(reference[0])
    ref_top1 = 0
    for idx, val in enumerate(reference):
        fv = float(val)
        if not isfinite(fv):
            raise ValueError(f"non-finite reference logit at index {idx}")
        if fv > ref_max:
            ref_max = fv
            ref_top1 = idx

    cand_max = float(candidate[0])
    cand_top1 = 0
    for idx, val in enumerate(candidate):
        fv = float(val)
        if not isfinite(fv):
            raise ValueError(f"non-finite candidate logit at index {idx}")
        if fv > cand_max:
            cand_max = fv
            cand_top1 = idx

    ref_sum_exp = math.fsum(exp(float(val) - ref_max) for val in reference)
    cand_sum_exp = math.fsum(exp(float(val) - cand_max) for val in candidate)
    if ref_sum_exp <= 0.0 or not isfinite(ref_sum_exp):
        raise ValueError("reference logsumexp normalization failed")
    if cand_sum_exp <= 0.0 or not isfinite(cand_sum_exp):
        raise ValueError("candidate logsumexp normalization failed")
    ref_lse = ref_max + math.log(ref_sum_exp)
    cand_lse = cand_max + math.log(cand_sum_exp)

    kl_total = 0.0
    kl_comp = 0.0
    sq_total = 0.0
    sq_comp = 0.0
    lpsq_total = 0.0
    lpsq_comp = 0.0
    max_abs_logit_diff = -1.0
    worst_logit_idx = 0
    worst_logit_ref = float(reference[0])
    worst_logit_cand = float(candidate[0])
    max_abs_logprob_diff = -1.0
    worst_logprob_idx = 0

    for idx, (r_raw, c_raw) in enumerate(zip(reference, candidate, strict=True)):
        r = float(r_raw)
        c = float(c_raw)
        diff = c - r
        abs_diff = diff if diff >= 0.0 else -diff
        if abs_diff > max_abs_logit_diff:
            max_abs_logit_diff = abs_diff
            worst_logit_idx = idx
            worst_logit_ref = r
            worst_logit_cand = c
        sq = diff * diff
        running = sq_total + sq
        if abs(sq_total) >= abs(sq):
            sq_comp += (sq_total - running) + sq
        else:
            sq_comp += (sq - running) + sq_total
        sq_total = running

        log_p = r - ref_lse
        log_q = c - cand_lse
        lp_diff = log_q - log_p
        abs_lp_diff = lp_diff if lp_diff >= 0.0 else -lp_diff
        if abs_lp_diff > max_abs_logprob_diff:
            max_abs_logprob_diff = abs_lp_diff
            worst_logprob_idx = idx
        lpsq = lp_diff * lp_diff
        running = lpsq_total + lpsq
        if abs(lpsq_total) >= abs(lpsq):
            lpsq_comp += (lpsq_total - running) + lpsq
        else:
            lpsq_comp += (lpsq - running) + lpsq_total
        lpsq_total = running

        p = exp(log_p)
        if p != 0.0:
            term = p * (log_p - log_q)
            running = kl_total + term
            if abs(kl_total) >= abs(term):
                kl_comp += (kl_total - running) + term
            else:
                kl_comp += (term - running) + kl_total
            kl_total = running

    kl = max(kl_total + kl_comp, 0.0)
    mean_sq_logit = max(0.0, (sq_total + sq_comp) / n)
    mean_sq_logprob = max(0.0, (lpsq_total + lpsq_comp) / n)

    return _build_position_metric(
        kl=kl,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        ref_max=ref_max,
        cand_max=cand_max,
        ref_lse=ref_lse,
        cand_lse=cand_lse,
        mean_sq_logit=mean_sq_logit,
        mean_sq_logprob=mean_sq_logprob,
        max_abs_logit_diff=max_abs_logit_diff,
        worst_logit_idx=worst_logit_idx,
        worst_logit_ref=worst_logit_ref,
        worst_logit_cand=worst_logit_cand,
        max_abs_logprob_diff=max_abs_logprob_diff,
        worst_logprob_idx=worst_logprob_idx,
        target_token_id=target_token_id,
        ref_target_logit=float(reference[target_token_id]) if target_token_id is not None else None,
        cand_target_logit=(
            float(candidate[target_token_id]) if target_token_id is not None else None
        ),
    )


def _compare_position_numpy(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    target_token_id: int | None = None,
) -> PositionMetric:  # pragma: no cover - optional fast path when numpy is installed
    assert _np is not None
    ref = _np.asarray(reference, dtype=_np.float64)
    cand = _np.asarray(candidate, dtype=_np.float64)
    if ref.ndim != 1 or cand.ndim != 1 or ref.size == 0 or ref.size != cand.size:
        raise ValueError("reference and candidate logits must be non-empty 1D equal length")
    n = int(ref.size)
    if target_token_id is not None and (
        isinstance(target_token_id, bool)
        or not isinstance(target_token_id, int)
        or not 0 <= target_token_id < n
    ):
        raise ValueError(f"target_token_id {target_token_id!r} out of bounds for vocab_size {n}")
    if not (_np.isfinite(ref).all() and _np.isfinite(cand).all()):
        raise ValueError("non-finite logit")

    ref_top1 = int(_np.argmax(ref))
    cand_top1 = int(_np.argmax(cand))
    ref_max = float(ref[ref_top1])
    cand_max = float(cand[cand_top1])

    ref_exp = _np.exp(ref - ref_max)
    cand_exp = _np.exp(cand - cand_max)
    ref_sum_exp = float(ref_exp.sum(dtype=_np.float64))
    cand_sum_exp = float(cand_exp.sum(dtype=_np.float64))
    if ref_sum_exp <= 0.0 or not math.isfinite(ref_sum_exp):
        raise ValueError("reference logsumexp normalization failed")
    if cand_sum_exp <= 0.0 or not math.isfinite(cand_sum_exp):
        raise ValueError("candidate logsumexp normalization failed")
    ref_lse = ref_max + math.log(ref_sum_exp)
    cand_lse = cand_max + math.log(cand_sum_exp)

    diff = cand - ref
    abs_diff = _np.abs(diff)
    worst_logit_idx = int(_np.argmax(abs_diff))
    max_abs_logit_diff = float(abs_diff[worst_logit_idx])
    mean_sq_logit = float(_np.mean(diff * diff, dtype=_np.float64))

    log_p = ref - ref_lse
    log_q = cand - cand_lse
    lp_diff = log_q - log_p
    abs_lp_diff = _np.abs(lp_diff)
    worst_logprob_idx = int(_np.argmax(abs_lp_diff))
    max_abs_logprob_diff = float(abs_lp_diff[worst_logprob_idx])
    mean_sq_logprob = float(_np.mean(lp_diff * lp_diff, dtype=_np.float64))

    p = ref_exp / ref_sum_exp
    kl_terms = _np.where(p != 0.0, p * (log_p - log_q), 0.0)
    kl = max(0.0, float(kl_terms.sum(dtype=_np.float64)))

    return _build_position_metric(
        kl=kl,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        ref_max=ref_max,
        cand_max=cand_max,
        ref_lse=ref_lse,
        cand_lse=cand_lse,
        mean_sq_logit=max(0.0, mean_sq_logit),
        mean_sq_logprob=max(0.0, mean_sq_logprob),
        max_abs_logit_diff=max_abs_logit_diff,
        worst_logit_idx=worst_logit_idx,
        worst_logit_ref=float(ref[worst_logit_idx]),
        worst_logit_cand=float(cand[worst_logit_idx]),
        max_abs_logprob_diff=max_abs_logprob_diff,
        worst_logprob_idx=worst_logprob_idx,
        target_token_id=target_token_id,
        ref_target_logit=float(ref[target_token_id]) if target_token_id is not None else None,
        cand_target_logit=float(cand[target_token_id]) if target_token_id is not None else None,
    )


def _build_position_metric(
    *,
    kl: float,
    ref_top1: int,
    cand_top1: int,
    ref_max: float,
    cand_max: float,
    ref_lse: float,
    cand_lse: float,
    mean_sq_logit: float,
    mean_sq_logprob: float,
    max_abs_logit_diff: float,
    worst_logit_idx: int,
    worst_logit_ref: float,
    worst_logit_cand: float,
    max_abs_logprob_diff: float,
    worst_logprob_idx: int,
    target_token_id: int | None,
    ref_target_logit: float | None,
    cand_target_logit: float | None,
) -> PositionMetric:
    ref_top1_logprob = ref_max - ref_lse
    cand_top1_logprob = cand_max - cand_lse
    ref_nll: float | None = None
    cand_nll: float | None = None
    delta_nll: float | None = None
    abs_delta_nll: float | None = None
    ref_target_prob: float | None = None
    cand_target_prob: float | None = None
    ref_target_hit: bool | None = None
    cand_target_hit: bool | None = None
    if target_token_id is not None:
        assert ref_target_logit is not None and cand_target_logit is not None
        ref_nll = max(0.0, ref_lse - ref_target_logit)
        cand_nll = max(0.0, cand_lse - cand_target_logit)
        delta_nll = cand_nll - ref_nll
        abs_delta_nll = abs(delta_nll)
        ref_target_prob = math.exp(-ref_nll)
        cand_target_prob = math.exp(-cand_nll)
        ref_target_hit = ref_top1 == target_token_id
        cand_target_hit = cand_top1 == target_token_id

    return PositionMetric(
        kl=kl,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        top1_match=ref_top1 == cand_top1,
        ref_top1_logprob=ref_top1_logprob,
        cand_top1_logprob=cand_top1_logprob,
        ref_top1_prob=math.exp(ref_top1_logprob),
        cand_top1_prob=math.exp(cand_top1_logprob),
        rmse=math.sqrt(mean_sq_logit),
        mean_sq_logit_error=mean_sq_logit,
        logprob_rmse=math.sqrt(mean_sq_logprob),
        mean_sq_logprob_error=mean_sq_logprob,
        max_abs_logit_diff=max_abs_logit_diff,
        worst_logit_vocab_id=worst_logit_idx,
        worst_logit_ref_value=worst_logit_ref,
        worst_logit_cand_value=worst_logit_cand,
        max_abs_logprob_diff=max_abs_logprob_diff,
        worst_logprob_vocab_id=worst_logprob_idx,
        target_token_id=target_token_id,
        ref_nll=ref_nll,
        cand_nll=cand_nll,
        delta_nll=delta_nll,
        abs_delta_nll=abs_delta_nll,
        ref_target_prob=ref_target_prob,
        cand_target_prob=cand_target_prob,
        ref_target_hit=ref_target_hit,
        cand_target_hit=cand_target_hit,
    )


def compare_position_logits(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    target_token_id: int | None = None,
    use_numpy: bool = True,
) -> PositionMetric:
    """Compute exact full-vocab metrics for one scored position."""
    if use_numpy and _np is not None:
        return _compare_position_numpy(reference, candidate, target_token_id=target_token_id)
    return _compare_position_python(reference, candidate, target_token_id=target_token_id)


@dataclass
class _Neumaier:
    total: float = 0.0
    compensation: float = 0.0
    count: int = 0
    maximum: float | None = None
    minimum: float | None = None

    def add(self, value: float) -> None:
        running = self.total + value
        if abs(self.total) >= abs(value):
            self.compensation += (self.total - running) + value
        else:
            self.compensation += (value - running) + self.total
        self.total = running
        self.count += 1
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        self.minimum = value if self.minimum is None else min(self.minimum, value)

    @property
    def sum(self) -> float:
        return self.total + self.compensation

    @property
    def mean(self) -> float | None:
        return self.sum / self.count if self.count else None


def _safe_exp(value: float | None) -> float | None:
    if value is None:
        return None
    if value > 700.0:
        return None
    if value < -700.0:
        return 0.0
    return math.exp(value)


def _position_snapshot(
    *,
    sample_id: str,
    domain: str | None,
    position: int,
    layer: int,
    step_index: int | None,
    metric: PositionMetric,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "domain": domain,
        "position": position,
        "layer": layer if layer >= 0 else None,
        "step_index": step_index,
        "target_token_id": metric.target_token_id,
        "kl": metric.kl,
        "rmse": metric.rmse,
        "logprob_rmse": metric.logprob_rmse,
        "max_abs_logit_diff": metric.max_abs_logit_diff,
        "worst_logit_vocab_id": metric.worst_logit_vocab_id,
        "worst_logit_ref_value": metric.worst_logit_ref_value,
        "worst_logit_cand_value": metric.worst_logit_cand_value,
        "max_abs_logprob_diff": metric.max_abs_logprob_diff,
        "worst_logprob_vocab_id": metric.worst_logprob_vocab_id,
        "ref_top1": metric.ref_top1,
        "cand_top1": metric.cand_top1,
        "top1_match": metric.top1_match,
        "ref_top1_prob": metric.ref_top1_prob,
        "cand_top1_prob": metric.cand_top1_prob,
        "ref_nll": metric.ref_nll,
        "cand_nll": metric.cand_nll,
        "delta_nll": metric.delta_nll,
        "abs_delta_nll": metric.abs_delta_nll,
    }


@dataclass
class MetricsBucket:
    """Streaming O(1)-memory accumulator across positions (overall or per-task)."""

    measured_positions: int = 0
    top1_matches: int = 0
    nll_positions: int = 0
    ref_target_hits: int = 0
    cand_target_hits: int = 0
    kl: _Neumaier = field(default_factory=_Neumaier)
    rmse: _Neumaier = field(default_factory=_Neumaier)
    mean_sq_logit: _Neumaier = field(default_factory=_Neumaier)
    logprob_rmse: _Neumaier = field(default_factory=_Neumaier)
    mean_sq_logprob: _Neumaier = field(default_factory=_Neumaier)
    ref_nll: _Neumaier = field(default_factory=_Neumaier)
    cand_nll: _Neumaier = field(default_factory=_Neumaier)
    delta_nll: _Neumaier = field(default_factory=_Neumaier)
    abs_delta_nll: _Neumaier = field(default_factory=_Neumaier)
    max_abs_logit_diff: float | None = None
    max_abs_logprob_diff: float | None = None
    kl_limit_exceeded: int = 0
    logprob_limit_exceeded: int = 0
    rmse_limit_exceeded: int = 0
    abs_delta_nll_limit_exceeded: int = 0
    first_top1_divergence: dict[str, Any] | None = None
    first_logprob_divergence: dict[str, Any] | None = None
    worst_by_kl: dict[str, Any] | None = None
    worst_by_rmse: dict[str, Any] | None = None
    worst_by_max_abs_logit_diff: dict[str, Any] | None = None
    worst_by_max_abs_logprob_diff: dict[str, Any] | None = None
    worst_by_abs_delta_nll: dict[str, Any] | None = None
    worst_by_positive_delta_nll: dict[str, Any] | None = None

    def observe(
        self,
        *,
        sample_id: str,
        domain: str | None,
        position: int,
        layer: int,
        step_index: int | None,
        metric: PositionMetric,
        thresholds: ContinuationThresholds,
    ) -> None:
        self.measured_positions += 1
        if metric.top1_match:
            self.top1_matches += 1
        self.kl.add(metric.kl)
        self.rmse.add(metric.rmse)
        self.mean_sq_logit.add(metric.mean_sq_logit_error)
        self.logprob_rmse.add(metric.logprob_rmse)
        self.mean_sq_logprob.add(metric.mean_sq_logprob_error)
        self.max_abs_logit_diff = (
            metric.max_abs_logit_diff
            if self.max_abs_logit_diff is None
            else max(self.max_abs_logit_diff, metric.max_abs_logit_diff)
        )
        self.max_abs_logprob_diff = (
            metric.max_abs_logprob_diff
            if self.max_abs_logprob_diff is None
            else max(self.max_abs_logprob_diff, metric.max_abs_logprob_diff)
        )

        if metric.kl > thresholds.logits.max_kl:
            self.kl_limit_exceeded += 1
        if metric.max_abs_logprob_diff > thresholds.logits.max_abs_logprob_diff:
            self.logprob_limit_exceeded += 1
        if thresholds.max_rmse is not None and metric.rmse > thresholds.max_rmse:
            self.rmse_limit_exceeded += 1

        snapshot = _position_snapshot(
            sample_id=sample_id,
            domain=domain,
            position=position,
            layer=layer,
            step_index=step_index,
            metric=metric,
        )

        if not metric.top1_match and self.first_top1_divergence is None:
            self.first_top1_divergence = {
                "sample_id": sample_id,
                "domain": domain,
                "position": position,
                "layer": layer if layer >= 0 else None,
                "step_index": step_index,
                "target_token_id": metric.target_token_id,
                "reference_token": metric.ref_top1,
                "candidate_token": metric.cand_top1,
                "reference_logprob": metric.ref_top1_logprob,
                "candidate_logprob": metric.cand_top1_logprob,
                "reference_probability": metric.ref_top1_prob,
                "candidate_probability": metric.cand_top1_prob,
                "kl": metric.kl,
            }
        if (
            metric.max_abs_logprob_diff > thresholds.logits.max_abs_logprob_diff
            and self.first_logprob_divergence is None
        ):
            self.first_logprob_divergence = {
                "sample_id": sample_id,
                "domain": domain,
                "position": position,
                "layer": layer if layer >= 0 else None,
                "step_index": step_index,
                "max_abs_logprob_diff": metric.max_abs_logprob_diff,
                "worst_logprob_vocab_id": metric.worst_logprob_vocab_id,
                "reference_token": metric.ref_top1,
                "candidate_token": metric.cand_top1,
                "kl": metric.kl,
            }

        if self.worst_by_kl is None or metric.kl > self.worst_by_kl["kl"]:
            self.worst_by_kl = snapshot
        if self.worst_by_rmse is None or metric.rmse > self.worst_by_rmse["rmse"]:
            self.worst_by_rmse = snapshot
        if (
            self.worst_by_max_abs_logit_diff is None
            or metric.max_abs_logit_diff > self.worst_by_max_abs_logit_diff["max_abs_logit_diff"]
        ):
            self.worst_by_max_abs_logit_diff = snapshot
        if (
            self.worst_by_max_abs_logprob_diff is None
            or metric.max_abs_logprob_diff
            > self.worst_by_max_abs_logprob_diff["max_abs_logprob_diff"]
        ):
            self.worst_by_max_abs_logprob_diff = snapshot

        if metric.target_token_id is not None:
            assert (
                metric.ref_nll is not None
                and metric.cand_nll is not None
                and metric.delta_nll is not None
                and metric.abs_delta_nll is not None
            )
            self.nll_positions += 1
            if metric.ref_target_hit:
                self.ref_target_hits += 1
            if metric.cand_target_hit:
                self.cand_target_hits += 1
            self.ref_nll.add(metric.ref_nll)
            self.cand_nll.add(metric.cand_nll)
            self.delta_nll.add(metric.delta_nll)
            self.abs_delta_nll.add(metric.abs_delta_nll)
            if (
                thresholds.max_abs_delta_nll is not None
                and metric.abs_delta_nll > thresholds.max_abs_delta_nll
            ):
                self.abs_delta_nll_limit_exceeded += 1
            if (
                self.worst_by_abs_delta_nll is None
                or metric.abs_delta_nll > self.worst_by_abs_delta_nll["abs_delta_nll"]
            ):
                self.worst_by_abs_delta_nll = snapshot
            if (
                self.worst_by_positive_delta_nll is None
                or metric.delta_nll > self.worst_by_positive_delta_nll["delta_nll"]
            ):
                self.worst_by_positive_delta_nll = snapshot

    def summary(self) -> dict[str, Any]:
        measured = self.measured_positions
        global_rmse = (
            math.sqrt(self.mean_sq_logit.mean) if self.mean_sq_logit.mean is not None else None
        )
        global_lp_rmse = (
            math.sqrt(self.mean_sq_logprob.mean)
            if self.mean_sq_logprob.mean is not None
            else None
        )
        nll_count = self.nll_positions
        nll_summary: dict[str, Any] = {
            "positions": nll_count,
            "ref_mean": self.ref_nll.mean,
            "cand_mean": self.cand_nll.mean,
            "ref_perplexity": _safe_exp(self.ref_nll.mean),
            "cand_perplexity": _safe_exp(self.cand_nll.mean),
            "perplexity_ratio": _safe_exp(self.delta_nll.mean),
            "mean_delta_nll": self.delta_nll.mean,
            "mean_abs_delta_nll": self.abs_delta_nll.mean,
            "max_abs_delta_nll": self.abs_delta_nll.maximum,
            "max_positive_delta_nll": self.delta_nll.maximum,
            "max_negative_delta_nll": self.delta_nll.minimum,
            "ref_target_top1_rate": self.ref_target_hits / nll_count if nll_count else None,
            "cand_target_top1_rate": self.cand_target_hits / nll_count if nll_count else None,
        }
        return {
            "measured_positions": measured,
            "top1_agreement": {
                "matches": self.top1_matches,
                "total": measured,
                "rate": self.top1_matches / measured if measured else None,
            },
            "kl": {
                "mean": self.kl.mean,
                "max": self.kl.maximum,
            },
            "rmse": {
                "mean": self.rmse.mean,
                "global_rms": global_rmse,
                "max": self.rmse.maximum,
            },
            "logprob_rmse": {
                "mean": self.logprob_rmse.mean,
                "global_rms": global_lp_rmse,
                "max": self.logprob_rmse.maximum,
            },
            "max_abs_logit_diff": self.max_abs_logit_diff,
            "max_abs_logprob_diff": self.max_abs_logprob_diff,
            "next_token_nll": nll_summary,
            "limit_exceeded_positions": {
                "kl": self.kl_limit_exceeded,
                "logprob_diff": self.logprob_limit_exceeded,
                "rmse": self.rmse_limit_exceeded,
                "abs_delta_nll": self.abs_delta_nll_limit_exceeded,
            },
            "first_top1_divergence": self.first_top1_divergence,
            "first_logprob_divergence": self.first_logprob_divergence,
            "max_divergence_positions": {
                "by_kl": self.worst_by_kl,
                "by_rmse": self.worst_by_rmse,
                "by_max_abs_logit_diff": self.worst_by_max_abs_logit_diff,
                "by_max_abs_logprob_diff": self.worst_by_max_abs_logprob_diff,
                "by_abs_delta_nll": self.worst_by_abs_delta_nll,
                "by_positive_delta_nll": self.worst_by_positive_delta_nll,
            },
        }
