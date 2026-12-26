"""Pure statistical functions (Python stdlib only) for acceptance measurements."""

from __future__ import annotations

import array
import hashlib
import math
import sys
from collections.abc import Sequence
from statistics import fmean, median, stdev
from typing import Any


def token_digest(ids: Sequence[int]) -> str:
    """Compute little-endian uint32 SHA-256 digest matching verification.workloads.run."""
    values = array.array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values).hexdigest()


def _betacf(a: float, b: float, x: float) -> float:
    max_iterations = 400
    epsilon = 3e-14
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        coeff = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + coeff * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coeff / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        coeff = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + coeff * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coeff / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(log_beta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _betacf(a, b, x) / a
    else:
        value = 1.0 - front * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, value))


def student_t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (p = 0.975) via exact incomplete beta inversion."""
    if df < 1:
        raise ValueError("df must be >= 1")
    # Two-tailed area P(|T| >= t) = I_{df / (df + t^2)}(df / 2, 1 / 2) = 0.05.
    target = 0.05
    lo = 0.0
    hi = 1.0
    while _regularized_incomplete_beta(df / 2.0, 0.5, df / (df + hi * hi)) > target:
        hi *= 2.0
    for _ in range(90):
        mid = (lo + hi) / 2.0
        tail = _regularized_incomplete_beta(df / 2.0, 0.5, df / (df + mid * mid))
        if tail > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12:
            break
    return (lo + hi) / 2.0


def percentile_nearest_rank(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return float(ordered[index])


def summarize_rates(
    per_run_rates: Sequence[float],
    *,
    total_tokens: int | None = None,
    total_seconds: float | None = None,
    total_steps: int | None = None,
) -> dict[str, Any]:
    """Summarize throughput rates with repeat mean, total tokens/sec, median, and 95% CI."""
    n = len(per_run_rates)
    if n == 0:
        return {
            "n": 0,
            "repeat_mean": None,
            "total_tokens_per_s": None,
            "total_steps_per_s": None,
            "median": None,
            "min": None,
            "max": None,
            "stdev": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean_val = fmean(per_run_rates)
    med_val = float(median(per_run_rates))
    min_val = float(min(per_run_rates))
    max_val = float(max(per_run_rates))
    sd_val: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    if n >= 2:
        sd_val = float(stdev(per_run_rates))
        half = student_t_critical_95(n - 1) * (sd_val / math.sqrt(n))
        ci_low = mean_val - half
        ci_high = mean_val + half

    total_tps = (
        total_tokens / total_seconds
        if total_tokens is not None and total_seconds is not None and total_seconds > 0.0
        else None
    )
    steps_tps = (
        total_steps / total_seconds
        if total_steps is not None and total_seconds is not None and total_seconds > 0.0
        else None
    )
    return {
        "n": n,
        "repeat_mean": round(mean_val, 4),
        "total_tokens_per_s": round(total_tps, 4) if total_tps is not None else None,
        "total_steps_per_s": round(steps_tps, 4) if steps_tps is not None else None,
        "median": round(med_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "stdev": round(sd_val, 4) if sd_val is not None else None,
        "ci95_low": round(ci_low, 4) if ci_low is not None else None,
        "ci95_high": round(ci_high, 4) if ci_high is not None else None,
    }


def summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    """Summarize latency series (ms) with mean, median, P95, P99, min, max, and 95% CI."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
            "stdev": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean_val = fmean(values)
    sd_val: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    if n >= 2:
        sd_val = float(stdev(values))
        half = student_t_critical_95(n - 1) * (sd_val / math.sqrt(n))
        ci_low = mean_val - half
        ci_high = mean_val + half
    p95 = percentile_nearest_rank(values, 0.95)
    p99 = percentile_nearest_rank(values, 0.99)
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "median": round(float(median(values)), 4),
        "p95": round(p95, 4) if p95 is not None else None,
        "p99": round(p99, 4) if p99 is not None else None,
        "min": round(float(min(values)), 4),
        "max": round(float(max(values)), 4),
        "stdev": round(sd_val, 4) if sd_val is not None else None,
        "ci95_low": round(ci_low, 4) if ci_low is not None else None,
        "ci95_high": round(ci_high, 4) if ci_high is not None else None,
    }
