"""Paired binary success-rate statistics with conservative one-sided confidence bounds."""

from __future__ import annotations

import math


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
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
        coefficient = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        coefficient = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b) for positive a, b and x in [0, 1]."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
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


def beta_ppf(probability: float, a: float, b: float) -> float:
    """Quantile of Beta(a, b) via bisection on the regularized incomplete beta."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between 0 and 1")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
    lower = 0.0
    upper = 1.0
    for _ in range(100):
        middle = (lower + upper) / 2.0
        if regularized_incomplete_beta(a, b, middle) < probability:
            lower = middle
        else:
            upper = middle
        if upper - lower <= 1e-15:
            break
    return (lower + upper) / 2.0


def clopper_pearson_upper(successes: int, trials: int, alpha: float) -> float:
    """One-sided (1 - alpha) upper bound for a binomial proportion."""
    _validate_binomial(successes, trials)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if successes >= trials:
        return 1.0
    return beta_ppf(1.0 - alpha, successes + 1.0, trials - successes)


def clopper_pearson_lower(successes: int, trials: int, alpha: float) -> float:
    """One-sided (1 - alpha) lower bound for a binomial proportion."""
    _validate_binomial(successes, trials)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if successes <= 0:
        return 0.0
    return beta_ppf(alpha, successes, trials - successes + 1.0)


def _validate_binomial(successes: int, trials: int) -> None:
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("counts must be integers")
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise TypeError("counts must be integers")
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials and trials > 0")


def paired_degradation_upper_bound(
    reference_only_degraded: int,
    candidate_only_improved: int,
    pairs: int,
    alpha: float = 0.05,
) -> float:
    """One-sided 95% upper bound on p_ref_success - p_candidate_success.

    Uses Bonferroni simultaneous Clopper-Pearson bounds on the two discordant
    probabilities (each at alpha/2), so the upper bound holds for any dependence
    between the paired outcomes.
    """
    _validate_binomial(reference_only_degraded, pairs)
    if isinstance(candidate_only_improved, bool) or not isinstance(
        candidate_only_improved, int
    ):
        raise TypeError("counts must be integers")
    if candidate_only_improved < 0 or (
        reference_only_degraded + candidate_only_improved > pairs
    ):
        raise ValueError("discordant counts must sum to at most the number of pairs")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    half = alpha / 2.0
    upper_degraded = clopper_pearson_upper(reference_only_degraded, pairs, half)
    lower_improved = clopper_pearson_lower(candidate_only_improved, pairs, half)
    return max(-1.0, min(1.0, upper_degraded - lower_improved))
