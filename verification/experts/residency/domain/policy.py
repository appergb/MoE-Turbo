"""Exact C++ residency policy constants and pure math helpers.

Mapped directly from:
- ``inference/experts/residency/history.hpp``
- ``upstream/patches/dispatch.patch``
- ``.work/polystrata/engine/src/poly/runtime.hpp``
- ``.work/polystrata/engine/src/poly/engine.cpp`` (``Engine::follow``, ``Engine::rank_swaps_fast``)
"""

from __future__ import annotations

import math

NUM_LAYERS = 40
EXPERTS_PER_LAYER = 256
TOTAL_EXPERTS = NUM_LAYERS * EXPERTS_PER_LAYER
DEFAULT_TOP_K = 8

# Logical weight-size estimate from docs/architecture/INFERENCE.md:
# 3 * 2048 * 512 weights * 4.5 bits / 8 = 1,769,472 bytes = 1.6875 MiB.
# Explicit model constant only (not a measured GGUF tensor size).
DEFAULT_EXPERT_MIB = 1.6875

# C++ runtime.hpp / history.hpp / engine.cpp constants.
CPP_SWAP_MIN = 2.0
CPP_DEFAULT_HALF_LIFE = 128
CPP_DEFAULT_TRADES = 64
CPP_ONCE_CAP = 16
CPP_ONCE_MIN_CAND = 1.0
CPP_ONCE_MAX_VICTIM = 0.5
CPP_ONCE_MARGIN = 1.0

CPP_MIN_HALF_LIFE = 1
CPP_MAX_HALF_LIFE = 4096
CPP_MIN_TRADES = 0  # 0 = static counterfactual baseline; C++ MOE_TURBO_TRADES uses 1..64
CPP_MAX_TRADES = 64
CPP_MIN_DISCOUNT = 0
CPP_MAX_DISCOUNT = 100


def credit(occurrences: int, duplicate_discount: int) -> float:
    """Exact ``moe_turbo::residency::Policy::credit(int occurrences)`` formula."""
    if occurrences < 2 or duplicate_discount == 0:
        return float(occurrences)
    return 1.0 + (occurrences - 1) * (0.01 * (100 - duplicate_discount))


def decay_factor(written: float, half_life: int) -> float:
    """Exact ``std::exp2(-written / swap_half)`` decay multiplier."""
    if written <= 0.0:
        return 1.0
    return math.pow(2.0, -written / float(half_life))


def inferred_rows_for_round(
    total_occurrences: int,
    *,
    num_layers: int = NUM_LAYERS,
    top_k: int = DEFAULT_TOP_K,
) -> float:
    """Estimate rows/tokens in a round from total occurrences across layers."""
    denom = num_layers * top_k
    if denom <= 0:
        return 1.0
    return total_occurrences / float(denom)


def round_written_units(
    total_occurrences: int,
    *,
    decay_units: str,
    written_per_round: float | None = None,
    num_layers: int = NUM_LAYERS,
    top_k: int = DEFAULT_TOP_K,
) -> float:
    """Determine ``written`` token units for ``exp2(-written / half_life)``."""
    if decay_units == "round":
        return 1.0
    if decay_units == "fixed":
        if written_per_round is None or written_per_round <= 0.0 or not math.isfinite(
            written_per_round
        ):
            raise ValueError("written_per_round must be a finite positive number when fixed")
        return float(written_per_round)
    if decay_units == "inferred-rows":
        inferred = inferred_rows_for_round(total_occurrences, num_layers=num_layers, top_k=top_k)
        return inferred if inferred > 0.0 else 1.0
    raise ValueError(f"unsupported decay_units: {decay_units!r}")
