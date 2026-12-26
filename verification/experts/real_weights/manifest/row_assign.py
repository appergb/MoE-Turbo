"""Deterministic, duplicate-free synthetic row assignment for MTHOT cold experts.

MTHOT records only per-round per-expert total occurrence counts (`occ`) and
residency (`res`). It does NOT record which token row selected which expert or
within-row ordering. This module constructs a mathematically consistent,
deterministic row assignment where:
- every expert with multiplicity ``m`` appears on exactly ``m`` distinct rows
  (zero duplicate experts within any row),
- every row receives at most ``top_k`` cold jobs (guaranteed whenever
  ``max(m) <= rows`` and ``sum(m) <= rows * top_k`` by least-loaded balancing),
- resulting jobs are sorted by non-decreasing ``row`` to satisfy
  ``strata::poly::cpu_experts()``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from ..domain.models import ExpertEntry, JobSpec


def _tie_key(seed: int, case_tag: str, expert: int, row: int) -> bytes:
    payload = f"{seed}:{case_tag}:{expert}:{row}".encode("ascii")
    return hashlib.sha256(payload).digest()[:8]


def assign_cold_jobs(
    *,
    layer: int,
    rows: int,
    expert_multiplicities: Sequence[tuple[int, int]],
    seed: int,
    case_tag: str,
    experts_per_layer: int = 256,
    top_k: int = 8,
) -> tuple[tuple[ExpertEntry, ...], tuple[JobSpec, ...]]:
    """Assign each ``(expert, multiplicity)`` to ``multiplicity`` distinct rows.

    Returns ``(experts, jobs)`` where ``experts`` is sorted by ascending ``idx``
    and ``jobs`` is sorted by ``(row, idx)``.
    """
    if rows < 1 or rows > 16:
        raise ValueError(f"rows must be in 1..16, got {rows}")
    if not expert_multiplicities:
        raise ValueError("expert_multiplicities must be non-empty")

    seen_experts: set[int] = set()
    total_jobs = 0
    for expert, mult in expert_multiplicities:
        if not (0 <= expert < experts_per_layer):
            raise ValueError(f"expert {expert} out of 0..{experts_per_layer - 1}")
        if expert in seen_experts:
            raise ValueError(f"duplicate expert {expert} in expert_multiplicities")
        if not (1 <= mult <= rows):
            raise ValueError(f"expert {expert} multiplicity {mult} outside 1..{rows}")
        seen_experts.add(expert)
        total_jobs += mult

    max_capacity = rows * top_k
    if total_jobs > max_capacity:
        raise ValueError(
            f"total cold jobs ({total_jobs}) exceeds rows * top_k ({rows} * {top_k} = {max_capacity})"
        )

    base_idx = layer * experts_per_layer
    # Place highest-multiplicity experts first; least-loaded bin assignment keeps
    # max(load) - min(load) <= 1 at every step, guaranteeing max(load) <= top_k.
    ordered_for_placement = sorted(
        expert_multiplicities,
        key=lambda item: (-item[1], item[0]),
    )
    row_loads = [0] * rows
    row_assignments: list[list[int]] = [[] for _ in range(rows)]

    for expert, mult in ordered_for_placement:
        ranked_rows = sorted(
            range(rows),
            key=lambda r: (row_loads[r], _tie_key(seed, case_tag, expert, r), r),
        )
        chosen = ranked_rows[:mult]
        for r in chosen:
            row_loads[r] += 1
            row_assignments[r].append(expert)

    experts_out = tuple(
        ExpertEntry(idx=base_idx + expert, expert=expert, multiplicity=mult)
        for expert, mult in sorted(expert_multiplicities, key=lambda item: item[0])
    )
    jobs_list: list[JobSpec] = []
    for r in range(rows):
        if len(row_assignments[r]) > top_k:
            raise AssertionError(f"row {r} load {len(row_assignments[r])} exceeded top_k={top_k}")
        if len(set(row_assignments[r])) != len(row_assignments[r]):
            raise AssertionError(f"duplicate expert assigned to row {r}")
        for expert in sorted(row_assignments[r]):
            jobs_list.append(JobSpec(row=r, idx=base_idx + expert, expert=expert))

    return experts_out, tuple(jobs_list)
