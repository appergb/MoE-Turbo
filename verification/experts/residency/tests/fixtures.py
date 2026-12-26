"""Synthetic MTHOT trace builders for unit, parity, causality, and performance tests.

All generated data is explicitly synthetic and contains no real model runs.
"""

from __future__ import annotations

import random
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path

from verification.experts.residency.domain.models import ParseMetadata, TraceData
from verification.experts.residency.domain.policy import EXPERTS_PER_LAYER, NUM_LAYERS

RoundEntry = tuple[int, int, int]  # (idx, occ, res)


def format_mthot_line(entries: Sequence[RoundEntry], *, prefix: str = "") -> str:
    body = " ".join(f"{idx},{occ},{res}" for idx, occ, res in sorted(entries, key=lambda x: x[0]))
    return f"{prefix}MTHOT {body}"


def write_mthot_log(
    path: Path,
    rounds: Sequence[Sequence[RoundEntry]],
    *,
    prefix_fn: Callable[[int], str] | None = None,
    noise_before: Sequence[str] = (),
    noise_between: Callable[[int], Sequence[str]] | None = None,
    crlf: bool = False,
) -> Path:
    sep = "\r\n" if crlf else "\n"
    lines: list[str] = list(noise_before)
    for r, entries in enumerate(rounds):
        prefix = prefix_fn(r) if prefix_fn is not None else ""
        lines.append(format_mthot_line(entries, prefix=prefix))
        if noise_between is not None:
            lines.extend(noise_between(r))
    path.write_bytes((sep.join(lines) + sep).encode("utf-8"))
    return path


def build_trace_from_rounds(
    rounds: Sequence[Sequence[RoundEntry]],
    *,
    num_layers: int = NUM_LAYERS,
    experts_per_layer: int = EXPERTS_PER_LAYER,
    source_name: str = "synthetic.log",
) -> TraceData:
    offsets = array("I", [0])
    indices = array("H")
    occurrences = array("I")
    residents = array("B")
    line_numbers = array("I")

    for r_idx, entries in enumerate(rounds, start=1):
        for idx, occ, res in sorted(entries, key=lambda x: x[0]):
            indices.append(idx)
            occurrences.append(occ)
            residents.append(res)
        offsets.append(len(indices))
        line_numbers.append(r_idx)

    meta = ParseMetadata(
        source_name=source_name,
        total_lines_read=len(rounds),
        mthot_rounds=len(rounds),
        prefixed_mthot_lines=0,
        ignored_non_mthot_lines=0,
        total_entries=len(indices),
        trace_sha256="0" * 64,
    )
    return TraceData(
        offsets=offsets,
        indices=indices,
        occurrences=occurrences,
        residents=residents,
        line_numbers=line_numbers,
        metadata=meta,
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
    )


def make_synthetic_workload_rounds(
    num_rounds: int,
    *,
    seed: int = 42,
    num_layers: int = NUM_LAYERS,
    experts_per_layer: int = EXPERTS_PER_LAYER,
    top_k: int = 8,
    rows_per_round: int = 1,
    hot_set_size: int = 16,
    shift_at: int | None = None,
) -> list[list[RoundEntry]]:
    """Generate a realistic skewed synthetic trace with optional mid-run working-set shift."""
    rng = random.Random(seed)
    rounds: list[list[RoundEntry]] = []
    # Fixed synthetic observed resident set for testing observe(): first 12 experts per layer
    obs_res_cap = 12

    for r in range(num_rounds):
        shifted = shift_at is not None and r >= shift_at
        hot_base = 32 if shifted else 0
        entries: list[RoundEntry] = []
        for layer in range(num_layers):
            counts: dict[int, int] = {}
            # Layer 0 has higher cold spread to test slowest-layer pressure detection
            cold_prob = 0.45 if layer == 0 else 0.15
            for _ in range(rows_per_round):
                picked: set[int] = set()
                while len(picked) < top_k:
                    if rng.random() > cold_prob:
                        e = (hot_base + rng.randrange(hot_set_size)) % experts_per_layer
                    else:
                        e = rng.randrange(experts_per_layer)
                    picked.add(e)
                for e in picked:
                    counts[e] = counts.get(e, 0) + 1
            base = layer * experts_per_layer
            for e in sorted(counts):
                res = 1 if (e < obs_res_cap and not (shifted and e < 4)) else 0
                entries.append((base + e, counts[e], res))
        rounds.append(entries)
    return rounds


def make_markov_cycle_rounds(
    num_rounds: int,
    *,
    num_layers: int = NUM_LAYERS,
    experts_per_layer: int = EXPERTS_PER_LAYER,
    cycle_len: int = 3,
    top_k: int = 8,
) -> list[list[RoundEntry]]:
    """Deterministic cyclic sequence where round r uses disjoint experts from round r-1."""
    rounds: list[list[RoundEntry]] = []
    for r in range(num_rounds):
        phase = r % cycle_len
        entries: list[RoundEntry] = []
        for layer in range(num_layers):
            base = layer * experts_per_layer
            start_e = phase * top_k
            for k in range(top_k):
                e = start_e + k
                res = 1 if phase == 0 else 0
                entries.append((base + e, 1, res))
        rounds.append(entries)
    return rounds
