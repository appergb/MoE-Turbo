"""Bounded numeric diagnostics for a slice that already failed byte equality."""

from __future__ import annotations

import math
import struct
from pathlib import Path

from .capture import CaptureError


def section_error(
    reference: Path,
    candidate: Path,
    start: int,
    other_start: int,
    length: int,
    *,
    dtype: str,
) -> dict:
    code, width = {"f16": ("e", 2), "f32": ("f", 4)}[dtype]
    if min(start, other_start) < 0 or length <= 0 or length % width:
        raise CaptureError("Invalid floating-point slice")
    changed = nonfinite_ref = nonfinite_cand = finite = 0
    peak = squared = norm = 0.0
    with reference.open("rb") as a, candidate.open("rb") as b:
        a.seek(start)
        b.seek(other_start)
        left = length
        while left:
            take = min(left, 64 * 1024)
            x, y = a.read(take), b.read(take)
            if len(x) != take or len(y) != take:
                raise CaptureError("Truncated floating-point slice")
            fmt = f"<{take // width}{code}"
            for u, v in zip(struct.unpack(fmt, x), struct.unpack(fmt, y), strict=True):
                if not (math.isfinite(u) and math.isfinite(v)):
                    nonfinite_ref += not math.isfinite(u)
                    nonfinite_cand += not math.isfinite(v)
                    continue
                delta = abs(v - u)
                peak = max(peak, delta)
                squared += delta * delta
                norm += u * u
                changed += u != v
                finite += 1
            left -= take
    return {
        "dtype": dtype,
        "elements": length // width,
        "finite_pairs": finite,
        "changed_finite_pairs": changed,
        "reference_nonfinite": nonfinite_ref,
        "candidate_nonfinite": nonfinite_cand,
        "max_absolute": peak if finite else None,
        "rms": math.sqrt(squared / finite) if finite else None,
        "relative_l2": math.sqrt(squared / norm) if norm else None,
    }
