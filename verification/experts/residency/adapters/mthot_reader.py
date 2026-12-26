"""Streaming binary reader for MTHOT expert residency logs.

Privacy and integrity invariants:
- Reads log files as raw bytes; non-MTHOT lines and stderr prefixes are immediately
  discarded and never decoded, stored, echoed, or serialized.
- Strictly validates every MTHOT record against ``inference/experts/residency/history.hpp``:
  each tuple must be ``<idx>,<occ>,<res>`` with ``0 <= idx < 10240``, ``occ >= 1``,
  ``res in {0, 1}``, and strictly ascending ``idx`` within each round.
- Any truncated, malformed, out-of-range, duplicate, non-ascending, empty, or mid-line
  interleaved MTHOT record raises ``CorruptTraceError`` with structural details only.
"""

from __future__ import annotations

import gzip
import hashlib
import sys
from array import array
from pathlib import Path

from ..domain.models import CorruptTraceError, ParseMetadata, TraceData
from ..domain.policy import EXPERTS_PER_LAYER, NUM_LAYERS

_MARKER = b"MTHOT"
_MARKER_LEN = len(_MARKER)
_UINT32_MAX = 0xFFFFFFFF


def _looks_like_tuple_attempt(rest: bytes) -> bool:
    """Return True if the first token after a prefixed MTHOT looks like a tuple."""
    if not rest:
        return False
    first_space = rest.find(b" ")
    first_tab = rest.find(b"\t")
    if first_space == -1:
        end = first_tab
    elif first_tab == -1:
        end = first_space
    else:
        end = min(first_space, first_tab)
    tok = rest if end == -1 else rest[:end]
    if b"," not in tok:
        return False
    b0 = tok[0]
    return (48 <= b0 <= 57) or b0 in (43, 45)  # '0'..'9', '+', '-'


def _extract_mthot_payload(line: bytes) -> tuple[bytes | None, bool]:
    """Extract raw MTHOT payload bytes from a single line without retaining any prefix.

    Returns ``(payload, was_prefixed)``. ``payload is None`` means non-MTHOT line.
    """
    stripped = line.lstrip(b" \t")
    if stripped.startswith(_MARKER) and (
        len(stripped) == _MARKER_LEN or stripped[_MARKER_LEN : _MARKER_LEN + 1] in (b" ", b"\t")
    ):
        return stripped[_MARKER_LEN:], False

    search_from = 0
    n = len(line)
    while True:
        pos = line.find(_MARKER, search_from)
        if pos == -1:
            return None, False
        end = pos + _MARKER_LEN
        if end < n and line[end : end + 1] in (b" ", b"\t"):
            rest = line[end:].lstrip(b" \t")
            if _looks_like_tuple_attempt(rest):
                return rest, True
        search_from = pos + 1


def _canonical_bytes(arr: array) -> bytes:
    if sys.byteorder == "little":
        return arr.tobytes()
    copied = array(arr.typecode, arr)
    copied.byteswap()
    return copied.tobytes()


class MthotLogReader:
    """Concrete ``TraceReader`` reading ONLY MTHOT records from a log file."""

    def __init__(
        self,
        *,
        num_layers: int = NUM_LAYERS,
        experts_per_layer: int = EXPERTS_PER_LAYER,
    ) -> None:
        self._num_layers = num_layers
        self._experts_per_layer = experts_per_layer
        self._total_experts = num_layers * experts_per_layer

    def read(self, path: Path, *, max_line_bytes: int = 16 * 1024 * 1024) -> TraceData:
        if max_line_bytes < 64:
            raise ValueError(f"max_line_bytes must be >= 64, got {max_line_bytes}")
        if not path.is_file():
            raise FileNotFoundError(f"trace log not found: {path}")

        offsets = array("I", [0])
        indices = array("H")
        occurrences = array("I")
        residents = array("B")
        line_numbers = array("I")

        total_lines = 0
        prefixed_lines = 0
        ignored_lines = 0
        total_experts = self._total_experts
        append_idx = indices.append
        append_occ = occurrences.append
        append_res = residents.append

        with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as fh:
            while True:
                raw = fh.readline(max_line_bytes + 1)
                if not raw:
                    break
                total_lines += 1
                if len(raw) > max_line_bytes and not raw.endswith(b"\n"):
                    raise CorruptTraceError(
                        f"line {total_lines}: exceeds max_line_bytes ({max_line_bytes})"
                    )
                if _MARKER not in raw:
                    ignored_lines += 1
                    continue

                if raw.endswith(b"\n"):
                    raw = raw[:-1]
                    if raw.endswith(b"\r"):
                        raw = raw[:-1]

                payload, was_prefixed = _extract_mthot_payload(raw)
                if payload is None:
                    ignored_lines += 1
                    continue

                if b"\t" in payload:
                    payload = payload.replace(b"\t", b" ")

                tokens = payload.split(b" ")
                prev_idx = -1
                round_count = 0
                field_num = 0

                for tok in tokens:
                    if not tok:
                        continue
                    field_num += 1
                    c1 = tok.find(b",")
                    if c1 <= 0:
                        raise CorruptTraceError(
                            f"line {total_lines}: malformed MTHOT tuple at field #{field_num}"
                        )
                    c2 = tok.find(b",", c1 + 1)
                    if c2 <= c1 + 1 or tok.find(b",", c2 + 1) != -1:
                        raise CorruptTraceError(
                            f"line {total_lines}: malformed MTHOT tuple at field #{field_num}"
                        )
                    b_idx = tok[:c1]
                    b_occ = tok[c1 + 1 : c2]
                    b_res = tok[c2 + 1 :]
                    if not (b_idx.isdigit() and b_occ.isdigit() and b_res.isdigit()):
                        raise CorruptTraceError(
                            f"line {total_lines}: non-numeric or interleaved token at field #{field_num}"
                        )

                    idx = int(b_idx)
                    if idx >= total_experts:
                        raise CorruptTraceError(
                            f"line {total_lines}: expert id {idx} out of range 0..{total_experts - 1} "
                            f"at field #{field_num}"
                        )
                    if idx <= prev_idx:
                        reason = "duplicate" if idx == prev_idx else "non-ascending (interleaved)"
                        raise CorruptTraceError(
                            f"line {total_lines}: {reason} expert id {idx} after {prev_idx} "
                            f"at field #{field_num}"
                        )

                    occ = int(b_occ)
                    if occ < 1 or occ > _UINT32_MAX:
                        raise CorruptTraceError(
                            f"line {total_lines}: invalid occurrence count {occ} at field #{field_num}"
                        )

                    if b_res == b"0":
                        res = 0
                    elif b_res == b"1":
                        res = 1
                    else:
                        raise CorruptTraceError(
                            f"line {total_lines}: resident flag must be 0 or 1 at field #{field_num}"
                        )

                    append_idx(idx)
                    append_occ(occ)
                    append_res(res)
                    prev_idx = idx
                    round_count += 1

                if round_count == 0:
                    raise CorruptTraceError(f"line {total_lines}: empty MTHOT record")

                if was_prefixed:
                    prefixed_lines += 1
                offsets.append(len(indices))
                line_numbers.append(total_lines)

        num_rounds = len(offsets) - 1
        if num_rounds == 0:
            raise CorruptTraceError("no valid MTHOT records found in log file")

        hasher = hashlib.sha256()
        hasher.update(f"{self._num_layers}:{self._experts_per_layer}:{num_rounds}:".encode("ascii"))
        hasher.update(_canonical_bytes(offsets))
        hasher.update(_canonical_bytes(indices))
        hasher.update(_canonical_bytes(occurrences))
        hasher.update(residents.tobytes())

        metadata = ParseMetadata(
            source_name=path.name,
            total_lines_read=total_lines,
            mthot_rounds=num_rounds,
            prefixed_mthot_lines=prefixed_lines,
            ignored_non_mthot_lines=ignored_lines,
            total_entries=len(indices),
            trace_sha256=hasher.hexdigest(),
        )
        return TraceData(
            offsets=offsets,
            indices=indices,
            occurrences=occurrences,
            residents=residents,
            line_numbers=line_numbers,
            metadata=metadata,
            num_layers=self._num_layers,
            experts_per_layer=self._experts_per_layer,
        )
