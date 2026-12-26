"""Parser and strict comparator for the upstream engine's SAVE session files.

The upstream ``--serve`` protocol already exposes an exact state snapshot via
``SAVE <path>``: a versioned frame, ``Conversations::save()`` bytes (tokens,
per-checkpoint FP32 recurrent states including GDN/conv/index tails, and the
KV rows from ``save_rows()``), and a 64-bit trailer hash.  This module parses
that format without needing any source patch so it can serve as the simple
reusable fallback and as a cross-check for the state probe.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAGIC = b"POLYSES1"
FRAME_HEADER = 16  # magic + binds
TRAILER = 8
MASK64 = (1 << 64) - 1
P1 = 0x9E3779B185EBCA87
P2 = 0xC2B2AE3D27D4EB4F
P3 = 0x165667B19E3779F9
P4 = 0x85EBCA77C2B2AE63
P5 = 0x27D4EB2F165667C5


class SessionFormatError(ValueError):
    """The file is not a valid upstream SAVE session."""


def _rotl(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (64 - shift))) & MASK64


def _round1(acc: int, word: int) -> int:
    return (_rotl((acc + word * P2) & MASK64, 31) * P1) & MASK64


class SessionHasher:
    """Python port of ``strata::core::SessionHasher`` (64-bit trailer hash)."""

    def __init__(self, seed: int = 0) -> None:
        self.lanes = [
            (seed + P1 + P2) & MASK64,
            (seed + P2) & MASK64,
            seed & MASK64,
            (seed - P1) & MASK64,
        ]
        self.pending = bytearray(32)
        self.npending = 0
        self.total = 0

    def _block(self, data: bytes | bytearray) -> None:
        for i in range(4):
            word = int.from_bytes(data[8 * i : 8 * i + 8], "little")
            self.lanes[i] = _round1(self.lanes[i], word)

    def update(self, data: bytes | bytearray | memoryview) -> None:
        view = memoryview(data)
        n = len(view)
        self.total = (self.total + n) & MASK64
        pos = 0
        if self.npending:
            take = min(n, 32 - self.npending)
            self.pending[self.npending : self.npending + take] = view[pos : pos + take]
            self.npending += take
            pos += take
            n -= take
            if self.npending < 32:
                return
            self._block(self.pending)
            self.npending = 0
        while n >= 32:
            self._block(view[pos : pos + 32])
            pos += 32
            n -= 32
        if n:
            self.pending[0:n] = view[pos : pos + n]
            self.npending = n
        else:
            self.npending = 0

    def digest(self) -> int:
        h = (
            _rotl(self.lanes[0], 1)
            + _rotl(self.lanes[1], 7)
            + _rotl(self.lanes[2], 12)
            + _rotl(self.lanes[3], 18)
        ) & MASK64
        for lane in self.lanes:
            h ^= _round1(0, lane)
            h = (h * P1 + P4) & MASK64
        h = (h + self.total) & MASK64
        i = 0
        while i + 8 <= self.npending:
            word = int.from_bytes(self.pending[i : i + 8], "little")
            h ^= _round1(0, word)
            h = (_rotl(h, 27) * P1 + P4) & MASK64
            i += 8
        while i < self.npending:
            h ^= (self.pending[i] * P5) & MASK64
            h = (_rotl(h, 11) * P1) & MASK64
            i += 1
        h ^= h >> 33
        h = (h * P2) & MASK64
        h ^= h >> 29
        h = (h * P3) & MASK64
        h ^= h >> 32
        return h & MASK64


def _hash_range(handle: Any, offset: int, length: int) -> tuple[str, int]:
    handle.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining:
        data = handle.read(min(1 << 20, remaining))
        if not data:
            raise SessionFormatError("unexpected end of session file")
        digest.update(data)
        remaining -= len(data)
    return digest.hexdigest(), length


def _first_diff(a: Path, off_a: int, b: Path, off_b: int, length: int) -> int | None:
    with a.open("rb") as fa, b.open("rb") as fb:
        fa.seek(off_a)
        fb.seek(off_b)
        pos = 0
        while pos < length:
            want = min(1 << 20, length - pos)
            da = fa.read(want)
            db = fb.read(want)
            if len(da) != want or len(db) != want:
                return pos
            if da != db:
                for i, (x, y) in enumerate(zip(da, db)):
                    if x != y:
                        return pos + i
                return pos
            pos += want
    return None


@dataclass(frozen=True)
class SessionFile:
    path: Path
    size: int
    binds: int
    row_bytes: int
    state_bytes: int
    tokens_count: int
    prompt: int
    marks_count: int
    piece_rows: int
    tokens: tuple[int, ...]
    mark_positions: tuple[int, ...]
    mark_state_offsets: tuple[int, ...]
    mark_state_hashes: tuple[str, ...]
    rows_offset: int
    rows_hash: str
    trailer_hash: int
    computed_hash: int
    hash_ok: bool
    problems: tuple[str, ...]

    @property
    def rows_bytes(self) -> int:
        return self.tokens_count * self.row_bytes

    def validate(self) -> None:
        if self.problems:
            raise SessionFormatError("; ".join(self.problems))


def parse_session(path: str | Path) -> SessionFile:
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise SessionFormatError(f"cannot stat {path}: {exc}") from exc
    if size < FRAME_HEADER + 48 + TRAILER:
        raise SessionFormatError("session file is too short")
    with path.open("rb") as handle:
        frame = handle.read(FRAME_HEADER)
        if len(frame) != FRAME_HEADER or frame[:8] != MAGIC:
            raise SessionFormatError("not a strata-poly session file (bad magic)")
        binds = struct.unpack_from("<Q", frame, 8)[0]
        body_size = size - FRAME_HEADER - TRAILER
        saved = handle.read(48)
        if len(saved) != 48:
            raise SessionFormatError("truncated Saved header")
        row_bytes, state_bytes, tokens_count, prompt, marks_count, piece_rows = struct.unpack(
            "<6Q", saved
        )
        if tokens_count == 0:
            raise SessionFormatError("session has no tokens")
        if tokens_count > 100_000_000 or marks_count > 64:
            raise SessionFormatError("session counts are unreasonably large")
        if piece_rows == 0 or row_bytes > (1 << 34) or state_bytes > (1 << 34):
            raise SessionFormatError("invalid Saved geometry")
        expected_body = (
            48
            + tokens_count * 4
            + marks_count * (8 + state_bytes)
            + tokens_count * row_bytes
        )
        if expected_body != body_size:
            raise SessionFormatError(
                f"session body size {body_size} disagrees with Saved layout {expected_body}"
            )
        tokens_raw = handle.read(tokens_count * 4)
        if len(tokens_raw) != tokens_count * 4:
            raise SessionFormatError("truncated tokens")
        tokens = struct.unpack(f"<{tokens_count}i", tokens_raw)
        mark_positions: list[int] = []
        mark_offsets: list[int] = []
        mark_hashes: list[str] = []
        cursor = FRAME_HEADER + 48 + tokens_count * 4
        for index in range(marks_count):
            handle.seek(cursor)
            pos_raw = handle.read(8)
            if len(pos_raw) != 8:
                raise SessionFormatError(f"truncated mark {index} position")
            pos = struct.unpack("<q", pos_raw)[0]
            if pos < 0 or pos > tokens_count:
                raise SessionFormatError(f"mark {index} position {pos} outside token range")
            mark_positions.append(pos)
            mark_offsets.append(cursor + 8)
            digest, _ = _hash_range(handle, cursor + 8, state_bytes)
            mark_hashes.append(digest)
            cursor += 8 + state_bytes
        if mark_positions != sorted(mark_positions):
            raise SessionFormatError("checkpoint positions are not sorted")
        if mark_positions and mark_positions[-1] != tokens_count:
            raise SessionFormatError("last checkpoint is not at the conversation end")
        rows_offset = cursor
        rows_hash, _ = _hash_range(handle, rows_offset, tokens_count * row_bytes)
        handle.seek(size - TRAILER)
        trailer_raw = handle.read(TRAILER)
        trailer_hash = struct.unpack("<Q", trailer_raw)[0]
        hasher = SessionHasher(0)
        handle.seek(0)
        remaining = size - TRAILER
        while remaining:
            chunk = handle.read(min(1 << 20, remaining))
            if not chunk:
                raise SessionFormatError("short read while hashing session")
            hasher.update(chunk)
            remaining -= len(chunk)
        computed = hasher.digest()
    problems: list[str] = []
    if computed != trailer_hash:
        problems.append("session trailer hash mismatch")
    return SessionFile(
        path=path,
        size=size,
        binds=binds,
        row_bytes=row_bytes,
        state_bytes=state_bytes,
        tokens_count=tokens_count,
        prompt=prompt,
        marks_count=marks_count,
        piece_rows=piece_rows,
        tokens=tuple(tokens),
        mark_positions=tuple(mark_positions),
        mark_state_offsets=tuple(mark_offsets),
        mark_state_hashes=tuple(mark_hashes),
        rows_offset=rows_offset,
        rows_hash=rows_hash,
        trailer_hash=trailer_hash,
        computed_hash=computed,
        hash_ok=computed == trailer_hash,
        problems=tuple(problems),
    )


def session_summary(session: SessionFile) -> dict[str, Any]:
    return {
        "path": str(session.path),
        "size": session.size,
        "binds": f"0x{session.binds:016x}",
        "row_bytes": session.row_bytes,
        "state_bytes": session.state_bytes,
        "tokens": session.tokens_count,
        "prompt": session.prompt,
        "marks": session.marks_count,
        "piece_rows": session.piece_rows,
        "mark_positions": list(session.mark_positions),
        "mark_state_sha256": list(session.mark_state_hashes),
        "rows_sha256": session.rows_hash,
        "rows_bytes": session.rows_bytes,
        "trailer_hash": f"0x{session.trailer_hash:016x}",
        "hash_ok": session.hash_ok,
        "problems": list(session.problems),
    }


def compare_sessions(reference_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    try:
        ref = parse_session(reference_path)
        cand = parse_session(candidate_path)
    except SessionFormatError as exc:
        return {
            "command": "session-compare",
            "verdict": "incomplete",
            "exit_code": 2,
            "reference": {"path": str(reference_path)},
            "candidate": {"path": str(candidate_path)},
            "failures": [],
            "issues": [str(exc)],
            "first_mismatch": None,
        }
    issues: list[str] = []
    for label, session in (("reference", ref), ("candidate", cand)):
        for problem in session.problems:
            issues.append(f"{label}: {problem}")
    failures: list[str] = []
    first_mismatch: dict[str, Any] | None = None
    compatibility_mismatches: list[dict[str, Any]] = []
    compatibility_fields = (
        "row_bytes",
        "state_bytes",
        "tokens_count",
        "prompt",
        "marks_count",
        "piece_rows",
    )
    for field in compatibility_fields:
        rv, cv = getattr(ref, field), getattr(cand, field)
        if rv != cv:
            compatibility_mismatches.append({"field": field, "reference": rv, "candidate": cv})
            failures.append(f"{field} differs ({rv} vs {cv})")
            if first_mismatch is None:
                first_mismatch = {
                    "category": "compatibility",
                    "field": field,
                    "reference": rv,
                    "candidate": cv,
                }
    tokens_differ = ref.tokens != cand.tokens
    if tokens_differ:
        index = 0
        for index in range(min(len(ref.tokens), len(cand.tokens))):
            if ref.tokens[index] != cand.tokens[index]:
                break
        else:
            index = min(len(ref.tokens), len(cand.tokens))
        failures.append(f"token sequence differs at index {index}")
        if first_mismatch is None:
            first_mismatch = {
                "category": "tokens",
                "index": index,
                "reference": ref.tokens[index] if index < len(ref.tokens) else None,
                "candidate": cand.tokens[index] if index < len(cand.tokens) else None,
            }
    if not failures:
        if ref.mark_positions != cand.mark_positions:
            first_index = next(
                (i for i, (a, b) in enumerate(zip(ref.mark_positions, cand.mark_positions)) if a != b),
                min(len(ref.mark_positions), len(cand.mark_positions)),
            )
            failures.append(f"checkpoint positions differ at index {first_index}")
            first_mismatch = {
                "category": "mark_positions",
                "index": first_index,
                "reference": ref.mark_positions[first_index]
                if first_index < len(ref.mark_positions)
                else None,
                "candidate": cand.mark_positions[first_index]
                if first_index < len(cand.mark_positions)
                else None,
            }
        else:
            for index, (rh, ch) in enumerate(zip(ref.mark_state_hashes, cand.mark_state_hashes)):
                if rh != ch:
                    offset = _first_diff(
                        ref.path,
                        ref.mark_state_offsets[index],
                        cand.path,
                        cand.mark_state_offsets[index],
                        ref.state_bytes,
                    )
                    failures.append(f"checkpoint state differs at index {index}")
                    first_mismatch = {
                        "category": "checkpoint_state",
                        "index": index,
                        "position": ref.mark_positions[index],
                        "byte_offset": offset,
                        "reference_sha256": rh,
                        "candidate_sha256": ch,
                    }
                    break
            if ref.rows_hash != cand.rows_hash:
                offset = _first_diff(
                    ref.path, ref.rows_offset, cand.path, cand.rows_offset, ref.rows_bytes
                )
                failures.append("KV row bytes differ")
                if first_mismatch is None:
                    detail: dict[str, Any] = {
                        "category": "rows",
                        "byte_offset": offset,
                        "reference_sha256": ref.rows_hash,
                        "candidate_sha256": cand.rows_hash,
                    }
                    piece_bytes = ref.row_bytes * ref.piece_rows
                    if offset is not None and piece_bytes > 0:
                        detail["row_piece_index"] = offset // piece_bytes
                        detail["byte_in_piece"] = offset % piece_bytes
                    first_mismatch = detail
    if failures:
        verdict = "fail"
    elif issues:
        verdict = "incomplete"
    else:
        verdict = "pass"
    return {
        "command": "session-compare",
        "verdict": verdict,
        "exit_code": {"pass": 0, "fail": 1, "incomplete": 2}[verdict],
        "reference": session_summary(ref),
        "candidate": session_summary(cand),
        "compatibility": {
            "ok": not compatibility_mismatches and not tokens_differ and not issues,
            "binds_equal": ref.binds == cand.binds,
            "mismatches": compatibility_mismatches,
            "tokens_equal": not tokens_differ,
        },
        "failures": failures,
        "issues": issues,
        "first_mismatch": first_mismatch,
    }
