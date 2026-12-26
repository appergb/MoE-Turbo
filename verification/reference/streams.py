"""Bounded-memory JSONL reading, issue tracking, sorted joins and expected-ID coverage."""

from __future__ import annotations

import heapq
import json
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024
_CHUNK_SIZE = 64 * 1024
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

_OK_STATUSES = {None, "ok", "success", "valid", "completed", "passed"}
_ERROR_STATUSES = {"error", "failed", "failure", "exception"}
_UNCOVERED_STATUSES = {
    "uncovered",
    "unverified",
    "not_run",
    "not-run",
    "skipped",
    "missing",
    "unsupported",
    "not_applicable",
}


class RecordStreamError(ValueError):
    """Raised when a JSONL stream cannot be read within the configured bound."""


class RecordProblem(ValueError):
    """A record or record pair cannot be used for measurement."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def iter_bounded_lines(path: Path, max_bytes: int) -> Iterator[tuple[int, bytes]]:
    """Yield (line_number, line_without_newline) without buffering a whole file."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    buffer = bytearray()
    line_number = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            buffer.extend(chunk)
            start = 0
            while True:
                newline = buffer.find(b"\n", start)
                if newline < 0:
                    break
                line_number += 1
                line = bytes(buffer[start:newline])
                if line.endswith(b"\r"):
                    line = line[:-1]
                if len(line) > max_bytes:
                    raise RecordStreamError(
                        f"line {line_number} exceeds max record size of {max_bytes} bytes"
                    )
                yield line_number, line
                start = newline + 1
            if start:
                del buffer[:start]
            if len(buffer) > max_bytes:
                raise RecordStreamError(
                    f"line {line_number + 1} exceeds max record size of {max_bytes} bytes"
                )
    if buffer:
        line_number += 1
        line = bytes(buffer)
        if line.endswith(b"\r"):
            line = line[:-1]
        if len(line) > max_bytes:
            raise RecordStreamError(
                f"line {line_number} exceeds max record size of {max_bytes} bytes"
            )
        yield line_number, line


@dataclass
class IssueLog:
    """Bounded diagnostic log: counts are exact, example payloads are capped."""

    limit: int = 20
    counts: dict[str, int] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)

    def add(self, category: str, message: str, **context: Any) -> None:
        self.counts[category] = self.counts.get(category, 0) + 1
        if len(self.examples) < self.limit:
            entry: dict[str, Any] = {"category": category, "message": message[:500]}
            if context:
                entry["context"] = {k: _short(v) for k, v in context.items()}
            self.examples.append(entry)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "counts": dict(sorted(self.counts.items())),
            "examples": list(self.examples),
        }


def _short(value: Any, limit: int = 240) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        text = repr(value) if isinstance(value, str) else value
        if isinstance(text, str) and len(text) > limit:
            return text[:limit] + "..."
        return text
    if isinstance(value, (list, tuple)):
        text = ", ".join(repr(v) for v in list(value)[:6])
        if len(value) > 6:
            text += ", ..."
        return "[" + text[:limit] + "]"
    if isinstance(value, Mapping):
        return {str(k): _short(v, limit=80) for k, v in list(value.items())[:6]}
    return _short(repr(value), limit)


def classify_record_status(record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Map a record's status/error fields to (problem_kind, message) or (None, None)."""
    status_value = record.get("status")
    if status_value is None:
        status = "ok"
    elif isinstance(status_value, str):
        status = status_value.strip().lower()
    else:
        return "invalid", f"status must be a string, got {type(status_value).__name__}"

    if "error" in record and not falsey(record.get("error")):
        return "error", f"record reports error: {str(record.get('error'))[:160]}"
    if status in _OK_STATUSES:
        return None, None
    if status in _ERROR_STATUSES:
        return "error", f"record status is {status!r}"
    if status in _UNCOVERED_STATUSES:
        return "uncovered", f"record status is {status!r}"
    return "invalid", f"unknown record status {status!r}"


def falsey(value: Any) -> bool:
    return value in (None, False, "", [], {})


def require_nonempty_str(record: Mapping[str, Any], field_name: str) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise RecordProblem("invalid", f"{field_name} must be a non-empty string")
    return value


def require_optional_str(record: Mapping[str, Any], field_name: str) -> str | None:
    value = record.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RecordProblem("invalid", f"{field_name} must be a non-empty string or null")
    return value


def require_int(record: Mapping[str, Any], field_name: str, *, minimum: int = 0) -> int:
    value = record.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordProblem("invalid", f"{field_name} must be an integer")
    if value < minimum:
        raise RecordProblem("invalid", f"{field_name} must be >= {minimum}")
    return value


def optional_int(
    record: Mapping[str, Any], field_name: str, *, minimum: int = 0, default: int = -1
) -> int:
    if field_name not in record or record[field_name] is None:
        return default
    return require_int(record, field_name, minimum=minimum)


def require_digest(record: Mapping[str, Any], field_name: str) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise RecordProblem("invalid", f"{field_name} must be a 64-character hex digest")
    return value.lower()


def optional_digest(record: Mapping[str, Any], field_name: str) -> str | None:
    if field_name not in record or record[field_name] is None:
        return None
    return require_digest(record, field_name)


@dataclass(frozen=True)
class ComparisonSpec:
    kind: str
    reference: str
    candidate: str


@dataclass(frozen=True)
class ParsedRecord:
    key: tuple[Any, ...]
    payload: Mapping[str, Any] | None = None
    problem_kind: str | None = None
    problem: str | None = None


@dataclass(frozen=True)
class VariantRecord:
    key: tuple[Any, ...]
    line: int
    variant: str
    payload: Mapping[str, Any] | None
    problem_kind: str | None = None
    problem: str | None = None


RecordParser = Callable[[Mapping[str, Any], int], ParsedRecord]


def _iter_variant(
    variant: str,
    path: Path,
    parser: RecordParser,
    issues: IssueLog,
    max_record_bytes: int,
) -> Iterator[VariantRecord]:
    if not path.is_file():
        issues.add("missing_file", f"variant {variant!r} file not found: {path}")
        return
    previous_key: tuple[Any, ...] | None = None
    try:
        for line_number, raw in iter_bounded_lines(path, max_record_bytes):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                issues.add(
                    "malformed_json",
                    f"{variant}:{line_number}: {exc}",
                    variant=variant,
                    line=line_number,
                )
                continue
            if not isinstance(record, dict):
                issues.add(
                    "invalid_record",
                    f"{variant}:{line_number}: JSON line must be an object",
                    variant=variant,
                    line=line_number,
                )
                continue
            try:
                parsed = parser(record, line_number)
            except RecordProblem as exc:
                issues.add(
                    "invalid_record",
                    f"{variant}:{line_number}: {exc}",
                    variant=variant,
                    line=line_number,
                )
                continue
            if previous_key is not None and parsed.key <= previous_key:
                issues.add(
                    "stream_order",
                    f"{variant}:{line_number}: keys must be strictly increasing; "
                    f"got {parsed.key} after {previous_key}",
                    variant=variant,
                    line=line_number,
                )
                return
            previous_key = parsed.key
            yield VariantRecord(
                key=parsed.key,
                line=line_number,
                variant=variant,
                payload=parsed.payload,
                problem_kind=parsed.problem_kind,
                problem=parsed.problem,
            )
    except RecordStreamError as exc:
        issues.add(
            "oversized_record",
            f"{variant}: {exc}",
            variant=variant,
        )
    except OSError as exc:
        issues.add("stream_error", f"{variant}: {exc}", variant=variant)


def merge_joins(
    sources: Mapping[str, Path],
    parser: RecordParser,
    issues: IssueLog,
    max_record_bytes: int,
) -> Iterator[tuple[tuple[Any, ...], dict[str, VariantRecord]]]:
    """Stream-join sorted variant files on a shared key without loading whole files."""
    names = list(sources)
    iterators = {
        name: _iter_variant(name, sources[name], parser, issues, max_record_bytes)
        for name in names
    }
    heap: list[tuple[tuple[Any, ...], int, VariantRecord]] = []
    for index, name in enumerate(names):
        first = next(iterators[name], None)
        if first is not None:
            heapq.heappush(heap, (first.key, index, first))
    while heap:
        key = heap[0][0]
        group: dict[str, VariantRecord] = {}
        while heap and heap[0][0] == key:
            _, index, record = heapq.heappop(heap)
            name = names[index]
            group[name] = record
            following = next(iterators[name], None)
            if following is not None:
                if following.key <= record.key:
                    issues.add("stream_order", f"{name}: non-increasing key {following.key}")
                else:
                    heapq.heappush(heap, (following.key, index, following))
        yield key, group


class ExpectedSamples:
    """Streaming checker for a sorted expected sample-ID manifest."""

    def __init__(
        self,
        path: Path | None,
        issues: IssueLog,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        examples_limit: int = 20,
    ) -> None:
        self.path = path
        self.missing_count = 0
        self._issues = issues
        self._max_record_bytes = max_record_bytes
        self._examples_limit = examples_limit
        self.missing_examples: list[str] = []
        self._lines: Iterator[tuple[int, bytes]] | None = None
        self._last: str | None = None
        self._next: str | None = None
        self._enabled = path is not None
        if path is None:
            return
        if not path.is_file():
            issues.add("missing_file", f"expected samples file not found: {path}", path=str(path))
            self._enabled = False
            return
        try:
            self._lines = iter_bounded_lines(path, max_record_bytes)
        except OSError as exc:  # pragma: no cover - open happens lazily in generator
            issues.add("invalid_expected", f"{path}: {exc}", path=str(path))
            self._enabled = False
            return
        self._advance()

    def _next_id(self) -> str | None:
        if not self._enabled or self._lines is None:
            return None
        while True:
            try:
                _, raw = next(self._lines)
            except StopIteration:
                return None
            except (RecordStreamError, OSError, UnicodeDecodeError) as exc:
                self._issues.add("invalid_expected", f"{self.path}: {exc}", path=str(self.path))
                self._enabled = False
                return None
            try:
                text = raw.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                self._issues.add("invalid_expected", f"{self.path}: {exc}", path=str(self.path))
                continue
            if not text or text.startswith("#"):
                continue
            return text

    def _advance(self) -> None:
        candidate = self._next_id()
        if candidate is not None:
            if self._last is not None and candidate <= self._last:
                self._issues.add(
                    "invalid_expected",
                    f"{self.path}: sample IDs must be sorted and unique; "
                    f"got {candidate!r} after {self._last!r}",
                    path=str(self.path),
                )
                self._enabled = False
                candidate = None
            self._last = candidate
        self._next = candidate

    def _record_missing(self, sample_id: str) -> None:
        self.missing_count += 1
        if len(self.missing_examples) < self._examples_limit:
            self.missing_examples.append(sample_id)
        self._issues.add(
            "missing_expected_sample",
            f"expected sample {sample_id!r} was not present in any variant",
            sample_id=sample_id,
        )

    def observe(self, sample_id: str | None) -> None:
        if not self._enabled or sample_id is None:
            return
        while self._next is not None and self._next < sample_id:
            missing = self._next
            self._advance()
            self._record_missing(missing)
        if self._next == sample_id:
            self._advance()

    def finish(self) -> None:
        while self._enabled and self._next is not None:
            missing = self._next
            self._advance()
            self._record_missing(missing)

    def as_dict(self) -> dict[str, Any]:
        return {
            "provided": self.path is not None,
            "path": str(self.path) if self.path is not None else None,
            "missing_count": self.missing_count,
            "missing_examples": list(self.missing_examples),
        }


@dataclass
class Coverage:
    paired: int = 0
    missing: int = 0
    errors: int = 0
    uncovered: int = 0
    invalid: int = 0
    missing_state: int = 0

    @property
    def complete(self) -> bool:
        return (
            self.paired > 0
            and self.missing == 0
            and self.errors == 0
            and self.uncovered == 0
            and self.invalid == 0
            and self.missing_state == 0
        )

    def add_problem(self, kind: str) -> None:
        if kind == "error":
            self.errors += 1
        elif kind == "uncovered":
            self.uncovered += 1
        elif kind == "missing_state":
            self.missing_state += 1
        else:
            self.invalid += 1

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "complete": self.complete,
            "paired": self.paired,
            "missing": self.missing,
            "errors": self.errors,
            "uncovered": self.uncovered,
            "invalid": self.invalid,
        }
        if self.missing_state:
            data["missing_state"] = self.missing_state
        return data


def worst_problem(*kinds: str | None) -> str | None:
    priority = {"error": 0, "uncovered": 1, "invalid": 2, "missing_state": 3}
    present = [kind for kind in kinds if kind is not None]
    if not present:
        return None
    return min(present, key=lambda kind: priority.get(kind, 99))
