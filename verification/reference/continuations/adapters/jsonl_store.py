"""Read-only adapter for existing verification.reference JSONL full-vocab logit files."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from verification.reference.logits import parse_logits_record, validate_logits_record
from verification.reference.streams import (
    DEFAULT_MAX_RECORD_BYTES,
    IssueLog,
    RecordProblem,
    RecordStreamError,
    iter_bounded_lines,
    optional_digest,
    optional_int,
)

from ..domain.models import FrozenSuite, LogitRow, VariantProvenance


class ReferenceJsonlSource:
    """Streams dense full-vocab logits from JSONL using verification.reference validators."""

    def __init__(
        self,
        variant_name: str,
        path: Path,
        *,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        provenance_path: Path | None = None,
    ) -> None:
        self._variant_name = variant_name
        self._path = path
        self._max_record_bytes = max_record_bytes
        self._provenance = self._load_sidecar_provenance(provenance_path)
        self._integrity_errors: list[str] = []

    def _load_sidecar_provenance(self, explicit: Path | None) -> VariantProvenance | None:
        candidate = explicit or self._path.with_suffix(self._path.suffix + ".provenance.json")
        if not candidate.is_file():
            return None
        data = json.loads(candidate.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "provenance" in data and isinstance(data["provenance"], dict):
            return VariantProvenance.from_dict(data["provenance"])
        if isinstance(data, dict):
            return VariantProvenance.from_dict(data)
        return None

    @property
    def variant_name(self) -> str:
        return self._variant_name

    @property
    def source_path(self) -> Path:
        return self._path

    def provenance(self) -> VariantProvenance | None:
        return self._provenance

    def integrity_errors(self) -> tuple[str, ...]:
        return tuple(self._integrity_errors)

    def iter_rows(
        self,
        issues: IssueLog,
        *,
        suite: FrozenSuite | None = None,
        only_samples: set[str] | None = None,
    ) -> Iterator[LogitRow]:
        del suite
        self._integrity_errors.clear()
        if not self._path.is_file():
            msg = f"variant {self._variant_name!r} file not found: {self._path}"
            self._integrity_errors.append(msg)
            issues.add(
                "missing_file",
                msg,
                variant=self._variant_name,
            )
            return
        try:
            for line_number, raw in iter_bounded_lines(self._path, self._max_record_bytes):
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    issues.add(
                        "malformed_json",
                        f"{self._variant_name}:{line_number}: {exc}",
                        variant=self._variant_name,
                        line=line_number,
                    )
                    continue
                if not isinstance(record, dict):
                    issues.add(
                        "invalid_record",
                        f"{self._variant_name}:{line_number}: JSON line must be an object",
                        variant=self._variant_name,
                        line=line_number,
                    )
                    continue
                try:
                    parsed = parse_logits_record(record, line_number)
                except RecordProblem as exc:
                    issues.add(
                        "invalid_record",
                        f"{self._variant_name}:{line_number}: {exc}",
                        variant=self._variant_name,
                        line=line_number,
                    )
                    continue
                sample_id, position, layer = (
                    str(parsed.key[0]),
                    int(parsed.key[1]),
                    int(parsed.key[2]),
                )
                if only_samples is not None and sample_id not in only_samples:
                    continue
                key = (sample_id, position, layer)
                domain = record.get("domain") if isinstance(record.get("domain"), str) else None
                if parsed.problem_kind is not None:
                    category = {
                        "error": "error_record",
                        "uncovered": "uncovered_record",
                        "invalid": "invalid_record",
                    }.get(parsed.problem_kind, "invalid_record")
                    issues.add(
                        category,
                        f"{self._variant_name}:{line_number}: {parsed.problem}",
                        variant=self._variant_name,
                        line=line_number,
                    )
                    yield LogitRow(
                        key=key,
                        sample_id=sample_id,
                        position=position,
                        layer=layer,
                        domain=domain,
                        problem_kind=parsed.problem_kind,
                        problem=parsed.problem,
                        source_location=f"{self._path}:{line_number}",
                    )
                    continue
                assert parsed.payload is not None
                try:
                    payload = validate_logits_record(parsed.payload)
                    target_raw = optional_int(
                        parsed.payload, "target_token_id", minimum=0, default=-1
                    )
                    target_token_id = target_raw if target_raw >= 0 else None
                    if target_token_id is not None and target_token_id >= payload.vocab_size:
                        raise RecordProblem(
                            "invalid",
                            f"target_token_id {target_token_id} >= vocab_size {payload.vocab_size}",
                        )
                    step_raw = optional_int(parsed.payload, "step_index", minimum=0, default=-1)
                    step_index = step_raw if step_raw >= 0 else None
                    seq_sha = optional_digest(parsed.payload, "sequence_sha256")
                except RecordProblem as exc:
                    issues.add(
                        "invalid_record",
                        f"{self._variant_name}:{line_number}: {exc}",
                        variant=self._variant_name,
                        line=line_number,
                        key=key,
                    )
                    yield LogitRow(
                        key=key,
                        sample_id=sample_id,
                        position=position,
                        layer=layer,
                        domain=domain,
                        problem_kind=exc.kind,
                        problem=str(exc),
                        source_location=f"{self._path}:{line_number}",
                    )
                    continue
                yield LogitRow(
                    key=key,
                    sample_id=sample_id,
                    position=position,
                    layer=layer,
                    domain=domain,
                    step_index=step_index,
                    input_sha256=payload.input_sha256,
                    sequence_sha256=seq_sha,
                    vocab_size=payload.vocab_size,
                    vocab_sha256=payload.vocab_sha256,
                    target_token_id=target_token_id,
                    logits=payload.logits,
                    source_location=f"{self._path}:{line_number}",
                )
        except RecordStreamError as exc:
            self._integrity_errors.append(str(exc))
            issues.add(
                "oversized_record",
                f"{self._variant_name}: {exc}",
                variant=self._variant_name,
            )
        except OSError as exc:
            self._integrity_errors.append(str(exc))
            issues.add(
                "stream_error",
                f"{self._variant_name}: {exc}",
                variant=self._variant_name,
            )
