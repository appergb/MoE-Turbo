"""Streaming raw float32 binary continuation store (zero disk redundancy, O(V) RAM)."""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verification.reference.streams import (
    IssueLog,
    RecordProblem,
    classify_record_status,
    require_digest,
    require_int,
    require_nonempty_str,
)

from ..domain.models import (
    SCHEMA_VERSION,
    ContinuationCase,
    FrozenSuite,
    LogitRow,
    VariantProvenance,
)

_FORBIDDEN_TRUNCATION_KEYS = ("top_k", "topk", "top_logits", "logits_top_k", "truncated_logits")


def inspect_and_hash_raw_f32(
    path: Path,
    *,
    expected_rows: int,
    vocab_size: int,
) -> tuple[int, str]:
    """Stream-verify exact byte size, finiteness of every float32, and SHA-256 in O(V) RAM."""
    if expected_rows < 1 or vocab_size < 1:
        raise ValueError("expected_rows and vocab_size must be positive")
    if not path.is_file():
        raise FileNotFoundError(f"raw logits file not found: {path}")
    actual_size = path.stat().st_size
    row_bytes = vocab_size * 4
    expected_bytes = expected_rows * row_bytes
    if actual_size != expected_bytes:
        if expected_rows > 1 and actual_size == row_bytes:
            raise ValueError(
                f"raw logits file {path.name} contains only 1 row ({actual_size} bytes; "
                f"possible legacy last-row dump), expected {expected_rows} rows "
                f"({expected_bytes} bytes)"
            )
        raise ValueError(
            f"raw logits file {path.name} size {actual_size} bytes != expected "
            f"{expected_bytes} bytes ({expected_rows} rows x {vocab_size} float32)"
        )

    hasher = hashlib.sha256()
    isfinite = math.isfinite
    with path.open("rb") as handle:
        for row_idx in range(expected_rows):
            chunk = handle.read(row_bytes)
            if len(chunk) != row_bytes:
                raise ValueError(
                    f"truncated read at row {row_idx} of {path.name}: "
                    f"got {len(chunk)} of {row_bytes} bytes"
                )
            hasher.update(chunk)
            values = array.array("f")
            values.frombytes(chunk)
            if sys.byteorder != "little":
                values.byteswap()
            for col_idx, val in enumerate(values):
                if not isfinite(val):
                    raise ValueError(
                        f"non-finite float32 logit at row {row_idx}, vocab index {col_idx} "
                        f"in {path.name}"
                    )
        trailing = handle.read(1)
        if trailing:
            raise ValueError(f"unexpected trailing bytes beyond {expected_bytes} in {path.name}")
    return actual_size, hasher.hexdigest()


def _check_not_truncated(mapping: Mapping[str, Any]) -> None:
    for key in mapping:
        low = str(key).lower()
        if low in _FORBIDDEN_TRUNCATION_KEYS or "top_k" in low or "topk" in low:
            raise RecordProblem(
                "invalid", f"{key!r} is forbidden: full-vocabulary raw logits are required"
            )
        if "truncat" in low and mapping[key] not in (None, False):
            raise RecordProblem("invalid", f"{key!r} indicates truncated logits")
    if mapping.get("full_vocab") is False:
        raise RecordProblem("invalid", "full_vocab is false; full-vocabulary logits are required")


def _safe_resolve_inside(base_dir: Path, relative_path: str) -> Path:
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_path).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise RecordProblem(
            "invalid", f"logits_file {relative_path!r} escapes capture directory"
        ) from exc
    return candidate


class RawContinuationSource:
    """Streams dense float32 rows from a captured multi-position directory."""

    def __init__(self, variant_name: str, path: Path) -> None:
        self._variant_name = variant_name
        self._path = path
        if path.is_dir():
            self._base_dir = path
            self._manifest_path = path / "manifest.json"
        else:
            self._base_dir = path.parent
            self._manifest_path = path
        self._manifest_cache: dict[str, Any] | None = None
        self._manifest_error: str | None = None
        self._provenance: VariantProvenance | None = None
        self._integrity_errors: list[str] = []
        self._load_header()

    def _load_header(self) -> None:
        if not self._manifest_path.is_file():
            self._manifest_error = f"manifest not found: {self._manifest_path}"
            return
        try:
            raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._manifest_error = f"failed to parse manifest {self._manifest_path}: {exc}"
            return
        if not isinstance(raw, dict):
            self._manifest_error = f"manifest must be a JSON object: {self._manifest_path}"
            return
        self._manifest_cache = raw
        prov_data = raw.get("provenance")
        if isinstance(prov_data, Mapping):
            self._provenance = VariantProvenance.from_dict(prov_data)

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
        self._integrity_errors.clear()
        if self._manifest_error is not None or self._manifest_cache is None:
            self._integrity_errors.append(self._manifest_error or "invalid manifest")
            issues.add(
                "missing_file" if not self._manifest_path.is_file() else "invalid_manifest",
                f"{self._variant_name}: {self._manifest_error}",
                variant=self._variant_name,
                path=str(self._manifest_path),
            )
            return

        manifest = self._manifest_cache
        try:
            _check_not_truncated(manifest)
            if manifest.get("schema_version") != SCHEMA_VERSION:
                raise RecordProblem(
                    "invalid",
                    f"unsupported manifest schema_version {manifest.get('schema_version')!r}",
                )
            samples = manifest.get("samples")
            if not isinstance(samples, list):
                raise RecordProblem("invalid", "manifest.samples must be a list")
        except RecordProblem as exc:
            self._integrity_errors.append(str(exc))
            issues.add(
                "invalid_manifest",
                f"{self._variant_name}: {exc}",
                variant=self._variant_name,
            )
            return

        suite_cases = suite.by_id() if suite is not None else {}
        previous_sample_id: str | None = None

        for sample_idx, sample in enumerate(samples):
            if not isinstance(sample, Mapping):
                issues.add(
                    "invalid_record",
                    f"{self._variant_name}: samples[{sample_idx}] must be an object",
                    variant=self._variant_name,
                )
                continue
            try:
                sample_id = require_nonempty_str(sample, "sample_id")
            except RecordProblem as exc:
                issues.add(
                    "invalid_record",
                    f"{self._variant_name}: samples[{sample_idx}]: {exc}",
                    variant=self._variant_name,
                )
                continue
            if previous_sample_id is not None and sample_id <= previous_sample_id:
                msg = (
                    f"{self._variant_name}: sample_ids must be strictly increasing; "
                    f"got {sample_id!r} after {previous_sample_id!r}"
                )
                self._integrity_errors.append(msg)
                issues.add(
                    "stream_order",
                    msg,
                    variant=self._variant_name,
                )
                return
            previous_sample_id = sample_id
            if only_samples is not None and sample_id not in only_samples:
                continue

            yield from self._iter_sample_rows(
                sample_id=sample_id,
                sample=sample,
                suite_case=suite_cases.get(sample_id),
                issues=issues,
            )

    def _iter_sample_rows(
        self,
        *,
        sample_id: str,
        sample: Mapping[str, Any],
        suite_case: ContinuationCase | None,
        issues: IssueLog,
    ) -> Iterator[LogitRow]:
        domain = sample.get("domain") if isinstance(sample.get("domain"), str) else None
        status_kind, status_msg = classify_record_status(sample)
        if status_kind is not None:
            category = {
                "error": "error_record",
                "uncovered": "uncovered_record",
                "invalid": "invalid_record",
            }.get(status_kind, "invalid_record")
            issues.add(
                category,
                f"{self._variant_name}:{sample_id}: {status_msg}",
                variant=self._variant_name,
                sample_id=sample_id,
            )
            positions = self._extract_problem_positions(sample, suite_case)
            for pos in positions:
                yield LogitRow(
                    key=(sample_id, pos, -1),
                    sample_id=sample_id,
                    position=pos,
                    domain=domain,
                    problem_kind=status_kind,
                    problem=status_msg,
                    source_location=f"{self._manifest_path}:{sample_id}@{pos}",
                )
            return

        try:
            _check_not_truncated(sample)
            eval_from = require_int(sample, "eval_from", minimum=0)
            eval_count = require_int(sample, "eval_count", minimum=1)
            vocab_size = require_int(sample, "vocab_size", minimum=1)
            vocab_sha256 = require_digest(sample, "vocab_sha256")
            sequence_sha256 = require_digest(sample, "input_sha256")
            raw_sha256 = require_digest(sample, "raw_sha256")
            byte_size = require_int(sample, "byte_size", minimum=1)
            logits_rel = require_nonempty_str(sample, "logits_file")
            dtype = sample.get("dtype")
            byte_order = sample.get("byte_order", "little")
            if dtype != "float32":
                raise RecordProblem("invalid", f"unsupported raw dtype {dtype!r}; expected float32")
            if byte_order != "little":
                raise RecordProblem(
                    "invalid", f"unsupported raw byte_order {byte_order!r}; expected little"
                )
            expected_positions = list(range(eval_from, eval_from + eval_count))
            declared_positions = sample.get("positions")
            if declared_positions is not None and declared_positions != expected_positions:
                raise RecordProblem(
                    "invalid",
                    f"positions array does not match contiguous range [{eval_from}, "
                    f"{eval_from + eval_count})",
                )
            expected_bytes = eval_count * vocab_size * 4
            if byte_size != expected_bytes:
                raise RecordProblem(
                    "invalid",
                    f"manifest byte_size {byte_size} != eval_count({eval_count}) * "
                    f"vocab_size({vocab_size}) * 4 ({expected_bytes})",
                )

            raw_targets = sample.get("target_token_ids")
            target_ids: list[int | None]
            if raw_targets is None:
                target_ids = [None] * eval_count
            else:
                if not isinstance(raw_targets, list) or len(raw_targets) != eval_count:
                    raise RecordProblem(
                        "invalid",
                        f"target_token_ids length must match eval_count ({eval_count})",
                    )
                target_ids = []
                for idx, tok in enumerate(raw_targets):
                    if isinstance(tok, bool) or not isinstance(tok, int) or not 0 <= tok < vocab_size:
                        raise RecordProblem(
                            "invalid",
                            f"target_token_ids[{idx}]={tok!r} invalid for vocab_size {vocab_size}",
                        )
                    target_ids.append(tok)

            pos_hashes = self._resolve_position_hashes(
                sample=sample,
                eval_from=eval_from,
                eval_count=eval_count,
                sequence_sha256=sequence_sha256,
                suite_case=suite_case,
            )

            raw_path = _safe_resolve_inside(self._base_dir, logits_rel)
            if not raw_path.is_file():
                raise RecordProblem("invalid", f"raw logits file missing: {raw_path}")
            actual_size = raw_path.stat().st_size
            row_bytes = vocab_size * 4
            if actual_size != expected_bytes:
                if eval_count > 1 and actual_size == row_bytes:
                    raise RecordProblem(
                        "invalid",
                        f"raw logits file {raw_path.name} has only 1 row ({actual_size} bytes; "
                        f"possible legacy last-row dump), expected {eval_count} rows "
                        f"({expected_bytes} bytes)",
                    )
                raise RecordProblem(
                    "invalid",
                    f"raw logits file {raw_path.name} has {actual_size} bytes, expected "
                    f"{expected_bytes} bytes ({eval_count} rows x {vocab_size} float32)",
                )
        except RecordProblem as exc:
            issues.add(
                "invalid_record",
                f"{self._variant_name}:{sample_id}: {exc}",
                variant=self._variant_name,
                sample_id=sample_id,
            )
            for pos in self._extract_problem_positions(sample, suite_case):
                yield LogitRow(
                    key=(sample_id, pos, -1),
                    sample_id=sample_id,
                    position=pos,
                    domain=domain,
                    problem_kind="invalid",
                    problem=str(exc),
                    source_location=f"{self._manifest_path}:{sample_id}@{pos}",
                )
            return

        hasher = hashlib.sha256()
        row_bytes = vocab_size * 4
        isfinite = math.isfinite
        with raw_path.open("rb") as handle:
            for step_index, pos in enumerate(expected_positions):
                chunk = handle.read(row_bytes)
                if len(chunk) != row_bytes:
                    msg = (
                        f"truncated raw logits at {sample_id}@{pos}: "
                        f"got {len(chunk)} of {row_bytes} bytes"
                    )
                    issues.add(
                        "invalid_record",
                        f"{self._variant_name}: {msg}",
                        variant=self._variant_name,
                        sample_id=sample_id,
                        position=pos,
                    )
                    yield LogitRow(
                        key=(sample_id, pos, -1),
                        sample_id=sample_id,
                        position=pos,
                        domain=domain,
                        step_index=step_index,
                        problem_kind="invalid",
                        problem=msg,
                        source_location=f"{raw_path}:row={step_index}",
                    )
                    return
                hasher.update(chunk)
                values = array.array("f")
                values.frombytes(chunk)
                if sys.byteorder != "little":
                    values.byteswap()
                nonfinite_idx = next((i for i, v in enumerate(values) if not isfinite(v)), None)
                if nonfinite_idx is not None:
                    msg = (
                        f"non-finite logit at {sample_id}@{pos}, vocab index {nonfinite_idx}"
                    )
                    issues.add(
                        "invalid_record",
                        f"{self._variant_name}: {msg}",
                        variant=self._variant_name,
                        sample_id=sample_id,
                        position=pos,
                    )
                    yield LogitRow(
                        key=(sample_id, pos, -1),
                        sample_id=sample_id,
                        position=pos,
                        domain=domain,
                        step_index=step_index,
                        problem_kind="invalid",
                        problem=msg,
                        source_location=f"{raw_path}:row={step_index}",
                    )
                    continue
                yield LogitRow(
                    key=(sample_id, pos, -1),
                    sample_id=sample_id,
                    position=pos,
                    layer=-1,
                    domain=domain,
                    step_index=step_index,
                    input_sha256=pos_hashes[step_index],
                    sequence_sha256=sequence_sha256,
                    vocab_size=vocab_size,
                    vocab_sha256=vocab_sha256,
                    target_token_id=target_ids[step_index],
                    logits=values,
                    source_location=f"{raw_path}:row={step_index}",
                )
            extra = handle.read(1)
            if extra:
                msg = (
                    f"{self._variant_name}:{sample_id}: unexpected trailing bytes in {raw_path.name}"
                )
                self._integrity_errors.append(msg)
                issues.add(
                    "invalid_record",
                    msg,
                    variant=self._variant_name,
                    sample_id=sample_id,
                )

        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != raw_sha256:
            msg = (
                f"{self._variant_name}:{sample_id}: raw file SHA-256 {actual_sha256} != "
                f"manifest {raw_sha256}"
            )
            self._integrity_errors.append(msg)
            issues.add(
                "raw_sha256_mismatch",
                msg,
                variant=self._variant_name,
                sample_id=sample_id,
            )

    @staticmethod
    def _resolve_position_hashes(
        *,
        sample: Mapping[str, Any],
        eval_from: int,
        eval_count: int,
        sequence_sha256: str,
        suite_case: ContinuationCase | None,
    ) -> list[str]:
        declared = sample.get("position_input_sha256s")
        if declared is not None:
            if not isinstance(declared, list) or len(declared) != eval_count:
                raise RecordProblem(
                    "invalid",
                    f"position_input_sha256s must have length {eval_count}",
                )
            hashes: list[str] = []
            for idx, item in enumerate(declared):
                hashes.append(require_digest({"digest": item}, "digest"))
            if hashes[-1] != sequence_sha256:
                raise RecordProblem(
                    "invalid",
                    "last position_input_sha256 does not match sample input_sha256",
                )
            return hashes
        if (
            suite_case is not None
            and suite_case.eval_from == eval_from
            and suite_case.eval_count == eval_count
            and suite_case.input_sha256 == sequence_sha256
        ):
            return [suite_case.position_input_sha256(i) for i in range(eval_count)]
        raise RecordProblem(
            "invalid",
            "position_input_sha256s missing and sample metadata does not match frozen suite",
        )

    @staticmethod
    def _extract_problem_positions(
        sample: Mapping[str, Any], suite_case: ContinuationCase | None
    ) -> list[int]:
        if suite_case is not None:
            return list(suite_case.positions())
        eval_from = sample.get("eval_from")
        eval_count = sample.get("eval_count")
        if (
            isinstance(eval_from, int)
            and not isinstance(eval_from, bool)
            and eval_from >= 0
            and isinstance(eval_count, int)
            and not isinstance(eval_count, bool)
            and eval_count >= 1
        ):
            return list(range(eval_from, eval_from + eval_count))
        return [0]


class RawContinuationWriter:
    """Atomically writes raw float32 logits and manifest.json with resume support."""

    def __init__(self, out_dir: Path, provenance: VariantProvenance) -> None:
        self.out_dir = out_dir
        self.logits_dir = out_dir / "logits"
        self.manifest_path = out_dir / "manifest.json"
        self.provenance = provenance
        self._samples: dict[str, dict[str, Any]] = {}

    def prepare_directory(self, *, resume: bool = False, overwrite: bool = False) -> set[str]:
        if resume and overwrite:
            raise ValueError("--resume and --overwrite are mutually exclusive")
        completed: set[str] = set()
        if self.manifest_path.exists():
            if not resume and not overwrite:
                raise FileExistsError(
                    f"Capture manifest already exists: {self.manifest_path}. "
                    "Pass --resume to continue or --overwrite to replace."
                )
            if resume:
                existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self._assert_resume_compatible(existing)
                for entry in existing.get("samples", []):
                    sid = entry.get("sample_id")
                    if not isinstance(sid, str):
                        continue
                    self._samples[sid] = dict(entry)
                    if entry.get("status") == "ok" and self._existing_sample_intact(entry):
                        completed.add(sid)
        self.logits_dir.mkdir(parents=True, exist_ok=True)
        return completed

    def _assert_resume_compatible(self, existing: Mapping[str, Any]) -> None:
        if existing.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Cannot resume: incompatible manifest schema_version")
        prior = VariantProvenance.from_dict(existing.get("provenance") or {})
        critical_fields = (
            "variant",
            "model_family",
            "weights_group",
            "weights_sha256",
            "precision",
            "compute_dtype",
            "kv_dtype",
            "backend",
            "capture_mode",
            "suite_id",
            "suite_sha256",
            "encoder_sha256",
            "vocab_size",
            "vocab_sha256",
            "runtime_flags",
        )
        for field_name in critical_fields:
            if getattr(prior, field_name) != getattr(self.provenance, field_name):
                raise ValueError(
                    f"Cannot resume capture: {field_name} differs "
                    f"({getattr(prior, field_name)!r} vs {getattr(self.provenance, field_name)!r})"
                )

    def _existing_sample_intact(self, entry: Mapping[str, Any]) -> bool:
        try:
            rel = entry["logits_file"]
            path = _safe_resolve_inside(self.out_dir, rel)
            actual_size, actual_sha = inspect_and_hash_raw_f32(
                path,
                expected_rows=int(entry["eval_count"]),
                vocab_size=int(entry["vocab_size"]),
            )
            return actual_size == int(entry["byte_size"]) and actual_sha == entry["raw_sha256"]
        except (KeyError, ValueError, OSError, RecordProblem):
            return False

    def temp_path_for(self, sample_id: str) -> Path:
        self.logits_dir.mkdir(parents=True, exist_ok=True)
        return self.logits_dir / f"{sample_id}.tmp.f32"

    def finalize_sample(
        self,
        case: ContinuationCase,
        temp_path: Path,
        *,
        elapsed_s: float,
    ) -> dict[str, Any]:
        actual_size, raw_sha256 = inspect_and_hash_raw_f32(
            temp_path,
            expected_rows=case.eval_count,
            vocab_size=case.vocab_size,
        )
        final_path = self.logits_dir / f"{case.sample_id}.f32"
        os.replace(temp_path, final_path)
        entry = {
            "sample_id": case.sample_id,
            "domain": case.domain,
            "status": "ok",
            "error": None,
            "eval_from": case.eval_from,
            "eval_count": case.eval_count,
            "positions": list(case.positions()),
            "vocab_size": case.vocab_size,
            "vocab_sha256": case.vocab_sha256,
            "prompt_sha256": case.prompt_sha256,
            "target_sha256": case.target_sha256,
            "input_sha256": case.input_sha256,
            "full_sha256": case.full_sha256,
            "position_input_sha256s": [
                case.position_input_sha256(step) for step in range(case.eval_count)
            ],
            "target_token_ids": list(case.target_ids),
            "logits_file": f"logits/{case.sample_id}.f32",
            "dtype": "float32",
            "byte_order": "little",
            "byte_size": actual_size,
            "raw_sha256": raw_sha256,
            "elapsed_s": round(float(elapsed_s), 4),
        }
        self._samples[case.sample_id] = entry
        self.flush_manifest()
        return entry

    def record_error(self, case: ContinuationCase, message: str) -> dict[str, Any]:
        entry = {
            "sample_id": case.sample_id,
            "domain": case.domain,
            "status": "error",
            "error": message[:500],
            "eval_from": case.eval_from,
            "eval_count": case.eval_count,
            "positions": list(case.positions()),
            "vocab_size": case.vocab_size,
            "vocab_sha256": case.vocab_sha256,
            "input_sha256": case.input_sha256,
        }
        self._samples[case.sample_id] = entry
        self.flush_manifest()
        return entry

    def flush_manifest(self) -> Path:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "format": "raw_f32_continuations",
            "full_vocab": True,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "provenance": self.provenance.as_dict(),
            "samples": [self._samples[sid] for sid in sorted(self._samples)],
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.manifest_path)
        return self.manifest_path


def write_raw_bytes_atomically(blob: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(blob)


def read_sample_entries(manifest_path: Path) -> Sequence[Mapping[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(data.get("samples", ()))
