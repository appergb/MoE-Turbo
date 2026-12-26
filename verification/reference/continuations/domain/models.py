"""Pure domain models for frozen continuation suites, provenance, metrics, and thresholds."""

from __future__ import annotations

import array
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from verification.reference.logits import LogitThresholds

SCHEMA_VERSION = 1
SUITE_ID = "qwen4-35b-a3b-continuations-v1"
MIN_SCORED_POSITIONS = 24
MAX_SCORED_POSITIONS = 128
REQUIRED_DOMAINS = ("code", "logic", "tool", "zh")


def token_ids_sha256(ids: Sequence[int]) -> str:
    """Canonical SHA-256 over little-endian uint32 token IDs (matches verification.workloads.run)."""
    values = array.array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values).hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ContinuationCase:
    sample_id: str
    domain: str
    description: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    eval_from: int
    eval_count: int
    vocab_size: int
    vocab_sha256: str
    prompt_sha256: str
    target_sha256: str
    input_sha256: str
    full_sha256: str

    def positions(self) -> tuple[int, ...]:
        return tuple(range(self.eval_from, self.eval_from + self.eval_count))

    def position_input_sha256(self, step_index: int) -> str:
        if not 0 <= step_index < self.eval_count:
            raise IndexError(f"step_index {step_index} out of range [0, {self.eval_count})")
        pos = self.eval_from + step_index
        return token_ids_sha256(self.input_ids[: pos + 1])

    def expected_raw_bytes(self) -> int:
        return self.eval_count * self.vocab_size * 4

    def validate(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string")
        if self.domain not in REQUIRED_DOMAINS:
            raise ValueError(f"domain {self.domain!r} not in {REQUIRED_DOMAINS}")
        if not self.prompt_ids:
            raise ValueError(f"{self.sample_id}: prompt_ids must be non-empty")
        if not MIN_SCORED_POSITIONS <= len(self.target_ids) <= MAX_SCORED_POSITIONS:
            raise ValueError(
                f"{self.sample_id}: target_ids length {len(self.target_ids)} outside "
                f"[{MIN_SCORED_POSITIONS}, {MAX_SCORED_POSITIONS}]"
            )
        if self.eval_from != len(self.prompt_ids) - 1:
            raise ValueError(
                f"{self.sample_id}: eval_from {self.eval_from} != len(prompt_ids)-1 "
                f"({len(self.prompt_ids) - 1})"
            )
        if self.eval_count != len(self.target_ids):
            raise ValueError(
                f"{self.sample_id}: eval_count {self.eval_count} != len(target_ids)"
            )
        expected_full = self.prompt_ids + self.target_ids
        expected_input = expected_full[:-1]
        if self.input_ids != expected_input:
            raise ValueError(f"{self.sample_id}: input_ids != (prompt_ids + target_ids)[:-1]")
        if len(self.input_ids) != self.eval_from + self.eval_count:
            raise ValueError(f"{self.sample_id}: input_ids length does not end at scored tail")
        if self.vocab_size <= 0:
            raise ValueError(f"{self.sample_id}: vocab_size must be positive")
        for label, seq in (
            ("prompt_ids", self.prompt_ids),
            ("target_ids", self.target_ids),
            ("input_ids", self.input_ids),
        ):
            for idx, tok in enumerate(seq):
                if isinstance(tok, bool) or not isinstance(tok, int) or not 0 <= tok < self.vocab_size:
                    raise ValueError(f"{self.sample_id}: invalid token {tok!r} at {label}[{idx}]")
        checks = (
            ("prompt_sha256", self.prompt_sha256, token_ids_sha256(self.prompt_ids)),
            ("target_sha256", self.target_sha256, token_ids_sha256(self.target_ids)),
            ("input_sha256", self.input_sha256, token_ids_sha256(self.input_ids)),
            ("full_sha256", self.full_sha256, token_ids_sha256(expected_full)),
        )
        for field_name, actual, expected in checks:
            if actual != expected:
                raise ValueError(f"{self.sample_id}: {field_name} mismatch ({actual} != {expected})")

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "domain": self.domain,
            "description": self.description,
            "eval_from": self.eval_from,
            "eval_count": self.eval_count,
            "vocab_size": self.vocab_size,
            "vocab_sha256": self.vocab_sha256,
            "prompt_sha256": self.prompt_sha256,
            "target_sha256": self.target_sha256,
            "input_sha256": self.input_sha256,
            "full_sha256": self.full_sha256,
            "prompt_ids": list(self.prompt_ids),
            "target_ids": list(self.target_ids),
            "input_ids": list(self.input_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContinuationCase:
        return cls(
            sample_id=str(data["sample_id"]),
            domain=str(data["domain"]),
            description=str(data["description"]),
            prompt_ids=tuple(int(x) for x in data["prompt_ids"]),
            target_ids=tuple(int(x) for x in data["target_ids"]),
            input_ids=tuple(int(x) for x in data["input_ids"]),
            eval_from=int(data["eval_from"]),
            eval_count=int(data["eval_count"]),
            vocab_size=int(data["vocab_size"]),
            vocab_sha256=str(data["vocab_sha256"]).lower(),
            prompt_sha256=str(data["prompt_sha256"]).lower(),
            target_sha256=str(data["target_sha256"]).lower(),
            input_sha256=str(data["input_sha256"]).lower(),
            full_sha256=str(data["full_sha256"]).lower(),
        )


@dataclass(frozen=True)
class FrozenSuite:
    schema_version: int
    suite_id: str
    suite_sha256: str
    reasoning_effort: str
    vocab_size: int
    vocab_sha256: str
    encoder_sha256: str
    template_encoder_sha256: str
    cases: tuple[ContinuationCase, ...]

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "suite_id": self.suite_id,
            "reasoning_effort": self.reasoning_effort,
            "vocab_size": self.vocab_size,
            "vocab_sha256": self.vocab_sha256,
            "encoder_sha256": self.encoder_sha256,
            "template_encoder_sha256": self.template_encoder_sha256,
            "cases": [case.as_dict() for case in self.cases],
        }

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported suite schema_version {self.schema_version}")
        if not self.suite_id.strip():
            raise ValueError("suite_id must be non-empty")
        if not self.cases:
            raise ValueError("suite must contain at least one case")
        sample_ids = [case.sample_id for case in self.cases]
        if sample_ids != sorted(set(sample_ids)):
            raise ValueError("suite cases must have strictly increasing unique sample_ids")
        domains = {case.domain for case in self.cases}
        missing_domains = sorted(set(REQUIRED_DOMAINS) - domains)
        if missing_domains:
            raise ValueError(f"suite missing required domains: {missing_domains}")
        for case in self.cases:
            case.validate()
            if case.vocab_size != self.vocab_size or case.vocab_sha256 != self.vocab_sha256:
                raise ValueError(f"{case.sample_id}: vocab metadata differs from suite header")
        expected_sha = canonical_json_sha256(self.canonical_payload())
        if self.suite_sha256 != expected_sha:
            raise ValueError(
                f"suite_sha256 mismatch: {self.suite_sha256} != {expected_sha}"
            )

    def by_id(self) -> dict[str, ContinuationCase]:
        return {case.sample_id: case for case in self.cases}

    def expected_positions(
        self, only: Sequence[str] | None = None
    ) -> dict[tuple[str, int], tuple[ContinuationCase, int]]:
        selected = set(only) if only is not None else None
        mapping: dict[tuple[str, int], tuple[ContinuationCase, int]] = {}
        for case in self.cases:
            if selected is not None and case.sample_id not in selected:
                continue
            for step_index, pos in enumerate(case.positions()):
                mapping[(case.sample_id, pos)] = (case, step_index)
        return mapping

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.canonical_payload(),
            "suite_sha256": self.suite_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrozenSuite:
        suite = cls(
            schema_version=int(data["schema_version"]),
            suite_id=str(data["suite_id"]),
            suite_sha256=str(data["suite_sha256"]).lower(),
            reasoning_effort=str(data["reasoning_effort"]),
            vocab_size=int(data["vocab_size"]),
            vocab_sha256=str(data["vocab_sha256"]).lower(),
            encoder_sha256=str(data["encoder_sha256"]).lower(),
            template_encoder_sha256=str(data["template_encoder_sha256"]).lower(),
            cases=tuple(ContinuationCase.from_dict(item) for item in data["cases"]),
        )
        suite.validate()
        return suite


@dataclass(frozen=True)
class VariantProvenance:
    variant: str
    model_family: str | None = None
    repo: str | None = None
    revision: str | None = None
    weights_group: str | None = None
    weights_sha256: str | None = None
    precision: str | None = None
    compute_dtype: str | None = None
    kv_dtype: str | None = None
    backend: str | None = None
    capture_mode: str | None = None
    executable_sha256: str | None = None
    suite_id: str | None = None
    suite_sha256: str | None = None
    encoder_sha256: str | None = None
    template_encoder_sha256: str | None = None
    vocab_size: int | None = None
    vocab_sha256: str | None = None
    reasoning_effort: str | None = None
    runtime_flags: Mapping[str, Any] = field(default_factory=dict)
    weight_files: tuple[Mapping[str, Any], ...] = ()
    provenance_verified: bool = False
    synthetic: bool = False
    source_format: str = "raw_f32"
    captured_at_utc: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "model_family": self.model_family,
            "repo": self.repo,
            "revision": self.revision,
            "weights_group": self.weights_group,
            "weights_sha256": self.weights_sha256,
            "precision": self.precision,
            "compute_dtype": self.compute_dtype,
            "kv_dtype": self.kv_dtype,
            "backend": self.backend,
            "capture_mode": self.capture_mode,
            "executable_sha256": self.executable_sha256,
            "suite_id": self.suite_id,
            "suite_sha256": self.suite_sha256,
            "encoder_sha256": self.encoder_sha256,
            "template_encoder_sha256": self.template_encoder_sha256,
            "vocab_size": self.vocab_size,
            "vocab_sha256": self.vocab_sha256,
            "reasoning_effort": self.reasoning_effort,
            "runtime_flags": dict(self.runtime_flags),
            "weight_files": [dict(item) for item in self.weight_files],
            "provenance_verified": self.provenance_verified,
            "synthetic": self.synthetic,
            "source_format": self.source_format,
            "captured_at_utc": self.captured_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VariantProvenance:
        return cls(
            variant=str(data.get("variant") or ""),
            model_family=data.get("model_family"),
            repo=data.get("repo"),
            revision=data.get("revision"),
            weights_group=data.get("weights_group"),
            weights_sha256=(
                str(data["weights_sha256"]).lower()
                if data.get("weights_sha256") is not None
                else None
            ),
            precision=data.get("precision"),
            compute_dtype=data.get("compute_dtype"),
            kv_dtype=data.get("kv_dtype"),
            backend=data.get("backend"),
            capture_mode=data.get("capture_mode"),
            executable_sha256=(
                str(data["executable_sha256"]).lower()
                if data.get("executable_sha256") is not None
                else None
            ),
            suite_id=data.get("suite_id"),
            suite_sha256=(
                str(data["suite_sha256"]).lower()
                if data.get("suite_sha256") is not None
                else None
            ),
            encoder_sha256=(
                str(data["encoder_sha256"]).lower()
                if data.get("encoder_sha256") is not None
                else None
            ),
            template_encoder_sha256=(
                str(data["template_encoder_sha256"]).lower()
                if data.get("template_encoder_sha256") is not None
                else None
            ),
            vocab_size=data.get("vocab_size"),
            vocab_sha256=(
                str(data["vocab_sha256"]).lower()
                if data.get("vocab_sha256") is not None
                else None
            ),
            reasoning_effort=data.get("reasoning_effort"),
            runtime_flags=dict(data.get("runtime_flags") or {}),
            weight_files=tuple(dict(item) for item in (data.get("weight_files") or ())),
            provenance_verified=bool(data.get("provenance_verified", False)),
            synthetic=bool(data.get("synthetic", False)),
            source_format=str(data.get("source_format") or "raw_f32"),
            captured_at_utc=data.get("captured_at_utc"),
        )


@dataclass(frozen=True)
class LogitRow:
    key: tuple[str, int, int]
    sample_id: str
    position: int
    layer: int = -1
    domain: str | None = None
    step_index: int | None = None
    input_sha256: str | None = None
    sequence_sha256: str | None = None
    vocab_size: int | None = None
    vocab_sha256: str | None = None
    target_token_id: int | None = None
    logits: Sequence[float] | None = None
    problem_kind: str | None = None
    problem: str | None = None
    source_location: str = ""


@dataclass(frozen=True)
class PositionMetric:
    kl: float
    ref_top1: int
    cand_top1: int
    top1_match: bool
    ref_top1_logprob: float
    cand_top1_logprob: float
    ref_top1_prob: float
    cand_top1_prob: float
    rmse: float
    mean_sq_logit_error: float
    logprob_rmse: float
    mean_sq_logprob_error: float
    max_abs_logit_diff: float
    worst_logit_vocab_id: int
    worst_logit_ref_value: float
    worst_logit_cand_value: float
    max_abs_logprob_diff: float
    worst_logprob_vocab_id: int
    target_token_id: int | None = None
    ref_nll: float | None = None
    cand_nll: float | None = None
    delta_nll: float | None = None
    abs_delta_nll: float | None = None
    ref_target_prob: float | None = None
    cand_target_prob: float | None = None
    ref_target_hit: bool | None = None
    cand_target_hit: bool | None = None


@dataclass(frozen=True)
class ComparabilityWarning:
    code: str
    severity: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ContinuationThresholds:
    logits: LogitThresholds = field(default_factory=LogitThresholds)
    max_rmse: float | None = None
    max_mean_delta_nll: float | None = None
    max_abs_delta_nll: float | None = None
    strict_comparability: bool = False

    def validate(self) -> None:
        self.logits.validate()
        for name in ("max_rmse", "max_mean_delta_nll", "max_abs_delta_nll"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number or None")
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.logits.as_dict(),
            "max_rmse": float(self.max_rmse) if self.max_rmse is not None else None,
            "max_mean_delta_nll": (
                float(self.max_mean_delta_nll) if self.max_mean_delta_nll is not None else None
            ),
            "max_abs_delta_nll": (
                float(self.max_abs_delta_nll) if self.max_abs_delta_nll is not None else None
            ),
            "strict_comparability": bool(self.strict_comparability),
        }
