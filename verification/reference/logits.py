"""Full-vocabulary logits comparison: stable KL(reference || candidate) and divergence tracing."""

from __future__ import annotations

import base64
import binascii
import math
import struct
import sys
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .streams import (
    DEFAULT_MAX_RECORD_BYTES,
    ComparisonSpec,
    Coverage,
    ExpectedSamples,
    IssueLog,
    ParsedRecord,
    RecordProblem,
    VariantRecord,
    classify_record_status,
    merge_joins,
    optional_int,
    require_digest,
    require_int,
    require_nonempty_str,
    worst_problem,
)

_DTYPES = {
    "float16": ("e", 2),
    "float32": ("f", 4),
    "float64": ("d", 8),
}
_FORBIDDEN_RECORD_KEYS = ("top_k", "topk", "top_logits", "logits_top_k", "truncated_logits")
_SUSPICIOUS_LOGIT_KEYS = ("top_k", "topk", "truncat", "indices", "values", "logprobs")


@dataclass(frozen=True)
class LogitThresholds:
    max_kl: float = 0.0
    max_mean_kl: float = 0.0
    min_top1_agreement: float = 1.0
    max_abs_logprob_diff: float = 0.0

    def validate(self) -> None:
        for name in ("max_kl", "max_mean_kl", "max_abs_logprob_diff"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        rate = self.min_top1_agreement
        if not isinstance(rate, (int, float)) or isinstance(rate, bool):
            raise TypeError("min_top1_agreement must be a number")
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("min_top1_agreement must be finite and within [0, 1]")

    def as_dict(self) -> dict[str, float]:
        return {
            "max_kl": float(self.max_kl),
            "max_mean_kl": float(self.max_mean_kl),
            "min_top1_agreement": float(self.min_top1_agreement),
            "max_abs_logprob_diff": float(self.max_abs_logprob_diff),
        }


@dataclass(frozen=True)
class LogitsPayload:
    input_sha256: str
    vocab_size: int
    vocab_sha256: str
    logits: Sequence[float]


@dataclass(frozen=True)
class LogitComparison:
    kl: float
    ref_top1: int
    cand_top1: int
    top1_match: bool
    ref_top1_logprob: float
    cand_top1_logprob: float
    ref_top1_prob: float
    cand_top1_prob: float
    max_abs_logprob_diff: float


def parse_logits_record(record: Mapping[str, Any], line: int) -> ParsedRecord:
    del line
    sample_id = require_nonempty_str(record, "sample_id")
    position = require_int(record, "position", minimum=0)
    layer = optional_int(record, "layer", minimum=0, default=-1)
    key = (sample_id, position, layer)
    kind, message = classify_record_status(record)
    if kind is not None:
        label = f"{sample_id}@{position}" + (f"/L{layer}" if layer >= 0 else "")
        return ParsedRecord(key, None, kind, f"{label}: {message}")
    return ParsedRecord(key, record)


def _reject_truncation_metadata(record: Mapping[str, Any], value: Any) -> None:
    for name in record:
        lowered = str(name).lower()
        if lowered in _FORBIDDEN_RECORD_KEYS or "top_k" in lowered or "topk" in lowered:
            raise RecordProblem(
                "invalid",
                f"{name!r} is not accepted: full-vocabulary logits are required",
            )
        if "truncat" in lowered and record[name] not in (None, False):
            raise RecordProblem(
                "invalid",
                f"{name!r} is set: truncated logits cannot be used for full KL",
            )
    if record.get("full_vocab") is False:
        raise RecordProblem("invalid", "full_vocab is false; full-vocabulary logits are required")
    if isinstance(value, Mapping):
        for name in value:
            lowered = str(name).lower()
            if any(token in lowered for token in _SUSPICIOUS_LOGIT_KEYS):
                raise RecordProblem(
                    "invalid",
                    f"logits metadata {name!r} suggests truncated/top-k data",
                )
        if value.get("full") is False or value.get("full_vocab") is False:
            raise RecordProblem("invalid", "truncated logits object is not accepted")
        if value.get("truncated") not in (None, False):
            raise RecordProblem("invalid", "truncated logits object is not accepted")


def decode_full_logits(value: Any, vocab_size: int) -> array:
    """Decode dense full-vocabulary logits; reject every truncated/top-k representation."""
    if isinstance(value, list):
        if len(value) != vocab_size:
            raise RecordProblem(
                "invalid",
                f"logits has {len(value)} entries but vocab_size is {vocab_size}; "
                "truncated logits are not accepted",
            )
        result = array("d")
        append = result.append
        for index, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise RecordProblem("invalid", f"logits[{index}] is not a number")
            number = float(item)
            if not math.isfinite(number):
                raise RecordProblem("invalid", f"logits[{index}] is not finite")
            append(number)
        return result
    if isinstance(value, Mapping):
        if value.get("encoding") != "base64":
            raise RecordProblem(
                "invalid",
                "logits object must use encoding 'base64' containing full-vocabulary values",
            )
        dtype = value.get("dtype", "float32")
        if dtype not in _DTYPES:
            raise RecordProblem("invalid", f"unsupported logits dtype {dtype!r}")
        count = value.get("count")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count != vocab_size
        ):
            raise RecordProblem(
                "invalid",
                f"logits count {count!r} does not match vocab_size {vocab_size}",
            )
        encoded = value.get("data")
        if not isinstance(encoded, str) or not encoded:
            raise RecordProblem("invalid", "logits.data must be a non-empty base64 string")
        try:
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
            raise RecordProblem("invalid", f"logits.data is not valid base64: {exc}") from exc
        typecode, item_size = _DTYPES[dtype]
        expected = vocab_size * item_size
        if len(raw) != expected:
            raise RecordProblem(
                "invalid",
                f"decoded logits size {len(raw)} bytes does not match vocab_size {vocab_size} "
                f"x {dtype} ({expected} bytes); truncated logits are not accepted",
            )
        if typecode == "e":
            result = array("d", struct.unpack(f"<{vocab_size}e", raw))
        else:
            result = array(typecode)
            result.frombytes(raw)
            if sys.byteorder != "little":
                result.byteswap()
        for index, item in enumerate(result):
            if not math.isfinite(item):
                raise RecordProblem("invalid", f"logits[{index}] is not finite")
        return result
    raise RecordProblem("invalid", "logits must be a JSON array or a base64 full-vocab object")


def validate_logits_record(record: Mapping[str, Any]) -> LogitsPayload:
    input_sha256 = require_digest(record, "input_sha256")
    vocab_size = require_int(record, "vocab_size", minimum=1)
    vocab_sha256 = require_digest(record, "vocab_sha256")
    value = record.get("logits")
    _reject_truncation_metadata(record, value)
    logits = decode_full_logits(value, vocab_size)
    return LogitsPayload(input_sha256, vocab_size, vocab_sha256, logits)


def _logsumexp(logits: Sequence[float]) -> float:
    maximum = logits[0]
    for value in logits:
        if not math.isfinite(value):
            raise ValueError("non-finite logit")
        maximum = max(maximum, value)
    total = math.fsum(math.exp(value - maximum) for value in logits)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("logsumexp normalization failed")
    return maximum + math.log(total)


def _argmax_first(logits: Sequence[float]) -> tuple[int, float]:
    best_index = 0
    best_value = logits[0]
    for index in range(1, len(logits)):
        value = logits[index]
        if value > best_value:
            best_index = index
            best_value = value
    return best_index, best_value


def _kl_terms(
    reference: Sequence[float],
    candidate: Sequence[float],
    ref_lse: float,
    cand_lse: float,
):
    for ref_logit, cand_logit in zip(reference, candidate, strict=True):
        log_p = ref_logit - ref_lse
        p = math.exp(log_p)
        if p != 0.0:
            yield p * (log_p - (cand_logit - cand_lse))


def compare_full_logits(
    reference: Sequence[float], candidate: Sequence[float]
) -> LogitComparison:
    """Compute exact full-vocabulary KL(reference || candidate) in a numerically stable way."""
    if len(reference) == 0 or len(reference) != len(candidate):
        raise ValueError("reference and candidate logits must be non-empty and equal length")
    ref_lse = _logsumexp(reference)
    cand_lse = _logsumexp(candidate)
    ref_top1, ref_max = _argmax_first(reference)
    cand_top1, cand_max = _argmax_first(candidate)
    max_abs_diff = 0.0
    for ref_logit, cand_logit in zip(reference, candidate, strict=True):
        diff = abs((ref_logit - ref_lse) - (cand_logit - cand_lse))
        max_abs_diff = max(max_abs_diff, diff)
    kl = math.fsum(_kl_terms(reference, candidate, ref_lse, cand_lse))
    if kl < 0.0:
        kl = max(0.0, kl)
    ref_top1_logprob = ref_max - ref_lse
    cand_top1_logprob = cand_max - cand_lse
    return LogitComparison(
        kl=kl,
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        top1_match=ref_top1 == cand_top1,
        ref_top1_logprob=ref_top1_logprob,
        cand_top1_logprob=cand_top1_logprob,
        ref_top1_prob=math.exp(ref_top1_logprob),
        cand_top1_prob=math.exp(cand_top1_logprob),
        max_abs_logprob_diff=max_abs_diff,
    )


@dataclass
class _Accumulator:
    total: float = 0.0
    compensation: float = 0.0
    maximum: float = 0.0

    def add(self, value: float) -> None:
        # Neumaier compensated summation keeps the streaming mean accurate.
        running = self.total + value
        if abs(self.total) >= abs(value):
            self.compensation += (self.total - running) + value
        else:
            self.compensation += (value - running) + self.total
        self.total = running
        self.maximum = max(self.maximum, value)

    @property
    def sum(self) -> float:
        return self.total + self.compensation


@dataclass
class _ComparisonState:
    kind: str
    reference: str
    candidate: str
    thresholds: LogitThresholds
    coverage: Coverage
    top1_matches: int = 0
    kl_total: _Accumulator | None = None
    max_kl: float = 0.0
    max_logprob_diff: float = 0.0
    kl_limit_exceeded: int = 0
    logprob_limit_exceeded: int = 0
    first_top1_divergence: dict[str, Any] | None = None
    first_logprob_divergence: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.kl_total = _Accumulator()

    def observe(
        self,
        key: tuple[Any, ...],
        metric: LogitComparison,
        ref_val: LogitsPayload,
        cand_val: LogitsPayload,
    ) -> None:
        self.coverage.paired += 1
        assert self.kl_total is not None
        self.kl_total.add(metric.kl)
        self.max_kl = max(self.max_kl, metric.kl)
        self.max_logprob_diff = max(self.max_logprob_diff, metric.max_abs_logprob_diff)
        if metric.top1_match:
            self.top1_matches += 1
        if metric.kl > self.thresholds.max_kl:
            self.kl_limit_exceeded += 1
        if metric.max_abs_logprob_diff > self.thresholds.max_abs_logprob_diff:
            self.logprob_limit_exceeded += 1
        if not metric.top1_match and self.first_top1_divergence is None:
            self.first_top1_divergence = {
                **_location(key),
                "reference_token": metric.ref_top1,
                "candidate_token": metric.cand_top1,
                "reference_logprob": metric.ref_top1_logprob,
                "candidate_logprob": metric.cand_top1_logprob,
                "reference_probability": metric.ref_top1_prob,
                "candidate_probability": metric.cand_top1_prob,
                "kl": metric.kl,
            }
        if (
            metric.max_abs_logprob_diff > self.thresholds.max_abs_logprob_diff
            and self.first_logprob_divergence is None
        ):
            self.first_logprob_divergence = {
                **_location(key),
                "max_abs_logprob_diff": metric.max_abs_logprob_diff,
                "reference_token": metric.ref_top1,
                "candidate_token": metric.cand_top1,
                "kl": metric.kl,
            }

    def report(self) -> dict[str, Any]:
        measured = self.coverage.paired
        assert self.kl_total is not None
        mean_kl = self.kl_total.sum / measured if measured else None
        top1_rate = self.top1_matches / measured if measured else None
        failures: list[str] = []
        if self.kl_limit_exceeded:
            failures.append(
                f"{self.kl_limit_exceeded} positions exceeded max_kl="
                f"{self.thresholds.max_kl}"
            )
        if mean_kl is not None and mean_kl > self.thresholds.max_mean_kl:
            failures.append(f"mean KL {mean_kl:.6g} exceeded max_mean_kl={self.thresholds.max_mean_kl}")
        if top1_rate is not None and top1_rate < self.thresholds.min_top1_agreement:
            failures.append(
                f"top-1 agreement {top1_rate:.6g} below min_top1_agreement="
                f"{self.thresholds.min_top1_agreement}"
            )
        if self.logprob_limit_exceeded:
            failures.append(
                f"{self.logprob_limit_exceeded} positions exceeded max_abs_logprob_diff="
                f"{self.thresholds.max_abs_logprob_diff}"
            )
        if failures:
            verdict = "fail"
        elif not self.coverage.complete:
            verdict = "incomplete"
        else:
            verdict = "pass"
        return {
            "kind": self.kind,
            "reference": self.reference,
            "candidate": self.candidate,
            "verdict": verdict,
            "thresholds": self.thresholds.as_dict(),
            "coverage": self.coverage.as_dict(),
            "measured_positions": measured,
            "top1_agreement": {
                "matches": self.top1_matches,
                "total": measured,
                "rate": top1_rate,
            },
            "kl": {
                "mean": mean_kl,
                "max": self.max_kl if measured else None,
            },
            "max_abs_logprob_diff": self.max_logprob_diff if measured else None,
            "kl_limit_exceeded_positions": self.kl_limit_exceeded,
            "logprob_limit_exceeded_positions": self.logprob_limit_exceeded,
            "first_top1_divergence": self.first_top1_divergence,
            "first_logprob_divergence": self.first_logprob_divergence,
            "failures": failures,
        }


def _location(key: tuple[Any, ...]) -> dict[str, Any]:
    sample_id = key[0]
    position = key[1] if len(key) > 1 else None
    layer = key[2] if len(key) > 2 else -1
    return {
        "sample_id": sample_id,
        "position": position,
        "layer": layer if layer is not None and layer >= 0 else None,
    }


LogitsComparisonSpec = ComparisonSpec


@dataclass
class _Validated:
    payload: LogitsPayload | None = None
    problem_kind: str | None = None
    problem: str | None = None


def _validate_variant_record(
    record: VariantRecord, issues: IssueLog
) -> _Validated:
    if record.problem_kind is not None:
        category = {
            "error": "error_record",
            "uncovered": "uncovered_record",
            "invalid": "invalid_record",
        }.get(record.problem_kind, "invalid_record")
        issues.add(
            category,
            f"{record.variant}:{record.line}: {record.problem}",
            variant=record.variant,
            line=record.line,
        )
        return _Validated(problem_kind=record.problem_kind, problem=record.problem)
    assert record.payload is not None
    try:
        payload = validate_logits_record(record.payload)
    except RecordProblem as exc:
        issues.add(
            "invalid_record",
            f"{record.variant}:{record.line}: {exc}",
            variant=record.variant,
            line=record.line,
            key=record.key,
        )
        return _Validated(problem_kind=exc.kind, problem=str(exc))
    return _Validated(payload=payload)


def run_logits(
    variants: Mapping[str, Path],
    comparisons: Sequence[LogitsComparisonSpec],
    *,
    thresholds: LogitThresholds | None = None,
    expected_path: Path | None = None,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    issue_limit: int = 20,
) -> dict[str, Any]:
    if not comparisons:
        raise ValueError("at least one comparison is required")
    threshold_config = thresholds or LogitThresholds()
    threshold_config.validate()
    used_variants = sorted(
        {name for spec in comparisons for name in (spec.reference, spec.candidate)}
    )
    for name in used_variants:
        if name not in variants:
            raise ValueError(f"comparison references unknown variant {name!r}")
    sources = {name: variants[name] for name in used_variants}

    issues = IssueLog(limit=issue_limit)
    expected = ExpectedSamples(expected_path, issues, max_record_bytes)
    states = {
        (spec.kind, spec.reference, spec.candidate): _ComparisonState(
            spec.kind, spec.reference, spec.candidate, threshold_config, Coverage()
        )
        for spec in comparisons
    }
    if len(states) != len(comparisons):
        raise ValueError("duplicate comparison specification")
    specs = list(comparisons)
    last_sample_id: str | None = None

    for key, group in merge_joins(sources, parse_logits_record, issues, max_record_bytes):
        sample_id = str(key[0])
        if sample_id != last_sample_id:
            expected.observe(sample_id)
            last_sample_id = sample_id
        validated = {
            name: _validate_variant_record(record, issues) for name, record in group.items()
        }
        for spec in specs:
            state = states[(spec.kind, spec.reference, spec.candidate)]
            ref_val = validated.get(spec.reference)
            cand_val = validated.get(spec.candidate)
            if ref_val is None or cand_val is None:
                state.coverage.missing += 1
                missing_names = tuple(
                    name for name, value in ((spec.reference, ref_val), (spec.candidate, cand_val))
                    if value is None
                )
                issues.add(
                    "missing_record",
                    f"{spec.kind}: missing {', '.join(missing_names)} for key {key}",
                    comparison=spec.kind,
                    key=key,
                )
                continue
            problem = worst_problem(ref_val.problem_kind, cand_val.problem_kind)
            if problem is not None:
                state.coverage.add_problem(problem)
                continue
            assert ref_val.payload is not None and cand_val.payload is not None
            if ref_val.payload.input_sha256 != cand_val.payload.input_sha256:
                state.coverage.invalid += 1
                issues.add(
                    "input_mismatch",
                    f"{spec.kind}: input_sha256 differs at {key}",
                    key=key,
                    reference=ref_val.payload.input_sha256,
                    candidate=cand_val.payload.input_sha256,
                )
                continue
            if (
                ref_val.payload.vocab_size != cand_val.payload.vocab_size
                or ref_val.payload.vocab_sha256 != cand_val.payload.vocab_sha256
            ):
                state.coverage.invalid += 1
                issues.add(
                    "vocab_mismatch",
                    f"{spec.kind}: vocabulary differs at {key}",
                    key=key,
                    reference_vocab_size=ref_val.payload.vocab_size,
                    candidate_vocab_size=cand_val.payload.vocab_size,
                )
                continue
            try:
                metric = compare_full_logits(ref_val.payload.logits, cand_val.payload.logits)
            except ValueError as exc:
                state.coverage.invalid += 1
                issues.add("invalid_logits", f"{spec.kind}: {key}: {exc}", key=key)
                continue
            state.observe(key, metric, ref_val.payload, cand_val.payload)

    expected.finish()
    comparison_reports = [state.report() for state in states.values()]
    report = {
        "command": "logits",
        "verdict": overall_verdict(comparison_reports, issues),
        "config": {
            "variants": {name: str(variants[name]) for name in used_variants},
            "comparisons": [
                {"kind": s.kind, "reference": s.reference, "candidate": s.candidate}
                for s in specs
            ],
            "thresholds": threshold_config.as_dict(),
            "max_record_bytes": max_record_bytes,
        },
        "comparisons": comparison_reports,
        "expected": expected.as_dict(),
        "issues": issues.as_dict(),
    }
    report["exit_code"] = {"pass": 0, "fail": 1, "incomplete": 2}[report["verdict"]]
    return report


def overall_verdict(comparison_reports: Sequence[Mapping[str, Any]], issues: IssueLog) -> str:
    verdicts = [report["verdict"] for report in comparison_reports]
    if any(verdict == "fail" for verdict in verdicts):
        return "fail"
    if any(verdict != "pass" for verdict in verdicts) or not verdicts or issues.total > 0:
        return "incomplete"
    return "pass"
