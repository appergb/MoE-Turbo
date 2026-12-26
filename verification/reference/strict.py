"""Strict temperature-0 greedy token sequences and exact state checks."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .logits import overall_verdict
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

StrictComparisonSpec = ComparisonSpec


def _canonical_state_value(value: Any) -> str:
    if value is None:
        raise RecordProblem("invalid", "state values must not be null")
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise RecordProblem("invalid", f"state value is not canonical JSON: {exc}") from exc


def _decode_states(record: Mapping[str, Any], *, required: bool) -> dict[str, str] | None:
    if "states" not in record or record["states"] is None:
        if required:
            raise RecordProblem("invalid", "states must be a non-empty object")
        return None
    value = record["states"]
    if not isinstance(value, Mapping) or not value:
        raise RecordProblem("invalid", "states must be a non-empty object")
    decoded: dict[str, str] = {}
    for name, item in value.items():
        if not isinstance(name, str) or not name.strip():
            raise RecordProblem("invalid", "state names must be non-empty strings")
        decoded[name] = _canonical_state_value(item)
    return decoded


def _preview(value: str | None, limit: int = 160) -> str | None:
    if value is None:
        return None
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


# ---------------------------------------------------------------------------
# Temperature-0 greedy token sequences
# ---------------------------------------------------------------------------


def parse_tokens_record(record: Mapping[str, Any], line: int) -> ParsedRecord:
    del line
    sample_id = require_nonempty_str(record, "sample_id")
    key = (sample_id,)
    kind, message = classify_record_status(record)
    if kind is not None:
        return ParsedRecord(key, None, kind, f"{sample_id}: {message}")
    return ParsedRecord(key, record)


@dataclass(frozen=True)
class TokensPayload:
    input_sha256: str
    vocab_size: int
    vocab_sha256: str
    tokens: tuple[int, ...]
    finish_reason: str | None
    states: Mapping[str, str] | None


def validate_tokens_record(record: Mapping[str, Any]) -> TokensPayload:
    input_sha256 = require_digest(record, "input_sha256")
    vocab_size = require_int(record, "vocab_size", minimum=1)
    vocab_sha256 = require_digest(record, "vocab_sha256")
    if "temperature" not in record or record["temperature"] is None:
        raise RecordProblem("invalid", "temperature must be explicitly 0 for greedy verification")
    temperature = record["temperature"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise RecordProblem("invalid", "temperature must be numeric 0 for greedy verification")
    if not math.isfinite(float(temperature)) or float(temperature) != 0.0:
        raise RecordProblem(
            "invalid",
            f"temperature must be 0 for greedy verification, got {temperature!r}",
        )
    if "do_sample" in record and record["do_sample"] not in (None, False):
        raise RecordProblem("invalid", "do_sample must be false for greedy verification")
    raw_tokens = record.get("tokens")
    if not isinstance(raw_tokens, list) or not raw_tokens:
        raise RecordProblem("invalid", "tokens must be a non-empty list of token IDs")
    tokens: list[int] = []
    for index, token in enumerate(raw_tokens):
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise RecordProblem("invalid", f"tokens[{index}] must be a non-negative integer")
        tokens.append(token)
    finish_reason = record.get("finish_reason")
    if finish_reason is not None and (
        not isinstance(finish_reason, str) or not finish_reason.strip()
    ):
        raise RecordProblem("invalid", "finish_reason must be a non-empty string or null")
    states = _decode_states(record, required=False)
    return TokensPayload(
        input_sha256=input_sha256,
        vocab_size=vocab_size,
        vocab_sha256=vocab_sha256,
        tokens=tuple(tokens),
        finish_reason=finish_reason,
        states=states,
    )


def first_token_divergence(
    sample_id: str, reference: tuple[int, ...], candidate: tuple[int, ...]
) -> dict[str, Any]:
    limit = min(len(reference), len(candidate))
    index = 0
    while index < limit and reference[index] == candidate[index]:
        index += 1
    ref_token = reference[index] if index < len(reference) else None
    cand_token = candidate[index] if index < len(candidate) else None
    if ref_token is not None and cand_token is not None:
        kind = "value"
    elif ref_token is None and cand_token is not None:
        kind = "reference_ended"
    elif cand_token is None and ref_token is not None:
        kind = "candidate_ended"
    else:  # pragma: no cover - identical sequences never call this function
        kind = "identical"
    return {
        "sample_id": sample_id,
        "index": index,
        "kind": kind,
        "reference_token": ref_token,
        "candidate_token": cand_token,
        "reference_length": len(reference),
        "candidate_length": len(candidate),
    }


def compare_state_maps(
    reference: Mapping[str, str], candidate: Mapping[str, str]
) -> tuple[int, dict[str, Any] | None]:
    entries_compared = 0
    first_mismatch: dict[str, Any] | None = None
    for state_name in sorted(set(reference) | set(candidate)):
        in_reference = state_name in reference
        in_candidate = state_name in candidate
        if in_reference and in_candidate:
            entries_compared += 1
            if reference[state_name] == candidate[state_name]:
                continue
            mismatch = {
                "state": state_name,
                "kind": "value",
                "reference": _preview(reference[state_name]),
                "candidate": _preview(candidate[state_name]),
            }
        else:
            mismatch = {
                "state": state_name,
                "kind": "missing_key",
                "reference": _preview(reference.get(state_name)),
                "candidate": _preview(candidate.get(state_name)),
            }
        if first_mismatch is None:
            first_mismatch = mismatch
    return entries_compared, first_mismatch


@dataclass
class _TokensState:
    kind: str
    reference: str
    candidate: str
    require_states: bool
    coverage: Coverage = field(default_factory=Coverage)
    tokens_matched: int = 0
    states_checked: int = 0
    strict_failure_samples: int = 0
    first_token_divergence: dict[str, Any] | None = None
    first_finish_reason_mismatch: dict[str, Any] | None = None
    first_state_mismatch: dict[str, Any] | None = None

    def report(self) -> dict[str, Any]:
        measured = self.coverage.paired
        match_rate = self.tokens_matched / measured if measured else None
        failures: list[str] = []
        if self.first_token_divergence is not None:
            failures.append(
                "temperature-0 tokens diverged at "
                f"{self.first_token_divergence['sample_id']}[{self.first_token_divergence['index']}]"
            )
        if self.strict_failure_samples:
            failures.append(f"{self.strict_failure_samples} samples failed strict checks")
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
            "thresholds": {
                "temperature": 0,
                "exact_tokens": True,
                "require_states": self.require_states,
            },
            "coverage": self.coverage.as_dict(),
            "samples_compared": measured,
            "tokens_matched": self.tokens_matched,
            "token_match_rate": match_rate,
            "states_checked": self.states_checked,
            "strict_failure_samples": self.strict_failure_samples,
            "first_token_divergence": self.first_token_divergence,
            "first_finish_reason_mismatch": self.first_finish_reason_mismatch,
            "first_state_mismatch": self.first_state_mismatch,
            "failures": failures,
        }


@dataclass
class _ValidatedTokens:
    payload: TokensPayload | None = None
    problem_kind: str | None = None


def _validate_tokens_variant(record: VariantRecord, issues: IssueLog) -> _ValidatedTokens:
    if record.problem_kind is not None:
        category = "error_record" if record.problem_kind == "error" else "uncovered_record"
        issues.add(
            category,
            f"{record.variant}:{record.line}: {record.problem}",
            variant=record.variant,
            line=record.line,
        )
        return _ValidatedTokens(problem_kind=record.problem_kind)
    assert record.payload is not None
    try:
        payload = validate_tokens_record(record.payload)
    except RecordProblem as exc:
        issues.add(
            "invalid_record",
            f"{record.variant}:{record.line}: {exc}",
            variant=record.variant,
            line=record.line,
            key=record.key,
        )
        return _ValidatedTokens(problem_kind=exc.kind)
    return _ValidatedTokens(payload=payload)


def _observe_tokens_pair(
    state: _TokensState,
    sample_id: str,
    ref_val: TokensPayload,
    cand_val: TokensPayload,
    issues: IssueLog,
) -> None:
    if ref_val.input_sha256 != cand_val.input_sha256:
        state.coverage.invalid += 1
        issues.add(
            "input_mismatch",
            f"{state.kind}: input_sha256 differs for {sample_id}",
            comparison=state.kind,
            sample_id=sample_id,
        )
        return
    if (
        ref_val.vocab_size != cand_val.vocab_size
        or ref_val.vocab_sha256 != cand_val.vocab_sha256
    ):
        state.coverage.invalid += 1
        issues.add(
            "vocab_mismatch",
            f"{state.kind}: vocabulary differs for {sample_id}",
            comparison=state.kind,
            sample_id=sample_id,
        )
        return

    strict_failed = False
    state.coverage.paired += 1
    if ref_val.tokens == cand_val.tokens:
        state.tokens_matched += 1
    else:
        strict_failed = True
        if state.first_token_divergence is None:
            state.first_token_divergence = first_token_divergence(
                sample_id, ref_val.tokens, cand_val.tokens
            )
    if ref_val.finish_reason != cand_val.finish_reason:
        strict_failed = True
        if state.first_finish_reason_mismatch is None:
            state.first_finish_reason_mismatch = {
                "sample_id": sample_id,
                "reference": ref_val.finish_reason,
                "candidate": cand_val.finish_reason,
            }

    ref_states = ref_val.states
    cand_states = cand_val.states
    if ref_states is None or cand_states is None:
        if state.require_states or (ref_states is None) != (cand_states is None):
            state.coverage.missing_state += 1
            issues.add(
                "missing_state",
                f"{state.kind}: states missing for {sample_id}",
                comparison=state.kind,
                sample_id=sample_id,
            )
    else:
        state.states_checked += 1
        entries, mismatch = compare_state_maps(ref_states, cand_states)
        del entries
        if mismatch is not None:
            strict_failed = True
            if state.first_state_mismatch is None:
                state.first_state_mismatch = {"sample_id": sample_id, **mismatch}
    if strict_failed:
        state.strict_failure_samples += 1


def run_tokens(
    variants: Mapping[str, Path],
    comparisons: Sequence[StrictComparisonSpec],
    *,
    require_states: bool = False,
    expected_path: Path | None = None,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    issue_limit: int = 20,
) -> dict[str, Any]:
    if not comparisons:
        raise ValueError("at least one comparison is required")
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
        (spec.kind, spec.reference, spec.candidate): _TokensState(
            spec.kind, spec.reference, spec.candidate, require_states
        )
        for spec in comparisons
    }
    if len(states) != len(comparisons):
        raise ValueError("duplicate comparison specification")
    specs = list(comparisons)
    for key, group in merge_joins(sources, parse_tokens_record, issues, max_record_bytes):
        sample_id = str(key[0])
        expected.observe(sample_id)
        validated = {
            name: _validate_tokens_variant(record, issues) for name, record in group.items()
        }
        for spec in specs:
            state = states[(spec.kind, spec.reference, spec.candidate)]
            ref_val = validated.get(spec.reference)
            cand_val = validated.get(spec.candidate)
            if ref_val is None or cand_val is None:
                state.coverage.missing += 1
                issues.add(
                    "missing_record",
                    f"{spec.kind}: missing record for sample {sample_id}",
                    comparison=spec.kind,
                    sample_id=sample_id,
                )
                continue
            problem = worst_problem(ref_val.problem_kind, cand_val.problem_kind)
            if problem is not None:
                state.coverage.add_problem(problem)
                continue
            assert ref_val.payload is not None and cand_val.payload is not None
            _observe_tokens_pair(state, sample_id, ref_val.payload, cand_val.payload, issues)
    expected.finish()
    reports = [state.report() for state in states.values()]
    report = {
        "command": "tokens",
        "verdict": overall_verdict(reports, issues),
        "config": {
            "variants": {name: str(variants[name]) for name in used_variants},
            "comparisons": [
                {"kind": s.kind, "reference": s.reference, "candidate": s.candidate}
                for s in specs
            ],
            "require_states": require_states,
            "max_record_bytes": max_record_bytes,
        },
        "comparisons": reports,
        "expected": expected.as_dict(),
        "issues": issues.as_dict(),
    }
    report["exit_code"] = {"pass": 0, "fail": 1, "incomplete": 2}[report["verdict"]]
    return report


# ---------------------------------------------------------------------------
# Strict state records
# ---------------------------------------------------------------------------


def parse_state_record(record: Mapping[str, Any], line: int) -> ParsedRecord:
    del line
    sample_id = require_nonempty_str(record, "sample_id")
    position = optional_int(record, "position", minimum=0, default=-1)
    layer = optional_int(record, "layer", minimum=0, default=-1)
    key = (sample_id, position, layer)
    kind, message = classify_record_status(record)
    if kind is not None:
        return ParsedRecord(key, None, kind, f"{sample_id}: {message}")
    return ParsedRecord(key, record)


@dataclass(frozen=True)
class StatePayload:
    input_sha256: str
    states: Mapping[str, str]


def validate_state_record(record: Mapping[str, Any]) -> StatePayload:
    input_sha256 = require_digest(record, "input_sha256")
    states = _decode_states(record, required=True)
    assert states is not None
    return StatePayload(input_sha256, states)


@dataclass
class _StateState:
    kind: str
    reference: str
    candidate: str
    required_states: tuple[str, ...]
    coverage: Coverage = field(default_factory=Coverage)
    entries_checked: int = 0
    mismatched_records: int = 0
    first_mismatch: dict[str, Any] | None = None

    def report(self) -> dict[str, Any]:
        measured = self.coverage.paired
        failures: list[str] = []
        if self.mismatched_records:
            failures.append(f"{self.mismatched_records} records had strict state mismatches")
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
            "required_states": list(self.required_states),
            "coverage": self.coverage.as_dict(),
            "records_compared": measured,
            "entries_checked": self.entries_checked,
            "mismatched_records": self.mismatched_records,
            "first_mismatch": self.first_mismatch,
            "failures": failures,
        }


@dataclass
class _ValidatedState:
    payload: StatePayload | None = None
    problem_kind: str | None = None


def _validate_state_variant(record: VariantRecord, issues: IssueLog) -> _ValidatedState:
    if record.problem_kind is not None:
        category = "error_record" if record.problem_kind == "error" else "uncovered_record"
        issues.add(
            category,
            f"{record.variant}:{record.line}: {record.problem}",
            variant=record.variant,
            line=record.line,
        )
        return _ValidatedState(problem_kind=record.problem_kind)
    assert record.payload is not None
    try:
        payload = validate_state_record(record.payload)
    except RecordProblem as exc:
        issues.add(
            "invalid_record",
            f"{record.variant}:{record.line}: {exc}",
            variant=record.variant,
            line=record.line,
            key=record.key,
        )
        return _ValidatedState(problem_kind=exc.kind)
    return _ValidatedState(payload=payload)


def _state_location(key: tuple[Any, ...]) -> dict[str, Any]:
    sample_id = key[0]
    position = key[1] if len(key) > 1 and key[1] >= 0 else None
    layer = key[2] if len(key) > 2 and key[2] >= 0 else None
    return {"sample_id": sample_id, "position": position, "layer": layer}


def run_states(
    variants: Mapping[str, Path],
    comparisons: Sequence[StrictComparisonSpec],
    *,
    required_states: Sequence[str] = (),
    expected_path: Path | None = None,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    issue_limit: int = 20,
) -> dict[str, Any]:
    if not comparisons:
        raise ValueError("at least one comparison is required")
    required: list[str] = []
    for name in required_states:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("required state names must be non-empty strings")
        if name not in required:
            required.append(name)
    required_tuple = tuple(required)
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
        (spec.kind, spec.reference, spec.candidate): _StateState(
            spec.kind, spec.reference, spec.candidate, required_tuple
        )
        for spec in comparisons
    }
    if len(states) != len(comparisons):
        raise ValueError("duplicate comparison specification")
    specs = list(comparisons)
    last_sample_id: str | None = None
    for key, group in merge_joins(sources, parse_state_record, issues, max_record_bytes):
        sample_id = str(key[0])
        if sample_id != last_sample_id:
            expected.observe(sample_id)
            last_sample_id = sample_id
        validated = {
            name: _validate_state_variant(record, issues) for name, record in group.items()
        }
        for spec in specs:
            state = states[(spec.kind, spec.reference, spec.candidate)]
            ref_val = validated.get(spec.reference)
            cand_val = validated.get(spec.candidate)
            if ref_val is None or cand_val is None:
                state.coverage.missing += 1
                issues.add(
                    "missing_record",
                    f"{spec.kind}: missing state record for key {key}",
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
                    comparison=spec.kind,
                    key=key,
                )
                continue
            missing_required = [
                name
                for name in state.required_states
                if name not in ref_val.payload.states or name not in cand_val.payload.states
            ]
            if missing_required:
                state.coverage.missing_state += 1
                issues.add(
                    "missing_state",
                    f"{spec.kind}: required states {missing_required} missing at {key}",
                    comparison=spec.kind,
                    key=key,
                    missing=missing_required,
                )
                continue
            entries, mismatch = compare_state_maps(
                ref_val.payload.states, cand_val.payload.states
            )
            state.entries_checked += entries
            state.coverage.paired += 1
            if mismatch is not None:
                state.mismatched_records += 1
                if state.first_mismatch is None:
                    state.first_mismatch = {**_state_location(key), **mismatch}
    expected.finish()
    reports = [state.report() for state in states.values()]
    report = {
        "command": "states",
        "verdict": overall_verdict(reports, issues),
        "config": {
            "variants": {name: str(variants[name]) for name in used_variants},
            "comparisons": [
                {"kind": s.kind, "reference": s.reference, "candidate": s.candidate}
                for s in specs
            ],
            "required_states": list(required_tuple),
            "max_record_bytes": max_record_bytes,
        },
        "comparisons": reports,
        "expected": expected.as_dict(),
        "issues": issues.as_dict(),
    }
    report["exit_code"] = {"pass": 0, "fail": 1, "incomplete": 2}[report["verdict"]]
    return report
