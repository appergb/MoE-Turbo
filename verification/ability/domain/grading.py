"""Deterministic, transparent auto-grading for JSON, static code, tool calls, and repetition."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from jsonschema import validators
from referencing import Registry

from .models import (
    AbilityIssue,
    TaskSpec,
    ToolCallExpectation,
    ToolCallRecord,
    TurnGrade,
    TurnObservation,
    TurnSpec,
)
from .repetition import RepetitionThresholds, detect_repetition
from .static_verify import verify_python_static

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} forbidden")


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object cleanly from fenced ```json blocks or raw balanced braces."""
    candidates: list[str] = []
    for match in _JSON_FENCE_RE.finditer(text):
        snippet = match.group(1).strip()
        if snippet.startswith("{"):
            candidates.append(snippet)

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    # Also scan for top-level balanced JSON objects in prose.
    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite)
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                candidates.append(text[pos:end])
            idx = end
        except ValueError:
            idx = pos + 1

    last_error: str | None = None
    parsed: list[dict[str, Any]] = []
    for raw in candidates:
        try:
            obj = json.loads(raw, parse_constant=_reject_nonfinite)
            if isinstance(obj, dict):
                parsed.append(obj)
        except ValueError as exc:
            last_error = str(exc)

    if not parsed:
        return None, last_error or "no_json_object_found"
    # Prefer the object with the most keys (full structured answer over tiny inline snippet).
    return max(parsed, key=lambda d: len(d)), None


def _values_match(
    actual: Any,
    expected: Any,
    *,
    float_tol: float,
    unordered_keys: frozenset[str] = frozenset(),
    key_name: str = "",
) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isfinite(float(actual)) and math.isclose(
            float(actual), expected, rel_tol=float_tol, abs_tol=float_tol
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip() == expected.strip()
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        if key_name in unordered_keys:
            try:
                return sorted(actual) == sorted(expected)
            except TypeError:
                return actual == expected
        return all(
            _values_match(a, e, float_tol=float_tol, unordered_keys=unordered_keys)
            for a, e in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            _values_match(
                actual[k],
                expected[k],
                float_tol=float_tol,
                unordered_keys=unordered_keys,
                key_name=k,
            )
            for k in expected
        )
    return actual == expected


def _grade_json(
    text: str,
    expected: dict[str, Any],
    *,
    float_tol: float,
    required_nonempty_str_fields: tuple[str, ...],
) -> tuple[bool, dict[str, Any], list[str]]:
    obj, err = extract_json_object(text)
    if obj is None:
        return False, {"parsed": False, "error": err}, [f"json_parse_failed:{err}"]

    mismatches: dict[str, Any] = {}
    for key, exp_val in expected.items():
        if key not in obj:
            mismatches[key] = {"expected": exp_val, "actual": "<missing>"}
            continue
        if not _values_match(obj[key], exp_val, float_tol=float_tol, key_name=key):
            mismatches[key] = {"expected": exp_val, "actual": obj[key]}

    for field in required_nonempty_str_fields:
        val = obj.get(field)
        if not isinstance(val, str) or len(val.strip()) < 12:
            mismatches[field] = {"expected": "<non-empty explanation >=12 chars>", "actual": val}

    failures = [f"json_field_mismatch:{k}" for k in sorted(mismatches)]
    return (
        not mismatches,
        {
            "parsed": True,
            "checked_fields": len(expected) + len(required_nonempty_str_fields),
            "matched_fields": len(expected) + len(required_nonempty_str_fields) - len(mismatches),
            "mismatches": mismatches,
        },
        failures,
    )


def _validate_tool_schema(call: ToolCallRecord, tools_by_name: dict[str, dict[str, Any]]) -> str | None:
    tool = tools_by_name.get(call.name)
    if tool is None:
        return f"undeclared_tool:{call.name}"
    schema = tool.get("parameters") or {"type": "object"}
    cls = validators.validator_for(schema)
    validator = cls(schema, registry=Registry())
    errors = list(validator.iter_errors(call.arguments))
    if errors:
        return f"schema_violation:{call.name}:{errors[0].message}"
    return None


def _grade_tool_calls(
    observed: Sequence[ToolCallRecord],
    expected: tuple[ToolCallExpectation, ...],
    tools: Sequence[dict[str, Any]],
    *,
    expect_none: bool,
) -> tuple[bool, dict[str, Any], list[str]]:
    tools_by_name = {
        (t["function"]["name"] if t.get("type") == "function" else t["name"]): (
            t["function"] if t.get("type") == "function" else t
        )
        for t in tools
    }
    failures: list[str] = []
    schema_errors: list[str] = []
    for call in observed:
        err = _validate_tool_schema(call, tools_by_name)
        if err is not None:
            schema_errors.append(err)
            failures.append(err)

    if expect_none:
        if observed:
            failures.append(f"unexpected_tool_calls:count={len(observed)}")
        return (
            not failures,
            {"observed_count": len(observed), "expected_count": 0, "schema_errors": schema_errors},
            failures,
        )

    if len(observed) != len(expected):
        failures.append(f"tool_call_count_mismatch:expected={len(expected)}:actual={len(observed)}")

    # Match expected calls order-insensitively across parallel calls.
    unmatched_indices = list(range(len(observed)))
    matched = 0
    call_details: list[dict[str, Any]] = []
    for exp in expected:
        found_idx = None
        for idx in unmatched_indices:
            cand = observed[idx]
            if cand.name != exp.name:
                continue
            if _values_match(
                cand.arguments,
                exp.expected_args,
                float_tol=1e-6,
                unordered_keys=frozenset(exp.unordered_list_fields),
            ):
                found_idx = idx
                break
        if found_idx is not None:
            unmatched_indices.remove(found_idx)
            matched += 1
            call_details.append({"name": exp.name, "matched": True})
        else:
            failures.append(f"missing_or_wrong_tool_call:{exp.name}")
            call_details.append(
                {
                    "name": exp.name,
                    "matched": False,
                    "expected_args": exp.expected_args,
                    "observed": [c.to_dict() for c in observed],
                }
            )

    return (
        not failures,
        {
            "observed_count": len(observed),
            "expected_count": len(expected),
            "matched_count": matched,
            "schema_errors": schema_errors,
            "calls": call_details,
        },
        failures,
    )


def grade_turn(
    task: TaskSpec,
    turn_spec: TurnSpec,
    obs: TurnObservation,
    *,
    previous_code_sha256: str | None = None,
    repetition_thresholds: RepetitionThresholds | None = None,
) -> tuple[TurnGrade, str | None]:
    """Deterministically grade one turn observation; returns (TurnGrade, latest_code_sha256)."""
    issues: list[AbilityIssue] = []
    checks: dict[str, Any] = {}
    latest_sha = previous_code_sha256

    if obs.error:
        issues.append(
            AbilityIssue(
                code="execution_error",
                severity="fail",
                message=f"Turn execution failed: {obs.error}",
                task_id=task.id,
                turn_index=obs.turn_index,
            )
        )

    finish = {"eos": "stop", "grammar": "stop", "limit": "length"}.get(obs.finish, obs.finish)
    if not obs.error and finish not in ("stop", "length"):
        issues.append(
            AbilityIssue(
                code="invalid_finish",
                severity="fail",
                message="Missing or unsupported terminal reason.",
                task_id=task.id,
                turn_index=obs.turn_index,
            )
        )

    if finish == "length" and not turn_spec.allow_length_finish:
        issues.append(
            AbilityIssue(
                code="truncated_output",
                severity="fail",
                message=f"Turn hit max_tokens ({obs.finish!r}) before natural completion.",
                task_id=task.id,
                turn_index=obs.turn_index,
                details={"output_tokens": obs.output_tokens},
            )
        )

    rep_kwargs: dict[str, Any] = {
        "reasoning": obs.reasoning,
        "finish": finish,
        "tool_calls": obs.tool_calls,
        "token_ids": obs.output_token_ids,
    }
    if repetition_thresholds is not None:
        rep_kwargs["thresholds"] = repetition_thresholds
    rep = detect_repetition(obs.text, **rep_kwargs)
    if rep.flagged:
        issues.append(
            AbilityIssue(
                code="repetition_detected",
                severity="fail",
                message="Repetition or degeneration detected: " + "; ".join(rep.reasons),
                task_id=task.id,
                turn_index=obs.turn_index,
                details=rep.to_dict(),
            )
        )

    if turn_spec.expected_tool_calls or turn_spec.expect_no_tool_calls:
        ok, detail, fails = _grade_tool_calls(
            obs.tool_calls,
            turn_spec.expected_tool_calls,
            task.tools,
            expect_none=turn_spec.expect_no_tool_calls,
        )
        checks["tool_calls"] = {"passed": ok, **detail}
        for code in fails:
            issues.append(
                AbilityIssue(
                    code="tool_call_check_failed",
                    severity="fail",
                    message=code,
                    task_id=task.id,
                    turn_index=obs.turn_index,
                )
            )

    if turn_spec.static_code is not None:
        outcome = verify_python_static(
            obs.text,
            turn_spec.static_code,
            previous_code_sha256=previous_code_sha256,
        )
        if outcome.code_sha256 is not None:
            latest_sha = outcome.code_sha256
        checks["static_code"] = {
            "passed": outcome.passed,
            "failures": list(outcome.failures),
            **outcome.details,
        }
        for fail_msg in outcome.failures:
            issues.append(
                AbilityIssue(
                    code="static_code_check_failed",
                    severity="fail",
                    message=fail_msg,
                    task_id=task.id,
                    turn_index=obs.turn_index,
                )
            )

    if turn_spec.expected_json is not None:
        ok, detail, fails = _grade_json(
            obs.text,
            turn_spec.expected_json,
            float_tol=turn_spec.json_float_tol,
            required_nonempty_str_fields=turn_spec.required_nonempty_str_fields,
        )
        checks["json_answer"] = {"passed": ok, **detail}
        for fail_msg in fails:
            issues.append(
                AbilityIssue(
                    code="json_answer_mismatch",
                    severity="fail",
                    message=fail_msg,
                    task_id=task.id,
                    turn_index=obs.turn_index,
                    details=detail.get("mismatches", {}),
                )
            )

    passed = not any(i.severity in ("fail", "incomplete") for i in issues)
    return (
        TurnGrade(
            turn_index=obs.turn_index,
            turn_id=obs.turn_id,
            passed=passed,
            checks=checks,
            repetition=rep,
            issues=tuple(issues),
        ),
        latest_sha,
    )
