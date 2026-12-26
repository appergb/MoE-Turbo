"""Strict, protocol-neutral validation rules without any SDK or service imports."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import SchemaError, validators

CALL_ID_PATTERN = re.compile(r"^call_[0-9a-f]{24}$")


class StrictJsonError(ValueError):
    pass


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise StrictJsonError(f"non-finite JSON constant {token!r}")


def strict_json_object(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw:
        raise StrictJsonError("tool arguments must be a non-empty JSON string")
    try:
        value = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise StrictJsonError(f"invalid JSON document: {exc}") from exc
    if not isinstance(value, dict):
        raise StrictJsonError("tool arguments must be a JSON object")
    return value


def exact_json_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            exact_json_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            exact_json_equal(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def validate_arguments(
    raw: str, schema: dict[str, Any], expected: dict[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse streamed JSON strictly, validate its schema, and require exact typed values."""
    try:
        arguments = strict_json_object(raw)
    except StrictJsonError as exc:
        return None, [str(exc)]
    issues: list[str] = []
    try:
        cls = validators.validator_for(schema)
        cls.check_schema(schema)
        errors = sorted(
            cls(schema).iter_errors(arguments),
            key=lambda item: ([str(part) for part in item.absolute_path], item.message),
        )
    except SchemaError as exc:
        issues.append(f"invalid declared schema: {str(exc.message)[:160]}")
    except (TypeError, ValueError) as exc:
        issues.append(f"could not validate declared schema: {type(exc).__name__}")
    else:
        for error in errors[:3]:
            where = ".".join(str(part) for part in error.absolute_path) or "<root>"
            issues.append(f"schema mismatch at {where}: {str(error.message)[:160]}")
    if not exact_json_equal(arguments, expected):
        issues.append("arguments do not match expected typed values")
    return arguments, issues


def validate_call_id(call_id: Any, seen: tuple[str, ...] | list[str] = ()) -> list[str]:
    issues: list[str] = []
    if not isinstance(call_id, str) or not CALL_ID_PATTERN.fullmatch(call_id):
        issues.append("call id must match call_ followed by 24 lowercase hex characters")
    elif call_id in seen:
        issues.append("call id must be unique within the turn")
    return issues


def answer_matches(text: Any, token: str) -> bool:
    return isinstance(text, str) and bool(token) and token in text.strip()
