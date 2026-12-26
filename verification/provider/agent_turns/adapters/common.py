"""Small adapter helpers shared by protocol drivers."""

from __future__ import annotations

from typing import Any

from ..domain.models import CaseOutcome


def result_from_issues(issues: list[str], evidence: dict[str, Any], *, turns: int) -> CaseOutcome:
    if issues:
        return CaseOutcome.failed("; ".join(issues), evidence, turns=turns)
    return CaseOutcome.passed(evidence, turns=turns)


def finish_name(value: Any) -> str | None:
    if value is None:
        return None
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        return enum_value
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)
