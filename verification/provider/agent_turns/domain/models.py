"""Pure domain models for the agent-turn acceptance slice."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CaseStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class CaseOutcome:
    status: CaseStatus
    turns: int = 0
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def passed(cls, evidence: dict[str, Any] | None = None, *, turns: int = 0) -> CaseOutcome:
        return cls(CaseStatus.PASSED, turns=turns, evidence=dict(evidence or {}))

    @classmethod
    def failed(
        cls, reason: str, evidence: dict[str, Any] | None = None, *, turns: int = 0
    ) -> CaseOutcome:
        return cls(CaseStatus.FAILED, turns=turns, reason=reason, evidence=dict(evidence or {}))

    @classmethod
    def not_applicable(cls, reason: str, *, turns: int = 0) -> CaseOutcome:
        return cls(CaseStatus.NOT_APPLICABLE, turns=turns, reason=reason)

    @property
    def passed_flag(self) -> bool | None:
        if self.status is CaseStatus.PASSED:
            return True
        if self.status is CaseStatus.FAILED:
            return False
        return None

    def row(self, *, case: str, protocol: str, kind: str, duration_ms: int) -> dict[str, Any]:
        return {
            "case": case,
            "protocol": protocol,
            "kind": kind,
            "status": self.status.value,
            "passed": self.passed_flag,
            "turns": self.turns,
            "duration_ms": duration_ms,
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }
