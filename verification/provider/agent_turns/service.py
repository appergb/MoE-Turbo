"""Application service: runs every protocol driver and classifies each case."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from .domain.models import CaseOutcome, CaseStatus
from .ports import AgentTurnDriver, LiveContext

CASE_KINDS = ("tool_flow", "stream_close_recovery", "cancel_state")


class AgentTurnsService:
    def __init__(self, context: LiveContext, drivers: Sequence[AgentTurnDriver]):
        if not drivers:
            raise ValueError("At least one protocol driver is required")
        names = [driver.protocol for driver in drivers]
        if len(set(names)) != len(names):
            raise ValueError("Protocol drivers must have unique names")
        self.context = context
        self.drivers = tuple(drivers)

    def run(self, record: Callable[[dict[str, Any]], None]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for driver in self.drivers:
            for kind in CASE_KINDS:
                row = self._run_case(driver, kind, record)
                rows.append(row)
        return rows

    def _run_case(
        self, driver: AgentTurnDriver, kind: str, record: Callable[[dict[str, Any]], None]
    ) -> dict[str, Any]:
        case = f"{kind}.{driver.protocol}"
        started = time.monotonic()
        try:
            outcome = getattr(driver, kind)(self.context)
            if not isinstance(outcome, CaseOutcome):
                raise TypeError(f"{case} returned an invalid outcome")
        except Exception as exc:  # noqa: BLE001 - provider boundaries report failures as rows
            outcome = CaseOutcome.failed(f"{type(exc).__name__}: {self.context.redact(str(exc))}")
        if outcome.reason is not None:
            outcome = replace(outcome, reason=self.context.redact(outcome.reason))
        duration_ms = round((time.monotonic() - started) * 1000)
        row = outcome.row(case=case, protocol=driver.protocol, kind=kind, duration_ms=duration_ms)
        record(row)
        return row


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["status"] for row in rows)
    return {
        "passed": counts[CaseStatus.PASSED.value],
        "failed": counts[CaseStatus.FAILED.value],
        "not_applicable": counts[CaseStatus.NOT_APPLICABLE.value],
        "total": len(rows),
    }


def exit_code(rows: Sequence[dict[str, Any]]) -> int:
    summary = summarize(rows)
    return 0 if summary["failed"] == 0 and summary["passed"] > 0 else 1
