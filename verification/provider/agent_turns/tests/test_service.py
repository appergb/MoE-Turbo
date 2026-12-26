from __future__ import annotations

import json

import pytest

from inference.placement.plan import Plan
from verification.provider.agent_turns.adapters.jsonl import ExclusiveJsonlReport
from verification.provider.agent_turns.composition import (
    build_drivers,
    resolve_plan,
    validate_name,
)
from verification.provider.agent_turns.domain.models import CaseOutcome
from verification.provider.agent_turns.ports import LiveContext
from verification.provider.agent_turns.service import (
    AgentTurnsService,
    exit_code,
    summarize,
)


class _Driver:
    def __init__(self, protocol: str, outcome: CaseOutcome | Exception):
        self.protocol = protocol
        self.outcome = outcome

    def _result(self, context: LiveContext) -> CaseOutcome:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        return self._result(context)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        return self._result(context)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        return self._result(context)


def _context(is_idle=lambda: True) -> LiveContext:
    return LiveContext(
        urls={"openai": "http://127.0.0.1:1"},
        api_key="offline-test-key",
        model="model",
        is_idle=is_idle,
        timeout_s=1,
        idle_timeout_s=0.2,
        poll_s=0.01,
    )


def test_service_classifies_pass_fail_and_not_applicable_and_redacts_key():
    context = _context()
    secret = context.api_key
    rows = []
    service = AgentTurnsService(
        context,
        [
            _Driver("alpha", CaseOutcome.passed({"ok": 1}, turns=2)),
            _Driver("beta", RuntimeError(f"boom {secret} in transport")),
        ],
    )
    rows = service.run(rows.append)
    assert [row["case"] for row in rows] == [
        "tool_flow.alpha",
        "stream_close_recovery.alpha",
        "cancel_state.alpha",
        "tool_flow.beta",
        "stream_close_recovery.beta",
        "cancel_state.beta",
    ]
    assert rows[0]["status"] == "passed" and rows[0]["passed"] is True
    assert rows[0]["turns"] == 2 and rows[0]["evidence"] == {"ok": 1}
    assert rows[3]["status"] == "failed" and rows[3]["passed"] is False
    assert "boom" in rows[3]["reason"] and secret not in rows[3]["reason"]
    assert "[redacted]" in rows[3]["reason"]
    assert summarize(rows) == {"passed": 3, "failed": 3, "not_applicable": 0, "total": 6}
    assert exit_code(rows) == 1
    assert secret not in repr(context)


def test_not_applicable_is_distinct_and_never_counts_as_passed():
    context = _context()
    rows = []
    AgentTurnsService(
        context,
        [_Driver("alpha", CaseOutcome.not_applicable("no addressable resource"))],
    ).run(rows.append)
    assert {row["status"] for row in rows} == {"not_applicable"}
    assert all(row["passed"] is None for row in rows)
    assert all(row["reason"] == "no addressable resource" for row in rows)
    assert summarize(rows) == {"passed": 0, "failed": 0, "not_applicable": 3, "total": 3}
    assert exit_code(rows) == 1
    assert (
        exit_code([CaseOutcome.passed().row(case="c", protocol="p", kind="k", duration_ms=1)]) == 0
    )
    mixed = [
        CaseOutcome.passed().row(case="a", protocol="p", kind="k", duration_ms=1),
        CaseOutcome.not_applicable("x").row(case="b", protocol="p", kind="k", duration_ms=1),
    ]
    assert exit_code(mixed) == 0


def test_wait_idle_times_out_explicitly():
    context = _context(is_idle=lambda: False)
    idle, elapsed = context.wait_idle(timeout_s=0.05)
    assert idle is False and elapsed >= 40
    context = _context()
    idle, _ = context.wait_idle(timeout_s=0.05)
    assert idle is True


def test_exclusive_jsonl_report_writes_one_line_per_case(tmp_path):
    path = tmp_path / "report.jsonl"
    lines = []
    rows = [
        CaseOutcome.passed({"n": 1}, turns=2).row(
            case="tool_flow.a", protocol="a", kind="tool_flow", duration_ms=3
        ),
        CaseOutcome.not_applicable("n/a").row(
            case="cancel_state.a", protocol="a", kind="cancel_state", duration_ms=0
        ),
    ]
    with ExclusiveJsonlReport(path, echo=lines.append) as report:
        for row in rows:
            report.record(row)
    assert [json.loads(line) for line in path.read_text("utf-8").splitlines()] == rows
    assert lines == path.read_text("utf-8").splitlines()
    with pytest.raises(FileExistsError), ExclusiveJsonlReport(path, echo=lines.append):
        pass


def test_name_validation_and_driver_matrix():
    validate_name("agent-turns_2026")
    for bad in ("", "bad name", "a/b", "a.b"):
        with pytest.raises(ValueError):
            validate_name(bad)
    assert [driver.protocol for driver in build_drivers()] == [
        "openai_chat",
        "openai_responses",
        "anthropic_messages",
        "gemini_generate_content",
        "gemini_interactions",
    ]


def test_plan_override_file_is_merged_through_application(tmp_path):
    class _App:
        root = tmp_path

        def __init__(self):
            self.installed = None
            self.recommended_args = None

        def installed_plan(self, overrides):
            self.installed = overrides
            return Plan(context=8192)

        def recommended(self, context, concurrency, backend):
            self.recommended_args = (context, concurrency, backend)
            return Plan(context=context, concurrency=concurrency, backend=backend or "poly")

    app = _App()
    assert resolve_plan(app, None) == Plan(context=8192)
    assert app.installed == {}
    path = tmp_path / ".work" / "service-candidate.json"
    path.parent.mkdir()
    path.write_text('\ufeff{"context": 16384, "draft": "off"}', encoding="utf-8")
    plan = resolve_plan(app, path.relative_to(tmp_path))
    assert plan.context == 16384 and plan.draft == "off"
    assert app.recommended_args == (16384, 1, None)
