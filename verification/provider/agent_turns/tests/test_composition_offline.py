from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.placement.plan import Plan
from verification.provider.agent_turns.composition import run_live
from verification.provider.agent_turns.domain import scenario
from verification.provider.agent_turns.tests.test_sdk_flows import scripted_tool_call
from verification.provider.conftest import Images, Scripted
from windows.launch.composition import Application


def test_run_live_wires_loopback_report_and_all_cases_offline(tmp_path):
    root = Path(__file__).resolve().parents[4]
    real = Application(root)
    if not real.source.is_dir() and (root / ".work/polystrata/terminal").is_dir():
        real.source = root / ".work/polystrata"
    if (
        not (real.source / "terminal/serve/server.py").exists()
        or not (real.model / "encoder/tiktoken.model").exists()
    ):
        pytest.skip("Offline integration requires the pinned PolyStrata and encoding assets")

    call = scripted_tool_call()
    final = scenario.FINAL_CODE
    probe = scenario.PROBE_CODE
    long = "word " * 400
    engine = Scripted()
    engine.outputs = [
        call,
        final,
        long,
        probe,
        call,
        final,
        long,
        probe,
        long,
        call,
        final,
        long,
        probe,
        call,
        final,
        long,
        probe,
        call,
        final,
        long,
        probe,
        long,
    ]
    engine.delay = 0.004
    keys: list[str] = []
    reports = tmp_path / "reports"

    class _App:
        def executor(self, plan, label):
            return engine

        def bind(self, bound_engine, accounts, *, media=None, plan=None):
            keys.extend(accounts.values())
            local, apps = real.bind(bound_engine, accounts, media=Images(), plan=None)
            bound_engine.codec = local.codec
            return local, apps

    app = _App()
    app.reports = reports
    code = run_live(app, Plan(), "offline-integration", timeout_s=15, idle_timeout_s=3)
    assert code == 0
    report = reports / "offline-integration.jsonl"
    text = report.read_text("utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 15
    assert all(row["case"] == f"{row['kind']}.{row['protocol']}" for row in rows)
    statuses = [row["status"] for row in rows]
    assert statuses.count("passed") == 12
    assert statuses.count("failed") == 0
    assert statuses.count("not_applicable") == 3
    assert all(row["passed"] is True for row in rows if row["status"] == "passed")
    assert all(row["passed"] is None for row in rows if row["status"] == "not_applicable")
    assert keys and len(keys[0]) >= 24
    assert keys[0] not in text
    assert engine.total == 22
    assert engine.stopped == engine.total
