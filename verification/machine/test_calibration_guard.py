"""The Windows installation lock is not reentrant. Real command dispatch must own it only once."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from inference.placement.plan import Plan
from verification.ability.execution.runtime_adapter import open_local_model, open_raw_executor
from verification.machine.test_memory_cache import HOST
from windows.launch import __main__ as cli
from windows.launch import composition
from windows.launch.composition import Application
from windows.maintenance import operator


@pytest.fixture
def locked(tmp_path, monkeypatch):
    seen = []

    @contextmanager
    def no_reentry(root):
        if seen and seen[-1] == "enter":
            raise RuntimeError("busy")
        seen.append("enter")
        try:
            yield
        finally:
            seen.append("exit")

    monkeypatch.setattr(operator, "service_lock", no_reentry)
    monkeypatch.setattr(composition, "platform", "win32", raising=False)
    monkeypatch.setattr(Application, "machine", lambda self: HOST)
    monkeypatch.setattr(
        Application, "_calibrate", lambda *a: pytest.fail("calibration during inference")
    )
    return Application(tmp_path), seen


def try_calibration(app, seen):
    assert seen == ["enter"]
    with pytest.raises(RuntimeError, match="busy"):
        app.calibrate()
    details = []
    app.calibrate_if_needed(log=details.append)
    assert details and "busy" in details[0]


@pytest.mark.parametrize("command", ["bench", "fill", "check-api"])
def test_dispatch_owns_one_lock_before_measuring_and_releases_on_cancel(
    locked, monkeypatch, command
):
    from verification.provider import live
    from verification.workloads import boundary

    app, seen = locked

    def exercise(application, *args):
        try_calibration(application, seen)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "benchmark", exercise)
    monkeypatch.setattr(live, "run", exercise)
    monkeypatch.setattr(boundary, "run_boundary", exercise)
    monkeypatch.setattr(sys, "argv", ["launch", "--root", str(app.root), command])
    with pytest.raises(KeyboardInterrupt):
        cli.main()
    assert seen == ["enter", "exit"]
    with app.measurement():
        assert seen[-1] == "enter"
    assert seen == ["enter", "exit"] * 2


@pytest.mark.parametrize("factory", [open_local_model, open_raw_executor])
def test_ability_model_or_worker_does_not_reenter_the_lock(locked, monkeypatch, factory):
    app, seen = locked
    worker = SimpleNamespace(close=lambda: None)
    model = SimpleNamespace(id="offline", capacity=32768, close=worker.close)
    monkeypatch.setattr(app, "verify", lambda *a: None)
    monkeypatch.setattr(app, "codec", object)
    monkeypatch.setattr(app, "executor", lambda *a: worker)
    monkeypatch.setattr(app, "_runtime", lambda *a: (model, object(), object()))
    with factory(app, Plan()):
        try_calibration(app, seen)
    assert seen == ["enter", "exit"]


def test_running_service_can_measure_inside_its_existing_lock(locked, monkeypatch):
    from monitoring.console import api
    from verification.workloads import run
    from windows.launch import serve
    from windows.machine import observe

    app, seen = locked
    resource = SimpleNamespace(close=lambda: None, restart=lambda: None)
    runtime = SimpleNamespace(
        codec=object(),
        media=resource,
        id="offline",
        measurements=SimpleNamespace(timings=lambda **k: None),
    )
    monkeypatch.setattr(serve, "credentials", lambda path: {})
    monkeypatch.setattr(app, "executor", lambda *a: resource)
    monkeypatch.setattr(app, "bind", lambda *a, **k: (runtime, {}))
    monkeypatch.setattr(api, "mount", lambda *a, **k: object())
    monkeypatch.setattr(observe, "WindowsSensors", lambda *a: resource)
    monkeypatch.setattr(run, "prompt", lambda *a: [1, 2])
    monkeypatch.setattr(run, "timed", lambda *a: ({"measured": True}, None))

    async def exercise(apps, addresses, control):
        try_calibration(app, seen)
        assert control.measure() == {"measured": True}

    monkeypatch.setattr(serve, "until_signal", exercise)
    app.serve(
        SimpleNamespace(monitor_host="127.0.0.1", monitor_port=0, monitor_network=None),
        HOST,
        Plan(),
    )
    assert seen == ["enter", "exit"]
