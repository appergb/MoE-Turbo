"""Late stock capability mismatches. No real hardware or files outside tmp_path."""

import json
from pathlib import Path

import pytest

from inference.placement.plan import Machine
from windows.launch.composition import Application
from windows.setup import environment, selection
from windows.setup.engines import inspect_engine

HOST = Machine(
    "Windows",
    "RTX 4070 Laptop",
    8192,
    7800,
    32768,
    28000,
    24,
    32,
    "621.47",
    "8.9",
    "i9",
    bandwidth_gbs=48,
    isa=("avx2",),
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"context": 1048576, "kv_warm_mib": 1024},
        {"context": 1048576, "kv_ahead": 16},
        {"context": 1048576, "kv_read_rows": 8192},
        {"context": 32768, "ple_warm_mib": 1024},
        {"context": 32768, "aggregate_tokens": 24576, "aggregate_stages": 3},
    ],
)
def test_stock_capabilities_checked_before_model_loading(tmp_path: Path, monkeypatch, overrides):
    stock = tmp_path / "build/upstream/strata-poly.exe"
    stock.parent.mkdir(parents=True)
    stock.write_bytes(b"stock")
    saved = tmp_path / ".runtime/plan.json"
    saved.parent.mkdir()
    saved.write_text(json.dumps({"backend": "poly", **overrides}), "utf-8")
    monkeypatch.setattr(Application, "machine", lambda self: HOST)
    app = Application(tmp_path)
    plan = app.installed_plan({})
    with pytest.raises(ValueError, match="native build"):
        app.native_files(plan, "stock")
    with pytest.raises(environment.SetupError, match="native build"):
        selection.plan_selection(tmp_path, HOST, vulkan_available=False)
    with pytest.raises(environment.SetupError, match="native build"):
        selection.plan_selection(tmp_path, HOST, build_native=False)
    assert selection.plan_selection(tmp_path, HOST, build_native=True).backend == "poly"
    monkeypatch.setattr(app, "verify", lambda *args: pytest.fail("unnecessary model checks"))
    with pytest.raises(ValueError, match="native build"):
        app.executor(plan, "stock")
    native = tmp_path / "build/native/strata-poly.exe"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native")
    assert selection.plan_selection(tmp_path, HOST, vulkan_available=False).backend == "poly"


@pytest.mark.parametrize("folder", ["native", "upstream", "custom"])
def test_empty_program_is_rejected_before_loading_weights(tmp_path, monkeypatch, folder):
    exe = tmp_path / "build" / folder / "strata-poly.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    (exe.parent / "strata-vision.exe").write_bytes(b"vision")
    monkeypatch.setattr(Application, "machine", lambda self: HOST)
    app = Application(tmp_path, exe if folder == "custom" else None)
    assert not app.native_storage
    if folder != "custom":
        assert not inspect_engine(tmp_path, "poly").ready
    plan = app.installed_plan({"backend": "poly"})
    monkeypatch.setattr(app, "verify", lambda *args: pytest.fail("unnecessary weight scan"))
    with pytest.raises(ValueError, match="empty"):
        app.executor(plan, "test")
