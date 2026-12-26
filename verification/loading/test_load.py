from __future__ import annotations

from pathlib import Path

import pytest

import moe_turbo
from inference.placement.plan import Plan
from models.qwen4_35b_a3b.assets import MODEL_ID
from moe_turbo import Model, load
from windows.launch.composition import Application

ROOT = Path(__file__).resolve().parents[2]


def test_default_load_uses_local_heretic_and_default_plan(rig):
    with load() as model:
        assert isinstance(model, Model)
        assert model.id == MODEL_ID == "qwen4-35b-a3b-heretic-v3"
        assert moe_turbo.Plan is Plan
        assert model.plan == Plan()
        assert model.capacity == model.plan.context == 32768
        call = rig.calls[-1]
        assert call["root"] == ROOT
        assert call["model"] == ROOT / ".runtime" / "model"
        assert call["label"] == "native"
        assert call["plan"] == Plan()
    assert model.closed
    assert rig.engine.closed == 1
    assert rig.fake_media.closed == 1


def test_custom_plan_and_overrides(rig):
    plan = Plan(context=4096, draft="off", kv="fp16", threads=2)
    first = load(plan=plan)
    try:
        assert first.plan is plan
        assert rig.calls[-1]["plan"] is plan
        assert first.capacity == 4096
        assert rig.engine.capacity == 4096
    finally:
        first.close()

    second = load(plan={"context": 8192, "draft": "off", "strategy": "baseline"})
    try:
        assert second.plan == Plan(context=8192, draft="off", strategy="baseline", window=1)
        assert rig.calls[-1]["plan"] == second.plan
        assert rig.engine.capacity == 8192
    finally:
        second.close()

    with pytest.raises(ValueError, match="Unknown plan option"):
        load(plan={"bogus": 1})
    with pytest.raises(ValueError):
        load(plan={"context": 0})
    with pytest.raises(TypeError):
        load(plan=object())
    assert len(rig.calls) == 2


def test_root_source_executable_and_label_reach_composition(monkeypatch, tmp_path):
    captured = []
    closed = []

    class Stub:
        id = "stub"
        capacity = 12345

        def close(self):
            closed.append(True)

    def local(self, plan, label="native"):
        captured.append((self.root, self.model, self.source, self.exe, plan, label))
        return Stub(), object()

    monkeypatch.setattr(Application, "local", local, raising=False)
    monkeypatch.setattr(Application, "recommended", lambda self, **kw: Plan())
    root = tmp_path / "repo"
    root.mkdir()
    source = tmp_path / "src"
    executable = tmp_path / "engine.exe"
    model = load(
        plan={"context": 2048},
        root=root,
        source=source,
        executable=executable,
        label="custom-run",
    )
    model.close()
    model.close()
    app_root, model_dir, app_source, app_exe, plan, label = captured[-1]
    assert app_root == root.resolve()
    assert model_dir == root.resolve() / ".runtime" / "model"
    assert app_source == source.resolve()
    assert app_exe == executable.resolve()
    assert plan == Plan(context=2048)
    assert label == "custom-run"
    assert closed == [True]


@pytest.mark.parametrize("label", ["", "../escape", "bad name", "a/b"])
def test_invalid_label_is_rejected_before_assembly(monkeypatch, label):
    called = False

    def local(self, plan, label="native"):
        nonlocal called
        called = True
        raise AssertionError("composition should not run for an invalid label")

    monkeypatch.setattr(Application, "local", local, raising=False)
    with pytest.raises(ValueError, match="label"):
        load(label=label)
    assert not called


def test_closed_model_rejects_new_work_and_close_is_idempotent(rig):
    model = load()
    rig.engine.output = "ok"
    assert model.generate("hi", effort="off").text == "ok"
    model.close()
    model.close()
    assert rig.engine.closed == 1
    assert rig.fake_media.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        model.generate("again")
    with pytest.raises(RuntimeError, match="closed"):
        model.stream("again")
    chat = model.chat()
    with pytest.raises(RuntimeError, match="closed"):
        chat.send("again")
    assert chat.messages == []


def test_sparse_overrides_keep_hardware_recommendations_and_installed_settings(
    tmp_path, monkeypatch
):
    from inference.placement.plan import Machine

    host = Machine("Windows", "RTX", 8188, 7428, 32496, 26000, 24, 32, "621.47", "8.9", "13900HX")
    monkeypatch.setattr(Application, "machine", lambda self: host)
    app = Application(tmp_path)
    (tmp_path / ".runtime").mkdir()
    (tmp_path / ".runtime" / "plan.json").write_text('{"threads":14, "kv":"fp16"}', "utf-8")
    active = app.installed_plan({"context": 1048576})
    assert active.context == 1048576 and active.chunked_kv and active.kv_blocks > 0
    assert active.kv == "fp16" and active.threads == 14 and active.draft == "dflash2"
    fixed = app.installed_plan({"draft": "off", "threads": 10, "resident": 1200})
    assert fixed.threads == 10 and fixed.window == 1 and not fixed.draft_screen
    assert fixed.expert_swaps == 0 and fixed.resident == 1200
    cpu = app.installed_plan({"backend": "llama-cpu"})
    assert cpu.backend == "llama-cpu" and cpu.draft == "off"
