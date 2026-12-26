"""Exercise load() and the real placement policy without starting a GPU worker."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from inference.placement.plan import Machine, recommend
from moe_turbo import Plan, load
from windows.launch.__main__ import select_plan
from windows.launch.composition import Application

LAPTOP = Machine(
    "Windows",
    "RTX Laptop",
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
FULL_WINDOW = 1_048_576


@pytest.fixture
def installation(tmp_path, monkeypatch):
    root = tmp_path / "MoE Turbo"
    native = root / "build/native/strata-poly.exe"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native")
    (root / ".runtime").mkdir()

    def local(self, plan, label):
        assert self.root == root and self.model == root / ".runtime/model"
        runtime = SimpleNamespace(id="stub", capacity=plan.context, close=lambda: None)
        return runtime, object()

    monkeypatch.setattr(Application, "machine", lambda self: LAPTOP)
    monkeypatch.setattr(Application, "local", local)
    return root


@pytest.mark.parametrize("vram", [6144, 8192, 12288, 24576])
def test_load_recommends_for_final_context_and_concurrency(installation, monkeypatch, vram):
    host = replace(LAPTOP, total_mib=vram, free_mib=vram - 392)
    monkeypatch.setattr(Application, "machine", lambda self: host)
    monkeypatch.setattr("moe_turbo.loading.DEFAULT_ROOT", installation)
    with load() as short:
        assert short.plan == recommend(host, 32768, native_storage=True)
    with load(context=FULL_WINDOW) as long:
        assert long.plan == recommend(host, FULL_WINDOW, native_storage=True)
        assert long.capacity == FULL_WINDOW and long.plan.chunked_kv
        assert long.plan.kv_warm_mib > 0 and not long.plan.kv_whole
        assert not long.plan.ple_warm_mib and not long.plan.aggregate_tokens
    with load(plan={"context": FULL_WINDOW}, concurrency=2) as shared:
        assert shared.plan == recommend(host, FULL_WINDOW, 2, native_storage=True)
        assert not shared.plan.kv_warm_mib


def test_external_installation_resolves_overrides_without_modifying_either_source(
    installation, monkeypatch, tmp_path
):
    saved = installation / ".runtime/plan.json"
    saved.write_text(
        json.dumps(
            {
                "backend": "poly",
                "context": 32768,
                "concurrency": 2,
                "kv": "q8_0",
                "threads": 10,
                "draft": "dflash2",
                "draft_vocabulary": "dynamic",
                "draft_screen": True,
                "draft_quant": "q4_0",
                "window": 8,
            }
        ),
        "utf-8-sig",
    )
    original = saved.read_bytes()
    other = tmp_path / ".runtime"
    other.mkdir()
    (other / "plan.json").write_text("invalid", "utf-8")
    monkeypatch.chdir(tmp_path)

    overrides = {"context": 8192, "draft": "off", "threads": 12}
    with load(root=installation.name, plan=overrides, context=FULL_WINDOW, concurrency=1) as model:
        expected = recommend(LAPTOP, FULL_WINDOW, 1, "poly", native_storage=True)
        assert model.plan == replace(
            expected, draft="off", draft_screen=False, window=1, kv="q8_0", threads=12
        )
    assert saved.read_bytes() == original
    assert overrides == {"context": 8192, "draft": "off", "threads": 12}
    with load(root=installation) as restored:
        assert restored.plan.context == 32768 and restored.plan.concurrency == 2
        assert restored.plan.threads == 10 and restored.plan.draft_vocabulary == "dynamic"


def test_explicit_binary_does_not_assume_native_storage(installation):
    with load(root=installation, executable="custom.exe", context=FULL_WINDOW) as model:
        assert model.plan == recommend(LAPTOP, FULL_WINDOW, native_storage=False)
        assert model.plan.chunked_kv and not model.plan.kv_warm_mib


def test_cli_and_source_share_the_same_saved_settings_and_override_rules(installation):
    saved = installation / ".runtime/plan.json"
    saved.write_text(
        json.dumps(
            {
                "context": FULL_WINDOW,
                "concurrency": 1,
                "backend": "poly",
                "threads": 12,
                "kv": "q8_0",
                "kv_warm_mib": 1024,
                "kv_prefill_mib": 128,
                "draft": "dflash2",
                "draft_quant": "q4_0",
            }
        ),
        "utf-8",
    )
    args = SimpleNamespace(
        plan=saved, profile="auto", context=None, concurrency=2, backend=None, draft="off"
    )
    with load(root=installation, concurrency=2, plan={"draft": "off"}) as model:
        assert model.plan == select_plan(args, LAPTOP, native_storage=True)
        assert model.plan.context == FULL_WINDOW and model.plan.concurrency == 2
        assert model.plan.kv_warm_mib == model.plan.kv_prefill_mib == 0
        assert model.plan.draft == "off" and model.plan.draft_quant == "auto"


@pytest.mark.parametrize("slots", [1, 2, 16])
def test_repeating_installed_concurrency_does_not_change_prefetch(installation, slots):
    saved = installation / ".runtime/plan.json"
    settings = {
        "concurrency": slots,
        "kv_blocks": 2048,
        "chunked_kv": True,
        "kv_ahead": 16,
        "kv_forecast": True,
    }
    saved.write_text(json.dumps(settings), "utf-8")
    with load(root=installation) as installed:
        assert installed.plan.kv_ahead == 16 and installed.plan.kv_forecast
    plans = []
    for concurrency in (None, slots):
        args = SimpleNamespace(
            plan=saved,
            profile="auto",
            context=None,
            backend=None,
            concurrency=concurrency,
            chunked_kv=False,
        )
        with load(root=installation, plan={"chunked_kv": False}, concurrency=concurrency) as model:
            assert model.plan == select_plan(args, LAPTOP, native_storage=True)
            plans.append(model.plan)
    assert plans[0] == plans[1]
    assert plans[0].kv_ahead == (16 if slots > 1 else 0)
    assert plans[0].kv_forecast == (slots > 1)
    assert json.loads(saved.read_text("utf-8")) == settings
    with pytest.raises(ValueError, match="KV prefetch"):
        load(root=installation, plan={"chunked_kv": False, "kv_ahead": 16}, concurrency=1)


def test_switching_backend_retains_precision_without_poly_specific_layout(installation):
    saved = installation / ".runtime/plan.json"
    saved.write_text(
        json.dumps(
            {
                "context": 65536,
                "backend": "poly",
                "kv": "q8_0",
                "threads": 12,
                "draft": "dflash2",
                "kv_blocks": 2048,
                "chunked_kv": True,
                "host_floor_mib": 4096,
                "diagnostic": False,
            }
        ),
        "utf-8",
    )
    with load(root=installation, plan={"backend": "llama-cpu"}) as model:
        expected = recommend(LAPTOP, 65536, 1, "llama-cpu", native_storage=True)
        assert model.plan == replace(expected, kv="q8_0", threads=12, diagnostic=False)
    with pytest.raises(ValueError, match="llama.cpp"):
        load(root=installation, plan={"backend": "llama-cpu", "draft": "dflash2"})


def test_switching_backend_discards_only_inherited_expert_tracing(installation):
    saved = installation / ".runtime/plan.json"
    saved.write_text('{"backend":"poly","trace_experts":true,"threads":7}', "utf-8")
    with load(root=installation, plan={"backend": "llama-cpu"}) as model:
        assert model.plan.threads == 7 and not model.plan.trace_experts
    with pytest.raises(ValueError, match="Hot expert"):
        load(root=installation, plan={"backend": "llama-cpu", "trace_experts": True})
    with load(root=installation) as restored:
        assert restored.plan.trace_experts


def test_switching_backend_requires_an_explicit_supported_precision(installation):
    saved = installation / ".runtime/plan.json"
    saved.write_text('{"backend":"poly","kv":"k8v4"}', "utf-8")
    with pytest.raises(ValueError, match="k8v4.*fp16.*q8_0"):
        load(root=installation, plan={"backend": "llama-cpu"})
    with load(root=installation, plan={"backend": "llama-cpu", "kv": "fp16"}) as model:
        assert model.plan.kv == "fp16"
    with load(root=installation) as restored:
        assert restored.plan.kv == "k8v4"


@pytest.mark.parametrize("kv", ["fp16", "q8_0"])
def test_shorter_context_releases_only_incompatible_saved_archive_controls(installation, kv):
    saved = installation / ".runtime/plan.json"
    config = {
        "backend": "poly",
        "context": FULL_WINDOW,
        "kv": kv,
        "kv_warm_mib": 1024,
        "kv_io_span": 4,
        "kv_prefill_mib": 128,
        "kv_forecast": True,
        "kv_ahead": 16,
    }
    saved.write_text(json.dumps(config), "utf-8")
    with load(root=installation, context=32768) as model:
        assert model.plan == replace(recommend(LAPTOP, 32768, native_storage=True), kv=kv)
    with pytest.raises(ValueError, match="Cold KV"):
        load(root=installation, context=32768, plan={"kv_warm_mib": 1024})
    with load(root=installation, context=524288) as model:
        assert model.plan.kv_warm_mib == 1024 and model.plan.kv == kv
        assert model.plan.kv_io_span == 4 and model.plan.kv_forecast
    assert json.loads(saved.read_text("utf-8")) == config


def test_full_plan_skips_settings_and_probe_and_rejects_shortcuts(installation, monkeypatch):
    (installation / ".runtime/plan.json").write_text("invalid", "utf-8")
    monkeypatch.setattr(Application, "machine", lambda self: pytest.fail("unexpected probe"))
    plan = Plan(context=65536)
    with load(root=installation, plan=plan) as model:
        assert model.plan is plan
    with pytest.raises(TypeError, match="Plan"):
        load(root=installation, plan=plan, context=FULL_WINDOW)
    with pytest.raises(TypeError, match="Plan"):
        load(root=installation, plan=plan, concurrency=2)


def test_invalid_installation_file_is_preserved_and_reloaded_on_retry(installation):
    saved = installation / ".runtime/plan.json"
    saved.write_text('{"context":', "utf-8")
    with pytest.raises(json.JSONDecodeError):
        load(root=installation, context=FULL_WINDOW)
    assert saved.read_text("utf-8") == '{"context":'
    saved.write_text('{"context": 65536, "threads": 9}', "utf-8")
    with load(root=installation) as model:
        assert model.capacity == 65536 and model.plan.threads == 9


@pytest.mark.parametrize("name,value", [("context", True), ("context", 1.5), ("concurrency", 2.0)])
def test_invalid_layout_types_do_not_reach_hardware(installation, monkeypatch, name, value):
    monkeypatch.setattr(Application, "machine", lambda self: pytest.fail("unexpected probe"))
    with pytest.raises(TypeError, match=name):
        load(root=installation, **{name: value})
    with pytest.raises(TypeError, match=name):
        load(root=installation, plan={name: value})


def test_failed_assembly_releases_each_acquired_runtime_and_retries(tmp_path, monkeypatch):
    closed = []

    def executor(self, plan, label):
        attempt = len(closed)
        return SimpleNamespace(close=lambda: closed.append(attempt))

    def runtime(self, engine, plan):
        if not closed:
            raise RuntimeError("missing codec")
        if len(closed) == 1:
            return engine, object(), object()
        engine.id = "ready"
        engine.capacity = plan.context
        return engine, object(), object()

    monkeypatch.setattr(Application, "executor", executor)
    monkeypatch.setattr(Application, "_runtime", runtime)
    with pytest.raises(RuntimeError, match="missing codec"):
        load(root=tmp_path, plan=Plan())
    assert closed == [0]
    with pytest.raises(AttributeError, match="id"):
        load(root=tmp_path, plan=Plan())
    assert closed == [0, 1]
    with load(root=tmp_path, plan=Plan()) as ready:
        assert ready.id == "ready"
    assert closed == [0, 1, 2]
