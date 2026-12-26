"""Check the text-only experiment through current hardware, configuration and launch ports."""

import gzip
import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest

from inference.execute.polystrata import EngineFiles, arguments, environment
from inference.placement.plan import Machine, Plan, recommend
from verification.ability.execution.runtime_adapter import resolve_plan
from windows.launch.__main__ import select_plan
from windows.launch.composition import Application

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
with gzip.open(
    ROOT / "verification/evidence/rtx4070-laptop/cold15a-grid8.jsonl.gz", "rt", encoding="utf-8"
) as stream:
    CONFIG = json.loads(stream.readline())
HOST = Machine(**CONFIG["hardware"])
TARGET = Plan(**CONFIG["plan"])
DEFAULT = recommend(HOST, 32768, native_storage=True)


def options(**changes):
    return Namespace(
        **{
            "plan": None,
            "backend": None,
            "profile": "auto",
            "context": None,
            "concurrency": None,
            "command": "bench",
            "images": False,
            "laptop_text": True,
            **changes,
        }
    )


@pytest.fixture
def app(tmp_path, monkeypatch):
    exe = tmp_path / "build/native/strata-poly.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"fixture")
    bound = Application(tmp_path)
    monkeypatch.setattr(bound, "machine", lambda: HOST)
    return bound


def test_text_mode_preserves_budgets_and_matches_the_actual_15a_arguments(tmp_path):
    plan = select_plan(options(), HOST, native_storage=True)
    assert DEFAULT.prefix_mib > 0
    assert replace(plan, prefix_mib=0) == TARGET
    assert plan.prefix_mib == DEFAULT.prefix_mib
    files = EngineFiles(
        tmp_path / "engine", tmp_path / "model", tmp_path / "draft", tmp_path, tmp_path / "log"
    )
    argv = arguments(plan, files)
    assert argv[argv.index("--vram-reserve-mib") + 1] == "384"
    assert "--vram-physical" not in argv and "--vram-pool" in argv
    assert "--radix-prefix" in argv and "--trace-events" not in argv
    assert environment(plan, {}) == environment(TARGET, {})
    assert (
        Plan(**json.loads((ROOT / "verification/workloads/rtx4070-laptop.json").read_text()))
        == TARGET
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"free_mib": 7679},
        {"available_mib": 24575},
        {"ram_mib": 24576, "available_mib": 21000},
        {"gpu": "RTX 4060 Laptop GPU"},
        {"gpu": "NVIDIA GeForce RTX 4070"},
        {"architecture": "8.6"},
        {"isa": ("avx2",)},
        {"bandwidth_gbs": 0.0},
        {"bandwidth_gbs": 38.9},
        {"logical_cores": 12, "physical_cores": 10, "core_classes": ()},
        {"total_mib": 6144, "free_mib": 5912},
        {"total_mib": 12288, "free_mib": 11700},
        {"total_mib": 24576, "free_mib": 23110},
    ],
)
def test_unsupported_hardware_keeps_existing_policy(changes):
    host = replace(HOST, **changes)
    assert select_plan(options(), host, native_storage=True) == recommend(
        host, 32768, native_storage=True
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"command": "serve"},
        {"command": "check-api", "images": True},
        {"command": "fill"},
        {"laptop_text": False},
        {"concurrency": 2},
        {"context": 1048576},
        {"context": 16384},
        {"backend": "llama-cpu"},
        {"kv": "q8_0"},
        {"draft": "off"},
        {"threads": 12},
        {"reserve_mib": 1024},
        {"aggregate_tokens": 20480},
        {"ple_direct": False},
        {"fixed_costs": False},
        {"experiments": ["cold-q6"]},
        {"pin_mib": 1024},
    ],
)
def test_mixed_media_and_user_tuning_keep_their_own_plan(settings):
    active = select_plan(options(**settings), HOST, native_storage=True)
    control = select_plan(options(**{**settings, "laptop_text": False}), HOST, native_storage=True)
    assert active == control


def test_only_text_api_keeps_explicit_cache_and_diagnostics(tmp_path):
    path = tmp_path / "stored.json"
    path.write_text(json.dumps({"backend": "poly", "prefix_mib": 768, "diagnostic": True}))
    chosen = options(command="check-api", images=False, plan=path)
    active = select_plan(chosen, HOST, native_storage=True)
    assert active == replace(TARGET, prefix_mib=768, diagnostic=True)
    assert select_plan(chosen, HOST) == select_plan(
        options(command="check-api", images=False, plan=path, laptop_text=False), HOST
    )


def test_ability_uses_the_same_installed_plan_and_explicit_controls(app, tmp_path):
    path = tmp_path / ".runtime/plan.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"backend": "poly", "prefix_mib": 768, "threads": 12}))
    assert resolve_plan(app) == app.installed_plan({})
    assert resolve_plan(app, overrides={"backend": "llama-cpu"}) == app.installed_plan(
        {"backend": "llama-cpu"}
    )
    assert resolve_plan(app, overrides={"draft": "off"}) == app.installed_plan({"draft": "off"})
    assert resolve_plan(app, context=1048576) == app.installed_plan({"context": 1048576})
    assert resolve_plan(app, laptop_text=True) == app.installed_plan({})


def test_ability_explicit_file_wins_and_rebuilds_concurrency(app, tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"concurrency": 2, "kv_blocks": 2048}))
    plan = resolve_plan(app, plan_path=path)
    assert plan.concurrency == 2 and plan.draft == "off" and not plan.ple_warm_mib
    path.write_text(json.dumps({"backend": "poly"}))
    assert resolve_plan(app, plan_path=path, laptop_text=True, force_cold_prefix=True) == TARGET
    assert resolve_plan(app, plan_path=path, laptop_text=True) == replace(
        TARGET, prefix_mib=DEFAULT.prefix_mib
    )


@pytest.mark.parametrize("images", [True, False])
def test_real_api_cli_protects_vision_and_installed_cache(app, tmp_path, monkeypatch, images):
    import sys
    from contextlib import nullcontext

    from verification.provider import live
    from windows.launch import __main__ as launch

    stored = tmp_path / ".runtime/plan.json"
    stored.parent.mkdir()
    stored.write_text(json.dumps({"backend": "poly", "prefix_mib": 768}))
    expected = replace(DEFAULT if images else TARGET, prefix_mib=768)
    seen = []
    monkeypatch.setattr(Application, "measurement", lambda self: nullcontext())
    monkeypatch.setattr(Application, "machine", lambda self: HOST)
    monkeypatch.setattr(
        live, "run", lambda root, plan, name, media, turns: seen.append((plan, media)) or 0
    )
    argv = ["launch", "--root", str(tmp_path), "check-api", "--laptop-text"]
    if not images:
        argv.append("--no-images")
    monkeypatch.setattr(sys, "argv", argv)
    assert launch.main() == 0
    assert seen == [(expected, images)]


def test_corpus_cli_keeps_requested_diagnostics(app, tmp_path, capsys):
    from contextlib import contextmanager

    from models.qwen4_35b_a3b.codec import Qwen4Codec
    from verification.ability.cli import run_cli
    from verification.ability.tests.fixtures import (
        CODE16K_GOLDEN_OUTPUTS,
        ScriptedBenchExecutor,
        synthetic_bench_config,
    )

    root = ROOT / ".runtime/model"
    if not (root / "encoder/tiktoken.model").is_file():
        pytest.skip("Requires pinned local encoder")
    codec = Qwen4Codec(root)
    collected = []

    @contextmanager
    def worker(application, plan, label):
        collected.append(plan)
        executor = ScriptedBenchExecutor(
            codec, [CODE16K_GOLDEN_OUTPUTS["code16k_serving_stack"]], capacity=32768
        )
        try:
            yield executor, codec, 0.8, synthetic_bench_config(context=32768)
        finally:
            executor.close()

    assert (
        run_cli(
            [
                "bench-corpus",
                "--root",
                str(tmp_path),
                "--corpus-root",
                str(ROOT),
                "--laptop-text",
                "--diagnostic",
                "--task",
                "code16k_serving_stack",
                "--benchmark-jsonl",
                str(tmp_path / "trial.jsonl"),
            ],
            app_factory=lambda *_: app,
            executor_context=worker,
        )
        == 0
    )
    capsys.readouterr()
    assert collected == [replace(TARGET, diagnostic=True)]
