import gzip
import json
import sys
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.placement.plan import Machine
from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.target import evaluate_speed
from windows.launch import __main__ as launch
from windows.launch.composition import Application
from windows.launch.measurement import workload

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence/rtx4070-laptop/cold15a-grid8.jsonl.gz"


def _args(**changes):
    return Namespace(
        **{
            "acceptance": True,
            "replay": False,
            "concurrency": None,
            "prefix_mib": None,
            "diagnostic": None,
            "save_ids": False,
            **changes,
        }
    )


def test_quick_default_is_unchanged_and_formal_arguments_do_not_leak():
    quick = workload(_args(acceptance=False))
    assert (quick.lengths, quick.limit, quick.repeat, quick.warmup) == ([2048], 256, 1, 0)
    assert not quick.save_ids
    source = _args()
    formal = workload(source)
    assert not source.save_ids
    assert (formal.lengths, formal.limit, formal.repeat, formal.warmup) == ([16384], 1024, 10, 3)
    assert (
        formal.prefix_mib == 0
        and formal.save_ids
        and formal.concurrency == 1
        and not formal.diagnostic
    )
    assert workload(_args(repeat=18)).repeat == 18


@pytest.mark.parametrize(
    "options",
    [
        {"lengths": [256]},
        {"limit": 1},
        {"prefix_mib": 2},
        {"concurrency": 2},
        {"replay": True},
        {"warmup": 2},
        {"repeat": 3},
        {"diagnostic": True},
    ],
)
def test_short_replays_cannot_be_presented_as_acceptance(options):
    with pytest.raises(ValueError, match="acceptance"):
        workload(_args(**options))


def test_formal_target_excludes_diagnostic_replay_even_when_throughput_is_adequate(monkeypatch):
    from dataclasses import replace

    from verification.acceptance import target

    source = EVIDENCE.with_name("strict12-code.jsonl.gz")
    monkeypatch.setattr(target, "TARGET", replace(target.TARGET, min_decode_tps=90))
    result = evaluate_speed(source, JsonlReportReader())
    assert result["gates"]["per_length"]["16384"]["decode_pass"]
    assert "diagnostic_schedule" in {r["code"] for r in result["rejections"]}
    assert not result["speed_target"]["passed_on_target"]


@pytest.mark.parametrize("half_life", [32, 64, 96])
def test_reordered_expert_trials_are_never_accepted_as_identical_fast_paths(tmp_path, half_life):
    from inference.placement.plan import Plan

    trial = Plan(expert_half_life=half_life, trades_per_round=32)
    assert Application(tmp_path).instrumentation(trial) == "expert-order"
    path = EVIDENCE.with_name(f"trial14-half{half_life}.jsonl.gz")
    result = JsonlReportReader().read(path, max_record_bytes=1 << 20)
    assert any(issue.code == "instrumented_binary" for issue in result.issues)


def test_formal_cli_reconstructs_the_recorded_plan(tmp_path, monkeypatch):
    with gzip.open(EVIDENCE, "rt", encoding="utf-8") as stream:
        cfg = json.loads(stream.readline())
    host = Machine(**cfg["hardware"])
    captured = {}

    def collect(app, options):
        plan = launch.select_plan(options, host, native_storage=True)
        captured.update(json.loads(json.dumps(asdict(plan))))
        assert options.save_ids and options.limit == 1024
        return 17

    monkeypatch.setattr(launch, "benchmark", collect)
    monkeypatch.setattr(launch, "Application", lambda *_: SimpleNamespace(measurement=nullcontext))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe-turbo",
            "--root",
            str(tmp_path),
            "bench",
            "--acceptance",
            "--plan",
            str(HERE / "rtx4070-laptop.json"),
        ],
    )
    assert launch.main() == 17
    assert captured == cfg["plan"]


def test_speed_gate_uses_actual_files_and_refuses_to_replace_a_verdict(tmp_path, capsys):
    app = Application(tmp_path)
    path = app.reports / "baseline.jsonl"
    with gzip.open(EVIDENCE, "rb") as stream:
        path.write_bytes(stream.read())
    assert app.assess_speed(path) == 1
    verdict = json.loads(path.with_suffix(".speed.json").read_text("utf-8"))
    assert verdict["gates"]["per_length"]["16384"]["prefill_pass"] is True
    assert verdict["gates"]["per_length"]["16384"]["decode_pass"] is False
    assert verdict["speed_target"]["matches_gpu_platform"]
    assert not verdict["speed_target"]["passed_on_target"]
    assert "123.37" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        app.assess_speed(path)
    lines = path.read_text("utf-8").splitlines()
    cfg = json.loads(lines[0])
    cfg["hardware"]["gpu"] = "NVIDIA GeForce RTX 4090 Laptop GPU"
    lines[0] = json.dumps(cfg)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    alt = evaluate_speed(path, JsonlReportReader())
    assert not alt["speed_target"]["matches_gpu_platform"]


@pytest.mark.parametrize("stage", ["warmup", "measured"])
def test_each_formal_output_needs_one_matching_id_record(stage, tmp_path):
    with gzip.open(EVIDENCE, "rt", encoding="utf-8") as source:
        rows = list(map(json.loads, source))
    path = tmp_path / "cold.jsonl"

    def evaluate(lines):
        path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
        return evaluate_speed(path, JsonlReportReader())

    sample = next(r for r in rows if r["phase"] == stage)
    token = next(r for r in rows if r["phase"] == "tokens" and r["stage"] == stage)
    incomplete = evaluate([r for r in rows if r is not token])
    assert "missing_output_ids" in {x["code"] for x in incomplete["incomplete_reasons"]}
    repeated = evaluate([*rows, token])
    assert "duplicate_output_ids" in {x["code"] for x in repeated["rejections"]}
    collision = evaluate([*rows, sample])
    assert "duplicate_sample_id" in {x["code"] for x in collision["rejections"]}
