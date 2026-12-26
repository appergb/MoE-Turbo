"""CLI tests verifying subcommands, exit codes, and single-composition-root delegation."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.codec import Qwen4Codec
from verification.ability.cli import run_cli
from verification.ability.tests.fixtures import (
    CODE16K_GOLDEN_OUTPUTS,
    ScriptedBenchExecutor,
    ScriptedChatModel,
    canonical_all_task_sessions,
    synthetic_bench_config,
)
from verification.acceptance.cli import run_cli as run_acceptance_cli

ROOT = Path(__file__).resolve().parents[3]


def test_frozen_corpus_does_not_change_runtime_root(tmp_path, capsys):
    args = [
        "inspect-corpus",
        "--root", str(tmp_path),
        "--corpus-root", str(ROOT),
        "--skip-tokenizer",
        "--print-json",
    ]
    assert run_cli(args) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["all_corpora_file_disjoint"] is True
    assert sum(c["file_count"] for c in inspected["corpora"]) == 38


def test_cli_list_and_inspect_corpus(capsys):
    code = run_cli(["list", "--print-json"])
    assert code == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["command"] == "list"
    assert len(listed["tasks"]) == 11
    assert set(listed["suites"]) >= {"all", "code16k", "multi_turn_code", "repo_cross_file", "zh_reasoning", "strict_tools"}

    skip_flag = (
        []
        if (ROOT / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file()
        else ["--skip-tokenizer"]
    )
    code2 = run_cli(["inspect-corpus", "--root", str(ROOT), *skip_flag, "--print-json"])
    assert code2 == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["verdict"] == "pass"
    assert inspected["all_corpora_file_disjoint"] is True
    assert len(inspected["corpora"]) == 4
    if not skip_flag:
        assert all(c["rendered_tokens"] >= 16384 for c in inspected["corpora"])


def test_cli_run_and_offline_score(tmp_path: Path, capsys):
    @contextmanager
    def fake_model_ctx(app, plan, label):
        del app, plan, label
        model = ScriptedChatModel(canonical_all_task_sessions())
        try:
            yield model
        finally:
            model.close()

    report_path = tmp_path / "ability-run.json"
    code = run_cli(
        [
            "run",
            "--root",
            str(ROOT),
            "--suite",
            "all",
            "--json-out",
            str(report_path),
        ],
        model_context=fake_model_ctx,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "verdict=pass" in out
    assert report_path.is_file()

    # Now re-score the recorded observations offline via `score` subcommand.
    score_code = run_cli(["score", str(report_path), "--print-json"])
    assert score_code == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["command"] == "score"
    assert rescored["verdict"] == "pass"
    assert rescored["ability_summary"]["tasks_passed"] == 11


def test_cli_bench_corpus_validated_by_acceptance_cli(tmp_path: Path, capsys):
    if not (ROOT / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file():
        pytest.skip("Qwen4 encoder assets not present")
    codec = Qwen4Codec(ROOT / ".runtime" / "model")

    @contextmanager
    def fake_exec_ctx(app, plan, label):
        del app, plan, label
        executor = ScriptedBenchExecutor(
            codec,
            [
                CODE16K_GOLDEN_OUTPUTS["code16k_serving_stack"],
                CODE16K_GOLDEN_OUTPUTS["code16k_runtime_and_launch"],
            ],
            capacity=32768,
        )
        try:
            yield executor, codec, 0.8, synthetic_bench_config(context=32768)
        finally:
            executor.close()

    bench_jsonl = tmp_path / "ability-16k.jsonl"
    ability_json = tmp_path / "ability-16k-report.json"
    code = run_cli(
        [
            "bench-corpus",
            "--root",
            str(ROOT),
            "--task",
            "code16k_serving_stack",
            "--task",
            "code16k_runtime_and_launch",
            "--benchmark-jsonl",
            str(bench_jsonl),
            "--json-out",
            str(ability_json),
            "--save-ids",
        ],
        executor_context=fake_exec_ctx,
    )
    assert code == 0
    capsys.readouterr()
    assert bench_jsonl.is_file()
    assert ability_json.is_file()

    # Run the real verification.acceptance CLI directly on the exported JSONL!
    acc_code = run_acceptance_cli(
        [
            "evaluate",
            str(bench_jsonl),
            "--min-cold-input-tokens",
            "16384",
            "--min-output-tokens",
            "64",
            "--min-repeats",
            "1",
            "--strict-cold-plan",
            "--print-json",
        ]
    )
    assert acc_code == 0
    acc_report = json.loads(capsys.readouterr().out)
    assert acc_report["verdict"] == "pass"
    assert acc_report["cold_prefix"]["runs"] == 2


def test_cli_rejects_invalid_label_with_exit_code_2(capsys):
    code = run_cli(["run", "--label", "../escape"])
    assert code == 2
    assert "configuration error" in capsys.readouterr().err
