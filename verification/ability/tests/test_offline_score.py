import json
from pathlib import Path

import pytest

from verification.ability.cli import run_cli
from verification.ability.execution.runner import score_recorded_observations
from verification.ability.tasks.registry import get_task
from verification.ability.tests.fixtures import CODE16K_GOLDEN_OUTPUTS


def test_score_accepts_packed_evidence_and_preserves_failures(capsys):
    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
    path = root / "verification/evidence/rtx4070-laptop/ability-all-01.json.gz"
    result = run_cli(["score", str(path), "--print-json"])
    captured = capsys.readouterr()
    assert result == 1, captured.err
    report = json.loads(captured.out)
    assert report["ability_summary"]["tasks_passed"] == 9
    assert {x["task_id"] for x in report["issues"]} == {
        "mt_code_lru_ttl_cache",
        "zh_logic_fault_diagnosis",
    }


def test_broken_gzip_reports_configuration_error(tmp_path, capsys):
    path = tmp_path / "broken.json.gz"
    path.write_bytes(b"\x1f\x8b\x08")
    assert run_cli(["score", str(path)]) == 2
    assert "configuration error" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_tokens": 16383},
        {"finish": None},
        {"finish": "cancelled"},
        {"turn_id": "wrong-turn"},
        {"turn_index": 7},
        {"tool_calls": [{"id": "call", "arguments": {}}]},
        {"tool_calls": [{"name": "tool", "arguments": "[]"}]},
        {"tool_calls": [42]},
        {"output_tokens": -1},
        {"output_tokens": True},
        {"read": 16384, "reused": 1},
        {"reused": 17000},
        {"decode_ms": float("inf")},
        {"wall_ms": -1},
        {"output_tokens": 3, "output_token_ids": [1, 2]},
    ],
)
def test_offline_score_preserves_live_turn_contract(change):
    task = get_task("code16k_serving_stack")
    row = {
        "turn_index": 0,
        "turn_id": task.turns[0].turn_id,
        "finish": "stop",
        "prompt_tokens": 16384,
        "text": CODE16K_GOLDEN_OUTPUTS[task.id],
    }
    assert score_recorded_observations([task], {task.id: [row]}).verdict == "pass"
    altered = {**row, **change}
    checked = score_recorded_observations([task], {task.id: [altered]})
    assert checked.verdict != "pass"
    assert checked.payload["ability_summary"]["tasks_passed"] == 0


def test_extra_observations_are_not_silently_ignored():
    task = get_task("code16k_serving_stack")
    row = {
        "turn_index": 0,
        "turn_id": task.turns[0].turn_id,
        "finish": "stop",
        "prompt_tokens": 16384,
        "text": CODE16K_GOLDEN_OUTPUTS[task.id],
    }
    assert score_recorded_observations([task], {task.id: [row, row]}).verdict == "fail"


@pytest.mark.parametrize("limits", [[1], [], [0], [True], ["2"], None])
def test_recorded_turn_cannot_exceed_the_declared_budget(limits):
    task = get_task("code16k_serving_stack")
    row = {
        "turn_index": 0,
        "turn_id": task.turns[0].turn_id,
        "finish": "stop",
        "prompt_tokens": 16384,
        "text": CODE16K_GOLDEN_OUTPUTS[task.id],
        "output_tokens": 2,
    }
    recorded = {task.id: [row]}
    valid = {"max_tokens_by_task": {task.id: [2]}}
    assert score_recorded_observations([task], recorded, metadata=valid).verdict == "pass"
    invalid = {"max_tokens_by_task": {task.id: limits}}
    assert score_recorded_observations([task], recorded, metadata=invalid).verdict == "fail"


@pytest.mark.parametrize("option,value", [("--limit", "0"), ("--warmup", "-1")])
def test_corpus_benchmark_validates_the_budget_before_opening_the_engine(
    option, value, tmp_path, capsys
):
    def never_load(*args):
        pytest.fail("An invalid benchmark must not load the model")

    args = ["bench-corpus", "--root", str(tmp_path), option, value]
    assert run_cli(args, app_factory=never_load) == 2
    assert option in capsys.readouterr().err
