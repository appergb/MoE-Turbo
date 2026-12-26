"""Keep native terminal reasons and effective generation limits consistent across grading modes."""

import pytest

from verification.ability.cli import run_cli
from verification.ability.corpus.whitelist import SafeRepoSourceReader
from verification.ability.execution.runner import AbilityRunner, score_recorded_observations
from verification.ability.tasks.registry import get_task
from verification.ability.tests.fixtures import ScriptedChatModel, golden_json_response, make_reply

TASK = get_task("zh_logic_fault_diagnosis")
TEXT = golden_json_response(TASK.turns[0].expected_json)


@pytest.mark.parametrize(
    ("finish", "verdict"),
    [
        ("stop", "pass"),
        ("eos", "pass"),
        ("grammar", "pass"),
        ("length", "fail"),
        ("limit", "fail"),
        ("cancelled", "fail"),
    ],
)
def test_live_and_offline_grade_the_same_terminal_reason(tmp_path, finish, verdict):
    model = ScriptedChatModel([[make_reply(TEXT, finish=finish)]])
    live = AbilityRunner(model, SafeRepoSourceReader(tmp_path), synthetic=True).run_suite([TASK])
    checked = score_recorded_observations([TASK], live.payload["observations"])
    assert live.verdict == checked.verdict == verdict
    if finish in ("length", "limit"):
        for result in (live, checked):
            assert "truncated_output" in {issue["code"] for issue in result.payload["issues"]}


@pytest.mark.parametrize("limit", [0, -1])
def test_bad_token_limit_stops_before_loading_the_model(tmp_path, limit, capsys):
    def never_load(*args):
        pytest.fail("An invalid output budget must fail before model loading")

    assert (
        run_cli(
            ["run", "--root", str(tmp_path), "--max-tokens", str(limit)], app_factory=never_load
        )
        == 2
    )
    assert "--max-tokens" in capsys.readouterr().err
    with pytest.raises(ValueError):
        AbilityRunner(
            ScriptedChatModel([]), SafeRepoSourceReader(tmp_path), max_tokens_override=limit
        )


@pytest.mark.parametrize("override", [None, 4096])
def test_saved_metadata_matches_each_effective_generation_budget(tmp_path, override):
    model = ScriptedChatModel([[make_reply(TEXT)]])
    report = AbilityRunner(
        model, SafeRepoSourceReader(tmp_path), synthetic=True, max_tokens_override=override
    ).run_suite([TASK])
    sent = model.created_sessions[0].send_options[0]["max_tokens"]
    assert sent == (override if override is not None else TASK.turns[0].max_tokens)
    assert report.payload["metadata"]["max_tokens_by_task"][TASK.id] == [sent]
