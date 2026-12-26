from __future__ import annotations

import json

import pytest

from verification.provider.agent_turns.domain import checks, scenario


def test_scenario_expectations_are_long_enough_to_stream_in_fragments():
    raw = json.dumps(scenario.EXPECTED_ARGUMENTS, ensure_ascii=False, separators=(",", ":"))
    assert len(raw) > 128
    parsed, issues = checks.validate_arguments(
        raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
    )
    assert issues == []
    assert parsed == scenario.EXPECTED_ARGUMENTS


@pytest.mark.parametrize(
    "raw",
    [
        '{"a":1,"a":2}',
        '{"a":NaN}',
        '{"a":Infinity}',
        '{"a":-Infinity}',
        "not json",
        "",
        "[1,2]",
        "null",
        '{"a":1} trailing',
    ],
)
def test_strict_json_rejects_duplicates_constants_and_non_objects(raw):
    with pytest.raises(checks.StrictJsonError):
        checks.strict_json_object(raw)


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ('{"code":"007","count":2.0,"payload":"' + scenario.TOOL_PAYLOAD + '"}', "typed"),
        ('{"code":"007","count":2,"payload":"wrong"}', "typed"),
        (
            '{"code":"007","count":2,"payload":"' + scenario.TOOL_PAYLOAD + '","extra":1}',
            "schema",
        ),
        ('{"code":"007","count":2}', "schema"),
        ('{"code":7,"count":2,"payload":"' + scenario.TOOL_PAYLOAD + '"}', "schema"),
        ('{"code":"007","count":true,"payload":"' + scenario.TOOL_PAYLOAD + '"}', "schema"),
    ],
)
def test_validate_arguments_rejects_schema_or_type_drift(raw, fragment):
    _parsed, issues = checks.validate_arguments(
        raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
    )
    assert issues
    assert any(fragment in issue for issue in issues)


def test_exact_json_equal_distinguishes_bool_float_and_key_sets():
    assert checks.exact_json_equal({"a": 1}, {"a": 1})
    assert not checks.exact_json_equal({"a": True}, {"a": 1})
    assert not checks.exact_json_equal({"a": 1.0}, {"a": 1})
    assert not checks.exact_json_equal({"a": 1, "b": 2}, {"a": 1})
    assert not checks.exact_json_equal([1, 2], [1, 2, 3])


def test_call_id_validation_is_strict_and_unique():
    valid = "call_" + "0123456789abcdef" + "01234567"
    assert checks.validate_call_id(valid) == []
    assert checks.validate_call_id(valid, seen=[valid])
    for bad in ("", "call_short", "call_" + "A" * 24, "call_" + "g" * 24, None, 12):
        assert checks.validate_call_id(bad)
    assert checks.validate_call_id(valid + "0")


def test_answer_matching_requires_exact_token():
    assert checks.answer_matches("The code is K7-419\n", "K7-419")
    assert not checks.answer_matches("no code here", "K7-419")
    assert not checks.answer_matches(None, "K7-419")
    assert not checks.answer_matches("anything", "")
