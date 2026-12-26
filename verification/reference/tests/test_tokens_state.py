from __future__ import annotations

import json
from pathlib import Path

from verification.reference import cli
from verification.reference.streams import ComparisonSpec
from verification.reference.strict import (
    compare_state_maps,
    first_token_divergence,
    run_states,
    run_tokens,
)
from verification.reference.tests.support import (
    state_record,
    token_record,
    write_expected,
    write_jsonl,
)


def test_temperature_zero_tokens_and_states_pass(tmp_path: Path) -> None:
    records = [
        token_record("s1", [1, 2, 3], states={"kv": "aa", "router": [1, 2]}),
        token_record("s2", [4], states={"gdn": {"state": 1}}),
    ]
    reference = write_jsonl(tmp_path / "ref.jsonl", records)
    candidate = write_jsonl(tmp_path / "cand.jsonl", records)
    output = tmp_path / "report.json"
    code = cli.main(
        [
            "tokens",
            "--variant",
            f"reference={reference}",
            "--variant",
            f"candidate={candidate}",
            "--compare",
            "engine:reference:candidate",
            "--require-states",
            "--json-out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    comparison = report["comparisons"][0]
    assert comparison["samples_compared"] == 2
    assert comparison["token_match_rate"] == 1.0
    assert comparison["states_checked"] == 2
    assert comparison["strict_failure_samples"] == 0
    assert comparison["first_token_divergence"] is None
    assert comparison["first_state_mismatch"] is None
    assert comparison["coverage"]["complete"] is True


def test_temperature_zero_token_divergence_is_localized(tmp_path: Path) -> None:
    reference = write_jsonl(
        tmp_path / "ref.jsonl",
        [
            token_record("s1", [1, 2, 3, 4], states={"kv": "aa"}),
            token_record("s2", [7, 8], states={"kv": "bb"}),
        ],
    )
    candidate = write_jsonl(
        tmp_path / "cand.jsonl",
        [
            token_record("s1", [1, 2, 9, 4], states={"kv": "aa"}),
            token_record("s2", [7], states={"kv": "bb"}),
        ],
    )
    report = run_tokens(
        {"ref": reference, "cand": candidate},
        [ComparisonSpec("engine", "ref", "cand")],
    )
    assert report["verdict"] == "fail"
    assert report["exit_code"] == 1
    comparison = report["comparisons"][0]
    assert comparison["samples_compared"] == 2
    assert comparison["tokens_matched"] == 0
    assert comparison["strict_failure_samples"] == 2
    divergence = comparison["first_token_divergence"]
    assert divergence == {
        "sample_id": "s1",
        "index": 2,
        "kind": "value",
        "reference_token": 3,
        "candidate_token": 9,
        "reference_length": 4,
        "candidate_length": 4,
    }
    assert first_token_divergence("s2", (7, 8), (7,)) == {
        "sample_id": "s2",
        "index": 1,
        "kind": "candidate_ended",
        "reference_token": 8,
        "candidate_token": None,
        "reference_length": 2,
        "candidate_length": 1,
    }
    assert first_token_divergence("s3", (7,), (7, 8))["kind"] == "reference_ended"


def test_temperature_must_be_explicit_zero(tmp_path: Path) -> None:
    good = write_jsonl(tmp_path / "good.jsonl", [token_record("s1", [1, 2])])
    bad_cases = {
        "warm": [token_record("s1", [1, 2], temperature=0.7)],
        "missing": [token_record("s1", [1, 2], temperature=None)],
        "string": [token_record("s1", [1, 2], temperature="0")],
        "sample": [token_record("s1", [1, 2], do_sample=True)],
        "empty_tokens": [token_record("s1", [])],
        "negative_token": [token_record("s1", [-1, 2])],
        "bool_token": [token_record("s1", [True, 2])],
    }
    for name, records in bad_cases.items():
        candidate = write_jsonl(tmp_path / f"{name}.jsonl", records)
        report = run_tokens(
            {"ref": good, "cand": candidate},
            [ComparisonSpec("engine", "ref", "cand")],
        )
        assert report["verdict"] == "incomplete", name
        assert report["exit_code"] == 2, name
        comparison = report["comparisons"][0]
        assert comparison["samples_compared"] == 0, name
        assert comparison["coverage"]["invalid"] == 1, name
        assert comparison["token_match_rate"] is None, name


def test_strict_state_protection_and_finish_reason(tmp_path: Path) -> None:
    baseline = [token_record("s1", [1, 2, 3], states={"kv": "aa", "router": [1]})]
    reference = write_jsonl(tmp_path / "ref.jsonl", baseline)
    spec = ComparisonSpec("engine", "ref", "cand")

    missing_one_side = write_jsonl(
        tmp_path / "no_states.jsonl", [token_record("s1", [1, 2, 3])]
    )
    report = run_tokens({"ref": reference, "cand": missing_one_side}, [spec])
    assert report["verdict"] == "incomplete"
    assert report["comparisons"][0]["coverage"]["missing_state"] == 1
    assert report["issues"]["counts"]["missing_state"] == 1

    required_but_missing = run_tokens(
        {"ref": write_jsonl(tmp_path / "nos_ref.jsonl", [token_record("s1", [1, 2, 3])]),
         "cand": write_jsonl(tmp_path / "nos_cand.jsonl", [token_record("s1", [1, 2, 3])])},
        [spec],
        require_states=True,
    )
    assert required_but_missing["verdict"] == "incomplete"
    assert required_but_missing["comparisons"][0]["coverage"]["missing_state"] == 1

    changed_state = write_jsonl(
        tmp_path / "changed.jsonl",
        [token_record("s1", [1, 2, 3], states={"kv": "bb", "router": [1]})],
    )
    mismatch = run_tokens({"ref": reference, "cand": changed_state}, [spec])
    assert mismatch["verdict"] == "fail"
    comparison = mismatch["comparisons"][0]
    assert comparison["first_state_mismatch"]["sample_id"] == "s1"
    assert comparison["first_state_mismatch"]["state"] == "kv"
    assert comparison["first_state_mismatch"]["kind"] == "value"
    assert comparison["strict_failure_samples"] == 1

    missing_key = write_jsonl(
        tmp_path / "missing_key.jsonl",
        [token_record("s1", [1, 2, 3], states={"kv": "aa"})],
    )
    key_mismatch = run_tokens({"ref": reference, "cand": missing_key}, [spec])
    assert key_mismatch["verdict"] == "fail"
    first = key_mismatch["comparisons"][0]["first_state_mismatch"]
    assert first["state"] == "router"
    assert first["kind"] == "missing_key"

    finish_only = write_jsonl(
        tmp_path / "finish.jsonl",
        [
            token_record(
                "s1",
                [1, 2, 3],
                states={"kv": "aa", "router": [1]},
                finish_reason="length",
            )
        ],
    )
    finish_report = run_tokens({"ref": reference, "cand": finish_only}, [spec])
    assert finish_report["verdict"] == "fail"
    assert finish_report["comparisons"][0]["first_finish_reason_mismatch"] == {
        "sample_id": "s1",
        "reference": "stop",
        "candidate": "length",
    }

    other_input = write_jsonl(
        tmp_path / "other_input.jsonl",
        [
            token_record(
                "s1",
                [1, 2, 3],
                states={"kv": "aa", "router": [1]},
                input_sha256="0" * 64,
            )
        ],
    )
    input_report = run_tokens({"ref": reference, "cand": other_input}, [spec])
    assert input_report["verdict"] == "incomplete"
    assert input_report["comparisons"][0]["coverage"]["invalid"] == 1
    assert input_report["issues"]["counts"]["input_mismatch"] == 1


def test_state_records_strict_validation_and_required_names(tmp_path: Path) -> None:
    records = [
        state_record(
            "s1",
            {"kv": "aa", "gdn": {"x": [1, 2]}},
            position=0,
            layer=3,
        ),
        state_record("s1", {"kv": "bb", "gdn": {"x": [1, 2]}}, position=1, layer=3),
    ]
    reference = write_jsonl(tmp_path / "ref.jsonl", records)
    candidate = write_jsonl(tmp_path / "cand.jsonl", records)
    spec = ComparisonSpec("engine", "ref", "cand")
    report = run_states(
        {"ref": reference, "cand": candidate},
        [spec],
        required_states=["kv", "gdn"],
    )
    assert report["verdict"] == "pass"
    comparison = report["comparisons"][0]
    assert comparison["records_compared"] == 2
    assert comparison["entries_checked"] == 4
    assert comparison["first_mismatch"] is None

    canonical = write_jsonl(
        tmp_path / "canonical.jsonl",
        [
            state_record("s1", {"kv": "aa", "gdn": {"x": [1, 2]}}, position=0, layer=3),
            state_record("s1", {"kv": "bb", "gdn": {"x": [1, 2]}}, position=1, layer=3),
        ],
    )
    assert run_states({"ref": reference, "cand": canonical}, [spec])["verdict"] == "pass"

    changed = write_jsonl(
        tmp_path / "changed.jsonl",
        [
            state_record("s1", {"kv": "aa", "gdn": {"x": [1, 2]}}, position=0, layer=3),
            state_record("s1", {"kv": "zz", "gdn": {"x": [1, 2]}}, position=1, layer=3),
        ],
    )
    mismatch = run_states({"ref": reference, "cand": changed}, [spec])
    assert mismatch["verdict"] == "fail"
    assert mismatch["exit_code"] == 1
    first = mismatch["comparisons"][0]["first_mismatch"]
    assert first["sample_id"] == "s1"
    assert first["position"] == 1
    assert first["layer"] == 3
    assert first["state"] == "kv"
    assert first["kind"] == "value"

    missing_key = write_jsonl(
        tmp_path / "missing_key.jsonl",
        [
            state_record("s1", {"gdn": {"x": [1, 2]}}, position=0, layer=3),
            state_record("s1", {"kv": "bb", "gdn": {"x": [1, 2]}}, position=1, layer=3),
        ],
    )
    missing_report = run_states({"ref": reference, "cand": missing_key}, [spec])
    assert missing_report["verdict"] == "fail"
    assert missing_report["comparisons"][0]["first_mismatch"]["state"] == "kv"
    assert missing_report["comparisons"][0]["first_mismatch"]["kind"] == "missing_key"

    required_missing = run_states(
        {"ref": reference, "cand": missing_key}, [spec], required_states=["kv"]
    )
    assert required_missing["verdict"] == "incomplete"
    assert required_missing["comparisons"][0]["coverage"]["missing_state"] == 1
    assert required_missing["comparisons"][0]["records_compared"] == 1
    assert required_missing["issues"]["counts"]["missing_state"] == 1

    empty_states = write_jsonl(
        tmp_path / "empty_states.jsonl", [state_record("s1", {})]
    )
    invalid = run_states(
        {"ref": write_jsonl(tmp_path / "one.jsonl", [state_record("s1", {"kv": "aa"})]),
         "cand": empty_states},
        [spec],
    )
    assert invalid["verdict"] == "incomplete"
    assert invalid["comparisons"][0]["coverage"]["invalid"] == 1

    other_input = write_jsonl(
        tmp_path / "other_input.jsonl",
        [state_record("s1", {"kv": "aa", "gdn": {"x": [1, 2]}}, position=0, layer=3,
                      input_sha256="0" * 64)],
    )
    input_report = run_states(
        {"ref": write_jsonl(tmp_path / "ref_one.jsonl", [records[0]]), "cand": other_input},
        [spec],
    )
    assert input_report["verdict"] == "incomplete"
    assert input_report["comparisons"][0]["coverage"]["invalid"] == 1


def test_state_map_comparison_distinguishes_types_and_order() -> None:
    entries, mismatch = compare_state_maps({"a": '{"x":1}'}, {"a": '{"x":1}'})
    assert entries == 1 and mismatch is None
    entries, mismatch = compare_state_maps({"a": "[1,2]"}, {"a": "[2,1]"})
    assert entries == 1 and mismatch is not None
    assert mismatch["kind"] == "value"
    entries, mismatch = compare_state_maps({"a": "1"}, {"a": "1.0"})
    assert entries == 1 and mismatch["kind"] == "value"
    entries, mismatch = compare_state_maps({"a": "1"}, {"b": "1"})
    assert entries == 0 and mismatch is not None
    assert mismatch["kind"] == "missing_key"


def test_state_expected_manifest_blocks_pass(tmp_path: Path) -> None:
    records = [state_record("s1", {"kv": "aa"})]
    reference = write_jsonl(tmp_path / "ref.jsonl", records)
    candidate = write_jsonl(tmp_path / "cand.jsonl", records)
    expected = write_expected(tmp_path / "expected.txt", ["s1", "s2"])
    report = run_states(
        {"ref": reference, "cand": candidate},
        [ComparisonSpec("engine", "ref", "cand")],
        expected_path=expected,
    )
    assert report["comparisons"][0]["verdict"] == "pass"
    assert report["verdict"] == "incomplete"
    assert report["expected"]["missing_count"] == 1
