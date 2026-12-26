from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from verification.reference import cli
from verification.reference.logits import (
    LogitThresholds,
    compare_full_logits,
    decode_full_logits,
    run_logits,
)
from verification.reference.streams import (
    ComparisonSpec,
    IssueLog,
    RecordProblem,
    RecordStreamError,
    iter_bounded_lines,
)
from verification.reference.tests.support import (
    digest,
    logit_record,
    logits_base64,
    write_expected,
    write_jsonl,
)


def test_full_vocab_kl_matches_closed_form_and_is_shift_stable() -> None:
    metric = compare_full_logits([0.0, 0.0], [0.0, math.log(3.0)])
    assert metric.kl == pytest.approx(0.5 * math.log(4.0 / 3.0), abs=1e-12)
    assert (metric.ref_top1, metric.cand_top1) == (0, 1)
    assert not metric.top1_match
    assert metric.ref_top1_logprob == pytest.approx(-math.log(2.0))
    assert metric.cand_top1_prob == pytest.approx(0.75)

    reference = [0.0, math.log(2.0), -1.0, 0.5]
    candidate = [0.1, 0.4, -0.3, 0.2]
    baseline = compare_full_logits(reference, candidate)
    shifted = compare_full_logits(
        [value + 1e6 for value in reference],
        [value - 2e5 for value in candidate],
    )
    assert shifted.kl == pytest.approx(baseline.kl, rel=1e-7, abs=1e-7)
    assert shifted.max_abs_logprob_diff == pytest.approx(
        baseline.max_abs_logprob_diff, rel=1e-7, abs=1e-7
    )
    assert shifted.kl >= 0.0

    identical = compare_full_logits([1000.0, -1000.0, 0.0], [1000.0, -1000.0, 0.0])
    assert identical.kl == 0.0
    assert identical.top1_match
    assert identical.max_abs_logprob_diff == 0.0

    extreme = compare_full_logits([1000.0, -1000.0], [-1000.0, 1000.0])
    assert math.isfinite(extreme.kl)
    assert extreme.kl == pytest.approx(2000.0, abs=1e-9)
    assert (extreme.ref_top1, extreme.cand_top1) == (0, 1)

    tie = compare_full_logits([5.0, 5.0, 1.0], [1.0, 5.0, 5.0])
    assert (tie.ref_top1, tie.cand_top1) == (0, 1)
    assert not tie.top1_match


def test_decode_full_logits_supports_dense_formats_and_rejects_truncation() -> None:
    assert list(decode_full_logits([0.5, -0.5], 2)) == [0.5, -0.5]
    for dtype, tolerance in (("float16", 1e-3), ("float32", 1e-6), ("float64", 0.0)):
        decoded = decode_full_logits(logits_base64([0.5, -0.25], dtype), 2)
        assert list(decoded) == pytest.approx([0.5, -0.25], abs=tolerance)

    with pytest.raises(RecordProblem, match="truncated"):
        decode_full_logits([0.0, 1.0], 3)
    with pytest.raises(RecordProblem, match="logits count|truncated"):
        decode_full_logits(logits_base64([0.0, 1.0], "float32"), 3)
    with pytest.raises(RecordProblem):
        decode_full_logits({"encoding": "topk", "tokens": [1], "values": [0.0]}, 2)
    with pytest.raises(RecordProblem):
        decode_full_logits({"encoding": "base64", "dtype": "int8", "data": "AAAA"}, 1)
    with pytest.raises(RecordProblem):
        decode_full_logits({"encoding": "base64", "dtype": "float32", "data": "!!!"}, 1)
    with pytest.raises(RecordProblem, match="not finite"):
        decode_full_logits([0.0, float("nan")], 2)
    with pytest.raises(RecordProblem, match="not finite"):
        decode_full_logits([0.0, float("inf")], 2)


def test_identical_full_logits_pass_and_write_json_report(tmp_path: Path) -> None:
    records = [
        logit_record("s1", 0, [0.1, 0.2, 0.3], dtype="float32"),
        logit_record("s1", 1, [0.5, -0.5, 0.0], dtype="float64", layer=3),
        logit_record("s2", 0, [1.0, 2.0, 3.0], dtype="float16", as_list=True),
    ]
    reference = write_jsonl(tmp_path / "official.jsonl", records)
    candidate = write_jsonl(tmp_path / "candidate.jsonl", records)
    output = tmp_path / "report.json"
    code = cli.main(
        [
            "logits",
            "--variant",
            f"official_bf16={reference}",
            "--variant",
            f"candidate={candidate}",
            "--compare",
            "engine:official_bf16:candidate",
            "--json-out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["command"] == "logits"
    assert report["verdict"] == "pass"
    assert report["exit_code"] == 0
    comparison = report["comparisons"][0]
    assert comparison["kind"] == "engine"
    assert comparison["measured_positions"] == 3
    assert comparison["top1_agreement"] == {"matches": 3, "total": 3, "rate": 1.0}
    assert comparison["kl"] == {"mean": 0.0, "max": 0.0}
    assert comparison["max_abs_logprob_diff"] == 0.0
    assert comparison["first_top1_divergence"] is None
    assert comparison["first_logprob_divergence"] is None
    assert comparison["coverage"]["complete"] is True
    assert comparison["failures"] == []
    assert report["expected"]["provided"] is False
    assert report["issues"]["total"] == 0


def test_first_divergence_thresholds_and_relaxation(tmp_path: Path) -> None:
    reference_records = [
        logit_record("a", 0, [0.2, 0.1, 0.0]),
        logit_record("a", 1, [2.0, 0.0, 0.0], layer=2),
        logit_record("b", 0, [2.0, 0.0, 0.0]),
    ]
    candidate_records = [
        logit_record("a", 0, [0.2, 0.1, 0.0]),
        logit_record("a", 1, [0.0, 2.0, 0.0], layer=2),
        logit_record("b", 0, [2.0, 1e-4, 0.0]),
    ]
    variants = {
        "reference": write_jsonl(tmp_path / "reference.jsonl", reference_records),
        "candidate": write_jsonl(tmp_path / "candidate.jsonl", candidate_records),
    }
    spec = ComparisonSpec("quantization", "reference", "candidate")
    strict = run_logits(variants, [spec])
    assert strict["verdict"] == "fail"
    assert strict["exit_code"] == 1
    comparison = strict["comparisons"][0]
    assert comparison["measured_positions"] == 3
    assert comparison["top1_agreement"]["matches"] == 2
    assert comparison["first_top1_divergence"]["sample_id"] == "a"
    assert comparison["first_top1_divergence"]["position"] == 1
    assert comparison["first_top1_divergence"]["layer"] == 2
    assert comparison["first_top1_divergence"]["reference_token"] == 0
    assert comparison["first_top1_divergence"]["candidate_token"] == 1
    assert comparison["first_logprob_divergence"]["sample_id"] == "a"
    assert comparison["first_logprob_divergence"]["position"] == 1
    assert comparison["kl_limit_exceeded_positions"] == 2
    assert comparison["logprob_limit_exceeded_positions"] == 2

    relaxed = run_logits(
        variants,
        [spec],
        thresholds=LogitThresholds(
            max_kl=2.0,
            max_mean_kl=2.0,
            min_top1_agreement=0.5,
            max_abs_logprob_diff=10.0,
        ),
    )
    assert relaxed["verdict"] == "pass"
    relaxed_comparison = relaxed["comparisons"][0]
    assert relaxed_comparison["thresholds"]["max_kl"] == 2.0
    assert relaxed_comparison["first_top1_divergence"]["position"] == 1
    assert relaxed_comparison["first_logprob_divergence"] is None
    assert relaxed_comparison["failures"] == []


def test_truncated_or_nonfinite_logits_never_pass(tmp_path: Path) -> None:
    good = logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4])
    bad_records = {
        "short_list": logit_record("s1", 0, [0.1, 0.2, 0.3], vocab_size=4, as_list=True),
        "top_k_field": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], top_k=2),
        "topk_field": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], logits_top_k=[1, 2]),
        "truncated_flag": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], truncated=True),
        "full_false": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], full_vocab=False),
        "short_base64": logit_record(
            "s1", 0, [0.1, 0.2, 0.3, 0.4], logits=logits_base64([0.1, 0.2, 0.3])
        ),
        "topk_object": logit_record(
            "s1",
            0,
            [0.1, 0.2, 0.3, 0.4],
            logits={"encoding": "topk", "tokens": [0, 1], "values": [0.1, 0.2]},
        ),
        "nan": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], logits=[0.1, float("nan"), 0.3, 0.4]),
        "inf": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], logits=[0.1, 0.2, float("inf"), 0.4]),
        "missing": logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], logits=None),
        "bad_count": logit_record(
            "s1",
            0,
            [0.1, 0.2, 0.3, 0.4],
            logits={**logits_base64([0.1, 0.2, 0.3, 0.4]), "count": 2},
        ),
    }
    reference = write_jsonl(tmp_path / "ref.jsonl", [good])
    for name, bad in bad_records.items():
        candidate = write_jsonl(tmp_path / f"{name}.jsonl", [bad])
        report = run_logits(
            {"ref": reference, "cand": candidate},
            [ComparisonSpec("engine", "ref", "cand")],
        )
        assert report["verdict"] == "incomplete", name
        assert report["exit_code"] == 2
        comparison = report["comparisons"][0]
        assert comparison["measured_positions"] == 0, name
        assert comparison["kl"] == {"mean": None, "max": None}, name
        assert comparison["top1_agreement"]["rate"] is None, name
        assert comparison["coverage"]["invalid"] == 1, name
        assert comparison["coverage"]["complete"] is False, name
        assert report["issues"]["total"] >= 1, name


def test_input_vocab_and_pair_validation(tmp_path: Path) -> None:
    reference = write_jsonl(
        tmp_path / "ref.jsonl", [logit_record("s1", 0, [0.1, 0.2, 0.3])]
    )
    input_other = write_jsonl(
        tmp_path / "input_other.jsonl",
        [logit_record("s1", 0, [0.1, 0.2, 0.3], input_sha256=digest("different-input"))],
    )
    vocab_other = write_jsonl(
        tmp_path / "vocab_other.jsonl",
        [logit_record("s1", 0, [0.1, 0.2, 0.3], vocab_sha256=digest("other-vocab"))],
    )
    vocab_size_other = write_jsonl(
        tmp_path / "vocab_size.jsonl",
        [logit_record("s1", 0, [0.1, 0.2, 0.3, 0.4], vocab_size=4)],
    )
    spec = ComparisonSpec("model_difference", "ref", "cand")

    for name, candidate, category in (
        ("input_other", input_other, "input_mismatch"),
        ("vocab_other", vocab_other, "vocab_mismatch"),
        ("vocab_size_other", vocab_size_other, "vocab_mismatch"),
    ):
        report = run_logits({"ref": reference, "cand": candidate}, [spec])
        assert report["verdict"] == "incomplete", name
        assert report["exit_code"] == 2
        comparison = report["comparisons"][0]
        assert comparison["measured_positions"] == 0, name
        assert comparison["coverage"]["invalid"] == 1, name
        assert comparison["kl"]["mean"] is None, name
        assert category in report["issues"]["counts"], name


def test_missing_error_uncovered_and_expected_samples_do_not_pass(tmp_path: Path) -> None:
    logits = [0.1, 0.2, 0.3]
    reference = write_jsonl(
        tmp_path / "ref.jsonl",
        [
            logit_record("s1", 0, logits),
            logit_record("s2", 0, logits),
            logit_record("s3", 0, logits),
            logit_record("s4", 0, logits),
        ],
    )
    candidate = write_jsonl(
        tmp_path / "cand.jsonl",
        [
            logit_record("s1", 0, logits),
            logit_record("s2", 0, logits, status="error", error="oom"),
            logit_record("s3", 0, logits, status="uncovered"),
        ],
    )
    spec = ComparisonSpec("engine", "ref", "cand")
    report = run_logits({"ref": reference, "cand": candidate}, [spec])
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2
    comparison = report["comparisons"][0]
    assert comparison["measured_positions"] == 1
    assert comparison["coverage"] == {
        "complete": False,
        "paired": 1,
        "missing": 1,
        "errors": 1,
        "uncovered": 1,
        "invalid": 0,
    }
    assert report["issues"]["counts"]["error_record"] == 1
    assert report["issues"]["counts"]["uncovered_record"] == 1
    assert report["issues"]["counts"]["missing_record"] == 1

    identical_ref = write_jsonl(tmp_path / "same_ref.jsonl", [logit_record("s1", 0, logits)])
    identical_cand = write_jsonl(tmp_path / "same_cand.jsonl", [logit_record("s1", 0, logits)])
    expected = write_expected(tmp_path / "expected.txt", ["s1", "s_missing"])
    expected_report = run_logits(
        {"ref": identical_ref, "cand": identical_cand}, [spec], expected_path=expected
    )
    assert expected_report["comparisons"][0]["verdict"] == "pass"
    assert expected_report["verdict"] == "incomplete"
    assert expected_report["exit_code"] == 2
    assert expected_report["expected"]["missing_count"] == 1
    assert expected_report["expected"]["missing_examples"] == ["s_missing"]
    assert expected_report["issues"]["counts"]["missing_expected_sample"] == 1

    empty_ref = write_jsonl(tmp_path / "empty_ref.jsonl", [])
    empty_cand = write_jsonl(tmp_path / "empty_cand.jsonl", [])
    empty_report = run_logits({"ref": empty_ref, "cand": empty_cand}, [spec])
    assert empty_report["verdict"] == "incomplete"
    assert empty_report["comparisons"][0]["measured_positions"] == 0
    assert empty_report["comparisons"][0]["kl"]["mean"] is None

    missing_file = run_logits({"ref": identical_ref, "cand": tmp_path / "absent.jsonl"}, [spec])
    assert missing_file["verdict"] == "incomplete"
    assert missing_file["issues"]["counts"]["missing_file"] == 1
    assert missing_file["comparisons"][0]["coverage"]["missing"] == 1


def test_bounded_reader_oversized_unsorted_malformed_and_duplicate(tmp_path: Path) -> None:
    bounded = tmp_path / "bounded.txt"
    bounded.write_bytes(b"first\n" + b"x" * 100 + b"\nlast\n")
    iterator = iter_bounded_lines(bounded, 16)
    assert next(iterator) == (1, b"first")
    with pytest.raises(RecordStreamError, match="exceeds max record size"):
        next(iterator)

    good_ref = write_jsonl(
        tmp_path / "ref.jsonl",
        [logit_record("s1", 0, [0.1, 0.2]), logit_record("s2", 0, [0.1, 0.2])],
    )
    oversize = run_logits(
        {
            "ref": good_ref,
            "cand": write_jsonl(
                tmp_path / "cand.jsonl", [logit_record("s1", 0, [0.1, 0.2])]
            ),
        },
        [ComparisonSpec("engine", "ref", "cand")],
        max_record_bytes=10,
    )
    assert oversize["verdict"] == "incomplete"
    assert oversize["issues"]["counts"]["oversized_record"] == 2

    unsorted = write_jsonl(
        tmp_path / "unsorted.jsonl",
        [logit_record("s2", 0, [0.1, 0.2]), logit_record("s1", 0, [0.1, 0.2])],
    )
    unordered = run_logits(
        {"ref": good_ref, "cand": unsorted},
        [ComparisonSpec("engine", "ref", "cand")],
    )
    assert unordered["verdict"] == "incomplete"
    assert unordered["issues"]["counts"]["stream_order"] == 1

    duplicate = write_jsonl(
        tmp_path / "duplicate.jsonl",
        [logit_record("s1", 0, [0.1, 0.2]), logit_record("s1", 0, [0.1, 0.2])],
    )
    duplicated = run_logits(
        {"ref": good_ref, "cand": duplicate},
        [ComparisonSpec("engine", "ref", "cand")],
    )
    assert duplicated["verdict"] == "incomplete"
    assert duplicated["issues"]["counts"]["stream_order"] == 1

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text(
        json.dumps(logit_record("s1", 0, [0.1, 0.2])) + "\n{not json}\n",
        encoding="utf-8",
    )
    broken = run_logits(
        {"ref": good_ref, "cand": malformed},
        [ComparisonSpec("engine", "ref", "cand")],
    )
    assert broken["verdict"] == "incomplete"
    assert broken["issues"]["counts"]["malformed_json"] == 1
    assert broken["comparisons"][0]["measured_positions"] == 1


def test_four_variant_roles_separate_model_precision_and_engine_errors(
    tmp_path: Path,
) -> None:
    official = write_jsonl(
        tmp_path / "official.jsonl", [logit_record("s1", 0, [2.0, 0.0, 0.0])]
    )
    heretic = write_jsonl(
        tmp_path / "heretic.jsonl", [logit_record("s1", 0, [1.8, 0.1, 0.0])]
    )
    official_fp16 = write_jsonl(
        tmp_path / "official_fp16.jsonl", [logit_record("s1", 0, [2.0, 0.01, 0.0])]
    )
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl", [logit_record("s1", 0, [0.0, 2.0, 0.0])]
    )
    output = tmp_path / "roles.json"
    code = cli.main(
        [
            "logits",
            "--variant",
            f"official_bf16={official}",
            "--variant",
            f"heretic_bf16={heretic}",
            "--variant",
            f"official_fp16={official_fp16}",
            "--variant",
            f"candidate={candidate}",
            "--compare",
            "model_difference:official_bf16:heretic_bf16",
            "--compare",
            "precision_conversion:official_bf16:official_fp16",
            "--compare",
            "engine:official_fp16:candidate",
            "--max-kl",
            "10",
            "--max-mean-kl",
            "10",
            "--min-top1-agreement",
            "0",
            "--max-logprob-diff",
            "10",
            "--json-out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    comparisons = {item["kind"]: item for item in report["comparisons"]}
    assert set(comparisons) == {"model_difference", "precision_conversion", "engine"}
    model = comparisons["model_difference"]
    precision = comparisons["precision_conversion"]
    engine = comparisons["engine"]
    assert model["top1_agreement"]["rate"] == 1.0
    assert precision["top1_agreement"]["rate"] == 1.0
    assert engine["top1_agreement"]["rate"] == 0.0
    assert model["kl"]["mean"] > precision["kl"]["mean"] > 0.0
    assert engine["kl"]["mean"] > 0.0
    assert model["first_top1_divergence"] is None
    assert precision["first_top1_divergence"] is None
    assert engine["first_top1_divergence"]["reference_token"] == 0
    assert engine["first_top1_divergence"]["candidate_token"] == 1
    assert model["first_logprob_divergence"] is None
    assert precision["first_logprob_divergence"] is None
    assert engine["first_logprob_divergence"] is None
    assert report["issues"]["total"] == 0


def test_cli_configuration_errors(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "data.jsonl", [logit_record("s1", 0, [0.0, 1.0])])
    assert cli.main(["logits", "--variant", f"a={path}", "--compare", "bad:a:a"]) == 2
    assert (
        cli.main(
            [
                "logits",
                "--variant",
                f"a={path}",
                "--variant",
                f"b={path}",
                "--compare",
                "unknown_kind:a:b",
            ]
        )
        == 2
    )
    assert (
        cli.main(
            [
                "logits",
                "--variant",
                f"a={path}",
                "--variant",
                f"b={path}",
                "--compare",
                "engine:a:b",
                "--max-kl",
                "-1",
            ]
        )
        == 2
    )
    assert (
        cli.main(
            [
                "logits",
                "--variant",
                f"a={path}",
                "--variant",
                f"b={path}",
                "--compare",
                "engine:a:c",
            ]
        )
        == 2
    )
    with pytest.raises(ValueError, match="duplicate comparison"):
        run_logits(
            {"a": path, "b": path},
            [ComparisonSpec("engine", "a", "b"), ComparisonSpec("engine", "a", "b")],
        )


def test_issue_log_is_bounded() -> None:
    log = IssueLog(limit=2)
    for index in range(10):
        log.add("sample", f"message {index}", index=index)
    data = log.as_dict()
    assert data["total"] == 10
    assert data["counts"] == {"sample": 10}
    assert len(data["examples"]) == 2
    assert data["examples"][0]["message"] == "message 0"
