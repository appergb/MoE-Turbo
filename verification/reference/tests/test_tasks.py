from __future__ import annotations

import json
from pathlib import Path

import pytest

from verification.reference import cli
from verification.reference.stats import (
    beta_ppf,
    clopper_pearson_lower,
    clopper_pearson_upper,
    paired_degradation_upper_bound,
    regularized_incomplete_beta,
)
from verification.reference.streams import ComparisonSpec
from verification.reference.tasks import TaskThresholds, run_tasks
from verification.reference.tests.support import (
    digest,
    task_record,
    write_expected,
    write_jsonl,
)


def test_binomial_bounds_and_paired_upper_bound() -> None:
    assert regularized_incomplete_beta(1.0, 1.0, 0.25) == pytest.approx(0.25)
    assert regularized_incomplete_beta(2.0, 1.0, 0.5) == pytest.approx(0.25)
    assert beta_ppf(0.5, 1.0, 1.0) == pytest.approx(0.5, abs=1e-9)

    upper_zero = clopper_pearson_upper(0, 100, 0.025)
    assert upper_zero == pytest.approx(1.0 - 0.025 ** (1.0 / 100.0), abs=1e-10)
    lower_one = clopper_pearson_lower(1, 100, 0.025)
    assert lower_one == pytest.approx(1.0 - 0.975 ** (1.0 / 100.0), abs=1e-10)
    assert clopper_pearson_upper(100, 100, 0.025) == 1.0
    assert clopper_pearson_lower(0, 100, 0.025) == 0.0
    with pytest.raises(ValueError):
        clopper_pearson_upper(5, 4, 0.025)
    with pytest.raises(ValueError):
        clopper_pearson_lower(0, 0, 0.025)

    zero_degradation = paired_degradation_upper_bound(0, 0, 500)
    assert zero_degradation == pytest.approx(1.0 - 0.025 ** (1.0 / 500.0), abs=1e-10)
    for b, c, n in ((0, 0, 500), (2, 0, 400), (5, 10, 1000), (10, 0, 20), (0, 10, 20)):
        estimate = (b - c) / n
        bound = paired_degradation_upper_bound(b, c, n)
        assert -1.0 <= bound <= 1.0
        assert bound >= estimate - 1e-12
    assert paired_degradation_upper_bound(10, 0, 10) == 1.0
    negative = paired_degradation_upper_bound(0, 10, 10)
    assert negative == pytest.approx(1.0 - 2.0 * (0.025 ** 0.1), abs=1e-9)
    assert negative < 0.0
    with pytest.raises(ValueError):
        paired_degradation_upper_bound(6, 5, 10)


def _write_paired_tasks(
    tmp_path: Path, reference: list[dict], candidate: list[dict], name: str = "pair"
) -> dict[str, Path]:
    return {
        "reference": write_jsonl(tmp_path / f"{name}_ref.jsonl", reference),
        "candidate": write_jsonl(tmp_path / f"{name}_cand.jsonl", candidate),
    }


def test_paired_domain_success_with_sufficient_sample_passes(tmp_path: Path) -> None:
    reference: list[dict] = []
    candidate: list[dict] = []
    for domain in ("code", "tool"):
        for index in range(500):
            task_id = f"{domain}-{index:04d}"
            success = index % 5 != 0
            reference.append(task_record(task_id, domain, success))
            candidate.append(task_record(task_id, domain, success))
    variants = _write_paired_tasks(tmp_path, reference, candidate, "large")
    output = tmp_path / "report.json"
    code = cli.main(
        [
            "tasks",
            "--variant",
            f"reference={variants['reference']}",
            "--variant",
            f"candidate={variants['candidate']}",
            "--compare",
            "quantization:reference:candidate",
            "--json-out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    comparison = report["comparisons"][0]
    assert comparison["coverage"]["complete"] is True
    assert comparison["coverage"]["paired"] == 1000
    assert comparison["overall"]["paired_tasks"] == 1000
    assert comparison["overall"]["reference_success_rate"] == pytest.approx(0.8)
    assert comparison["overall"]["candidate_success_rate"] == pytest.approx(0.8)
    assert comparison["overall"]["reference_minus_candidate_pp"] == 0.0
    assert comparison["overall"]["degradation_ci95_upper_pp"] <= 1.0
    assert comparison["overall"]["passes_threshold"] is True
    assert [item["domain"] for item in comparison["domains"]] == ["code", "tool"]
    for domain in comparison["domains"]:
        assert domain["paired_tasks"] == 500
        assert domain["passes_threshold"] is True
        assert domain["degradation_ci95_upper_pp"] <= 1.0


def test_small_sample_and_domain_degradation_fail_until_sample_is_larger(
    tmp_path: Path,
) -> None:
    records = [task_record(f"small-{index:03d}", "code", True) for index in range(100)]
    variants = _write_paired_tasks(tmp_path, records, records, "small")
    spec = ComparisonSpec("engine", "reference", "candidate")
    small = run_tasks(variants, [spec])
    assert small["verdict"] == "fail"
    assert small["exit_code"] == 1
    stats = small["comparisons"][0]["overall"]
    assert stats["reference_minus_candidate_pp"] == 0.0
    assert stats["degradation_ci95_upper_pp"] == pytest.approx(
        100.0 * (1.0 - 0.025 ** (1.0 / 100.0)), abs=1e-8
    )
    assert stats["passes_threshold"] is False
    relaxed = run_tasks(variants, [spec], thresholds=TaskThresholds(5.0))
    assert relaxed["verdict"] == "pass"
    assert relaxed["comparisons"][0]["overall"]["threshold_pp"] == 5.0

    reference: list[dict] = []
    candidate: list[dict] = []
    for index in range(500):
        task_id = f"code-{index:04d}"
        reference.append(task_record(task_id, "code", True))
        candidate.append(task_record(task_id, "code", True))
    for index in range(20):
        task_id = f"vision-{index:04d}"
        reference.append(task_record(task_id, "vision", True))
        candidate.append(task_record(task_id, "vision", index >= 2))
    degraded = run_tasks(
        _write_paired_tasks(tmp_path, reference, candidate, "degraded"), [spec]
    )
    assert degraded["verdict"] == "fail"
    comparison = degraded["comparisons"][0]
    domains = {item["domain"]: item for item in comparison["domains"]}
    assert domains["code"]["passes_threshold"] is True
    assert domains["vision"]["paired_tasks"] == 20
    assert domains["vision"]["reference_minus_candidate_pp"] == pytest.approx(10.0)
    assert domains["vision"]["discordant_reference_only"] == 2
    assert domains["vision"]["passes_threshold"] is False
    assert any("vision" in failure for failure in comparison["failures"])


def test_missing_error_uncovered_invalid_and_expected_tasks_block_pass(
    tmp_path: Path,
) -> None:
    reference = write_jsonl(
        tmp_path / "ref.jsonl",
        [
            task_record("t1", "code", True),
            task_record("t2", "code", True),
            task_record("t3", "code", True),
            task_record("t4", "code", True),
            task_record("t5", "code", True),
        ],
    )
    candidate = write_jsonl(
        tmp_path / "cand.jsonl",
        [
            task_record("t1", "code", True),
            task_record("t2", "code", True, status="error", error="timeout"),
            task_record("t3", "code", True, status="uncovered"),
            task_record("t5", "code", 1),
        ],
    )
    spec = ComparisonSpec("engine", "ref", "cand")
    report = run_tasks(
        {"ref": reference, "cand": candidate},
        [spec],
        thresholds=TaskThresholds(100.0),
    )
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2
    comparison = report["comparisons"][0]
    assert comparison["coverage"] == {
        "complete": False,
        "paired": 1,
        "missing": 1,
        "errors": 1,
        "uncovered": 1,
        "invalid": 1,
    }
    assert comparison["overall"]["paired_tasks"] == 1
    assert report["issues"]["counts"]["error_record"] == 1
    assert report["issues"]["counts"]["uncovered_record"] == 1
    assert report["issues"]["counts"]["missing_record"] == 1
    assert report["issues"]["counts"]["invalid_record"] == 1

    same_ref = write_jsonl(tmp_path / "same_ref.jsonl", [task_record("t1", "code", True)])
    same_cand = write_jsonl(tmp_path / "same_cand.jsonl", [task_record("t1", "code", True)])
    expected = write_expected(tmp_path / "expected.txt", ["t1", "t_missing"])
    expected_report = run_tasks(
        {"ref": same_ref, "cand": same_cand},
        [spec],
        thresholds=TaskThresholds(100.0),
        expected_path=expected,
    )
    assert expected_report["comparisons"][0]["verdict"] == "pass"
    assert expected_report["verdict"] == "incomplete"
    assert expected_report["expected"]["missing_count"] == 1

    domain_mismatch = write_jsonl(
        tmp_path / "domain.jsonl", [task_record("t2", "tool", True)]
    )
    domain_report = run_tasks(
        {"ref": write_jsonl(tmp_path / "dref.jsonl", [task_record("t2", "code", True)]),
         "cand": domain_mismatch},
        [spec],
    )
    assert domain_report["verdict"] == "incomplete"
    assert domain_report["issues"]["counts"]["domain_mismatch"] == 1

    ref_hash = write_jsonl(
        tmp_path / "href.jsonl",
        [task_record("t1", "code", True, input_sha256=digest("a"))],
    )
    cand_hash = write_jsonl(
        tmp_path / "hcand.jsonl",
        [task_record("t1", "code", True, input_sha256=digest("b"))],
    )
    input_report = run_tasks({"ref": ref_hash, "cand": cand_hash}, [spec])
    assert input_report["verdict"] == "incomplete"
    assert input_report["issues"]["counts"]["input_mismatch"] == 1

    empty_ref = write_jsonl(tmp_path / "empty_ref.jsonl", [])
    empty_cand = write_jsonl(tmp_path / "empty_cand.jsonl", [])
    empty_report = run_tasks({"ref": empty_ref, "cand": empty_cand}, [spec])
    assert empty_report["verdict"] == "incomplete"
    comparison = empty_report["comparisons"][0]
    assert comparison["overall"] is None
    assert comparison["domains"] == []
