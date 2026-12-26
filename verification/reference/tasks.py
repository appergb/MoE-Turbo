"""Domain-stratified paired task-success comparison with one-sided confidence bounds."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .logits import overall_verdict
from .stats import paired_degradation_upper_bound
from .streams import (
    DEFAULT_MAX_RECORD_BYTES,
    ComparisonSpec,
    Coverage,
    ExpectedSamples,
    IssueLog,
    ParsedRecord,
    RecordProblem,
    VariantRecord,
    classify_record_status,
    merge_joins,
    optional_digest,
    require_nonempty_str,
    worst_problem,
)

TaskComparisonSpec = ComparisonSpec
CI_METHOD = "bonferroni-clopper-pearson-paired-one-sided-95"


def parse_task_record(record: Mapping[str, Any], line: int) -> ParsedRecord:
    del line
    task_id = require_nonempty_str(record, "task_id")
    key = (task_id,)
    kind, message = classify_record_status(record)
    if kind is not None:
        return ParsedRecord(key, None, kind, f"{task_id}: {message}")
    return ParsedRecord(key, record)


@dataclass(frozen=True)
class TaskPayload:
    task_id: str
    domain: str
    success: bool
    input_sha256: str | None


def validate_task_record(record: Mapping[str, Any]) -> TaskPayload:
    task_id = require_nonempty_str(record, "task_id")
    domain = require_nonempty_str(record, "domain")
    success = record.get("success")
    if not isinstance(success, bool):
        raise RecordProblem("invalid", "success must be a JSON boolean")
    input_sha256 = optional_digest(record, "input_sha256")
    return TaskPayload(task_id, domain, success, input_sha256)


@dataclass
class TaskThresholds:
    max_degradation_pp: float = 1.0

    def validate(self) -> None:
        value = self.max_degradation_pp
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("max_degradation_pp must be a number")
        if not math.isfinite(value) or not -100.0 <= value <= 100.0:
            raise ValueError("max_degradation_pp must be finite and within [-100, 100]")

    def as_dict(self) -> dict[str, float]:
        return {"max_degradation_pp": float(self.max_degradation_pp)}


@dataclass
class _Counts:
    paired: int = 0
    both_success: int = 0
    both_failure: int = 0
    reference_only_success: int = 0
    candidate_only_success: int = 0

    def add(self, reference_success: bool, candidate_success: bool) -> None:
        self.paired += 1
        if reference_success and candidate_success:
            self.both_success += 1
        elif not reference_success and not candidate_success:
            self.both_failure += 1
        elif reference_success:
            self.reference_only_success += 1
        else:
            self.candidate_only_success += 1

    def stats(self, threshold_pp: float) -> dict[str, Any]:
        n = self.paired
        if n <= 0:
            raise ValueError("paired counts must be positive")
        reference_successes = self.both_success + self.reference_only_success
        candidate_successes = self.both_success + self.candidate_only_success
        reference_rate = reference_successes / n
        candidate_rate = candidate_successes / n
        degradation = reference_rate - candidate_rate
        upper = paired_degradation_upper_bound(
            self.reference_only_success, self.candidate_only_success, n
        )
        upper_pp = upper * 100.0
        return {
            "paired_tasks": n,
            "reference_successes": reference_successes,
            "candidate_successes": candidate_successes,
            "reference_success_rate": reference_rate,
            "candidate_success_rate": candidate_rate,
            "reference_minus_candidate_pp": degradation * 100.0,
            "candidate_minus_reference_pp": -degradation * 100.0,
            "degradation_ci95_upper": upper,
            "degradation_ci95_upper_pp": upper_pp,
            "ci_method": CI_METHOD,
            "discordant_reference_only": self.reference_only_success,
            "discordant_candidate_only": self.candidate_only_success,
            "both_success": self.both_success,
            "both_failure": self.both_failure,
            "threshold_pp": float(threshold_pp),
            "passes_threshold": upper_pp <= threshold_pp + 1e-12,
        }


@dataclass
class _TaskComparison:
    kind: str
    reference: str
    candidate: str
    thresholds: TaskThresholds
    coverage: Coverage = field(default_factory=Coverage)
    overall: _Counts = field(default_factory=_Counts)
    domains: dict[str, _Counts] = field(default_factory=dict)

    def report(self) -> dict[str, Any]:
        failures: list[str] = []
        overall_stats = (
            self.overall.stats(self.thresholds.max_degradation_pp)
            if self.overall.paired
            else None
        )
        domain_reports: list[dict[str, Any]] = []
        for domain in sorted(self.domains):
            stats = self.domains[domain].stats(self.thresholds.max_degradation_pp)
            domain_reports.append({"domain": domain, **stats})
            if not stats["passes_threshold"]:
                failures.append(
                    f"domain {domain!r}: 95% upper degradation "
                    f"{stats['degradation_ci95_upper_pp']:.4f}pp exceeds "
                    f"threshold {self.thresholds.max_degradation_pp}pp"
                )
        if overall_stats is not None and not overall_stats["passes_threshold"]:
            failures.append(
                "overall: 95% upper degradation "
                f"{overall_stats['degradation_ci95_upper_pp']:.4f}pp exceeds "
                f"threshold {self.thresholds.max_degradation_pp}pp"
            )
        if failures:
            verdict = "fail"
        elif not self.coverage.complete:
            verdict = "incomplete"
        else:
            verdict = "pass"
        return {
            "kind": self.kind,
            "reference": self.reference,
            "candidate": self.candidate,
            "verdict": verdict,
            "thresholds": self.thresholds.as_dict(),
            "coverage": self.coverage.as_dict(),
            "overall": overall_stats,
            "domains": domain_reports,
            "failures": failures,
        }


@dataclass
class _ValidatedTask:
    payload: TaskPayload | None = None
    problem_kind: str | None = None


def _validate_task_variant(record: VariantRecord, issues: IssueLog) -> _ValidatedTask:
    if record.problem_kind is not None:
        category = "error_record" if record.problem_kind == "error" else "uncovered_record"
        issues.add(
            category,
            f"{record.variant}:{record.line}: {record.problem}",
            variant=record.variant,
            line=record.line,
        )
        return _ValidatedTask(problem_kind=record.problem_kind)
    assert record.payload is not None
    try:
        payload = validate_task_record(record.payload)
    except RecordProblem as exc:
        issues.add(
            "invalid_record",
            f"{record.variant}:{record.line}: {exc}",
            variant=record.variant,
            line=record.line,
            key=record.key,
        )
        return _ValidatedTask(problem_kind=exc.kind)
    return _ValidatedTask(payload=payload)


def _observe_task_pair(
    state: _TaskComparison,
    task_id: str,
    ref_val: TaskPayload,
    cand_val: TaskPayload,
    issues: IssueLog,
) -> None:
    if ref_val.domain != cand_val.domain:
        state.coverage.invalid += 1
        issues.add(
            "domain_mismatch",
            f"{state.kind}: domain differs for task {task_id}: "
            f"{ref_val.domain!r} vs {cand_val.domain!r}",
            comparison=state.kind,
            task_id=task_id,
        )
        return
    if (
        ref_val.input_sha256 is not None
        or cand_val.input_sha256 is not None
    ) and ref_val.input_sha256 != cand_val.input_sha256:
        state.coverage.invalid += 1
        issues.add(
            "input_mismatch",
            f"{state.kind}: input_sha256 differs or is missing for task {task_id}",
            comparison=state.kind,
            task_id=task_id,
        )
        return
    state.coverage.paired += 1
    state.overall.add(ref_val.success, cand_val.success)
    domain_counts = state.domains.setdefault(ref_val.domain, _Counts())
    domain_counts.add(ref_val.success, cand_val.success)


def run_tasks(
    variants: Mapping[str, Path],
    comparisons: Sequence[TaskComparisonSpec],
    *,
    thresholds: TaskThresholds | None = None,
    expected_path: Path | None = None,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    issue_limit: int = 20,
) -> dict[str, Any]:
    if not comparisons:
        raise ValueError("at least one comparison is required")
    threshold_config = thresholds or TaskThresholds()
    threshold_config.validate()
    used_variants = sorted(
        {name for spec in comparisons for name in (spec.reference, spec.candidate)}
    )
    for name in used_variants:
        if name not in variants:
            raise ValueError(f"comparison references unknown variant {name!r}")
    sources = {name: variants[name] for name in used_variants}
    issues = IssueLog(limit=issue_limit)
    expected = ExpectedSamples(expected_path, issues, max_record_bytes)
    states = {
        (spec.kind, spec.reference, spec.candidate): _TaskComparison(
            spec.kind, spec.reference, spec.candidate, threshold_config
        )
        for spec in comparisons
    }
    if len(states) != len(comparisons):
        raise ValueError("duplicate comparison specification")
    specs = list(comparisons)
    for key, group in merge_joins(sources, parse_task_record, issues, max_record_bytes):
        task_id = str(key[0])
        expected.observe(task_id)
        validated = {
            name: _validate_task_variant(record, issues) for name, record in group.items()
        }
        for spec in specs:
            state = states[(spec.kind, spec.reference, spec.candidate)]
            ref_val = validated.get(spec.reference)
            cand_val = validated.get(spec.candidate)
            if ref_val is None or cand_val is None:
                state.coverage.missing += 1
                issues.add(
                    "missing_record",
                    f"{spec.kind}: missing task {task_id}",
                    comparison=spec.kind,
                    task_id=task_id,
                )
                continue
            problem = worst_problem(ref_val.problem_kind, cand_val.problem_kind)
            if problem is not None:
                state.coverage.add_problem(problem)
                continue
            assert ref_val.payload is not None and cand_val.payload is not None
            _observe_task_pair(state, task_id, ref_val.payload, cand_val.payload, issues)
    expected.finish()
    reports = [state.report() for state in states.values()]
    report = {
        "command": "tasks",
        "verdict": overall_verdict(reports, issues),
        "config": {
            "variants": {name: str(variants[name]) for name in used_variants},
            "comparisons": [
                {"kind": s.kind, "reference": s.reference, "candidate": s.candidate}
                for s in specs
            ],
            "thresholds": threshold_config.as_dict(),
            "max_record_bytes": max_record_bytes,
        },
        "comparisons": reports,
        "expected": expected.as_dict(),
        "issues": issues.as_dict(),
    }
    report["exit_code"] = {"pass": 0, "fail": 1, "incomplete": 2}[report["verdict"]]
    return report
