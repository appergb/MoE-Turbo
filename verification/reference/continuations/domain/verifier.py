"""Streaming multi-position teacher-forcing logits verifier."""

from __future__ import annotations

import heapq
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verification.reference.logits import overall_verdict
from verification.reference.streams import (
    DEFAULT_MAX_RECORD_BYTES,
    ComparisonSpec,
    Coverage,
    ExpectedSamples,
    IssueLog,
    worst_problem,
)

from .metrics import MetricsBucket, compare_position_logits
from .models import (
    SCHEMA_VERSION,
    ContinuationThresholds,
    FrozenSuite,
    LogitRow,
    VariantProvenance,
)
from .ports import LogitSourcePort
from .provenance import assess_comparability


def _merge_sources(
    sources: Mapping[str, LogitSourcePort],
    issues: IssueLog,
    suite: FrozenSuite | None,
    only_samples: set[str] | None,
) -> Iterator[tuple[tuple[str, int, int], dict[str, LogitRow]]]:
    """Stream-join sorted LogitSourcePort instances in O(variants * vocab_size) memory."""
    names = list(sources)
    iterators = {
        name: sources[name].iter_rows(issues, suite=suite, only_samples=only_samples)
        for name in names
    }
    last_keys: dict[str, tuple[str, int, int] | None] = {name: None for name in names}
    heap: list[tuple[tuple[str, int, int], int, LogitRow]] = []

    def _pull(name: str) -> LogitRow | None:
        row = next(iterators[name], None)
        if row is None:
            return None
        prev = last_keys[name]
        if prev is not None and row.key <= prev:
            issues.add(
                "stream_order",
                f"{name}: keys must be strictly increasing; got {row.key} after {prev}",
                variant=name,
                key=row.key,
            )
            return None
        last_keys[name] = row.key
        return row

    for index, name in enumerate(names):
        first = _pull(name)
        if first is not None:
            heapq.heappush(heap, (first.key, index, first))

    while heap:
        key = heap[0][0]
        group: dict[str, LogitRow] = {}
        while heap and heap[0][0] == key:
            _, index, row = heapq.heappop(heap)
            name = names[index]
            group[name] = row
            nxt = _pull(name)
            if nxt is not None:
                heapq.heappush(heap, (nxt.key, index, nxt))
        yield key, group


@dataclass
class _TaskState:
    sample_id: str
    domain: str | None
    coverage: Coverage = field(default_factory=Coverage)
    metrics: MetricsBucket = field(default_factory=MetricsBucket)

    def report(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "domain": self.domain,
            "coverage": self.coverage.as_dict(),
            **self.metrics.summary(),
        }


@dataclass
class _ComparisonState:
    spec: ComparisonSpec
    thresholds: ContinuationThresholds
    ref_provenance: VariantProvenance | None
    cand_provenance: VariantProvenance | None
    coverage: Coverage = field(default_factory=Coverage)
    overall: MetricsBucket = field(default_factory=MetricsBucket)
    tasks: dict[str, _TaskState] = field(default_factory=dict)

    def task_for(self, sample_id: str, domain: str | None) -> _TaskState:
        state = self.tasks.get(sample_id)
        if state is None:
            state = _TaskState(sample_id=sample_id, domain=domain)
            self.tasks[sample_id] = state
        elif state.domain is None and domain is not None:
            state.domain = domain
        return state

    def report(self, expected_suite: FrozenSuite | None) -> dict[str, Any]:
        overall_summary = self.overall.summary()
        task_counts = {
            sid: task.metrics.measured_positions
            for sid, task in self.tasks.items()
            if task.metrics.measured_positions > 0
        }
        warnings = assess_comparability(
            self.spec,
            self.ref_provenance,
            self.cand_provenance,
            expected_suite=expected_suite,
            observed_task_counts=task_counts,
            observed_paired_positions=self.overall.measured_positions,
            observed_nll_positions=self.overall.nll_positions,
        )

        failures: list[str] = []
        if self.overall.kl_limit_exceeded:
            failures.append(
                f"{self.overall.kl_limit_exceeded} positions exceeded "
                f"max_kl={self.thresholds.logits.max_kl}"
            )
        mean_kl = overall_summary["kl"]["mean"]
        if mean_kl is not None and mean_kl > self.thresholds.logits.max_mean_kl:
            failures.append(
                f"mean KL {mean_kl:.6g} exceeded max_mean_kl={self.thresholds.logits.max_mean_kl}"
            )
        top1_rate = overall_summary["top1_agreement"]["rate"]
        if top1_rate is not None and top1_rate < self.thresholds.logits.min_top1_agreement:
            failures.append(
                f"top-1 agreement {top1_rate:.6g} below "
                f"min_top1_agreement={self.thresholds.logits.min_top1_agreement}"
            )
        if self.overall.logprob_limit_exceeded:
            failures.append(
                f"{self.overall.logprob_limit_exceeded} positions exceeded "
                f"max_abs_logprob_diff={self.thresholds.logits.max_abs_logprob_diff}"
            )
        if self.overall.rmse_limit_exceeded:
            failures.append(
                f"{self.overall.rmse_limit_exceeded} positions exceeded "
                f"max_rmse={self.thresholds.max_rmse}"
            )
        mean_delta_nll = overall_summary["next_token_nll"]["mean_delta_nll"]
        if (
            self.thresholds.max_mean_delta_nll is not None
            and mean_delta_nll is not None
            and mean_delta_nll > self.thresholds.max_mean_delta_nll
        ):
            failures.append(
                f"mean delta NLL {mean_delta_nll:.6g} exceeded "
                f"max_mean_delta_nll={self.thresholds.max_mean_delta_nll}"
            )
        if self.overall.abs_delta_nll_limit_exceeded:
            failures.append(
                f"{self.overall.abs_delta_nll_limit_exceeded} positions exceeded "
                f"max_abs_delta_nll={self.thresholds.max_abs_delta_nll}"
            )
        if self.thresholds.strict_comparability:
            error_warnings = [w for w in warnings if w.severity == "error"]
            for warning in error_warnings:
                failures.append(f"incomparability[{warning.code}]: {warning.message}")

        if failures:
            verdict = "fail"
        elif not self.coverage.complete:
            verdict = "incomplete"
        else:
            verdict = "pass"

        return {
            "kind": self.spec.kind,
            "reference": self.spec.reference,
            "candidate": self.spec.candidate,
            "verdict": verdict,
            "thresholds": self.thresholds.as_dict(),
            "provenance": {
                "reference": (
                    self.ref_provenance.as_dict() if self.ref_provenance is not None else None
                ),
                "candidate": (
                    self.cand_provenance.as_dict() if self.cand_provenance is not None else None
                ),
            },
            "incomparability_warnings": [warning.as_dict() for warning in warnings],
            "coverage": self.coverage.as_dict(),
            **overall_summary,
            "by_task": [self.tasks[sid].report() for sid in sorted(self.tasks)],
            "failures": failures,
        }


def run_continuation_comparison(
    sources: Mapping[str, LogitSourcePort],
    comparisons: Sequence[ComparisonSpec],
    *,
    thresholds: ContinuationThresholds | None = None,
    suite: FrozenSuite | None = None,
    only_samples: Sequence[str] | None = None,
    expected_path: Path | None = None,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    issue_limit: int = 50,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Compare full-vocabulary multi-position logits across variants in streaming O(V) memory."""
    if not comparisons:
        raise ValueError("at least one comparison is required")
    threshold_config = thresholds or ContinuationThresholds()
    threshold_config.validate()
    if suite is not None:
        suite.validate()
    used_variants = sorted(
        {name for spec in comparisons for name in (spec.reference, spec.candidate)}
    )
    for name in used_variants:
        if name not in sources:
            raise ValueError(f"comparison references unknown variant {name!r}")
    active_sources = {name: sources[name] for name in used_variants}
    provenances = {name: active_sources[name].provenance() for name in used_variants}

    issues = IssueLog(limit=issue_limit)
    expected = ExpectedSamples(expected_path, issues, max_record_bytes)
    states: dict[tuple[str, str, str], _ComparisonState] = {}
    for spec in comparisons:
        identity = (spec.kind, spec.reference, spec.candidate)
        if identity in states:
            raise ValueError("duplicate comparison specification")
        states[identity] = _ComparisonState(
            spec=spec,
            thresholds=threshold_config,
            ref_provenance=provenances[spec.reference],
            cand_provenance=provenances[spec.candidate],
        )
    specs = list(comparisons)

    expected_suite_positions = (
        suite.expected_positions(only=only_samples) if suite is not None else None
    )
    seen_suite_positions: set[tuple[str, int]] = set()
    only_set = set(only_samples) if only_samples is not None else None
    last_sample_id: str | None = None

    for key, group in _merge_sources(active_sources, issues, suite, only_set):
        sample_id, position, layer = key
        if sample_id != last_sample_id:
            expected.observe(sample_id)
            last_sample_id = sample_id

        suite_case = None
        suite_step: int | None = None
        suite_expected_input_sha: str | None = None
        suite_target_id: int | None = None
        if expected_suite_positions is not None:
            found = expected_suite_positions.get((sample_id, position))
            if found is None:
                issues.add(
                    "unexpected_position",
                    f"position {sample_id}@{position} is not in frozen suite {suite.suite_id}",
                    sample_id=sample_id,
                    position=position,
                )
            else:
                suite_case, suite_step = found
                seen_suite_positions.add((sample_id, position))
                suite_expected_input_sha = suite_case.position_input_sha256(suite_step)
                suite_target_id = suite_case.target_ids[suite_step]

        for spec in specs:
            state = states[(spec.kind, spec.reference, spec.candidate)]
            ref_row = group.get(spec.reference)
            cand_row = group.get(spec.candidate)
            domain = (
                suite_case.domain
                if suite_case is not None
                else (
                    ref_row.domain
                    if ref_row and ref_row.domain
                    else (cand_row.domain if cand_row else None)
                )
            )
            task = state.task_for(sample_id, domain)

            if ref_row is None or cand_row is None:
                state.coverage.missing += 1
                task.coverage.missing += 1
                missing_names = tuple(
                    name
                    for name, row in ((spec.reference, ref_row), (spec.candidate, cand_row))
                    if row is None
                )
                issues.add(
                    "missing_record",
                    f"{spec.kind}: missing {', '.join(missing_names)} for {sample_id}@{position}",
                    comparison=spec.kind,
                    key=key,
                )
                continue

            problem = worst_problem(ref_row.problem_kind, cand_row.problem_kind)
            if problem is not None:
                state.coverage.add_problem(problem)
                task.coverage.add_problem(problem)
                continue

            if suite is not None and suite_case is None:
                state.coverage.invalid += 1
                task.coverage.invalid += 1
                continue

            if not _validate_pair(
                spec=spec,
                key=key,
                ref_row=ref_row,
                cand_row=cand_row,
                suite_case=suite_case,
                suite_expected_input_sha=suite_expected_input_sha,
                suite_target_id=suite_target_id,
                issues=issues,
            ):
                state.coverage.invalid += 1
                task.coverage.invalid += 1
                continue

            assert ref_row.logits is not None and cand_row.logits is not None
            target_id = (
                suite_target_id
                if suite_target_id is not None
                else (
                    ref_row.target_token_id
                    if ref_row.target_token_id is not None
                    else cand_row.target_token_id
                )
            )
            step_index = (
                suite_step
                if suite_step is not None
                else (
                    ref_row.step_index
                    if ref_row.step_index is not None
                    else cand_row.step_index
                )
            )
            try:
                metric = compare_position_logits(
                    ref_row.logits,
                    cand_row.logits,
                    target_token_id=target_id,
                    use_numpy=use_numpy,
                )
            except ValueError as exc:
                state.coverage.invalid += 1
                task.coverage.invalid += 1
                issues.add("invalid_logits", f"{spec.kind}: {key}: {exc}", key=key)
                continue

            state.coverage.paired += 1
            task.coverage.paired += 1
            state.overall.observe(
                sample_id=sample_id,
                domain=domain,
                position=position,
                layer=layer,
                step_index=step_index,
                metric=metric,
                thresholds=threshold_config,
            )
            task.metrics.observe(
                sample_id=sample_id,
                domain=domain,
                position=position,
                layer=layer,
                step_index=step_index,
                metric=metric,
                thresholds=threshold_config,
            )

    missing_suite_positions: list[dict[str, Any]] = []
    if expected_suite_positions is not None:
        for (sid, pos), (case, _step) in sorted(expected_suite_positions.items()):
            if (sid, pos) not in seen_suite_positions:
                for state in states.values():
                    state.coverage.missing += 1
                    state.task_for(sid, case.domain).coverage.missing += 1
                if len(missing_suite_positions) < 20:
                    missing_suite_positions.append({"sample_id": sid, "position": pos})
                issues.add(
                    "missing_suite_position",
                    f"frozen suite position {sid}@{pos} missing from all compared variants",
                    sample_id=sid,
                    position=pos,
                )

    for spec in specs:
        state = states[(spec.kind, spec.reference, spec.candidate)]
        ref_errs = len(active_sources[spec.reference].integrity_errors())
        cand_errs = len(active_sources[spec.candidate].integrity_errors())
        if ref_errs or cand_errs:
            state.coverage.invalid += ref_errs + cand_errs

    expected.finish()
    comparison_reports = [state.report(suite) for state in states.values()]
    verdict = overall_verdict(comparison_reports, issues)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "continuations.compare",
        "verdict": verdict,
        "exit_code": {"pass": 0, "fail": 1, "incomplete": 2}[verdict],
        "suite": (
            {
                "suite_id": suite.suite_id,
                "suite_sha256": suite.suite_sha256,
                "expected_positions": len(expected_suite_positions or {}),
                "missing_positions_count": (
                    len(expected_suite_positions) - len(seen_suite_positions)
                    if expected_suite_positions is not None
                    else 0
                ),
                "missing_positions_examples": missing_suite_positions,
            }
            if suite is not None
            else None
        ),
        "config": {
            "variants": {name: str(active_sources[name].source_path) for name in used_variants},
            "comparisons": [
                {"kind": s.kind, "reference": s.reference, "candidate": s.candidate}
                for s in specs
            ],
            "thresholds": threshold_config.as_dict(),
            "only_samples": list(only_samples) if only_samples is not None else None,
            "max_record_bytes": max_record_bytes,
        },
        "provenance": {
            name: (provenances[name].as_dict() if provenances[name] is not None else None)
            for name in used_variants
        },
        "comparisons": comparison_reports,
        "expected": expected.as_dict(),
        "issues": issues.as_dict(),
    }
    return report


def _validate_pair(
    *,
    spec: ComparisonSpec,
    key: tuple[str, int, int],
    ref_row: LogitRow,
    cand_row: LogitRow,
    suite_case: Any,
    suite_expected_input_sha: str | None,
    suite_target_id: int | None,
    issues: IssueLog,
) -> bool:
    if (
        ref_row.input_sha256 is None
        or cand_row.input_sha256 is None
        or ref_row.input_sha256 != cand_row.input_sha256
    ):
        issues.add(
            "input_mismatch",
            f"{spec.kind}: input_sha256 differs at {key}",
            comparison=spec.kind,
            key=key,
            reference=ref_row.input_sha256,
            candidate=cand_row.input_sha256,
        )
        return False
    if (
        ref_row.sequence_sha256 is not None
        and cand_row.sequence_sha256 is not None
        and ref_row.sequence_sha256 != cand_row.sequence_sha256
    ):
        issues.add(
            "sequence_mismatch",
            f"{spec.kind}: sequence input_sha256 differs at {key}",
            comparison=spec.kind,
            key=key,
            reference=ref_row.sequence_sha256,
            candidate=cand_row.sequence_sha256,
        )
        return False
    if (
        ref_row.vocab_size is None
        or cand_row.vocab_size is None
        or ref_row.vocab_size != cand_row.vocab_size
        or ref_row.vocab_sha256 is None
        or cand_row.vocab_sha256 is None
        or ref_row.vocab_sha256 != cand_row.vocab_sha256
    ):
        issues.add(
            "vocab_mismatch",
            f"{spec.kind}: vocabulary differs at {key}",
            comparison=spec.kind,
            key=key,
            reference_vocab_size=ref_row.vocab_size,
            candidate_vocab_size=cand_row.vocab_size,
        )
        return False
    if (
        ref_row.target_token_id is not None
        and cand_row.target_token_id is not None
        and ref_row.target_token_id != cand_row.target_token_id
    ):
        issues.add(
            "target_mismatch",
            f"{spec.kind}: target_token_id differs at {key}",
            comparison=spec.kind,
            key=key,
            reference=ref_row.target_token_id,
            candidate=cand_row.target_token_id,
        )
        return False
    if suite_case is not None:
        if (
            ref_row.vocab_size != suite_case.vocab_size
            or ref_row.vocab_sha256 != suite_case.vocab_sha256
        ):
            issues.add(
                "suite_vocab_mismatch",
                f"{spec.kind}: vocab differs from frozen suite at {key}",
                comparison=spec.kind,
                key=key,
            )
            return False
        if suite_expected_input_sha is not None and ref_row.input_sha256 != suite_expected_input_sha:
            issues.add(
                "suite_input_mismatch",
                f"{spec.kind}: input_sha256 differs from frozen suite at {key}",
                comparison=spec.kind,
                key=key,
                actual=ref_row.input_sha256,
                expected=suite_expected_input_sha,
            )
            return False
        if (
            suite_target_id is not None
            and ref_row.target_token_id is not None
            and ref_row.target_token_id != suite_target_id
        ):
            issues.add(
                "suite_target_mismatch",
                f"{spec.kind}: target_token_id differs from frozen suite at {key}",
                comparison=spec.kind,
                key=key,
                actual=ref_row.target_token_id,
                expected=suite_target_id,
            )
            return False
    return True
