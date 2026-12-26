"""Capability suite execution engine with strict ability vs speed separation."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from .. import SCHEMA_VERSION
from ..corpus.builder import attach_rendered_tokens, format_corpus_prompt
from ..domain.grading import grade_turn
from ..domain.models import (
    EXIT_CODES,
    AbilityIssue,
    AbilityVerdict,
    CorpusManifest,
    SuiteReport,
    TaskResult,
    TaskSpec,
    ToolCallRecord,
    TurnGrade,
    TurnObservation,
)
from ..domain.ports import ChatModelPort, SourceReaderPort
from ..domain.repetition import RepetitionThresholds
from .recording import recording_error


def _timing_summary(observations: Sequence[TurnObservation]) -> dict[str, Any]:
    total_prompt = sum(o.prompt_tokens for o in observations)
    total_reused = sum(o.reused for o in observations)
    total_read = sum(o.read for o in observations)
    total_output = sum(o.output_tokens for o in observations)
    total_prefill_ms = sum(o.prefill_ms for o in observations)
    total_decode_ms = sum(o.decode_ms for o in observations)
    total_wall_ms = sum(o.wall_ms for o in observations)
    return {
        "is_speed_gate": False,
        "turns": len(observations),
        "prompt_tokens": total_prompt,
        "reused_tokens": total_reused,
        "read_tokens": total_read,
        "output_tokens": total_output,
        "prefill_ms": round(total_prefill_ms, 3),
        "decode_ms": round(total_decode_ms, 3),
        "wall_ms": round(total_wall_ms, 3),
        "effective_decode_tps_non_gate": (
            round(total_output * 1000.0 / total_decode_ms, 2) if total_decode_ms > 0 else None
        ),
    }


def _aggregate_domain_stats(results: Sequence[TaskResult]) -> dict[str, Any]:
    by_domain: dict[str, list[TaskResult]] = defaultdict(list)
    for res in results:
        by_domain[res.domain].append(res)
    summary: dict[str, Any] = {}
    for domain, items in sorted(by_domain.items()):
        passed = sum(1 for r in items if r.passed)
        errors = sum(1 for r in items if r.status == "error")
        rep_flags = sum(
            1 for r in items for g in r.turn_grades if g.repetition.flagged
        )
        summary[domain] = {
            "total": len(items),
            "passed": passed,
            "failed": len(items) - passed,
            "errors": errors,
            "pass_rate": round(passed / len(items), 4) if items else None,
            "repetition_flagged_turns": rep_flags,
        }
    return summary


def build_suite_report(
    command: str,
    results: Sequence[TaskResult],
    *,
    metadata: dict[str, Any] | None = None,
    observations_by_task: dict[str, list[dict[str, Any]]] | None = None,
    extra_issues: Sequence[AbilityIssue] = (),
    benchmark_jsonl: str | None = None,
) -> SuiteReport:
    """Assemble final ability SuiteReport separating ability verdicts from non-gate timings."""
    all_issues: list[AbilityIssue] = [*extra_issues]
    for res in results:
        all_issues.extend(res.issues)

    if not results:
        all_issues.append(
            AbilityIssue(
                code="no_tasks_executed",
                severity="incomplete",
                message="Zero capability tasks were executed.",
            )
        )

    has_fail = any(not r.passed for r in results) or any(i.severity == "fail" for i in all_issues)
    has_incomplete = any(i.severity == "incomplete" for i in all_issues)
    verdict: AbilityVerdict = "fail" if has_fail else ("incomplete" if has_incomplete else "pass")

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    rep_flagged_turns = sum(
        1 for r in results for g in r.turn_grades if g.repetition.flagged
    )

    limitations: list[str] = [
        (
            "Ability acceptance verifies real application-level task correctness, static AST contracts, "
            "strict tool schemas/continuations, cross-file repo comprehension, and anti-repetition; "
            "it does NOT replace verification.reference (BF16/FP16 logit & greedy token parity) or "
            "verification.acceptance (formal speed gates at 16,384 cold / 1,024 decode)."
        ),
    ]
    if (metadata or {}).get("synthetic"):
        limitations.append(
            "synthetic=true: run used a scripted/fake executor for tool verification only; "
            "NOT real Qwen4-35B-A3B Heretic-v3 hardware evidence."
        )

    payload: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "ability_summary": {
            "tasks_total": total,
            "tasks_passed": passed,
            "tasks_failed": total - passed,
            "pass_rate": round(passed / total, 4) if total else None,
            "repetition_flagged_turns": rep_flagged_turns,
            "by_domain": _aggregate_domain_stats(results),
        },
        "speed_separation_notice": {
            "ability_verdict_is_speed_independent": True,
            "formal_speed_verifier": "python -m verification.acceptance evaluate <benchmark.jsonl>",
            "benchmark_jsonl": benchmark_jsonl,
        },
        "tasks": [r.to_dict() for r in results],
        "issues": [i.to_dict() for i in all_issues],
        "evidence_limitations": limitations,
    }
    if observations_by_task is not None:
        payload["observations"] = observations_by_task

    return SuiteReport(
        schema_version=SCHEMA_VERSION,
        command=command,
        verdict=verdict,
        exit_code=EXIT_CODES[verdict],
        payload=payload,
    )


class AbilityRunner:
    """Executes single- and multi-turn capability tasks over an injected ChatModelPort."""

    def __init__(
        self,
        model: ChatModelPort,
        reader: SourceReaderPort,
        *,
        effort: str = "off",
        seed: int = 42,
        temperature: float = 0.0,
        preserve_thinking: bool = True,
        max_tokens_override: int | None = None,
        repetition_thresholds: RepetitionThresholds | None = None,
        synthetic: bool = False,
        record_observations: bool = True,
    ):
        self._model = model
        self._reader = reader
        self._effort = effort
        self._seed = seed
        self._temperature = temperature
        self._preserve_thinking = preserve_thinking
        if max_tokens_override is not None and (
            type(max_tokens_override) is not int or max_tokens_override < 1
        ):
            raise ValueError("max_tokens_override must be a positive integer")
        self._max_tokens_override = max_tokens_override
        self._repetition_thresholds = repetition_thresholds
        self._synthetic = synthetic
        self._record_observations = record_observations

    def run_task(self, task: TaskSpec) -> tuple[TaskResult, list[TurnObservation]]:
        """Run one capability task cleanly in an isolated multi-turn Chat session."""
        manifest: CorpusManifest | None = None
        first_prompt_override: str | None = None
        task_issues: list[AbilityIssue] = []

        if task.corpus is not None:
            if not task.turns or task.turns[0].user_prompt is None:
                raise ValueError(f"Corpus task {task.id!r} must have a Turn 1 user prompt")
            manifest, first_prompt_override = format_corpus_prompt(
                task.corpus, self._reader, task.turns[0].user_prompt
            )

        chat = self._model.chat(
            system=task.system_prompt,
            tools=task.tools or None,
            effort=self._effort,
            preserve_thinking=self._preserve_thinking,
            temperature=self._temperature,
            seed=self._seed,
        )

        observations: list[TurnObservation] = []
        turn_grades: list[TurnGrade] = []
        prev_code_sha: str | None = None
        had_error = False
        can_continue_tool_chain = True

        for turn_idx, turn_spec in enumerate(task.turns):
            prompt = (
                first_prompt_override
                if turn_idx == 0 and first_prompt_override is not None
                else turn_spec.user_prompt
            )

            # If a native tool continuation turn has no preceding tool result because Turn N-1 failed,
            # fail closed without issuing a broken model request.
            if prompt is None and not can_continue_tool_chain:
                obs = TurnObservation(
                    turn_index=turn_idx,
                    turn_id=turn_spec.turn_id,
                    text="",
                    reasoning="",
                    tool_calls=(),
                    finish="error",
                    prompt_tokens=0,
                    output_tokens=0,
                    reused=0,
                    read=0,
                    prefill_ms=0.0,
                    decode_ms=0.0,
                    wall_ms=0.0,
                    error="Skipped continuation because prior turn did not produce required tool call(s)",
                )
                observations.append(obs)
                grade, prev_code_sha = grade_turn(
                    task,
                    turn_spec,
                    obs,
                    previous_code_sha256=prev_code_sha,
                    repetition_thresholds=self._repetition_thresholds,
                )
                turn_grades.append(grade)
                task_issues.extend(grade.issues)
                had_error = True
                continue

            limit = self._max_tokens_override or turn_spec.max_tokens
            send_opts: dict[str, Any] = {
                "max_tokens": limit,
                "parallel_tools": turn_spec.parallel_tools,
            }
            if turn_spec.tool_choice is not None:
                send_opts["tool_choice"] = turn_spec.tool_choice

            started = time.perf_counter_ns()
            try:
                reply = chat.send(prompt, **send_opts)
                wall_ms = (time.perf_counter_ns() - started) / 1e6
                calls = tuple(
                    ToolCallRecord(id=c.id, name=c.name, arguments=dict(c.arguments))
                    for c in reply.tool_calls
                )
                obs = TurnObservation(
                    turn_index=turn_idx,
                    turn_id=turn_spec.turn_id,
                    text=reply.text,
                    reasoning=reply.reasoning,
                    tool_calls=calls,
                    finish=reply.finish,
                    prompt_tokens=reply.stats.prompt_tokens,
                    output_tokens=reply.stats.output_tokens,
                    reused=reply.stats.reused,
                    read=reply.stats.read,
                    prefill_ms=reply.stats.prefill_ms,
                    decode_ms=reply.stats.decode_ms,
                    wall_ms=wall_ms,
                    reasoning_tokens=reply.reasoning_tokens,
                )
                if turn_idx == 0 and manifest is not None and task.corpus is not None:
                    manifest = attach_rendered_tokens(
                        manifest,
                        reply.stats.prompt_tokens,
                        min_tokens=task.corpus.min_tokens,
                    )
                if turn_spec.tool_responder is not None:
                    if reply.tool_calls:
                        for call in reply.tool_calls:
                            tool_output = turn_spec.tool_responder(call.name, dict(call.arguments))
                            chat.tool_result(call, tool_output)
                        can_continue_tool_chain = True
                    else:
                        can_continue_tool_chain = False
            except Exception as exc:  # noqa: BLE001 - fail closed per task without aborting suite
                wall_ms = (time.perf_counter_ns() - started) / 1e6
                had_error = True
                can_continue_tool_chain = False
                obs = TurnObservation(
                    turn_index=turn_idx,
                    turn_id=turn_spec.turn_id,
                    text="",
                    reasoning="",
                    tool_calls=(),
                    finish="error",
                    prompt_tokens=0,
                    output_tokens=0,
                    reused=0,
                    read=0,
                    prefill_ms=0.0,
                    decode_ms=0.0,
                    wall_ms=wall_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )

            observations.append(obs)
            grade, prev_code_sha = grade_turn(
                task,
                turn_spec,
                obs,
                previous_code_sha256=prev_code_sha,
                repetition_thresholds=self._repetition_thresholds,
            )
            turn_grades.append(grade)
            task_issues.extend(grade.issues)

        passed = (not had_error) and all(g.passed for g in turn_grades)
        status = "pass" if passed else ("error" if had_error else "fail")
        result = TaskResult(
            task_id=task.id,
            domain=task.domain,
            title=task.title,
            passed=passed,
            status=status,
            turn_grades=tuple(turn_grades),
            corpus_manifest=manifest.summary_dict() if manifest is not None else None,
            timing_summary=_timing_summary(observations),
            issues=tuple(task_issues),
        )
        return result, observations

    def run_suite(
        self,
        tasks: Sequence[TaskSpec],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> SuiteReport:
        results: list[TaskResult] = []
        obs_map: dict[str, list[dict[str, Any]]] | None = (
            {} if self._record_observations else None
        )
        for task in tasks:
            res, observations = self.run_task(task)
            results.append(res)
            if obs_map is not None:
                obs_map[task.id] = [asdict(o) for o in observations]

        meta = {
            "model": self._model.id,
            "capacity": self._model.capacity,
            "effort": self._effort,
            "seed": self._seed,
            "temperature": self._temperature,
            "preserve_thinking": self._preserve_thinking,
            "synthetic": self._synthetic,
            **dict(metadata or {}),
            "max_tokens_by_task": {
                task.id: [self._max_tokens_override or turn.max_tokens for turn in task.turns]
                for task in tasks
            },
        }
        return build_suite_report(
            "run",
            results,
            metadata=meta,
            observations_by_task=obs_map,
        )


def score_recorded_observations(
    tasks: Sequence[TaskSpec],
    observations_by_task: dict[str, Sequence[dict[str, Any]]],
    *,
    metadata: dict[str, Any] | None = None,
    repetition_thresholds: RepetitionThresholds | None = None,
) -> SuiteReport:
    """Offline deterministic re-grading of previously recorded turn observations."""
    results: list[TaskResult] = []
    extra_issues: list[AbilityIssue] = []

    for task in tasks:
        raw_turns = observations_by_task.get(task.id)
        if not isinstance(raw_turns, (list, tuple)):
            extra_issues.append(
                AbilityIssue(
                    code="missing_task_observations",
                    severity="incomplete",
                    message=f"No recorded observations found for task {task.id!r}.",
                    task_id=task.id,
                )
            )
            continue

        obs_list: list[TurnObservation] = []
        grades: list[TurnGrade] = []
        task_issues: list[AbilityIssue] = []
        prev_code_sha: str | None = None
        had_error = False

        if len(raw_turns) > len(task.turns):
            had_error = True
            task_issues.append(
                AbilityIssue(
                    code="unexpected_turn_observation",
                    severity="fail",
                    message="Recorded observations exceed the number of requested turns.",
                    task_id=task.id,
                )
            )
        for idx, turn_spec in enumerate(task.turns):
            if idx >= len(raw_turns):
                had_error = True
                issue = AbilityIssue(
                    code="missing_turn_observation",
                    severity="incomplete",
                    message=f"Missing turn {idx} ({turn_spec.turn_id}) for task {task.id!r}.",
                    task_id=task.id,
                    turn_index=idx,
                )
                task_issues.append(issue)
                continue
            raw = raw_turns[idx]
            if (
                not isinstance(raw, dict)
                or type(raw.get("turn_index")) is not int
                or raw["turn_index"] != idx
                or raw.get("turn_id") != turn_spec.turn_id
            ):
                had_error = True
                task_issues.append(
                    AbilityIssue(
                        code="invalid_turn_observation",
                        severity="fail",
                        message="Turn identity does not match the requested task.",
                        task_id=task.id,
                        turn_index=idx,
                    )
                )
                continue
            if task.corpus is not None and idx == 0 and (
                type(raw.get("prompt_tokens")) is not int
                or raw["prompt_tokens"] < task.corpus.min_tokens
            ):
                had_error = True
                task_issues.append(
                    AbilityIssue(
                        code="short_corpus_observation",
                        severity="fail",
                        message=f"Expected at least {task.corpus.min_tokens} rendered input tokens.",
                        task_id=task.id,
                        turn_index=idx,
                    )
                )
                continue
            invalid = recording_error(raw, task, idx, metadata)
            if invalid:
                had_error = True
                task_issues.append(
                    AbilityIssue(
                        code="invalid_recorded_evidence",
                        severity="fail",
                        message=invalid,
                        task_id=task.id,
                        turn_index=idx,
                    )
                )
                continue
            calls = tuple(
                ToolCallRecord(
                    id=str(c.get("id", f"call_{i}")),
                    name=str(c["name"]),
                    arguments=dict(c.get("arguments") or {}),
                )
                for i, c in enumerate(raw.get("tool_calls") or ())
            )
            obs = TurnObservation(
                turn_index=idx,
                turn_id=raw["turn_id"],
                text=str(raw.get("text") or ""),
                reasoning=str(raw.get("reasoning") or ""),
                tool_calls=calls,
                finish=str(raw.get("finish") or "error"),
                prompt_tokens=int(raw.get("prompt_tokens") or 0),
                output_tokens=int(raw.get("output_tokens") or 0),
                reused=int(raw.get("reused") or 0),
                read=int(raw.get("read") or 0),
                prefill_ms=float(raw.get("prefill_ms") or 0.0),
                decode_ms=float(raw.get("decode_ms") or 0.0),
                wall_ms=float(raw.get("wall_ms") or 0.0),
                reasoning_tokens=int(raw.get("reasoning_tokens") or 0),
                input_sha256=raw.get("input_sha256"),
                output_sha256=raw.get("output_sha256"),
                output_token_ids=tuple(raw.get("output_token_ids") or ()),
                error=raw.get("error"),
            )
            if obs.error:
                had_error = True
            obs_list.append(obs)
            grade, prev_code_sha = grade_turn(
                task,
                turn_spec,
                obs,
                previous_code_sha256=prev_code_sha,
                repetition_thresholds=repetition_thresholds,
            )
            grades.append(grade)
            task_issues.extend(grade.issues)

        passed = (
            not had_error
            and len(grades) == len(task.turns)
            and all(g.passed for g in grades)
        )
        status = "pass" if passed else ("error" if had_error else "fail")
        results.append(
            TaskResult(
                task_id=task.id,
                domain=task.domain,
                title=task.title,
                passed=passed,
                status=status,
                turn_grades=tuple(grades),
                corpus_manifest=None,
                timing_summary=_timing_summary(obs_list),
                issues=tuple(task_issues),
            )
        )

    return build_suite_report(
        "score",
        results,
        metadata=dict(metadata or {}),
        extra_issues=extra_issues,
    )
