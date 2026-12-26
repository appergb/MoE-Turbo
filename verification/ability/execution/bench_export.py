"""Standard verification.acceptance-compatible JSONL wrapper for 16k natural-code corpus tasks.

Strict separation invariants:
1. All whitelisted file reading, prompt formatting, and Qwen4 tokenization run BEFORE `timed()`.
2. Engine execution runs directly through `verification.workloads.run.timed()` with ZERO grading,
   decoding, or file I/O inside the timed section.
3. Emitted benchmark JSONL contains ONLY standard `verification.acceptance` phases
   (`config`, `ready`, `warmup`, `measured`, `tokens`, `trace`, `summary`, `failure`).
4. Ability grading and repetition checks run AFTER timing completes and are reported in a
   separate `SuiteReport` so capability verdicts and speed metrics are never conflated.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from serving.generation.ports import Executor
from verification.workloads.run import PromptCodec, summarize, timed, token_digest

from ..corpus.render import render_benchmark_input
from ..domain.grading import grade_turn
from ..domain.models import (
    CorpusManifest,
    SuiteReport,
    TaskResult,
    TaskSpec,
    TurnObservation,
)
from ..domain.ports import SourceReaderPort
from ..domain.repetition import RepetitionThresholds
from .runner import _timing_summary, build_suite_report


def _split_decoded_output(
    codec: PromptCodec,
    output_ids: Sequence[int],
    *,
    thinking: bool,
) -> tuple[str, str, int]:
    """Decode raw generated token IDs into (visible_text, reasoning_text, reasoning_tokens)."""
    special = getattr(codec, "special", {}) or {}
    eos_ids = {
        special[k]
        for k in ("<|im_end|>", "<|endoftext|>")
        if k in special
    }
    trimmed = [tok for tok in output_ids if tok not in eos_ids]
    think_close = special.get("</think>")

    if thinking and think_close is not None:
        if think_close in trimmed:
            pos = trimmed.index(think_close)
            reasoning_ids = trimmed[:pos]
            visible_ids = trimmed[pos + 1 :]
            return codec.decode(visible_ids), codec.decode(reasoning_ids), len(reasoning_ids)
        # Model never closed </think> before stopping: entire output stayed inside reasoning.
        return "", codec.decode(trimmed), len(trimmed)

    text = codec.decode(trimmed)
    text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
    return text, "", 0


def _warmup_prompt_ids(codec: PromptCodec, index: int, effort: str) -> list[int]:
    """Disjoint warmup prompt that shares zero source-file prefix with any 16k corpus task."""
    messages = [
        {
            "role": "user",
            "content": (
                f"Warmup calibration probe {index:04d}. "
                "State briefly in plain English the steps of validating an immutable configuration object."
            ),
        }
    ]
    return codec.render(messages, None, effort)


def run_corpus_benchmark(
    executor: Executor,
    codec: PromptCodec,
    reader: SourceReaderPort,
    tasks: Sequence[TaskSpec],
    *,
    config_record: dict[str, Any],
    ready_elapsed_s: float,
    benchmark_jsonl_path: Path,
    effort: str = "off",
    seed: int = 42,
    limit: int = 1024,
    warmup: int = 0,
    save_ids: bool = False,
    diagnostic: bool = False,
    repetition_thresholds: RepetitionThresholds | None = None,
) -> SuiteReport:
    """Execute 16k natural-code tasks with pure timing, emitting acceptance JSONL + ability report."""
    if not tasks:
        raise ValueError("At least one benchmark-eligible 16k natural-code task is required")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    # Stage 1 (strictly OUTSIDE engine timing): load whitelisted files, render tokens, verify floors.
    prepared: list[tuple[TaskSpec, CorpusManifest, list[int], str]] = []
    seen_digests: set[str] = set()
    for task in tasks:
        manifest, ids = render_benchmark_input(task, reader, codec, effort)
        if len(ids) + limit > executor.capacity:
            raise ValueError(
                f"Task {task.id!r} input ({len(ids)}) + limit ({limit}) exceeds "
                f"active context capacity ({executor.capacity}); inputs are never truncated."
            )
        digest = token_digest(ids)
        if digest in seen_digests:
            raise ValueError(
                f"Duplicate input_sha256 detected for task {task.id!r}; cold tasks must be distinct."
            )
        seen_digests.add(digest)
        prepared.append((task, manifest, ids, digest))

    benchmark_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    sampling = {"temperature": 0, "seed": seed}
    measured_rows: list[dict[str, Any]] = []
    raw_outputs: list[tuple[TaskSpec, CorpusManifest, dict[str, Any], list[int]]] = []

    with benchmark_jsonl_path.open("w", encoding="utf-8") as handle:

        def record(item: dict[str, Any]) -> None:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

        config_payload = {
            **config_record,
            "phase": "config",
            "effort": effort,
            "seed": seed,
            "sampling": sampling,
            "workload": {
                "version": 1,
                "suite": "ability_code16k",
                "tasks": [t.id for t, _, _, _ in prepared],
                "corpora": {m.corpus_id: m.corpus_sha256 for _, m, _, _ in prepared},
                "limit": limit,
                "warmup": warmup,
                "repeat": 1,
                "replay": False,
            },
        }
        record(config_payload)
        record(
            {
                "phase": "ready",
                "elapsed_s": ready_elapsed_s,
                "capacity": executor.capacity,
                "slots": executor.slots,
            }
        )

        index = 0
        try:
            # Optional warmup runs (strictly isolated from measured rows).
            for w in range(warmup):
                index += 1
                w_ids = _warmup_prompt_ids(codec, index, effort)
                w_stats, w_out = timed(
                    executor, w_ids, min(64, limit), sampling, request_id=f"warmup-{index}"
                )
                record(
                    {
                        "phase": "warmup",
                        "case": "warmup_probe",
                        "run": w,
                        "index": index,
                        "input": len(w_ids),
                        "seed": seed,
                        "temperature": 0,
                        **w_stats,
                    }
                )
                if save_ids:
                    record(
                        {
                            "phase": "tokens",
                            "index": index,
                            "stage": "warmup",
                            "token_ids": w_out,
                        }
                    )
                if diagnostic and hasattr(executor, "drain_trace"):
                    events = executor.drain_trace()
                    record({"phase": "trace", "events": events, "after_index": index})

            # Stage 2 (PURE engine timing via verification.workloads.run.timed).
            for task, manifest, ids, _ in prepared:
                index += 1
                stats, output_ids = timed(
                    executor, ids, limit, sampling, request_id=f"measured-{index}"
                )
                row = {
                    "phase": "measured",
                    "case": task.id,
                    "run": 0,
                    "index": index,
                    "input": len(ids),
                    "seed": seed,
                    "temperature": 0,
                    **stats,
                }
                record(row)
                measured_rows.append(row)
                raw_outputs.append((task, manifest, row, output_ids))
                if save_ids:
                    record(
                        {
                            "phase": "tokens",
                            "index": index,
                            "stage": "measured",
                            "token_ids": output_ids,
                        }
                    )
                if diagnostic and hasattr(executor, "drain_trace"):
                    events = executor.drain_trace()
                    record({"phase": "trace", "events": events, "after_index": index})
                    if len(events) >= 4096:
                        raise RuntimeError("Trace backlog reached capacity during one measurement")
        except Exception as exc:
            record({"phase": "failure", "error": str(exc), "type": type(exc).__name__})
            raise

        for case, size in sorted({(r["case"], r["input"]) for r in measured_rows}):
            record(
                {
                    "phase": "summary",
                    "case": case,
                    "input": size,
                    **summarize(
                        [r for r in measured_rows if r["case"] == case and r["input"] == size]
                    ),
                }
            )

    # Stage 3 (strictly OUTSIDE engine timing): decode and auto-grade ability separately.
    results: list[TaskResult] = []
    observations_by_task: dict[str, list[dict[str, Any]]] = {}
    for task, manifest, row, output_ids in raw_outputs:
        turn_spec = task.turns[0]
        visible_text, reasoning_text, reasoning_tokens = _split_decoded_output(
            codec, output_ids, thinking=(effort != "off")
        )
        obs = TurnObservation(
            turn_index=0,
            turn_id=turn_spec.turn_id,
            text=visible_text,
            reasoning=reasoning_text,
            tool_calls=(),
            finish=str(row["finish"]),
            prompt_tokens=int(row["prompt_tokens"]),
            output_tokens=int(row["output_tokens"]),
            reused=int(row["reused"]),
            read=int(row["read"]),
            prefill_ms=float(row["prefill_ms"]),
            decode_ms=float(row["decode_ms"]),
            wall_ms=float(row["wall_ms"]),
            reasoning_tokens=reasoning_tokens,
            input_sha256=str(row["input_sha256"]),
            output_sha256=str(row["output_sha256"]),
            output_token_ids=tuple(output_ids),
        )
        grade, _ = grade_turn(
            task,
            turn_spec,
            obs,
            repetition_thresholds=repetition_thresholds,
        )
        passed = grade.passed
        results.append(
            TaskResult(
                task_id=task.id,
                domain=task.domain,
                title=task.title,
                passed=passed,
                status="pass" if passed else "fail",
                turn_grades=(grade,),
                corpus_manifest=manifest.summary_dict(),
                timing_summary=_timing_summary((obs,)),
                issues=grade.issues,
            )
        )
        observations_by_task[task.id] = [asdict(obs)]

    return build_suite_report(
        "bench-corpus",
        results,
        metadata={
            "model": config_record.get("model"),
            "effort": effort,
            "seed": seed,
            "limit": limit,
            "warmup": warmup,
            "synthetic": bool(config_record.get("synthetic", False)),
        },
        observations_by_task=observations_by_task,
        benchmark_jsonl=str(benchmark_jsonl_path),
    )
