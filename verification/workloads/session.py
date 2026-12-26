"""Measure single requests and synchronized waves without timing tokenization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Barrier

from serving.generation.ports import Executor

from .recall import check, check_object, structured
from .run import PromptCodec, prompt, timed


@dataclass(frozen=True)
class Trial:
    index: int
    run: int
    task: str
    ids: list[int]
    grammar: tuple | None = None


def exercise(
    worker: Executor,
    codec: PromptCodec,
    trial: Trial,
    phase: str,
    limit: int,
    seed: int,
    gate=None,
    group=None,
    slot=0,
):
    name = f"{phase}-{trial.index}"
    if gate:
        gate.wait(timeout=30)
    stats, output = timed(
        worker,
        trial.ids,
        limit,
        {"temperature": 0, "seed": seed},
        request_id=name,
        grammar=trial.grammar,
    )
    row = {
        "phase": phase,
        "case": trial.task,
        "run": trial.run,
        "index": trial.index,
        "input": len(trial.ids),
        "seed": seed,
        "temperature": 0,
        **stats,
    }
    if group:
        row.update(concurrent_group=group, slot=slot)
    if phase == "replay":
        row["replay_source_phase"] = "measured"
    if trial.task in ("recall", "recall-object"):
        answer = codec.decode(output).removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        grade = check_object if trial.grammar else check
        row["recall"] = grade(answer, trial.index)
        if trial.grammar:
            row["grammar_id"] = trial.grammar[0][0]
    return row, output


def run_suite(
    worker: Executor, codec: PromptCodec, options, record, diagnostic: bool, *, formats=None
) -> list[dict]:
    runs = []
    index = 0
    size = worker.slots
    if size > 1 and options.replay:
        raise ValueError("Run cache replays separately from concurrency waves")
    pool = ThreadPoolExecutor(max_workers=size, thread_name_prefix="bench") if size > 1 else None
    with pool if pool else nullcontext():
        for stage, count in (("warmup", options.warmup), ("measured", options.repeat)):
            for run in range(count):
                for length in options.lengths:
                    for task in options.tasks:
                        trials = []
                        for _ in range(size):
                            index += 1
                            grammar = None
                            if task == "recall-object":
                                if (
                                    options.effort != "off"
                                    or formats is None
                                    or not getattr(worker, "supports_grammar", False)
                                ):
                                    raise ValueError(
                                        "Structured recall requires native grammar and effort off"
                                    )
                                ids, grammar = structured(codec, formats, length, index)
                            else:
                                ids = prompt(codec, task, length, index, options.effort)
                            if length and len(ids) != length:
                                raise RuntimeError("Rendered prompt length mismatch")
                            if len(ids) + options.limit > worker.capacity:
                                raise ValueError("Workload exceeds the active context")
                            trials.append(Trial(index, run, task, ids, grammar))
                        stages = (
                            ("measured", "replay")
                            if options.replay and stage == "measured"
                            else (stage,)
                        )
                        for phase in stages:
                            if pool:
                                gate = Barrier(size)
                                group = f"{phase}-{trials[0].index}"
                                tasks = [
                                    pool.submit(
                                        exercise,
                                        worker,
                                        codec,
                                        trial,
                                        phase,
                                        options.limit,
                                        options.seed,
                                        gate,
                                        group,
                                        slot,
                                    )
                                    for slot, trial in enumerate(trials)
                                ]
                                results = [f.result() for f in tasks]
                            else:
                                results = [
                                    exercise(
                                        worker, codec, trials[0], phase, options.limit, options.seed
                                    )
                                ]
                            for row, output in results:
                                record(row)
                                runs.append(row)
                                if options.save_ids:
                                    record(
                                        {
                                            "phase": "tokens",
                                            "index": row["index"],
                                            "stage": phase,
                                            "token_ids": output,
                                        }
                                    )
                                if options.show:
                                    print(codec.decode(output)[: options.show], flush=True)
                            if diagnostic:
                                events = worker.drain_trace()
                                record({"phase": "trace", "events": events, "after_index": index})
                                if len(events) >= 4096:
                                    raise RuntimeError(
                                        "Trace backlog reached capacity during one measurement"
                                    )
    return runs
