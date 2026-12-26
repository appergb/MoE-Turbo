"""Check every input position, including the last. No decode or retrieval score is inferred."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import asdict
from typing import Protocol

from serving.generation.ports import Completion, Generation

from .recall import make
from .run import token_digest


class PrefillPort(Protocol):
    capacity: int

    def prefill(self, ids: list[int], progress: Callable) -> Completion: ...
    def run(self, request: Generation): ...


def check_window(worker: PrefillPort, ids: list[int], progress: Callable) -> dict:
    if len(ids) != worker.capacity or not ids:
        raise ValueError("The boundary request must occupy the entire configured context")
    try:
        next(iter(worker.run(Generation(ids, 1, {"temperature": 0}))))
    except ValueError as exc:
        if "context" not in str(exc).lower():
            raise
    else:
        raise RuntimeError("Input plus one output exceeded the context without rejection")
    start = time.perf_counter()
    result = worker.prefill(ids, progress)
    wall = time.perf_counter() - start
    if (
        result.prompt_tokens != len(ids)
        or result.output_tokens
        or result.read != len(ids)
        or result.reused
    ):
        raise RuntimeError("A full cold forward was not verified")
    if result.prefill_ms <= 0 or result.prefill_ms > wall * 1000 + 5:
        raise RuntimeError("Invalid native prefill time")
    return {
        **asdict(result),
        "phase": "full_forward",
        "capacity": worker.capacity,
        "input_sha256": token_digest(ids),
        "max_plus_one_rejected": True,
        "wall_s": wall,
        "cold_input_tps": len(ids) * 1000 / result.prefill_ms,
    }


def run_boundary(app, plan, label):
    if plan.backend != "poly" or plan.concurrency != 1 or plan.prefix_mib:
        raise ValueError("A single PolyStrata sequence with zero prefix budget is required")
    path = app.reports / f"{label}.jsonl"
    ids = make(app.codec(), plan.context, 1, "off")
    host = app.machine()
    with path.open("x", encoding="utf-8") as log, ExitStack() as resources:
        sensors = (
            resources.enter_context(closing(app.boundary_sensors(host)))
            if plan.diagnostic and plan.context >= 131072
            else None
        )

        def sample():
            if sensors is None:
                return {}
            samples = sensors.snapshot()["samples"]
            if not samples:
                return {}
            keys = ("at", "ram_available", "commit_free", "vram_used", "watts", "temp_c")
            return {"sample": {k: samples[-1][k] for k in keys if k in samples[-1]}}

        def record(row):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(json.dumps(row, allow_nan=False), flush=True)

        def report(done, total, ms):
            if done > plan.context or total != plan.context:
                raise RuntimeError("Unexpected native context position")
            record(
                {
                    "phase": "progress",
                    "processed": done,
                    "total": total,
                    "elapsed_ms": ms,
                    **sample(),
                }
            )

        record(
            {
                "phase": "boundary_config",
                "input_sha256": token_digest(ids),
                "plan": asdict(plan),
                "binary": app.executable_digest(plan),
                "hardware": asdict(host),
                **app.asset_digests(plan),
            }
        )
        try:
            with closing(app.executor(plan, label)) as worker:
                record(check_window(worker, ids, report))
        except Exception as e:
            record({"phase": "failure", "reason": str(e), **sample()})
            raise
    return 0
