"""Thin binding to the pinned upstream process adapter, including its stream and cancel logic."""

from __future__ import annotations

import importlib
import math
import os
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import ModuleType

from inference.execute.tuning import scheduling_environment
from inference.placement.plan import Plan
from serving.generation.ports import Completion, Generation


def completion(last: dict, prompt_tokens: int, generated: int) -> Completion:
    if not last or last.get("finish") not in ("stop", "length", "eos", "limit", "grammar"):
        raise RuntimeError(f"Invalid model completion: {last.get('finish')!r}")
    if (
        type(last.get("generated")) is not int
        or type(last.get("prompt_tokens")) is not int
        or last["generated"] != generated
        or last["prompt_tokens"] != prompt_tokens
    ):
        raise RuntimeError("Native token counters disagree with the request stream")
    if not all(
        type(last.get(k)) in (int, float) and math.isfinite(last[k]) and last[k] >= 0
        for k in ("prompt_ms", "decode_ms")
    ):
        raise RuntimeError("Missing or non-finite native duration")
    if type(last.get("prompt_read")) is not int or type(last.get("reused")) is not int:
        raise RuntimeError("Missing native prefix accounting")
    reused, read = last["reused"], last["prompt_read"]
    if not 0 <= reused <= prompt_tokens or read < 0 or reused + read != prompt_tokens:
        raise RuntimeError("Invalid native prefix accounting")
    return Completion(
        last["finish"],
        prompt_tokens,
        generated,
        reused,
        read,
        float(last["prompt_ms"]),
        float(last["decode_ms"]),
        int(last.get("drafts_accepted") or 0),
        int(last.get("drafts_offered") or 0),
        int(last.get("hits") or 0),
        int(last.get("lookups") or 0),
    )


@dataclass(frozen=True)
class EngineFiles:
    executable: Path
    model: Path
    draft: Path | None
    work: Path
    log: Path
    proposal_ids: Path | None = None


def upstream(path: Path) -> ModuleType:
    terminal = (path / "terminal").resolve(strict=True)
    for d in (terminal / "tools", terminal):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    module = importlib.import_module("serve.server")
    if Path(module.__file__).resolve() != terminal / "serve" / "server.py":
        raise RuntimeError("Another PolyStrata installation shadows the pinned source")
    return module


def arguments(plan: Plan, files: EngineFiles) -> list[str]:
    args = [
        "--model",
        str(files.model),
        "--max-context",
        str(plan.context),
        "--kv",
        plan.kv,
        "--snap-dtype",
        "f32",
        "--checkpoint-dtype",
        "f32",
        "--vram-reserve-mib",
        str(plan.reserve_mib),
        "--prompt-batch",
        str(plan.prompt_batch),
        "--expert-swaps",
        str(plan.expert_swaps),
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
        "--cache-bias",
        "0",
        "--cpu-share",
        "0",
        "--ple-direct" if plan.ple_direct else "--ple-mmap",
    ]
    if plan.kv_whole:
        args.append("--kv-whole")
    if plan.host_floor_mib is not None:
        args.extend(["--conversation-cache-min-free-mib", str(plan.host_floor_mib)])
    if plan.kv_warm_mib:
        args.append("--no-graphs")
    if plan.vram_pool:
        args.append("--vram-pool")
    if plan.threads:
        args.extend(["--threads", str(plan.threads)])
    if plan.pin_workers:
        args.extend(["--pin-workers", "auto"])
    if plan.draft == "off":
        args.extend(["--no-draft", "--window", "1", "--lookup", "0"])
    else:
        args.extend(["--window", str(plan.window), "--lookup", str(plan.draft_lookup)])
        if plan.draft_vocabulary in ("en-cjk", "en"):
            if files.proposal_ids is None:
                raise ValueError("A verified token list is required for draft filtering")
            args.extend(["--draft-vocab-file", str(files.proposal_ids)])
        if plan.draft == "dflash2":
            if files.draft is None:
                raise ValueError("DFlash2 requires a verified draft")
            args.extend(["--draft-model", str(files.draft)])
            if plan.draft_cut != "off":
                args.extend(["--dflash2-conf-cut", str(plan.draft_cut)])
        if plan.exact_sampling:
            args.append("--leviathan")
        if "draft-head-q4" in plan.experiments:
            args.append("--draft-head-q4")
        if plan.draft_screen:
            args.append("--draft-screen")
    if plan.concurrency > 1 or plan.chunked_kv:
        args.extend(["--batch", str(plan.concurrency)])
        if plan.draft != "off":
            args.extend(["--batch-mtp", "on"])
    if plan.prefill_pipeline:
        args.extend(["--stage-ring", "1", "--stage-next", "1"])
    if plan.diagnostic or plan.trace_steps:
        args.append("--trace-events")
    if plan.kv_blocks:
        args.extend(
            [
                "--kv-block-cache",
                str(plan.kv_blocks),
                "--kv-block-stage-above",
                str(plan.kv_stage_above),
            ]
        )
    args.extend(["--conversation-cache-mib", str(plan.prefix_mib)])
    if plan.prefix_mib:
        args.extend(["--shared-prefix-mib", str(plan.prefix_mib // 2), "--radix-prefix"])
    return args


def environment(
    plan: Plan, inherited: dict[str, str], files: EngineFiles | None = None
) -> dict[str, str]:
    env = {
        k: v for k, v in inherited.items() if not k.upper().startswith(("STRATA_", "MOE_TURBO_"))
    }
    dma = plan.strategy in ("demand", "predict")
    env.update(
        {
            "STRATA_POLY_CUDA_GDN_STATE_BF16": "0",
            "STRATA_POLY_IDX_POOL_FP16": "1" if plan.compact_index else "0",
            "STRATA_ROUTE_TAIL_SKIP": "0",
            "STRATA_DEFER_RANK": "-1",
            "STRATA_POLY_AHEAD": "1" if dma else "0",
            "STRATA_POLY_CARD_FAR": "0",
            "STRATA_SPEC_FIXED": str(int(plan.fixed_costs)),
            "STRATA_POLY_DCUT_FORCE_MAX": str(int(plan.force_window)),
            "MOE_TURBO_PIPELINE": plan.strategy,
        }
    )
    if (plan.concurrency > 1 or plan.chunked_kv) and plan.draft == "dflash2":
        env["STRATA_POLY_HYBRID_DF2"] = "1"
    env.update(scheduling_environment(plan))
    if plan.draft_vocabulary == "dynamic":
        if files is None or files.proposal_ids is None:
            raise ValueError("Dynamic screening requires the verified tokenizer vocabulary")
        env["MOE_TURBO_DRAFT_VOCAB"] = "dynamic,greedy_only=1"
        env["MOE_TURBO_DRAFT_VOCAB_SOURCE"] = str(files.proposal_ids)
    if plan.expert_swaps == 0:
        env["STRATA_FREEZE_EXPERTS"] = "1"
    if plan.resident is not None:
        env["STRATA_GPU_EXPERTS"] = str(plan.resident)
    if plan.strategy != "baseline":
        env["STRATA_QWEN4_BELL"] = env["STRATA_POLY_BELL_MULTI"] = "0" if dma else "1"
        env["STRATA_POLY_PREFILL_FAST"] = str(int(plan.prefill_pipeline))
    if dma or plan.pin_mib is not None:
        env["STRATA_POLY_MIRROR"] = "0" if plan.pin_mib == 0 else "1"
    if plan.pin_mib is not None:
        env["MOE_TURBO_PIN_MIB"] = str(plan.pin_mib)
    return env


class PolyStrata:
    def restart(self) -> None:
        self.worker.restart()

    def __init__(
        self, module: ModuleType, files: EngineFiles, plan: Plan, *, env: dict[str, str] | None = None
    ):
        files.log.parent.mkdir(parents=True, exist_ok=True)
        self.progress = None
        self.wire = module
        self.args = arguments(plan, files)
        self.slots = plan.concurrency
        self.worker = module.StrataEngine(
            str(files.executable),
            self.args,
            cwd=str(files.work),
            log=str(files.log),
            env=environment(plan, dict(os.environ) if env is None else env, files),
            exact_top_k=True,
        )
        self.capacity = self.worker.max_context
        if self.capacity != plan.context or (self.worker.batch or 1) != self.slots:
            self.close()
            raise RuntimeError("Engine reduced requested context or slot count")

    @property
    def supports_grammar(self):
        return self.worker.info.get("grammar") == 1

    def prefill(self, ids: list[int], progress) -> Completion:
        if self.slots != 1 or not 0 < len(ids) <= self.capacity:
            raise ValueError("Invalid single-sequence prefill context")
        marker = 0
        with closing(self.worker.generate(ids, 0, {}, Event(), prefill_only=True)) as gen:
            for event in gen:
                if event is not None:
                    raise RuntimeError("The prefill-only call emitted an output token")
                point = self.worker.progress
                if point and (point[0] >= marker + 16384 or point[0] == len(ids)):
                    marker = point[0]
                    progress(marker, point[1], self.worker.progress_ms)
        return completion(self.worker.last.copy(), len(ids), 0)

    def run(self, request: Generation) -> Iterator[int | Completion]:
        if request.limit < 1 or len(request.ids) + request.limit > self.capacity:
            raise ValueError("Requested context exceeds the model's active window")
        sampling = dict(request.sampling)
        if request.request_id is not None:
            request.cancel._strata_request_id = request.request_id
        if request.prefix:
            sampling[self.wire.PREFIX_AT_KEY] = request.prefix
        if request.media:
            sampling.update(image_pad=request.image_pad, strata_img_keys=list(request.image_keys))
        if request.grammar and self.supports_grammar:
            spec, trigger, tool_pair = request.grammar
            if not tool_pair or self.worker.info.get("grammar_tool") == 1:
                sampling[self.wire.GRAMMAR_KEY] = spec[0]
                sampling[self.wire.GRAMMAR_SPEC_KEY] = spec
                if trigger:
                    sampling[self.wire.GRAMMAR_TRIG_KEY] = trigger
                if tool_pair:
                    sampling[self.wire.GRAMMAR_TOOL_KEY] = tool_pair
        count = 0
        checkpoint = 0
        with closing(
            self.worker.generate(
                request.ids,
                request.limit,
                sampling,
                request.cancel,
                embeddings=request.media,
            )
        ) as gen:
            for token in gen:
                if request.cancel.is_set():
                    return
                if token is None and self.progress is not None:
                    state = self.worker.progress
                    if state and state[0] >= checkpoint + 16384:
                        checkpoint = state[0]
                        self.progress(checkpoint, state[1], self.worker.progress_ms)
                if token is not None:
                    count += 1
                    yield token
        if request.cancel.is_set():
            return
        yield completion(self.worker.last.copy(), len(request.ids), count)

    def trace(self) -> list[dict]:
        with self.worker._trace_lock:
            return list(self.worker.trace_events)

    def drain_trace(self) -> list[dict]:
        with self.worker._trace_lock:
            events = list(self.worker.trace_events)
            self.worker.trace_events.clear()
            return events

    def close(self) -> None:
        self.worker.close()
