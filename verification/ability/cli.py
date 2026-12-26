"""CLI entrypoint for verification.ability (delegates runtime wiring to Application)."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from models.qwen4_35b_a3b.assets import MODEL_ID
from windows.launch.composition import Application
from windows.machine.measure import environment as probe_environment

from . import SCHEMA_VERSION
from .corpus.builder import attach_rendered_tokens, format_corpus_prompt
from .corpus.whitelist import SafeRepoSourceReader
from .domain.models import EXIT_CODES, AbilityIssue
from .domain.ports import ChatModelPort, ReportWriterPort, SourceReaderPort
from .execution.bench_export import run_corpus_benchmark
from .execution.runner import AbilityRunner, score_recorded_observations
from .execution.runtime_adapter import open_local_model, open_raw_executor, resolve_plan
from .reporting.presenter import AbilityPresenter
from .tasks.registry import SUITES, select_tasks


class ConfigError(ValueError):
    """Raised on invalid CLI configuration."""


def _validate_label(label: str) -> str:
    if not label or not all(c.isalnum() or c in "_-" for c in label):
        raise ConfigError("Label must contain only letters, digits, '_' or '-'")
    return label


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root directory")
    parser.add_argument("--exe", type=Path, default=None, help="override engine executable path")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="override pinned PolyStrata source directory passed into Application",
    )
    parser.add_argument("--plan", type=Path, default=None, help="JSON Plan override file")
    parser.add_argument(
        "--laptop-text",
        action="store_true",
        help="Try the RTX 4070 Laptop text profile on a compatible native installation",
    )
    parser.add_argument("--context", type=int, default=None, help="override Plan.context")
    parser.add_argument(
        "--backend",
        choices=("poly", "llama-cpu", "llama-cuda", "llama-vulkan"),
        default=None,
    )
    parser.add_argument("--draft", choices=("off", "mtp", "dflash2"), default=None)
    parser.add_argument("--kv", choices=("fp16", "q8_0", "k8v4"), default=None)
    parser.add_argument("--prefix-mib", type=int, default=None)
    parser.add_argument("--label", default="ability", help="engine log label under .work/logs/")
    parser.add_argument(
        "--effort",
        choices=("off", "low", "high", "xhigh"),
        default="off",
        help="reasoning effort (default: off for deterministic structured checks)",
    )
    parser.add_argument("--seed", type=int, default=42, help="deterministic sampling seed")


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json-out", type=Path, default=None, help="write full JSON report to FILE")
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print JSON report to stdout instead of the human summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.ability",
        description=(
            "Real-workload capability acceptance slice for Qwen4-35B-A3B Heretic-v3. "
            "Covers multi-turn code editing (static AST verified, zero host execution), "
            "whitelisted 16k real-repo cross-file comprehension, Chinese logical reasoning, "
            "strict multi-parameter tool calls + continuations, repetition detection, "
            "and verification.acceptance-compatible benchmark JSONL export."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list", help="list available capability suites and tasks")
    _add_output_args(ls)

    insp = sub.add_parser(
        "inspect-corpus",
        help="verify whitelisted 16k natural-code corpora and exact Qwen4 token counts offline",
    )
    insp.add_argument("--root", type=Path, default=Path.cwd(), help="repository root directory")
    insp.add_argument(
        "--effort",
        choices=("off", "low", "high", "xhigh"),
        default="off",
        help="chat template reasoning effort used to measure exact rendered tokens",
    )
    insp.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="validate whitelist and manifests without loading Qwen4Codec",
    )
    _add_output_args(insp)

    run_p = sub.add_parser(
        "run",
        help="run capability tasks against the single Application composition root",
    )
    _add_runtime_args(run_p)
    run_p.add_argument(
        "--suite",
        choices=sorted(SUITES),
        default="all",
        help="task suite to run (default: all)",
    )
    run_p.add_argument(
        "--task",
        action="append",
        dest="tasks",
        default=None,
        help="specific task ID to run (repeatable; overrides --suite)",
    )
    run_p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="override per-turn max_tokens limit",
    )
    run_p.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="retain historical reasoning tokens across multi-turn prompts (default: on)",
    )
    _add_output_args(run_p)

    bench_p = sub.add_parser(
        "bench-corpus",
        help=(
            "run fixed 16k natural-code corpus tasks via verification.workloads.run.timed, "
            "emitting verification.acceptance-compatible JSONL + separate ability report"
        ),
    )
    _add_runtime_args(bench_p)
    for source_parser in (insp, run_p, bench_p):
        source_parser.add_argument(
            "--corpus-root",
            type=Path,
            help="read only the whitelisted source files from a frozen snapshot",
        )
    bench_p.add_argument(
        "--task",
        action="append",
        dest="tasks",
        default=None,
        help="specific 16k corpus task ID (repeatable; defaults to all 4 code16k tasks)",
    )
    bench_p.add_argument(
        "--benchmark-jsonl",
        type=Path,
        default=None,
        help="output path for verification.acceptance-compatible JSONL (default: reports/<label>.jsonl)",
    )
    bench_p.add_argument(
        "--limit",
        type=int,
        default=1024,
        help="output token limit per measured 16k corpus task (default: 1024)",
    )
    bench_p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="disjoint warmup requests before measured 16k corpus tasks (default: 0)",
    )
    bench_p.add_argument(
        "--save-ids",
        action="store_true",
        help="emit phase='tokens' rows for downstream token_digest verification",
    )
    bench_p.add_argument(
        "--diagnostic",
        action="store_true",
        help="drain engine traces into phase='trace' rows when supported",
    )
    _add_output_args(bench_p)

    score_p = sub.add_parser(
        "score",
        help="offline deterministic re-grading of previously recorded ability report observations",
    )
    score_p.add_argument(
        "observations",
        type=Path,
        help="JSON or JSON.gz file containing {'observations': {task_id: [...]}} from a prior run",
    )
    score_p.add_argument("--suite", choices=sorted(SUITES), default="all")
    score_p.add_argument("--task", action="append", dest="tasks", default=None)
    _add_output_args(score_p)

    return parser


def _make_application(root: Path, exe: Path | None, source: Path | None) -> Application:
    app = Application(root, exe)
    if source is not None:
        app.source = source.expanduser().resolve()
    return app


def _plan_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides = {
        k: getattr(args, k)
        for k in ("backend", "draft", "kv", "prefix_mib")
        if getattr(args, k, None) is not None
    }
    if getattr(args, "diagnostic", False):
        overrides["diagnostic"] = True
    return overrides


def _cmd_list() -> dict[str, Any]:
    tasks = select_tasks(suite="all")
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "list",
        "verdict": "pass",
        "exit_code": 0,
        "suites": {name: [t.id for t in items] for name, items in sorted(SUITES.items())},
        "tasks": [
            {
                "id": t.id,
                "domain": t.domain,
                "title": t.title,
                "turns": len(t.turns),
                "corpus_id": t.corpus.id if t.corpus else None,
                "benchmark_eligible": t.benchmark_eligible,
                "tags": list(t.tags),
            }
            for t in tasks
        ],
    }


def _cmd_inspect_corpus(
    args: argparse.Namespace,
    *,
    reader: SourceReaderPort | None = None,
    codec: Any = None,
) -> dict[str, Any]:
    root = args.root.expanduser().resolve()
    active_reader = reader or SafeRepoSourceReader((args.corpus_root or root).expanduser())
    tasks = select_tasks(suite="code16k")

    active_codec = codec
    if active_codec is None and not args.skip_tokenizer:
        app = Application(root)
        active_codec = app.codec()

    issues: list[AbilityIssue] = []
    corpora_out: list[dict[str, Any]] = []
    seen_files: dict[str, str] = {}
    disjoint = True

    for task in tasks:
        assert task.corpus is not None
        for rel in task.corpus.files:
            if rel in seen_files:
                disjoint = False
                issues.append(
                    AbilityIssue(
                        code="overlapping_corpus_file",
                        severity="fail",
                        message=f"File {rel!r} appears in both {seen_files[rel]!r} and {task.corpus.id!r}.",
                        task_id=task.id,
                    )
                )
            seen_files[rel] = task.corpus.id

        try:
            manifest, prompt_text = format_corpus_prompt(
                task.corpus, active_reader, task.turns[0].user_prompt or ""
            )
            if active_codec is not None:
                ids = active_codec.render(
                    [{"role": "user", "content": prompt_text}], None, args.effort
                )
                manifest = attach_rendered_tokens(
                    manifest, len(ids), min_tokens=task.corpus.min_tokens
                )
            corpora_out.append(manifest.summary_dict())
        except Exception as exc:  # noqa: BLE001 - report clean failure verdict
            issues.append(
                AbilityIssue(
                    code="corpus_inspection_error",
                    severity="fail",
                    message=f"{type(exc).__name__}: {exc}",
                    task_id=task.id,
                )
            )

    verdict = "fail" if any(i.severity == "fail" for i in issues) else "pass"
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "inspect-corpus",
        "verdict": verdict,
        "exit_code": EXIT_CODES[verdict],
        "effort": args.effort,
        "tokenizer_checked": active_codec is not None,
        "all_corpora_file_disjoint": disjoint,
        "corpora": corpora_out,
        "issues": [i.to_dict() for i in issues],
    }


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    app_factory: Callable[[Path, Path | None, Path | None], Application] | None = None,
    model_context: Callable[[Application, Any, str], AbstractContextManager[ChatModelPort]] | None = None,
    executor_context: Callable[
        [Application, Any, str], AbstractContextManager[tuple[Any, Any, float, dict[str, Any]]]
    ]
    | None = None,
    reader: SourceReaderPort | None = None,
    codec: Any = None,
    writer: ReportWriterPort | None = None,
) -> int:
    """Run CLI with injectable collaborators (uses single Application root by default)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    active_writer = writer or AbilityPresenter()

    try:
        if args.command == "list":
            result = _cmd_list()
        elif args.command == "inspect-corpus":
            result = _cmd_inspect_corpus(args, reader=reader, codec=codec)
        elif args.command == "score":
            opener = gzip.open if args.observations.suffix.lower() == ".gz" else open
            try:
                with opener(args.observations, "rt", encoding="utf-8-sig") as source:
                    raw = json.load(source)
            except (gzip.BadGzipFile, EOFError) as exc:
                raise ConfigError("Invalid compressed ability report") from exc
            if not isinstance(raw, dict) or not isinstance(raw.get("observations"), dict):
                raise ConfigError("Input JSON must contain an 'observations' object keyed by task ID")
            if raw.get("metadata") is not None and not isinstance(raw["metadata"], dict):
                raise ConfigError("Report metadata must be an object")
            tasks = select_tasks(suite=args.suite, task_ids=args.tasks)
            result = score_recorded_observations(
                tasks,
                raw["observations"],
                metadata=raw.get("metadata"),
            ).to_dict()
        elif args.command == "run":
            if args.max_tokens is not None and args.max_tokens < 1:
                raise ConfigError("--max-tokens must be a positive integer")
            label = _validate_label(args.label)
            tasks = select_tasks(suite=args.suite, task_ids=args.tasks)
            root = args.root.expanduser().resolve()
            active_reader = reader or SafeRepoSourceReader((args.corpus_root or root).expanduser())
            make_app = app_factory or _make_application
            app = make_app(root, args.exe, args.source)
            plan = resolve_plan(
                app,
                plan_path=args.plan,
                overrides=_plan_overrides(args),
                context=args.context,
                laptop_text=args.laptop_text,
            )
            ctx_mgr = (
                model_context(app, plan, label)
                if model_context is not None
                else open_local_model(app, plan, label=label)
            )
            with ctx_mgr as model:
                runner = AbilityRunner(
                    model,
                    active_reader,
                    effort=args.effort,
                    seed=args.seed,
                    preserve_thinking=args.preserve_thinking,
                    max_tokens_override=args.max_tokens,
                    synthetic=bool(model_context is not None),
                )
                result = runner.run_suite(
                    tasks,
                    metadata={"plan": asdict(plan), "label": label},
                ).to_dict()
        elif args.command == "bench-corpus":
            if args.limit < 1:
                raise ConfigError("--limit must be a positive integer")
            if args.warmup < 0:
                raise ConfigError("--warmup must be non-negative")
            label = _validate_label(args.label)
            tasks = select_tasks(suite="code16k", task_ids=args.tasks)
            root = args.root.expanduser().resolve()
            active_reader = reader or SafeRepoSourceReader((args.corpus_root or root).expanduser())
            make_app = app_factory or _make_application
            app = make_app(root, args.exe, args.source)
            plan = resolve_plan(
                app,
                plan_path=args.plan,
                overrides=_plan_overrides(args),
                context=args.context,
                force_cold_prefix=True,
                laptop_text=args.laptop_text,
            )
            jsonl_out = args.benchmark_jsonl or (
                app.reports / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            )

            if executor_context is not None:
                with executor_context(app, plan, label) as (worker, active_codec, ready_s, cfg):
                    result = run_corpus_benchmark(
                        worker,
                        active_codec,
                        active_reader,
                        tasks,
                        config_record=cfg,
                        ready_elapsed_s=ready_s,
                        benchmark_jsonl_path=jsonl_out,
                        effort=args.effort,
                        seed=args.seed,
                        limit=args.limit,
                        warmup=args.warmup,
                        save_ids=args.save_ids,
                        diagnostic=args.diagnostic,
                    ).to_dict()
            else:
                host = app.machine()
                cfg = {
                    "model": MODEL_ID,
                    "hardware": asdict(host),
                    "environment": probe_environment(host, app.root),
                    "plan": asdict(plan),
                    "binary": app.executable_digest(plan),
                    "instrumentation": app.instrumentation(plan),
                    **app.asset_digests(plan),
                }
                with open_raw_executor(app, plan, label=label) as (worker, active_codec, ready_s):
                    result = run_corpus_benchmark(
                        worker,
                        active_codec,
                        active_reader,
                        tasks,
                        config_record=cfg,
                        ready_elapsed_s=ready_s,
                        benchmark_jsonl_path=jsonl_out,
                        effort=args.effort,
                        seed=args.seed,
                        limit=args.limit,
                        warmup=args.warmup,
                        save_ids=args.save_ids,
                        diagnostic=args.diagnostic or plan.diagnostic or plan.trace_steps,
                    ).to_dict()
        else:  # pragma: no cover - argparse enforces choices
            raise ConfigError(f"Unknown command: {args.command!r}")
    except (ConfigError, TypeError, ValueError, PermissionError, FileNotFoundError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        try:
            active_writer.write_json(args.json_out, result)
        except (OSError, ValueError) as exc:
            print(f"could not write JSON report: {exc}", file=sys.stderr)
            return 2

    if args.print_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(active_writer.render_summary(result))
    return int(result["exit_code"])


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(argv)


# Re-export nullcontext only if imported downstream; keep module surface lean.
__all__ = ["ConfigError", "build_parser", "main", "run_cli"]
