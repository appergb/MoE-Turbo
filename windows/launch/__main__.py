from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from inference.placement.features import DRAFTERS, EXPERIMENTS, WINDOW_POLICIES
from inference.placement.laptop import compatible_text_settings
from inference.placement.plan import Plan, recommend
from inference.placement.settings import NAMES, checked, configure
from models.qwen4_35b_a3b.assets import MODEL_ID
from verification.workloads.run import TASKS, summarize
from verification.workloads.session import run_suite
from windows.launch.composition import Application
from windows.launch.measurement import workload
from windows.machine.measure import environment


def select_plan(args, host, *, native_storage: bool = False) -> Plan:
    options = checked(json.loads(args.plan.read_text("utf-8-sig"))) if args.plan else {}
    overrides = {k: v for k, v in vars(args).items() if k in NAMES and v is not None}
    context = args.context or options.get("context", 32768)
    plan = recommend(
        host,
        context,
        args.concurrency or options.get("concurrency", 1),
        args.backend or options.get("backend"),
        native_storage=native_storage,
        laptop_text=(
            getattr(args, "laptop_text", False)
            and (args.command == "bench" or (args.command == "check-api" and not args.images))
            and compatible_text_settings({**options, **overrides})
        ),
    )
    if args.profile == "baseline":
        plan = Plan(
            context=context,
            draft="off",
            window=1,
            strategy="baseline",
            prefill_pipeline=False,
            expert_swaps=0,
        )
    return configure(plan, options, overrides)


def benchmark(app: Application, options) -> int:
    host = app.machine()
    plan = select_plan(options, host, native_storage=app.native_storage)
    if options.prefix_mib is None and not options.plan and not options.replay:
        plan = replace(plan, prefix_mib=0)
    codec = app.codec()
    label = options.name or time.strftime("bench-%Y%m%d-%H%M%S")
    if not label or not all(c.isalnum() or c in "_-" for c in label):
        raise ValueError("Invalid run name")
    report = app.reports / f"{label}.jsonl"
    if options.acceptance and report.with_suffix(".speed.json").exists():
        raise FileExistsError(report.with_suffix(".speed.json"))
    if options.acceptance and app.instrumentation(plan):
        raise ValueError(
            "Use a production build without experimental instrumentation for --acceptance"
        )
    if options.limit < 1 or options.repeat < 1 or options.warmup < 0:
        raise ValueError("Invalid measurement count")
    structured = "recall-object" in options.tasks
    if structured and options.tasks != ["recall-object"]:
        raise ValueError("Measure structured recall separately from free generation")
    with report.open("x", encoding="utf-8") as handle:

        def record(item: dict) -> None:
            line = json.dumps(item, ensure_ascii=False, allow_nan=False)
            print(line, file=handle, flush=True)
            if item["phase"] not in ("trace", "tokens"):
                print(line, flush=True)

        record(
            {
                "phase": "config",
                "model": MODEL_ID,
                "hardware": asdict(host),
                "environment": environment(host, app.root),
                "plan": asdict(plan),
                "binary": app.executable_digest(plan),
                "instrumentation": app.instrumentation(plan),
                "effort": options.effort,
                "seed": options.seed,
                "sampling": {"temperature": 0, "seed": options.seed},
                "workload": {
                    "version": 1,
                    **({"structured_recall": True} if structured else {}),
                    "tasks": options.tasks,
                    "lengths": options.lengths,
                    "limit": options.limit,
                    "warmup": options.warmup,
                    "repeat": options.repeat,
                    "replay": options.replay,
                },
                **app.asset_digests(plan),
            }
        )
        try:
            app.verify(*plan.assets)
            start = time.perf_counter()
            with closing(app.executor(plan, label)) as worker:
                record(
                    {
                        "phase": "ready",
                        "elapsed_s": time.perf_counter() - start,
                        "capacity": worker.capacity,
                        "slots": worker.slots,
                    }
                )
                if plan.context >= 131072 and plan.concurrency == 1:

                    def report_progress(processed, total, ms):
                        record(
                            {
                                "phase": "progress",
                                "processed": processed,
                                "total": total,
                                "elapsed_ms": ms,
                            }
                        )

                    worker.progress = report_progress
                runs = run_suite(
                    worker,
                    codec,
                    options,
                    record,
                    plan.diagnostic or plan.trace_steps,
                    formats=app.formats(codec) if structured else None,
                )
        except Exception as exc:
            record({"phase": "failure", "error": str(exc), "type": type(exc).__name__})
            raise
        for case, size in sorted({(s["case"], s["input"]) for s in runs}):
            record(
                {
                    "phase": "summary",
                    "case": case,
                    "input": size,
                    **summarize([s for s in runs if s["case"] == case and s["input"] == size]),
                }
            )
    return app.assess_speed(report) if options.acceptance else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="MoE Turbo")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--exe", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    from windows.maintenance.operator import ACTIONS, command

    commands.add_parser("manage").add_argument("action", choices=ACTIONS)
    commands.add_parser("calibrate", help="Build missing tools and measure RAM and GPU transfers while idle")
    commands.add_parser("probe", help="Report Windows, CPU, memory and GPU")
    commands.add_parser("verify", help="Rehash the pinned model and vision assets")
    runtime = argparse.ArgumentParser(add_help=False)
    runtime.add_argument("--name")
    runtime.add_argument("--profile", choices=("auto", "baseline"), default="auto")
    runtime.add_argument("--plan", type=Path)
    runtime.add_argument("--backend", choices=("poly", "llama-cpu", "llama-cuda", "llama-vulkan"))
    runtime.add_argument("--moe-cache-mib", type=int)
    runtime.add_argument("--aggregate-tokens", type=int)
    runtime.add_argument("--aggregate-stages", type=int)
    runtime.add_argument("--chain-threshold", type=float)
    runtime.add_argument("--bulk-pin-mib", type=int)
    runtime.add_argument("--cold-kernel", choices=("upstream", "all", "single", "multi"))
    runtime.add_argument("--cold-prefetch", type=int)
    runtime.add_argument("--cold-gate-rows", type=int)
    runtime.add_argument("--cold-down-rows", type=int)
    runtime.add_argument("--experiments", nargs="+", choices=EXPERIMENTS)
    runtime.add_argument("--draft-quant", choices=("auto", "q4_0", "q8_0", "bf16"))
    runtime.add_argument("--ple-cache-rows", type=int)
    runtime.add_argument("--quantization", choices=("ud-q4-k-xl", "q4-k-pure"))
    runtime.add_argument("--drafter", choices=DRAFTERS)
    runtime.add_argument("--prefill-kick-ms", type=int)
    runtime.add_argument("--staged-tiles", type=int, nargs="+")
    runtime.add_argument("--threads", type=int)
    runtime.add_argument("--worker-tail", type=int)
    runtime.add_argument("--worker-spin-us", type=int)
    runtime.add_argument("--draft", choices=("off", "mtp", "dflash2"))
    runtime.add_argument(
        "--strategy", choices=("baseline", "doorbell", "tiles", "forecast", "demand", "predict")
    )
    runtime.add_argument("--window", type=int)
    runtime.add_argument("--window-policy", choices=WINDOW_POLICIES)
    runtime.add_argument("--window-slope", type=float)
    runtime.add_argument("--resident", type=int)
    runtime.add_argument("--draft-cut")
    runtime.add_argument("--draft-lookup", type=int)
    runtime.add_argument("--draft-vocabulary", choices=("full", "en-cjk", "en", "dynamic"))
    runtime.add_argument("--concurrency", type=int)
    runtime.add_argument("--context", type=int)
    runtime.add_argument("--kv-blocks", type=int)
    runtime.add_argument("--kv-ahead", type=int)
    runtime.add_argument("--kv-warm-mib", type=int)
    runtime.add_argument("--kv-prefill-mib", type=int)
    runtime.add_argument("--ple-warm-mib", type=int)
    runtime.add_argument("--kv-read-rows", type=int)
    runtime.add_argument("--kv-io-hints", type=int)
    runtime.add_argument("--kv-io-span", type=int)
    runtime.add_argument("--kv-reuse-mib", type=int)
    runtime.add_argument("--kv-stage-above", type=int)
    runtime.add_argument("--prompt-batch", type=int)
    runtime.add_argument("--prefix-mib", type=int)
    runtime.add_argument("--pin-mib", type=int)
    runtime.add_argument("--expert-swaps", type=int)
    runtime.add_argument("--expert-half-life", type=int)
    runtime.add_argument(
        "--expert-placement", choices=("per-byte", "frequency", "balanced", "transfer")
    )
    runtime.add_argument("--trades-per-round", type=int)
    runtime.add_argument("--duplicate-discount", type=int)
    runtime.add_argument("--q8-gemv-max", type=int)
    runtime.add_argument("--reserve-mib", type=int)
    runtime.add_argument("--host-floor-mib", type=int)
    runtime.add_argument("--kv", choices=("fp16", "q8_0", "k8v4"))
    for flag in (
        "prefill-pipeline",
        "vram-pool",
        "kv-whole",
        "chunked-kv",
        "kv-forecast",
        "exact-sampling",
        "fixed-costs",
        "force-window",
        "ple-direct",
        "pin-workers",
        "diagnostic",
        "draft-screen",
        "compact-index",
        "bell-thread",
        "bell-prearm",
        "lend-stage",
        "full-graph",
        "cold-vnni",
        "coalesce-staging",
        "ple-prefetch",
        "spin-backoff",
        "read-ahead",
        "trace-steps",
        "trace-experts",
        "big-pool",
        "demote-reclaim",
    ):
        runtime.add_argument("--" + flag, action=argparse.BooleanOptionalAction)
    serve = commands.add_parser("serve", parents=[runtime])
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--monitor-host", default="0.0.0.0")
    serve.add_argument("--monitor-port", type=int, default=8090)
    serve.add_argument("--monitor-network", action="append")
    serve.add_argument("--openai-port", type=int, default=8091)
    serve.add_argument("--anthropic-port", type=int, default=8092)
    serve.add_argument("--gemini-port", type=int, default=8093)
    live = commands.add_parser("check-api", parents=[runtime])
    live.add_argument("--images", action=argparse.BooleanOptionalAction, default=True)
    live.add_argument("--prefix-turns", type=int, default=0, choices=range(33))
    commands.add_parser(
        "fill", parents=[runtime], help="Check an entire cold input window without generation"
    )
    bench = commands.add_parser("bench", parents=[runtime])
    for command_parser in (bench, live):
        command_parser.add_argument(
            "--laptop-text",
            action="store_true",
            help="Try the RTX 4070 Laptop text profile when eligible (check-api requires --no-images)",
        )
    bench.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["code"])
    bench.add_argument(
        "--acceptance",
        action="store_true",
        help="Run the 16K cold single-request workload and evaluate both throughput thresholds",
    )
    bench.add_argument("--lengths", type=int, nargs="+")
    bench.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="off")
    bench.add_argument("--repeat", type=int)
    bench.add_argument("--warmup", type=int)
    bench.add_argument("--limit", type=int)
    bench.add_argument("--replay", action="store_true")
    bench.add_argument("--save-ids", action="store_true")
    bench.add_argument("--show", type=int, default=0)
    bench.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    app = Application(args.root, args.exe)
    if getattr(args, "laptop_text", False) and args.plan is None:
        installed = app.root / ".runtime/plan.json"
        if installed.is_file():
            args.plan = installed
    if args.command == "manage":
        print(json.dumps(command(app.root, args.action), ensure_ascii=False))
    elif args.command == "probe":
        print(json.dumps(asdict(app.machine()), ensure_ascii=False))
    elif args.command == "calibrate":
        print(json.dumps(app.calibrate(), ensure_ascii=False))
    elif args.command == "verify":
        app.verify("encoder", "weights", "vision", force=True)
        print("Verified official encoding, Heretic-v3 UD-Q4_K_XL and vision projection")
    elif args.command == "check-api":
        from verification.provider.live import run

        label = args.name or time.strftime("api-%Y%m%d-%H%M%S")
        if not label or not all(c.isalnum() or c in "_-" for c in label):
            raise ValueError("Invalid run name")
        plan = select_plan(args, app.machine(), native_storage=app.native_storage)
        with app.measurement():
            return run(app, plan, label, args.images, args.prefix_turns)
    elif args.command == "serve":
        host = app.machine()
        app.serve(args, host, select_plan(args, host, native_storage=app.native_storage))
    elif args.command == "fill":
        from verification.workloads.boundary import run_boundary

        label = args.name or time.strftime("window-%Y%m%d-%H%M%S")
        if not all(c.isalnum() or c in "_-" for c in label):
            raise ValueError("Invalid run name")
        if args.context is None and not args.plan:
            args.context = 1048576
        plan = select_plan(args, app.machine(), native_storage=app.native_storage)
        if args.prefix_mib is None and not args.plan:
            plan = replace(plan, prefix_mib=0)
        with app.measurement():
            return run_boundary(app, plan, label)
    elif args.command == "bench":
        with app.measurement():
            return benchmark(app, workload(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
