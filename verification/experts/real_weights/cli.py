"""Single Python composition root and stdlib CLI for ``verification.experts.real_weights``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from verification.experts.residency.domain.models import CorruptTraceError

from .adapters import (
    JsonManifestStore,
    ReportPresenter,
    ResidencyMthotAdapter,
    SubprocessBenchRunner,
)
from .compare import (
    VALID_PRESETS,
    JsonlParseError,
    MatrixCompareService,
    build_preset_arms,
    load_arms_from_json,
)
from .compare.service import ArmExecutionError
from .domain.models import DEFAULT_SEED, ModelContractSpec
from .domain.ports import (
    BenchProcessPort,
    ManifestStorePort,
    ReportWriterPort,
    TraceReaderPort,
)
from .manifest import ManifestBuildService, SelectionConfig
from .manifest.selector import DEFAULT_PROFILES, DEFAULT_TARGET_ROWS


class ConfigError(ValueError):
    """Raised on invalid CLI arguments."""


def _parse_int_csv(raw: str, flag_name: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ConfigError(f"{flag_name} must be a non-empty comma-separated integer list")
    out: list[int] = []
    for p in parts:
        if not p.isdigit():
            raise ConfigError(f"{flag_name} contains invalid non-negative integer {p!r}")
        out.append(int(p))
    return tuple(out)


def _parse_str_csv(raw: str, flag_name: str) -> tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ConfigError(f"{flag_name} must be a non-empty comma-separated list")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.experts.real_weights",
        description=(
            "Reproducible CPU cold-expert real-weight manifest generator and independent-process "
            "comparison runner (never reads prompt/generated text; enforces byte-for-byte SHA-256 "
            "parity; never claims isolated microbenchmarks are end-to-end model tok/s)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: manifest
    mf = sub.add_parser(
        "manifest",
        help="generate a fixed, privacy-safe idx/multiplicity/job-row manifest from MTHOT logs",
    )
    mf.add_argument(
        "traces",
        nargs="+",
        type=Path,
        help="one or more MTHOT trace files (e.g. routed-code-01.mthot.gz routed-zh-01.mthot.gz)",
    )
    mf.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output path for canonical JSON manifest",
    )
    mf.add_argument(
        "--rows",
        type=str,
        default=",".join(str(r) for r in DEFAULT_TARGET_ROWS),
        help="comma-separated row counts to sample (default: 1,2,4,8)",
    )
    mf.add_argument(
        "--profiles",
        type=str,
        default=",".join(DEFAULT_PROFILES),
        help="comma-separated layer profiles in priority order",
    )
    mf.add_argument(
        "--max-per-row",
        type=int,
        default=3,
        help="maximum distinct (round, layer) cases per (source, rows) (default: 3)",
    )
    mf.add_argument(
        "--min-unique",
        type=int,
        default=2,
        help="minimum unique cold experts per sampled layer (default: 2 for cold-wave eligibility)",
    )
    mf.add_argument(
        "--max-unique-experts",
        type=int,
        default=450,
        help="32 GiB RAM guard on total deduplicated unique experts (default: 450)",
    )
    mf.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"fixed seed for synthetic row assignment & activation seeds (default: {DEFAULT_SEED})",
    )
    mf.add_argument(
        "--max-line-bytes",
        type=int,
        default=16 * 1024 * 1024,
        help="maximum bytes per MTHOT log line (default: 16 MiB)",
    )

    # Subcommand 2: compare
    cmp_p = sub.add_parser(
        "compare",
        help="run independent real_weight_cpu_bench processes and verify byte-for-byte parity",
    )
    cmp_p.add_argument(
        "--bench-bin", type=Path, required=True, help="path to real_weight_cpu_bench"
    )
    cmp_p.add_argument(
        "--model", type=Path, required=True, help="path to any shard of the GGUF model"
    )
    cmp_p.add_argument("--manifest", type=Path, required=True, help="path to manifest JSON")
    arm_src = cmp_p.add_mutually_exclusive_group(required=True)
    arm_src.add_argument(
        "--preset",
        choices=VALID_PRESETS,
        default=None,
        help="built-in screening matrix preset",
    )
    arm_src.add_argument(
        "--matrix-json",
        type=Path,
        default=None,
        help="path to custom JSON file defining comparison arms",
    )
    cmp_p.add_argument(
        "--base-threads",
        type=int,
        default=16,
        help="worker count for non-thread-sweep presets (default: 16)",
    )
    cmp_p.add_argument(
        "--pin-workers",
        type=str,
        default="auto",
        help="worker pinning for preset arms: none | auto | CPU list (default: auto)",
    )
    cmp_p.add_argument(
        "--cache-regime",
        choices=("both", "page_warmed_pool", "short_cache"),
        default="both",
        help="cache regime passed to real_weight_cpu_bench (default: both)",
    )
    cmp_p.add_argument(
        "--iters", type=int, default=15, help="timed iterations per case (default: 15)"
    )
    cmp_p.add_argument(
        "--warmup", type=int, default=3, help="warmup iterations per case (default: 3)"
    )
    cmp_p.add_argument(
        "--llc-flush-mib",
        type=int,
        default=96,
        help="LLC eviction scratch buffer MiB for page_warmed_pool (default: 96)",
    )
    cmp_p.add_argument(
        "--max-pool-mib",
        type=int,
        default=2048,
        help="32 GiB RAM cap on warmed GGUF expert bytes (default: 2048)",
    )
    cmp_p.add_argument(
        "--rows", type=str, default=None, help="optional row filter CSV e.g. 1,2,4,8"
    )
    cmp_p.add_argument("--layers", type=str, default=None, help="optional layer filter CSV")
    cmp_p.add_argument(
        "--reference-arm",
        type=str,
        default=None,
        help="explicit arm_id used as parity & timing reference (default: first arm)",
    )
    cmp_p.add_argument(
        "--jsonl-dir",
        type=Path,
        default=None,
        help="optional directory to save each arm's raw C++ JSONL file",
    )
    cmp_p.add_argument("--json-out", type=Path, default=None, help="write comparison JSON report")
    cmp_p.add_argument("--print-json", action="store_true", help="print JSON report to stdout")
    cmp_p.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
        help="per-arm subprocess timeout in seconds (default: 600)",
    )
    cmp_p.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="extra raw argument forwarded to real_weight_cpu_bench (repeatable)",
    )

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    trace_reader: TraceReaderPort | None = None,
    manifest_store: ManifestStorePort | None = None,
    bench_runner: BenchProcessPort | None = None,
    report_writer: ReportWriterPort | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Single composition root injects concrete adapters unless overridden by tests.
    active_reader = trace_reader or ResidencyMthotAdapter()
    active_store = manifest_store or JsonManifestStore()
    active_runner = bench_runner or SubprocessBenchRunner()
    active_writer = report_writer or ReportPresenter()

    try:
        if args.command == "manifest":
            target_rows = _parse_int_csv(args.rows, "--rows")
            profiles = _parse_str_csv(args.profiles, "--profiles")
            cfg = SelectionConfig(
                target_rows=target_rows,
                profiles=profiles,
                seed=args.seed,
                min_unique_cold=args.min_unique,
                max_cases_per_source_rows=args.max_per_row,
                contract=ModelContractSpec(),
            )
            svc = ManifestBuildService(active_reader, active_store)
            manifest = svc.build_and_write(
                args.traces,
                args.out,
                cfg,
                max_line_bytes=args.max_line_bytes,
                max_unique_experts=args.max_unique_experts,
            )
            print(
                f"Wrote manifest {args.out}: {len(manifest.cases)} cases across "
                f"{len(manifest.sources)} traces, {manifest.unique_layer_expert_count()} "
                f"deduplicated unique experts (seed={manifest.seed}, rows={list(manifest.target_rows)})."
            )
            return 0

        if args.command == "compare":
            if args.preset is not None:
                arms = build_preset_arms(
                    args.preset,
                    base_threads=args.base_threads,
                    pin_workers=args.pin_workers,
                )
            else:
                arms = load_arms_from_json(args.matrix_json)

            extra: list[str] = [
                "--cache-regime",
                args.cache_regime,
                "--iters",
                str(args.iters),
                "--warmup",
                str(args.warmup),
                "--llc-flush-mib",
                str(args.llc_flush_mib),
                "--max-pool-mib",
                str(args.max_pool_mib),
            ]
            if args.rows:
                extra.extend(["--rows", args.rows])
            if args.layers:
                extra.extend(["--layers", args.layers])
            extra.extend(args.extra_arg)

            cmp_svc = MatrixCompareService(active_runner)
            report = cmp_svc.run_matrix(
                arms,
                bench_bin=args.bench_bin,
                model_path=args.model,
                manifest_path=args.manifest,
                extra_args=extra,
                jsonl_dir=args.jsonl_dir,
                reference_arm_id=args.reference_arm,
                timeout_seconds=args.timeout_seconds,
            )

            if args.json_out is not None:
                active_writer.write_json(args.json_out, report.to_dict())

            if args.print_json:
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(active_writer.render_compare_summary(report))

            return 0 if report.all_arms_bitwise_equal else 3

        raise ConfigError(f"unknown command: {args.command!r}")
    except (
        ConfigError,
        CorruptTraceError,
        JsonlParseError,
        ArmExecutionError,
        TypeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(argv)
