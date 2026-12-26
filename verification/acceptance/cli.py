"""Single composition root and CLI entry point for verification.acceptance."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .adapters import JsonlReportReader, TextJsonPresenter
from .compare import compare_cohorts
from .domain.models import AcceptanceOptions
from .domain.ports import ReportReader, ReportWriter
from .evaluate import evaluate_cohort


class ConfigError(ValueError):
    """Invalid CLI arguments."""


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-output-tokens",
        type=int,
        default=64,
        metavar="N",
        help="reject measured samples with fewer than N committed output tokens (default: 64)",
    )
    parser.add_argument(
        "--min-cold-input-tokens",
        type=int,
        default=256,
        metavar="N",
        help="reject cold-prefix samples with fewer than N prompt tokens (default: 256)",
    )
    parser.add_argument(
        "--min-repeats",
        type=int,
        default=10,
        metavar="N",
        help="minimum valid measured repeats per (case, input) bucket (default: 10)",
    )
    parser.add_argument(
        "--min-warmup",
        type=int,
        default=3,
        metavar="N",
        help="recommended minimum warmup samples (default: 3)",
    )
    parser.add_argument(
        "--require-warmup",
        action="store_true",
        help="mark verdict incomplete if warmup count < --min-warmup",
    )
    parser.add_argument(
        "--min-prefill-tps",
        type=float,
        default=None,
        metavar="FLOAT",
        help="optional cold-prefix gate on balanced mean AND total tokens/s (never peak/replay)",
    )
    parser.add_argument(
        "--min-decode-tps",
        type=float,
        default=None,
        metavar="FLOAT",
        help="optional single-request decode gate on balanced mean AND total tokens/s (never peak/concurrent)",
    )
    parser.add_argument(
        "--target-input-length",
        type=int,
        default=None,
        metavar="N",
        help="restrict performance gate evaluation to this exact input token length (e.g., 16384)",
    )
    parser.add_argument(
        "--allow-eos-mix",
        action="store_true",
        help="downgrade mixing finish='length' and finish='stop' in one bucket from rejection to limitation",
    )
    parser.add_argument(
        "--strict-cold-plan",
        action="store_true",
        help="reject any cold-prefix cohort whose plan.prefix_mib > 0",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="reject diagnostic configurations and traces, as in the Windows speed target",
    )
    parser.add_argument(
        "--check-determinism",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify bit-identical output_sha256/finish for matching inputs (default: on)",
    )
    parser.add_argument(
        "--max-record-bytes",
        type=int,
        default=64 * 1024 * 1024,
        metavar="N",
        help="bounded maximum JSONL line size in bytes (default: 64 MiB)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="write full machine-readable JSON report to FILE",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print JSON report to stdout instead of the human summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.acceptance",
        description=(
            "Offline acceptance verifier for MoE-Turbo JSONL reports. "
            "Strictly separates cold-prefix, single-request decode (repeat mean & total tok/s), "
            "peak, replay, and concurrency while rejecting invalid merges, short samples, "
            "stealth cache hits, failures, and ignored records."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser(
        "evaluate",
        help="evaluate one or more same-hardware, same-model, same-policy JSONL reports",
    )
    ev.add_argument("reports", nargs="+", type=Path, help="JSONL report file(s) in one cohort")
    _add_shared_options(ev)

    cmp_p = sub.add_parser(
        "compare",
        help="compare same-hardware, same-model baseline vs candidate cohorts with hash parity",
    )
    cmp_p.add_argument(
        "--baseline",
        action="append",
        required=True,
        type=Path,
        metavar="FILE",
        help="baseline JSONL report file (repeatable for multi-file same-policy cohort)",
    )
    cmp_p.add_argument(
        "--candidate",
        action="append",
        required=True,
        type=Path,
        metavar="FILE",
        help="candidate JSONL report file (repeatable for multi-file same-policy cohort)",
    )
    _add_shared_options(cmp_p)
    return parser


def _options_from_args(args: argparse.Namespace) -> AcceptanceOptions:
    opts = AcceptanceOptions(
        min_output_tokens=args.min_output_tokens,
        min_cold_input_tokens=args.min_cold_input_tokens,
        min_repeats=args.min_repeats,
        min_warmup=args.min_warmup,
        require_warmup=args.require_warmup,
        min_prefill_tps=args.min_prefill_tps,
        min_decode_tps=args.min_decode_tps,
        target_input_length=args.target_input_length,
        allow_eos_mix=args.allow_eos_mix,
        strict_cold_plan=args.strict_cold_plan,
        production_only=args.production_only,
        check_determinism=args.check_determinism,
        max_record_bytes=args.max_record_bytes,
    )
    opts.validate()
    return opts


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    reader: ReportReader | None = None,
    writer: ReportWriter | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Single composition root injects concrete adapters when not overridden by tests.
    active_reader = reader or JsonlReportReader()
    active_writer = writer or TextJsonPresenter()

    try:
        options = _options_from_args(args)
        if args.command == "evaluate":
            result = evaluate_cohort(args.reports, active_reader, options).report.to_dict()
        elif args.command == "compare":
            result = compare_cohorts(
                args.baseline, args.candidate, active_reader, options
            ).to_dict()
        else:  # pragma: no cover - argparse enforces choices
            raise ConfigError(f"Unknown command {args.command!r}")
    except (ConfigError, ValueError) as exc:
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
