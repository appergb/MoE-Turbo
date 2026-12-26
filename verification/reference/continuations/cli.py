"""Command-line entry point for multi-position teacher-forcing continuation verification."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verification.reference.cli import (
    COMPARISON_KINDS,
    ConfigError,
    parse_comparisons,
    parse_variants,
)
from verification.reference.logits import LogitThresholds
from verification.reference.streams import DEFAULT_MAX_RECORD_BYTES

from .capture.service import CaptureService
from .cases.definitions import verify_reference_correctness
from .cases.service import DEFAULT_SUITE_PATH, materialize_cases
from .composition import SUPPORTED_CAPTURE_VARIANTS, ContinuationsCompositionRoot
from .domain.models import SUITE_ID, ContinuationThresholds
from .domain.verifier import run_continuation_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.reference.continuations",
        description=(
            "Multi-position teacher-forcing continuation suite preparation, capture, and "
            "offline full-vocabulary comparison (KL, Top-1, RMSE, next-token NLL delta, "
            "worst positions, provenance, and incomparability warnings)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    verify_cmd = sub.add_parser(
        "verify-suite",
        help="verify frozen continuation suite digests, reference correctness, and Qwen4Codec parity",
    )
    verify_cmd.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    verify_cmd.add_argument("--root", type=Path, default=None)
    verify_cmd.add_argument(
        "--offline",
        action="store_true",
        help="validate suite.json integrity and correctness only, without loading .runtime/model/encoder",
    )
    verify_cmd.add_argument("--print-json", action="store_true")

    prep_cmd = sub.add_parser(
        "prepare",
        help="verify frozen suite against Qwen4Codec and materialize .ids/inputs.jsonl/expected.txt",
    )
    prep_cmd.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    prep_cmd.add_argument("--root", type=Path, default=None)
    prep_cmd.add_argument(
        "--out",
        type=Path,
        default=Path(".runtime/reference/continuations/cases"),
    )
    prep_cmd.add_argument(
        "--offline",
        action="store_true",
        help="materialize directly from frozen suite.json without re-rendering via Qwen4Codec",
    )

    cap_cmd = sub.add_parser(
        "capture",
        help="capture multi-position raw float32 logits for one variant with full provenance",
    )
    cap_cmd.add_argument("variant", choices=SUPPORTED_CAPTURE_VARIANTS)
    cap_cmd.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    cap_cmd.add_argument("--root", type=Path, default=None)
    cap_cmd.add_argument("--reference-root", type=Path, default=None)
    cap_cmd.add_argument(
        "--quantization", choices=("ud-q4-k-xl", "q4-k-pure"), default="ud-q4-k-xl"
    )
    cap_cmd.add_argument("--kv", choices=("fp16", "q8_0", "k8v4"), default="q8_0")
    cap_cmd.add_argument("--exe", type=Path, default=None)
    cap_cmd.add_argument("--chunk-size", type=int, default=128)
    cap_cmd.add_argument("--threads", type=int, default=8)
    cap_cmd.add_argument(
        "--resident",
        type=int,
        help="Freeze and verify the exact GPU expert count for candidate captures",
    )
    cap_cmd.add_argument("--cases-dir", type=Path, default=None)
    cap_cmd.add_argument("--only", nargs="+", default=None)
    cap_cmd.add_argument("--resume", action="store_true")
    cap_cmd.add_argument("--overwrite", action="store_true")
    cap_cmd.add_argument("--continue-on-error", action="store_true")
    cap_cmd.add_argument("--verify-codec", action="store_true")
    cap_cmd.add_argument("--out", type=Path, default=None)

    cmp_cmd = sub.add_parser(
        "compare",
        help="stream-compare multi-position raw directories or verification.reference JSONL captures",
    )
    cmp_cmd.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named capture directory (manifest.json + logits/*.f32) or JSONL file",
    )
    cmp_cmd.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="KIND:REFERENCE:CANDIDATE",
        help=f"comparison; KIND is one of {', '.join(COMPARISON_KINDS)}",
    )
    cmp_cmd.add_argument(
        "--suite",
        type=Path,
        default=None,
        help=(
            "explicit frozen suite.json to cross-verify positions/hashes/targets; "
            "auto-enabled if all variants declare the built-in suite_id"
        ),
    )
    cmp_cmd.add_argument(
        "--no-suite-check",
        action="store_true",
        help="disable automatic cross-check against the built-in frozen suite.json",
    )
    cmp_cmd.add_argument("--only", nargs="+", default=None)
    cmp_cmd.add_argument("--expected", type=Path, default=None)
    cmp_cmd.add_argument("--max-kl", type=float, default=0.0)
    cmp_cmd.add_argument("--max-mean-kl", type=float, default=0.0)
    cmp_cmd.add_argument("--min-top1-agreement", type=float, default=1.0)
    cmp_cmd.add_argument("--max-logprob-diff", type=float, default=0.0)
    cmp_cmd.add_argument("--max-rmse", type=float, default=None)
    cmp_cmd.add_argument("--max-mean-delta-nll", type=float, default=None)
    cmp_cmd.add_argument("--max-abs-delta-nll", type=float, default=None)
    cmp_cmd.add_argument(
        "--strict-comparability",
        action="store_true",
        help="fail verdict if any severity=error incomparability warning is present",
    )
    cmp_cmd.add_argument("--max-record-bytes", type=int, default=DEFAULT_MAX_RECORD_BYTES)
    cmp_cmd.add_argument("--issue-limit", type=int, default=50)
    cmp_cmd.add_argument("--json-out", type=Path, default=None)
    cmp_cmd.add_argument("--print-json", action="store_true")
    return parser


def _run_verify_suite(args: argparse.Namespace) -> int:
    root = ContinuationsCompositionRoot(args.root)
    verify_reference_correctness()
    suite = root.load_suite(args.suite, verify_codec=not args.offline)
    summary: dict[str, Any] = {
        "command": "continuations.verify-suite",
        "verdict": "pass",
        "suite_id": suite.suite_id,
        "suite_sha256": suite.suite_sha256,
        "codec_verified": not args.offline,
        "vocab_size": suite.vocab_size,
        "vocab_sha256": suite.vocab_sha256,
        "total_scored_positions": sum(c.eval_count for c in suite.cases),
        "cases": [
            {
                "sample_id": c.sample_id,
                "domain": c.domain,
                "eval_from": c.eval_from,
                "eval_count": c.eval_count,
                "input_len": len(c.input_ids),
                "expected_raw_bytes": c.expected_raw_bytes(),
                "input_sha256": c.input_sha256,
            }
            for c in suite.cases
        ],
    }
    if args.print_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"verified suite={suite.suite_id} sha256={suite.suite_sha256[:12]} "
            f"cases={len(suite.cases)} total_positions={summary['total_scored_positions']} "
            f"codec_verified={summary['codec_verified']}"
        )
    return 0


def _run_prepare(args: argparse.Namespace) -> int:
    root = ContinuationsCompositionRoot(args.root)
    verify_reference_correctness()
    suite = root.load_suite(args.suite, verify_codec=not args.offline)
    written = materialize_cases(suite, args.out)
    print(
        f"materialized {len(suite.cases)} cases ({sum(c.eval_count for c in suite.cases)} "
        f"scored positions) into {written.parent}"
    )
    return 0


def _run_capture(args: argparse.Namespace) -> int:
    root = ContinuationsCompositionRoot(args.root, reference_root=args.reference_root)
    suite = root.load_suite(args.suite, verify_codec=args.verify_codec)
    out_dir = args.out or (root.reference_root / "continuations" / args.variant)
    backend = root.build_backend(
        args.variant,
        suite,
        quantization=args.quantization,
        kv=args.kv,
        exe=args.exe,
        chunk_size=args.chunk_size,
        threads=args.threads,
        resident=args.resident,
        cases_dir=args.cases_dir,
    )
    service = CaptureService(suite)
    result = service.run(
        backend,
        out_dir,
        only=args.only,
        resume=args.resume,
        overwrite=args.overwrite,
        continue_on_error=args.continue_on_error,
        on_progress=lambda msg: print(msg, flush=True),
    )
    return 1 if result["errors"] else 0


def _run_compare(args: argparse.Namespace) -> int:
    if args.max_record_bytes <= 0:
        raise ConfigError("--max-record-bytes must be positive")
    if args.issue_limit <= 0:
        raise ConfigError("--issue-limit must be positive")
    variant_paths = parse_variants(args.variant)
    comparisons = parse_comparisons(args.compare, variant_paths)
    thresholds = ContinuationThresholds(
        logits=LogitThresholds(
            max_kl=args.max_kl,
            max_mean_kl=args.max_mean_kl,
            min_top1_agreement=args.min_top1_agreement,
            max_abs_logprob_diff=args.max_logprob_diff,
        ),
        max_rmse=args.max_rmse,
        max_mean_delta_nll=args.max_mean_delta_nll,
        max_abs_delta_nll=args.max_abs_delta_nll,
        strict_comparability=args.strict_comparability,
    )
    thresholds.validate()

    root = ContinuationsCompositionRoot()
    sources = {
        name: root.open_source(name, path, max_record_bytes=args.max_record_bytes)
        for name, path in variant_paths.items()
    }

    suite = None
    if args.suite is not None:
        suite = root.load_suite(args.suite, verify_codec=False)
    elif not args.no_suite_check:
        provs = [src.provenance() for src in sources.values()]
        if any(p is not None and p.suite_id == SUITE_ID for p in provs):
            suite = root.load_suite(DEFAULT_SUITE_PATH, verify_codec=False)

    report = run_continuation_comparison(
        sources,
        comparisons,
        thresholds=thresholds,
        suite=suite,
        only_samples=args.only,
        expected_path=args.expected,
        max_record_bytes=args.max_record_bytes,
        issue_limit=args.issue_limit,
    )
    presenter = root.presenter()
    if args.json_out is not None:
        presenter.write_json(args.json_out, report)
    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(presenter.format_summary(report))
    return int(report["exit_code"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-suite":
            return _run_verify_suite(args)
        if args.command == "prepare":
            return _run_prepare(args)
        if args.command == "capture":
            return _run_capture(args)
        if args.command == "compare":
            return _run_compare(args)
        raise ConfigError(f"unknown command {args.command!r}")
    except (ConfigError, ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
