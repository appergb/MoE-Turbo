"""Command-line entry point for offline reference-quality verification."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION
from .logits import LogitThresholds, run_logits
from .streams import DEFAULT_MAX_RECORD_BYTES, ComparisonSpec
from .strict import run_states, run_tokens
from .tasks import TaskThresholds, run_tasks

COMPARISON_KINDS = (
    "model_difference",
    "precision_conversion",
    "quantization",
    "engine",
    "combined",
)
_VARIANT_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class ConfigError(ValueError):
    """Invalid CLI configuration."""


def parse_variants(specifications: Sequence[str]) -> dict[str, Path]:
    variants: dict[str, Path] = {}
    for specification in specifications:
        if "=" not in specification:
            raise ConfigError(f"variant must be NAME=PATH, got {specification!r}")
        name, raw_path = specification.split("=", 1)
        name = name.strip()
        if not _VARIANT_NAME.fullmatch(name):
            raise ConfigError(f"invalid variant name {name!r}")
        if not raw_path:
            raise ConfigError(f"variant {name!r} needs a path")
        if name in variants:
            raise ConfigError(f"duplicate variant name {name!r}")
        variants[name] = Path(raw_path)
    if len(variants) < 2:
        raise ConfigError("at least two --variant NAME=PATH entries are required")
    return variants


def parse_comparisons(
    specifications: Sequence[str], variants: dict[str, Path]
) -> list[ComparisonSpec]:
    comparisons: list[ComparisonSpec] = []
    seen: set[tuple[str, str, str]] = set()
    for specification in specifications:
        parts = specification.split(":")
        if len(parts) != 3:
            raise ConfigError(
                f"comparison must be KIND:REFERENCE:CANDIDATE, got {specification!r}"
            )
        kind, reference, candidate = (part.strip() for part in parts)
        if kind not in COMPARISON_KINDS:
            raise ConfigError(
                f"unknown comparison kind {kind!r}; choose from {', '.join(COMPARISON_KINDS)}"
            )
        if reference == candidate:
            raise ConfigError(f"reference and candidate must differ for {specification!r}")
        for role, name in (("reference", reference), ("candidate", candidate)):
            if name not in variants:
                raise ConfigError(f"{role} variant {name!r} is not defined by --variant")
        identity = (kind, reference, candidate)
        if identity in seen:
            raise ConfigError(f"duplicate comparison {specification!r}")
        seen.add(identity)
        comparisons.append(ComparisonSpec(kind, reference, candidate))
    if not comparisons:
        raise ConfigError("at least one --compare KIND:REFERENCE:CANDIDATE is required")
    return comparisons


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named JSONL variant file; repeat for each compared path",
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="KIND:REFERENCE:CANDIDATE",
        help=f"comparison; KIND is one of {', '.join(COMPARISON_KINDS)}",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        default=None,
        metavar="FILE",
        help="sorted expected sample/task IDs; missing IDs prevent a pass",
    )
    parser.add_argument(
        "--max-record-bytes",
        type=int,
        default=DEFAULT_MAX_RECORD_BYTES,
        metavar="N",
        help="bounded maximum JSONL line size in bytes",
    )
    parser.add_argument(
        "--issue-limit",
        type=int,
        default=20,
        metavar="N",
        help="maximum diagnostic examples retained in the report",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="write the full machine-readable JSON report",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print the JSON report to stdout instead of the short summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.reference",
        description=(
            "Offline quality verification against same-input reference samples. "
            "Uses only the Python standard library; missing or uncovered data never passes."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    logits = subparsers.add_parser(
        "logits",
        help="full-vocabulary logits: stable KL(reference||candidate), Top-1 and first divergence",
    )
    _add_common(logits)
    logits.add_argument("--max-kl", type=float, default=0.0, metavar="FLOAT")
    logits.add_argument("--max-mean-kl", type=float, default=0.0, metavar="FLOAT")
    logits.add_argument("--min-top1-agreement", type=float, default=1.0, metavar="FLOAT")
    logits.add_argument("--max-logprob-diff", type=float, default=0.0, metavar="FLOAT")

    tokens = subparsers.add_parser(
        "tokens",
        help="strict temperature-0 greedy token sequences and optional state digests",
    )
    _add_common(tokens)
    tokens.add_argument(
        "--require-states",
        action="store_true",
        help="require states in every paired sample (missing states prevent a pass)",
    )

    states = subparsers.add_parser(
        "states",
        help="strict state digest comparison with optional required state names",
    )
    _add_common(states)
    states.add_argument(
        "--require-state",
        action="append",
        default=[],
        metavar="NAME",
        help="state category that must be present in both variants (repeatable)",
    )

    tasks = subparsers.add_parser(
        "tasks",
        help="domain-stratified paired task-success differences and 95%% upper bounds",
    )
    _add_common(tasks)
    tasks.add_argument(
        "--max-degradation-pp",
        type=float,
        default=1.0,
        metavar="PP",
        help="maximum allowed 95%% upper confidence bound on success-rate degradation",
    )
    return parser


def _validate_common(args: argparse.Namespace) -> None:
    if args.max_record_bytes <= 0:
        raise ConfigError("--max-record-bytes must be positive")
    if args.issue_limit <= 0:
        raise ConfigError("--issue-limit must be positive")


def run_from_args(args: argparse.Namespace) -> dict[str, Any]:
    _validate_common(args)
    variants = parse_variants(args.variant)
    comparisons = parse_comparisons(args.compare, variants)
    if args.command == "logits":
        thresholds = LogitThresholds(
            max_kl=args.max_kl,
            max_mean_kl=args.max_mean_kl,
            min_top1_agreement=args.min_top1_agreement,
            max_abs_logprob_diff=args.max_logprob_diff,
        )
        thresholds.validate()
        report = run_logits(
            variants,
            comparisons,
            thresholds=thresholds,
            expected_path=args.expected,
            max_record_bytes=args.max_record_bytes,
            issue_limit=args.issue_limit,
        )
    elif args.command == "tokens":
        report = run_tokens(
            variants,
            comparisons,
            require_states=args.require_states,
            expected_path=args.expected,
            max_record_bytes=args.max_record_bytes,
            issue_limit=args.issue_limit,
        )
    elif args.command == "states":
        report = run_states(
            variants,
            comparisons,
            required_states=args.require_state,
            expected_path=args.expected,
            max_record_bytes=args.max_record_bytes,
            issue_limit=args.issue_limit,
        )
    elif args.command == "tasks":
        thresholds = TaskThresholds(max_degradation_pp=args.max_degradation_pp)
        thresholds.validate()
        report = run_tasks(
            variants,
            comparisons,
            thresholds=thresholds,
            expected_path=args.expected,
            max_record_bytes=args.max_record_bytes,
            issue_limit=args.issue_limit,
        )
    else:  # pragma: no cover - argparse enforces the subcommand choices
        raise ConfigError(f"unknown command {args.command!r}")
    return {"schema_version": SCHEMA_VERSION, **report}


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def print_summary(report: dict[str, Any]) -> None:
    print(f"command={report['command']} verdict={report['verdict']} exit={report['exit_code']}")
    for comparison in report["comparisons"]:
        head = (
            f"  [{comparison['kind']}] {comparison['reference']} -> "
            f"{comparison['candidate']}: {comparison['verdict']}"
        )
        coverage = comparison["coverage"]
        cov = (
            f"paired={coverage['paired']} missing={coverage['missing']} "
            f"errors={coverage['errors']} uncovered={coverage['uncovered']} "
            f"invalid={coverage['invalid']}"
        )
        if coverage.get("missing_state"):
            cov += f" missing_state={coverage['missing_state']}"
        print(f"{head} ({cov})")
        if report["command"] == "logits":
            print(
                "    top1="
                f"{_rate(comparison['top1_agreement']['rate'])} "
                f"mean_kl={_rate(comparison['kl']['mean'])} "
                f"max_kl={_rate(comparison['kl']['max'])} "
                f"max_abs_logprob_diff={_rate(comparison['max_abs_logprob_diff'])}"
            )
        elif report["command"] == "tokens":
            print(
                f"    token_match_rate={_rate(comparison['token_match_rate'])} "
                f"states_checked={comparison['states_checked']} "
                f"strict_failures={comparison['strict_failure_samples']}"
            )
        elif report["command"] == "states":
            print(
                f"    records={comparison['records_compared']} "
                f"entries={comparison['entries_checked']} "
                f"mismatched_records={comparison['mismatched_records']}"
            )
        elif report["command"] == "tasks":
            for item in [comparison["overall"], *comparison["domains"]]:
                if item is None:
                    continue
                label = item.get("domain", "overall")
                print(
                    f"    {label}: n={item['paired_tasks']} "
                    f"degradation_pp={item['reference_minus_candidate_pp']:.4f} "
                    f"ci95_upper_pp={item['degradation_ci95_upper_pp']:.4f} "
                    f"threshold_pp={item['threshold_pp']} "
                    f"passes={item['passes_threshold']}"
                )
        for failure in comparison["failures"]:
            print(f"    failure: {failure}")
    expected = report["expected"]
    if expected["missing_count"]:
        print(
            f"  expected samples missing: {expected['missing_count']} "
            f"(examples: {expected['missing_examples'][:5]})"
        )
    issues = report["issues"]
    if issues["total"]:
        counts = ", ".join(f"{key}={value}" for key, value in issues["counts"].items())
        print(f"  issues: total={issues['total']} ({counts})")


def _emit(report: dict[str, Any], args: argparse.Namespace) -> int:
    if args.json_out is not None:
        try:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:
            print(f"could not write JSON report: {exc}", file=sys.stderr)
            return 2
    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_summary(report)
    return int(report["exit_code"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_from_args(args)
    except (ConfigError, ValueError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    return _emit(report, args)
