"""Single composition root and stdlib CLI for ``verification.experts.residency``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from .adapters import MthotLogReader, TextJsonPresenter
from .domain.models import (
    CorruptTraceError,
    PolicyConfig,
    PredictConfig,
    PredictorKind,
    ReplayConfig,
)
from .domain.policy import (
    CPP_DEFAULT_HALF_LIFE,
    CPP_DEFAULT_TRADES,
    DEFAULT_EXPERT_MIB,
    DEFAULT_TOP_K,
    NUM_LAYERS,
)
from .domain.ports import ReportWriter, TraceReader
from .observe import analyze_observed_file
from .predict import evaluate_prediction_file
from .replay import run_replay_file, run_sweep_file
from .replay.service import VALID_SWEEP_SORT_KEYS


class ConfigError(ValueError):
    """Raised on invalid CLI arguments."""


def _parse_range(raw: str | None) -> tuple[int | None, int | None]:
    if raw is None:
        return None, None
    parts = raw.split(":")
    if len(parts) != 2:
        raise ConfigError(f"--range must have format START:END (e.g. 100:600), got {raw!r}")
    lo_s, hi_s = parts[0].strip(), parts[1].strip()
    lo: int | None = None
    hi: int | None = None
    if lo_s:
        if not lo_s.isdigit():
            raise ConfigError(f"--range start must be a non-negative integer, got {lo_s!r}")
        lo = int(lo_s)
    if hi_s:
        if not hi_s.isdigit():
            raise ConfigError(f"--range end must be a non-negative integer, got {hi_s!r}")
        hi = int(hi_s)
    if lo is not None and hi is not None and lo >= hi:
        raise ConfigError(f"--range start ({lo}) must be < end ({hi})")
    return lo, hi


def _parse_int_csv(raw: str, flag_name: str) -> list[int]:
    items = [part.strip() for part in raw.split(",")]
    if not items or any(not part for part in items):
        raise ConfigError(f"{flag_name} must be a comma-separated list of integers, got {raw!r}")
    out: list[int] = []
    for part in items:
        if not part.isdigit():
            raise ConfigError(f"{flag_name} contains invalid non-negative integer {part!r}")
        out.append(int(part))
    return out


def _parse_predictors_csv(raw: str) -> tuple[PredictorKind, ...]:
    items = [part.strip() for part in raw.split(",")]
    if not items or any(not part for part in items):
        raise ConfigError(f"--predictors must be a non-empty comma-separated list, got {raw!r}")
    valid = {"recency-ewma", "last-round", "frequency", "markov"}
    out: list[PredictorKind] = []
    for item in items:
        if item not in valid:
            raise ConfigError(
                f"unsupported predictor {item!r}; choose from {sorted(valid)}"
            )
        out.append(cast(PredictorKind, item))
    return tuple(out)


def _resolve_budget(args: argparse.Namespace) -> int:
    if args.budget is not None:
        return int(args.budget)
    if args.per_layer_budget is not None:
        return int(args.per_layer_budget) * NUM_LAYERS
    raise ConfigError("either --budget or --per-layer-budget must be specified")


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "log_path",
        type=Path,
        help="path to stderr/engine log containing MTHOT lines (reads ONLY MTHOT payloads)",
    )
    parser.add_argument(
        "--range",
        dest="round_range",
        type=str,
        default=None,
        metavar="START:END",
        help="optional 0-based half-open slice of MTHOT rounds (e.g. 100:600, 100:, :500)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        metavar="N",
        help="leading rounds in selected slice reserved for warmup and excluded from eval (default: 0)",
    )
    parser.add_argument(
        "--expert-mib",
        type=float,
        default=DEFAULT_EXPERT_MIB,
        metavar="FLOAT",
        help=(
            f"assumed uniform expert weight size in MiB for logical byte estimates "
            f"(default: {DEFAULT_EXPERT_MIB})"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="K",
        help=f"assumed routed experts per token per layer for row inference (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--buckets",
        type=int,
        default=4,
        metavar="N",
        help="number of contiguous time-evolution buckets across evaluated rounds (default: 4)",
    )
    parser.add_argument(
        "--max-line-bytes",
        type=int,
        default=16 * 1024 * 1024,
        metavar="BYTES",
        help="maximum raw bytes per input log line (default: 16 MiB)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="write machine-readable JSON report to FILE",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print full JSON report to stdout instead of the human-readable summary",
    )


def _add_budget_options(parser: argparse.ArgumentParser, *, default_scope: str) -> None:
    parser.add_argument(
        "--scope",
        choices=("global", "per-layer"),
        default=default_scope,
        help=(
            f"budget scope: global (single shared pool, n_trade=1) or per-layer "
            f"(equal budget per layer, n_trade=40) (default: {default_scope})"
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--budget",
        type=int,
        default=None,
        metavar="N",
        help="total expert slots across all 40 layers (must be divisible by 40 for per-layer scope)",
    )
    group.add_argument(
        "--per-layer-budget",
        type=int,
        default=None,
        metavar="K",
        help="expert slots per layer (sets total budget = K * 40)",
    )


def _add_replay_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ranker",
        choices=("cpp-async", "cpp-sync"),
        default="cpp-async",
        help=(
            "C++ swap ranker semantics: cpp-async (rank_swaps_fast Phase 1 + Phase 2 once cap 16) "
            "or cpp-sync (legacy STRATA_POLY_ASYNC_SWAP=0 Phase 1 only) (default: cpp-async)"
        ),
    )
    parser.add_argument(
        "--init-mode",
        choices=("empty-fill", "cpp-no-prior", "warmup-observed"),
        default="empty-fill",
        help=(
            "strictly non-peeking initial residency: empty-fill (causal cold fill), "
            "cpp-no-prior (exact engine.cpp zero-prior order), or warmup-observed "
            "(requires --warmup >= 1) (default: empty-fill)"
        ),
    )
    parser.add_argument(
        "--swap-latency",
        choices=("inflight", "immediate"),
        default="inflight",
        help=(
            "swap arrival timing: inflight (Engine::run 1-round delay: victim evicted immediately, "
            "incoming lands after 1 round) or immediate (0-round idealized) (default: inflight)"
        ),
    )
    parser.add_argument(
        "--decay-units",
        choices=("inferred-rows", "round", "fixed"),
        default="inferred-rows",
        help=(
            "written units passed to exp2(-written / half_life): inferred-rows "
            "(total_occ / (40 * top_k)), round (1.0), or fixed (default: inferred-rows)"
        ),
    )
    parser.add_argument(
        "--written-per-round",
        type=float,
        default=None,
        metavar="FLOAT",
        help="explicit written units per round (required only when --decay-units fixed)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.experts.residency",
        description=(
            "Offline expert residency trace analyzer for MoE-Turbo MTHOT logs. "
            "Reads ONLY MTHOT records (never stores prompt text), strictly rejects corrupted or "
            "interleaved records, separates real observed metrics from counterfactual models, "
            "and never claims tok/s inference speeds."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. observe
    obs = sub.add_parser(
        "observe",
        help="analyze real observed residency, cold pressure, logical cost, and temporal drift",
    )
    _add_shared_options(obs)

    # 2. replay
    rep = sub.add_parser(
        "replay",
        help="run strictly causal budgeted counterfactual replay matching C++ history/swap rules",
    )
    _add_shared_options(rep)
    _add_budget_options(rep, default_scope="global")
    _add_replay_model_options(rep)
    rep.add_argument(
        "--half-life",
        type=int,
        default=CPP_DEFAULT_HALF_LIFE,
        metavar="N",
        help=f"MOE_TURBO_HALF decay half-life in written units, 1..4096 (default: {CPP_DEFAULT_HALF_LIFE})",
    )
    rep.add_argument(
        "--duplicate-discount",
        type=int,
        default=0,
        metavar="D",
        help="MOE_TURBO_DUPLICATE_DISCOUNT in 0..100 (default: 0)",
    )
    rep.add_argument(
        "--trades",
        type=int,
        default=CPP_DEFAULT_TRADES,
        metavar="T",
        help=(
            f"MOE_TURBO_TRADES cap per round in 0..64 (0 = static/frozen baseline, "
            f"default: {CPP_DEFAULT_TRADES})"
        ),
    )

    # 3. sweep
    swp = sub.add_parser(
        "sweep",
        help="equal-budget counterfactual grid sweep over half-life, duplicate discount, and trades",
    )
    _add_shared_options(swp)
    _add_budget_options(swp, default_scope="global")
    _add_replay_model_options(swp)
    swp.add_argument(
        "--half-lives",
        type=str,
        default="32,64,128,256,512",
        metavar="CSV",
        help="comma-separated half-life values in 1..4096 (default: 32,64,128,256,512)",
    )
    swp.add_argument(
        "--discounts",
        type=str,
        default="0,50,100",
        metavar="CSV",
        help="comma-separated duplicate-discount values in 0..100 (default: 0,50,100)",
    )
    swp.add_argument(
        "--trades-list",
        type=str,
        default="0,16,32,64",
        metavar="CSV",
        help="comma-separated trades-per-round caps in 0..64 (default: 0,16,32,64)",
    )
    swp.add_argument(
        "--baseline-half-life",
        type=int,
        default=None,
        metavar="N",
        help="optional explicit equal-budget baseline half-life",
    )
    swp.add_argument(
        "--baseline-discount",
        type=int,
        default=None,
        metavar="D",
        help="optional explicit equal-budget baseline duplicate discount",
    )
    swp.add_argument(
        "--baseline-trades",
        type=int,
        default=None,
        metavar="T",
        help="optional explicit equal-budget baseline trades per round",
    )
    swp.add_argument(
        "--sort-by",
        choices=VALID_SWEEP_SORT_KEYS,
        default="weighted-hit-rate",
        help="metric used to rank equal-budget sweep table (default: weighted-hit-rate)",
    )

    # 4. predict
    prd = sub.add_parser(
        "predict",
        help="strictly causal next-round prediction with 100%% on-demand miss repair accounting",
    )
    _add_shared_options(prd)
    _add_budget_options(prd, default_scope="per-layer")
    prd.add_argument(
        "--target",
        choices=("all-used", "cold-prefetch"),
        default="all-used",
        help=(
            "prediction target: all-used (all active experts in round r) or cold-prefetch "
            "(observed cold experts, filtering candidates by causal last-observed residency) "
            "(default: all-used)"
        ),
    )
    prd.add_argument(
        "--predictors",
        type=str,
        default="recency-ewma,last-round,frequency,markov",
        metavar="CSV",
        help="comma-separated predictors (default: recency-ewma,last-round,frequency,markov)",
    )
    prd.add_argument(
        "--half-life",
        type=int,
        default=CPP_DEFAULT_HALF_LIFE,
        metavar="N",
        help=f"decay half-life for recency-ewma and markov (default: {CPP_DEFAULT_HALF_LIFE})",
    )
    prd.add_argument(
        "--duplicate-discount",
        type=int,
        default=0,
        metavar="D",
        help="duplicate discount in 0..100 for recency-ewma and markov (default: 0)",
    )
    prd.add_argument(
        "--decay-units",
        choices=("inferred-rows", "round", "fixed"),
        default="inferred-rows",
        help="written units for exponential decay (default: inferred-rows)",
    )
    prd.add_argument(
        "--written-per-round",
        type=float,
        default=None,
        metavar="FLOAT",
        help="explicit written units per round when --decay-units fixed",
    )

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    reader: TraceReader | None = None,
    writer: ReportWriter | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Single composition root injects concrete I/O adapters unless overridden by tests.
    active_reader = reader or MthotLogReader()
    active_writer = writer or TextJsonPresenter()

    try:
        start, end = _parse_range(args.round_range)
        if args.command == "observe":
            report = analyze_observed_file(
                args.log_path,
                active_reader,
                max_line_bytes=args.max_line_bytes,
                start=start,
                end=end,
                warmup=args.warmup,
                expert_mib=args.expert_mib,
                top_k=args.top_k,
                buckets=args.buckets,
            ).to_dict()
        elif args.command == "replay":
            total_budget = _resolve_budget(args)
            cfg = ReplayConfig(
                scope=args.scope,
                total_budget=total_budget,
                policy=PolicyConfig(
                    half_life=args.half_life,
                    duplicate_discount=args.duplicate_discount,
                    trades_per_round=args.trades,
                    ranker=args.ranker,
                ),
                init_mode=args.init_mode,
                swap_latency=args.swap_latency,
                decay_units=args.decay_units,
                written_per_round=args.written_per_round,
                start=start,
                end=end,
                warmup=args.warmup,
                expert_mib=args.expert_mib,
                top_k=args.top_k,
                buckets=args.buckets,
            )
            report = run_replay_file(
                args.log_path,
                active_reader,
                cfg,
                max_line_bytes=args.max_line_bytes,
            ).to_dict()
        elif args.command == "sweep":
            total_budget = _resolve_budget(args)
            half_lives = _parse_int_csv(args.half_lives, "--half-lives")
            discounts = _parse_int_csv(args.discounts, "--discounts")
            trades_list = _parse_int_csv(args.trades_list, "--trades-list")
            baseline_policy: PolicyConfig | None = None
            if (
                args.baseline_half_life is not None
                or args.baseline_discount is not None
                or args.baseline_trades is not None
            ):
                baseline_policy = PolicyConfig(
                    half_life=(
                        args.baseline_half_life
                        if args.baseline_half_life is not None
                        else CPP_DEFAULT_HALF_LIFE
                    ),
                    duplicate_discount=(
                        args.baseline_discount if args.baseline_discount is not None else 0
                    ),
                    trades_per_round=(
                        args.baseline_trades
                        if args.baseline_trades is not None
                        else CPP_DEFAULT_TRADES
                    ),
                    ranker=args.ranker,
                )
            base_cfg = ReplayConfig(
                scope=args.scope,
                total_budget=total_budget,
                policy=PolicyConfig(ranker=args.ranker),
                init_mode=args.init_mode,
                swap_latency=args.swap_latency,
                decay_units=args.decay_units,
                written_per_round=args.written_per_round,
                start=start,
                end=end,
                warmup=args.warmup,
                expert_mib=args.expert_mib,
                top_k=args.top_k,
                buckets=args.buckets,
            )
            report = run_sweep_file(
                args.log_path,
                active_reader,
                base_cfg,
                half_lives=half_lives,
                discounts=discounts,
                trades_list=trades_list,
                baseline_policy=baseline_policy,
                sort_by=args.sort_by,
                max_line_bytes=args.max_line_bytes,
            ).to_dict()
        elif args.command == "predict":
            total_budget = _resolve_budget(args)
            predictors = _parse_predictors_csv(args.predictors)
            cfg_p = PredictConfig(
                scope=args.scope,
                total_budget=total_budget,
                target=args.target,
                predictors=predictors,
                half_life=args.half_life,
                duplicate_discount=args.duplicate_discount,
                decay_units=args.decay_units,
                written_per_round=args.written_per_round,
                start=start,
                end=end,
                warmup=args.warmup,
                expert_mib=args.expert_mib,
                top_k=args.top_k,
                buckets=args.buckets,
            )
            report = evaluate_prediction_file(
                args.log_path,
                active_reader,
                cfg_p,
                max_line_bytes=args.max_line_bytes,
            ).to_dict()
        else:  # pragma: no cover - argparse enforces choices
            raise ConfigError(f"unknown command: {args.command!r}")
    except (ConfigError, CorruptTraceError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        try:
            active_writer.write_json(args.json_out, report)
        except (OSError, ValueError) as exc:
            print(f"could not write JSON report: {exc}", file=sys.stderr)
            return 2

    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(active_writer.render_summary(report))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(argv)
