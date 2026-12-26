"""Compare bounded per-layer linear vs tree capture JSONL streams at identical (run, pos, prefix_hash, token).

Distinguishes three fail-closed verdicts:
  - PASS (exit 0): Complete proof over all committed positions with exact 0..expected_layers-1 & pick parity.
  - DIVERGENCE (exit 1): First measured divergence on a known common prefix (routing vs numeric vs prefix).
  - INCONCLUSIVE (exit 2): Cannot prove due to empty, unsynced, skewed, malformed, missing, gap, or ambiguous input.

Usage:
    python -m inference.speculation.divergence.compare linear.jsonl tree.jsonl
        [--all-nodes] [--require-tree] [--expected-layers 40] [--allow-dense-layers]
        [--pos-min N] [--pos-max N] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from inference.speculation.divergence.layer_checks import (
    DEFAULT_EXPECTED_LAYERS,
    compare_node_pair,
    pair_meta,
)
from inference.speculation.divergence.stream_checks import (
    index_streams,
    load_jsonl,
    scan_speculative,
    validate_stream,
)

_ROUTING_KINDS = frozenset({"qsa_sel_routing", "moe_route_ids"})


def _category_for(verdict: str, kind: str) -> str:
    if verdict == "PASS":
        return "none"
    if verdict == "INCONCLUSIVE":
        return "inconclusive"
    return (
        "prefix"
        if kind == "prefix_mismatch"
        else ("routing" if kind in _ROUTING_KINDS else "numeric")
    )


@dataclass(frozen=True)
class CompareSummary:
    verdict: str  # "PASS" | "DIVERGENCE" | "INCONCLUSIVE"
    found: bool  # True iff verdict == "DIVERGENCE"
    kind: str
    category: str  # "none" | "routing" | "numeric" | "prefix" | "inconclusive"
    run: int = -1
    logical_pos: int = -1
    prefix_hash: str = ""
    layer: int = -1
    is_gdn: bool = False
    linear_win_n: int = 0
    tree_win_n: int = 0
    linear_row: int = -1
    tree_row: int = -1
    tree_branched: bool = False
    main_path_pair: bool = False
    upstream_ffn_in_equal: bool = False
    route_id_mismatches: int = 0
    linear_ids: list[int] = field(default_factory=list)
    tree_ids: list[int] = field(default_factory=list)
    delta_l2: float = 0.0
    delta_sum: float = 0.0
    delta_abs_max: float = 0.0
    linear_argmax: int = -1
    tree_argmax: int = -1
    linear_top1_logit_bits: str = ""
    tree_top1_logit_bits: str = ""
    comparable_positions: int = 0
    exact_positions: int = 0
    tree_branched_positions: int = 0
    prefix_mismatched_positions: int = 0
    missing_linear_positions: int = 0
    missing_tree_positions: int = 0
    unsynced_positions: int = 0
    duplicate_conflicts: int = 0
    unpaired_speculative_nodes: int = 0
    detail: str = ""


def _build_summary(verdict: str, kind: str, **kwargs: Any) -> CompareSummary:
    for key in ("linear_ids", "tree_ids"):
        if key in kwargs:
            kwargs[key] = list(kwargs[key])
    return CompareSummary(
        verdict=verdict,
        found=(verdict == "DIVERGENCE"),
        kind=kind,
        category=_category_for(verdict, kind),
        **kwargs,
    )


def _summary_from_event(event: dict[str, Any], **counts: int) -> CompareSummary:
    fields = {k: v for k, v in event.items() if k not in ("verdict", "kind")}
    return _build_summary(str(event["verdict"]), str(event["kind"]), **{**fields, **counts})


def _inc(kind: str, run_id: int, pos: int, detail: str, **extra: Any) -> dict[str, Any]:
    return {
        "verdict": "INCONCLUSIVE",
        "kind": kind,
        "run": run_id,
        "logical_pos": pos,
        "detail": detail,
        **extra,
    }


def _order_of(ev: dict[str, Any]) -> tuple[int, int]:
    return (int(ev.get("run", -1)), int(ev.get("logical_pos", -1)))


def compare_captures(
    linear_records: list[dict[str, Any]],
    tree_records: list[dict[str, Any]],
    *,
    main_path_only: bool = True,
    expected_layers: int = DEFAULT_EXPECTED_LAYERS,
    require_route: bool = True,
    require_tree: bool = False,
    pos_min: int | None = None,
    pos_max: int | None = None,
) -> CompareSummary:
    if expected_layers <= 0:
        return _build_summary(
            "INCONCLUSIVE", "malformed_record", detail="expected_layers must be positive"
        )
    if (
        (pos_min is not None and pos_min < 0)
        or (pos_max is not None and pos_max <= 0)
        or (pos_min is not None and pos_max is not None and pos_min >= pos_max)
    ):
        return _build_summary("INCONCLUSIVE", "empty_capture", detail="invalid position range")

    lin_valid, lin_err = validate_stream(linear_records, "linear")
    if lin_err is not None or lin_valid is None:
        return _summary_from_event(
            lin_err or {"verdict": "INCONCLUSIVE", "kind": "malformed_record"}
        )
    tree_valid, tree_err = validate_stream(tree_records, "tree")
    if tree_err is not None or tree_valid is None:
        return _summary_from_event(
            tree_err or {"verdict": "INCONCLUSIVE", "kind": "malformed_record"}
        )

    idx = index_streams(
        lin_valid, tree_valid, main_path_only=main_path_only, pos_min=pos_min, pos_max=pos_max
    )
    if not idx.lin_committed or not idx.tree_committed:
        side = (
            "linear or tree"
            if (not idx.lin_committed and not idx.tree_committed)
            else ("linear" if not idx.lin_committed else "tree")
        )
        return _build_summary(
            "INCONCLUSIVE", "empty_capture", detail=f"no committed records on {side}"
        )
    if not (idx.lin_runs & idx.tree_runs):
        return _build_summary(
            "INCONCLUSIVE",
            "run_mismatch",
            run=min(idx.lin_runs),
            detail="disjoint run sets between linear and tree",
        )

    counts = {
        "comparable_positions": 0,
        "exact_positions": 0,
        "tree_branched_positions": 0,
        "prefix_mismatched_positions": 0,
        "missing_linear_positions": 0,
        "missing_tree_positions": 0,
        "unsynced_positions": 0,
        "duplicate_conflicts": 0,
        "unpaired_speculative_nodes": 0,
    }
    exact_in_run: dict[int, int] = {}
    branched_in_run: dict[int, int] = {}
    first_event: dict[str, Any] | None = None

    def record_event(ev: dict[str, Any]) -> None:
        nonlocal first_event
        if first_event is None or _order_of(ev) < _order_of(first_event):
            first_event = ev

    for run_id, r_pos0, side in idx.uncommitted_rounds:
        counts[f"missing_{side}_positions"] += 1
        record_event(
            _inc("missing_row", run_id, r_pos0, f"emitted round has no committed rows on {side}")
        )

    for run_id in sorted(idx.obs_by_run):
        obs_positions = sorted(idx.obs_by_run[run_id])
        req_start = pos_min if pos_min is not None else obs_positions[0]
        expected_pos, req_end = (
            req_start,
            (pos_max - 1) if pos_max is not None else obs_positions[-1],
        )

        for pos in obs_positions:
            if pos > expected_pos:
                gap = pos - expected_pos
                counts["missing_linear_positions"] += gap
                counts["missing_tree_positions"] += gap
                record_event(
                    _inc(
                        "missing_row",
                        run_id,
                        expected_pos,
                        "committed position gap (missing on both linear and tree)",
                    )
                )

            lin, tr = idx.lin_committed.get((run_id, pos)), idx.tree_committed.get((run_id, pos))
            if lin is None or tr is None:
                missing_side = "linear" if lin is None else "tree"
                present = tr if lin is None else lin
                assert present is not None
                counts[f"missing_{missing_side}_positions"] += 1
                if not present["prefix_synced"]:
                    counts["unsynced_positions"] += 1
                if require_tree and lin is not None and lin["branched"]:
                    record_event(
                        _inc(
                            "non_linear_reference",
                            run_id,
                            pos,
                            "reference linear capture contains branched row",
                            prefix_hash=lin["prefix_hash"],
                        )
                    )
                else:
                    run_skew = run_id not in (idx.lin_runs if lin is None else idx.tree_runs)
                    other = "tree" if missing_side == "linear" else "linear"
                    detail = (
                        f"{other} run absent from {missing_side}"
                        if run_skew
                        else f"committed position missing on {missing_side}"
                    )
                    record_event(
                        _inc(
                            "run_mismatch" if run_skew else "missing_row",
                            run_id,
                            pos,
                            detail,
                            prefix_hash=present["prefix_hash"],
                        )
                    )
            else:
                meta = pair_meta(lin, tr)
                if require_tree and lin["branched"]:
                    record_event(
                        {
                            **meta,
                            "verdict": "INCONCLUSIVE",
                            "kind": "non_linear_reference",
                            "detail": "reference linear capture contains branched row",
                        }
                    )
                elif not lin["prefix_synced"] or not tr["prefix_synced"]:
                    counts["unsynced_positions"] += 1
                    who = (
                        "both linear and tree"
                        if (not lin["prefix_synced"] and not tr["prefix_synced"])
                        else ("linear" if not lin["prefix_synced"] else "tree")
                    )
                    record_event(
                        {
                            **meta,
                            "verdict": "INCONCLUSIVE",
                            "kind": "unsynced_prefix",
                            "detail": f"prefix_synced=0 on {who}",
                        }
                    )
                elif lin["prefix_hash"] != tr["prefix_hash"]:
                    counts["prefix_mismatched_positions"] += 1
                    has_common = exact_in_run.get(run_id, 0) > 0
                    detail = (
                        "committed prefix forked after verified common prefix"
                        if has_common
                        else "prefix_hash mismatch with no established common prefix"
                    )
                    record_event(
                        {
                            **meta,
                            "verdict": "DIVERGENCE" if has_common else "INCONCLUSIVE",
                            "kind": "prefix_mismatch",
                            "detail": detail,
                        }
                    )
                elif lin["token"] != tr["token"]:
                    counts["prefix_mismatched_positions"] += 1
                    record_event(
                        {
                            **meta,
                            "verdict": "INCONCLUSIVE",
                            "kind": "prefix_mismatch",
                            "detail": "token mismatch despite identical prefix_hash",
                        }
                    )
                else:
                    counts["comparable_positions"] += 1
                    if tr["branched"]:
                        counts["tree_branched_positions"] += 1
                        branched_in_run[run_id] = branched_in_run.get(run_id, 0) + 1
                    diff = compare_node_pair(
                        lin, tr, expected_layers=expected_layers, require_route=require_route
                    )
                    if diff is None:
                        counts["exact_positions"] += 1
                        exact_in_run[run_id] = exact_in_run.get(run_id, 0) + 1
                    else:
                        record_event(diff)
            expected_pos = pos + 1

        if expected_pos <= req_end:
            gap = req_end - expected_pos + 1
            counts["missing_linear_positions"] += gap
            counts["missing_tree_positions"] += gap
            record_event(
                _inc(
                    "missing_row",
                    run_id,
                    expected_pos,
                    "requested range missing trailing positions on both linear and tree",
                )
            )

        if require_tree and branched_in_run.get(run_id, 0) == 0:
            ev = _inc(
                "missing_tree_branch",
                run_id,
                req_start,
                "strict tree mode requires >=1 committed branched comparable row per run",
            )
            if (
                first_event is None
                or _order_of(ev) < _order_of(first_event)
                or (first_event.get("run") == run_id and first_event.get("verdict") == "DIVERGENCE")
            ):
                first_event = ev

    if not main_path_only:
        scan_speculative(
            idx, counts, record_event, expected_layers=expected_layers, require_route=require_route
        )

    if first_event is None:
        if require_tree and (pos_min is None or pos_max is None):
            first_run = min(idx.obs_by_run)
            return _build_summary(
                "INCONCLUSIVE",
                "missing_range",
                run=first_run,
                logical_pos=min(idx.obs_by_run[first_run]),
                detail="strict tree mode requires explicit [pos_min, pos_max) range",
                **counts,
            )
        if (
            counts["comparable_positions"] > 0
            and counts["exact_positions"] == counts["comparable_positions"]
            and counts["missing_linear_positions"] == 0
            and counts["missing_tree_positions"] == 0
            and counts["unsynced_positions"] == 0
            and counts["duplicate_conflicts"] == 0
            and counts["prefix_mismatched_positions"] == 0
        ):
            return _build_summary("PASS", "none", upstream_ffn_in_equal=True, **counts)
        return _build_summary(
            "INCONCLUSIVE",
            "empty_capture",
            detail="no complete comparable committed evidence",
            **counts,
        )
    return _summary_from_event(first_event, **counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare linear vs tree per-layer divergence JSONL captures."
    )
    parser.add_argument("linear_jsonl", type=Path)
    parser.add_argument("tree_jsonl", type=Path)
    parser.add_argument(
        "--all-nodes", action="store_true", help="Include uncommitted speculative nodes."
    )
    parser.add_argument(
        "--expected-layers",
        type=int,
        default=DEFAULT_EXPECTED_LAYERS,
        help="Required 0..N-1 layers (default: 40).",
    )
    parser.add_argument(
        "--allow-dense-layers",
        action="store_true",
        help="Allow symmetric non-MoE layers (unit fixtures only).",
    )
    parser.add_argument(
        "--require-tree",
        action="store_true",
        help="Strict tree mode: linear ref, >=1 branched comparable row/run, explicit --pos-min/--pos-max.",
    )
    parser.add_argument(
        "--pos-min", type=int, default=None, help="Inclusive lower logical_pos bound."
    )
    parser.add_argument(
        "--pos-max", type=int, default=None, help="Exclusive upper logical_pos bound."
    )
    parser.add_argument(
        "--json", dest="json_out", type=Path, default=None, help="Optional JSON report path."
    )
    args = parser.parse_args(argv)

    try:
        linear_records, tree_records = load_jsonl(args.linear_jsonl), load_jsonl(args.tree_jsonl)
    except (OSError, ValueError, TypeError) as exc:
        summary = _build_summary("INCONCLUSIVE", "malformed_record", detail=str(exc))
    else:
        summary = compare_captures(
            linear_records,
            tree_records,
            main_path_only=not args.all_nodes,
            expected_layers=args.expected_layers,
            require_route=not args.allow_dense_layers,
            require_tree=args.require_tree,
            pos_min=args.pos_min,
            pos_max=args.pos_max,
        )

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")

    if summary.verdict == "PASS":
        print(
            f"PASS exact={summary.exact_positions}/{summary.comparable_positions} "
            f"tree_branched={summary.tree_branched_positions} "
            f"unpaired_spec={summary.unpaired_speculative_nodes}"
        )
        return 0
    if summary.verdict == "INCONCLUSIVE":
        print(
            f"INCONCLUSIVE kind={summary.kind} run={summary.run} pos={summary.logical_pos} "
            f"layer={summary.layer} exact={summary.exact_positions}/{summary.comparable_positions} "
            f"tree_branched={summary.tree_branched_positions} "
            f"missing[lin={summary.missing_linear_positions} tree={summary.missing_tree_positions}] "
            f"unsynced={summary.unsynced_positions} dup={summary.duplicate_conflicts} "
            f"prefix_mm={summary.prefix_mismatched_positions} detail={summary.detail}"
        )
        return 2

    layer_tag = (
        f"{summary.layer}({'GDN' if summary.is_gdn else 'QSA'})" if summary.layer >= 0 else "post"
    )
    print(
        f"DIVERGENCE run={summary.run} pos={summary.logical_pos} prefix={summary.prefix_hash} "
        f"layer={layer_tag} kind={summary.kind} category={summary.category} "
        f"win[lin={summary.linear_win_n}:r{summary.linear_row} tree={summary.tree_win_n}:r{summary.tree_row} "
        f"br={int(summary.tree_branched)} main={int(summary.main_path_pair)}] "
        f"ffn_in_eq={int(summary.upstream_ffn_in_equal)} route_mm={summary.route_id_mismatches} "
        f"delta[l2={summary.delta_l2:.3e} sum={summary.delta_sum:.3e} max={summary.delta_abs_max:.3e}] "
        f"pick[lin={summary.linear_argmax}:{summary.linear_top1_logit_bits} "
        f"tree={summary.tree_argmax}:{summary.tree_top1_logit_bits}] "
        f"exact={summary.exact_positions}/{summary.comparable_positions} "
        f"tree_branched={summary.tree_branched_positions} "
        f"missing[lin={summary.missing_linear_positions} tree={summary.missing_tree_positions}] "
        f"prefix_mm={summary.prefix_mismatched_positions}"
    )
    if summary.route_id_mismatches > 0:
        print(f"  linear_ids={summary.linear_ids} tree_ids={summary.tree_ids}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
