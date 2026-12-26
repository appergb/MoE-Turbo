"""JSONL loading, node header bounds, stream sequence checks, and stream indexing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inference.speculation.divergence.layer_checks import (
    compare_node_pair,
    node_semantics_equal,
    parse_bool_flag,
    parse_int,
    parse_nonempty_str,
    parse_top1_bits,
)

MAX_WINDOW_NODES = 16


@dataclass(frozen=True)
class IndexedStreams:
    lin_committed: dict[tuple[int, int], dict[str, Any]]
    tree_committed: dict[tuple[int, int], dict[str, Any]]
    lin_spec: dict[tuple[int, int, str], list[dict[str, Any]]]
    tree_spec: dict[tuple[int, int, str], list[dict[str, Any]]]
    lin_runs: set[int]
    tree_runs: set[int]
    obs_by_run: dict[int, set[int]]
    uncommitted_rounds: tuple[tuple[int, int, str], ...]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: malformed JSON: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise TypeError(f"{path}:{line_no}: expected JSON object")
            records.append(obj)
    return records


def _parse_record_header(
    rec: Any, side: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(rec, dict):
        return None, {
            "verdict": "INCONCLUSIVE",
            "kind": "malformed_record",
            "detail": f"non-object record on {side}",
        }

    run = parse_int(rec.get("run"))
    round_seq = parse_int(rec.get("round"))
    pos0 = parse_int(rec.get("pos0"))
    win_n = parse_int(rec.get("win_n"))
    win_row = parse_int(rec.get("win_row"))
    pos = parse_int(rec.get("logical_pos"))
    tok = parse_int(rec.get("token"))
    ph = parse_nonempty_str(rec.get("prefix_hash"))
    synced = parse_bool_flag(rec.get("prefix_synced"))
    branched = parse_bool_flag(rec.get("branched"))
    committed = parse_bool_flag(rec.get("committed"))
    has_pick = parse_bool_flag(rec.get("has_pick"))
    layers = rec.get("layers")

    required = (
        run,
        round_seq,
        pos0,
        win_n,
        win_row,
        pos,
        tok,
        ph,
        synced,
        branched,
        committed,
        has_pick,
    )
    if any(v is None for v in required) or not isinstance(layers, list):
        return None, {
            "verdict": "INCONCLUSIVE",
            "kind": "malformed_record",
            "detail": f"missing or invalid required header fields on {side}",
        }
    assert run is not None and round_seq is not None and pos0 is not None
    assert win_n is not None and win_row is not None and pos is not None and tok is not None
    assert ph is not None and synced is not None and branched is not None
    assert committed is not None and has_pick is not None

    base = {
        "verdict": "INCONCLUSIVE",
        "kind": "malformed_record",
        "run": run,
        "logical_pos": pos,
        "prefix_hash": ph,
    }
    if (
        run < 0
        or round_seq < 1
        or pos0 < 0
        or win_n < 1
        or win_n > MAX_WINDOW_NODES
        or win_row < 0
        or win_row >= win_n
        or pos < pos0
        or pos >= pos0 + win_n
    ):
        return None, {**base, "detail": f"out-of-bounds node metadata on {side}"}
    if not branched and pos != pos0 + win_row:
        return None, {**base, "detail": f"linear logical_pos != pos0 + win_row on {side}"}

    top1_status, top1_bits = parse_top1_bits(rec)
    if top1_status == "malformed":
        return None, {**base, "detail": f"conflicting top1_logit_bits and top1_bits on {side}"}

    return {
        "run": run,
        "round": round_seq,
        "pos0": pos0,
        "win_n": win_n,
        "win_row": win_row,
        "logical_pos": pos,
        "token": tok,
        "prefix_hash": ph,
        "prefix_synced": synced,
        "branched": branched,
        "committed": committed,
        "has_pick": has_pick,
        "argmax_tok": parse_int(rec.get("argmax_tok")),
        "top1_status": top1_status,
        "top1_bits": top1_bits,
        "layers": layers,
    }, None


def validate_stream(
    raw_records: list[dict[str, Any]], side: str
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    normalized: list[dict[str, Any]] = []
    prev_run: int | None = None
    prev_round: int | None = None
    seen_committed: set[tuple[int, int]] = set()
    seen_round_run: dict[int, int] = {}
    last_committed_pos: dict[int, int] = {}
    last_pos0: dict[int, int] = {}
    round_meta: dict[tuple[int, int], tuple[int, int, bool, int, set[int]]] = {}

    for raw in raw_records:
        rec, err = _parse_record_header(raw, side)
        if err is not None or rec is None:
            return None, err

        run, rnd, pos0 = rec["run"], rec["round"], rec["pos0"]
        win_n, win_row, pos, ph, branched = (
            rec["win_n"],
            rec["win_row"],
            rec["logical_pos"],
            rec["prefix_hash"],
            rec["branched"],
        )
        base = {"verdict": "INCONCLUSIVE", "run": run, "logical_pos": pos, "prefix_hash": ph}

        if prev_run is not None and run < prev_run:
            return None, {
                **base,
                "kind": "run_mismatch",
                "detail": f"run regressed in stream order on {side}",
            }

        if rec["committed"]:
            if (run, pos) in seen_committed:
                return None, {
                    **base,
                    "kind": "duplicate_conflict",
                    "duplicate_conflicts": 1,
                    "detail": f"duplicate committed (run, logical_pos) on {side}",
                }
            seen_committed.add((run, pos))

        if prev_run is not None and prev_round is not None and run > prev_run and rnd == prev_round:
            return None, {
                **base,
                "kind": "run_mismatch",
                "detail": f"round split across different runs on {side}",
            }
        if rnd in seen_round_run and seen_round_run[rnd] != run:
            return None, {
                **base,
                "kind": "duplicate_conflict",
                "duplicate_conflicts": 1,
                "detail": f"round reused across runs on {side}",
            }
        if prev_round is not None and rnd < prev_round:
            return None, {
                **base,
                "kind": "malformed_record",
                "detail": f"round regressed in stream order on {side}",
            }

        if rec["committed"]:
            if run in last_committed_pos and pos <= last_committed_pos[run]:
                return None, {
                    **base,
                    "kind": "malformed_record",
                    "detail": f"committed logical_pos not strictly increasing on {side}",
                }
            last_committed_pos[run] = pos

        rk = (run, rnd)
        if rk in round_meta:
            m_pos0, m_win_n, m_br, last_row, seen_rows = round_meta[rk]
            if (m_pos0, m_win_n, m_br) != (pos0, win_n, branched):
                return None, {
                    **base,
                    "kind": "malformed_record",
                    "detail": f"inconsistent window metadata within round on {side}",
                }
            if win_row in seen_rows:
                return None, {
                    **base,
                    "kind": "duplicate_conflict",
                    "duplicate_conflicts": 1,
                    "detail": f"duplicate win_row within round on {side}",
                }
            if win_row < last_row:
                return None, {
                    **base,
                    "kind": "malformed_record",
                    "detail": f"win_row regressed within round on {side}",
                }
            seen_rows.add(win_row)
            round_meta[rk] = (m_pos0, m_win_n, m_br, win_row, seen_rows)
        else:
            if run in last_pos0 and pos0 <= last_pos0[run]:
                return None, {
                    **base,
                    "kind": "malformed_record",
                    "detail": f"window pos0 did not advance across rounds on {side}",
                }
            last_pos0[run] = pos0
            round_meta[rk] = (pos0, win_n, branched, win_row, {win_row})

        seen_round_run[rnd] = run
        prev_run, prev_round = run, rnd
        normalized.append(rec)

    return normalized, None


def index_streams(
    lin_valid: list[dict[str, Any]],
    tree_valid: list[dict[str, Any]],
    *,
    main_path_only: bool,
    pos_min: int | None,
    pos_max: int | None,
) -> IndexedStreams:
    lin_c: dict[tuple[int, int], dict[str, Any]] = {}
    tree_c: dict[tuple[int, int], dict[str, Any]] = {}
    lin_s: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    tree_s: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    lin_runs: set[int] = set()
    tree_runs: set[int] = set()
    obs_by_run: dict[int, set[int]] = {}
    uncommitted_rounds: list[tuple[int, int, str]] = []

    def in_range(pos: int) -> bool:
        return (pos_min is None or pos >= pos_min) and (pos_max is None or pos < pos_max)

    for side, records, committed_map, spec_map, runs in (
        ("linear", lin_valid, lin_c, lin_s, lin_runs),
        ("tree", tree_valid, tree_c, tree_s, tree_runs),
    ):
        rounds_info: dict[tuple[int, int], list[Any]] = {}
        for rec in records:
            rk = (rec["run"], rec["round"])
            entry = rounds_info.setdefault(rk, [rec["pos0"], False])
            if rec["committed"]:
                entry[1] = True
            pos = rec["logical_pos"]
            if not in_range(pos):
                continue
            if rec["committed"]:
                committed_map[(rec["run"], pos)] = rec
                runs.add(rec["run"])
                obs_by_run.setdefault(rec["run"], set()).add(pos)
            elif not main_path_only:
                spec_map.setdefault((rec["run"], pos, rec["prefix_hash"]), []).append(rec)
        for (run_id, _rnd), (r_pos0, has_comm) in sorted(rounds_info.items()):
            if not has_comm and in_range(int(r_pos0)):
                uncommitted_rounds.append((run_id, int(r_pos0), side))

    return IndexedStreams(
        lin_c, tree_c, lin_s, tree_s, lin_runs, tree_runs, obs_by_run, tuple(uncommitted_rounds)
    )


def scan_speculative(
    idx: IndexedStreams,
    counts: dict[str, int],
    record_event: Any,
    *,
    expected_layers: int,
    require_route: bool,
) -> None:
    for run_id, pos, ph in sorted(set(idx.lin_spec) | set(idx.tree_spec)):
        if run_id not in idx.lin_runs or run_id not in idx.tree_runs:
            record_event(
                {
                    "verdict": "INCONCLUSIVE",
                    "kind": "run_mismatch",
                    "run": run_id,
                    "logical_pos": pos,
                    "prefix_hash": ph,
                    "detail": "speculative node belongs to unmatched run",
                }
            )
            continue
        lvec_s, tvec_s = idx.lin_spec.get((run_id, pos, ph)), idx.tree_spec.get((run_id, pos, ph))
        lnode, lerr = (
            pick_unique_spec(lvec_s, "linear", run_id, pos, ph) if lvec_s else (None, None)
        )
        tnode, terr = pick_unique_spec(tvec_s, "tree", run_id, pos, ph) if tvec_s else (None, None)
        for err in (lerr, terr):
            if err is not None:
                key = (
                    "unsynced_positions"
                    if err["kind"] == "unsynced_prefix"
                    else "duplicate_conflicts"
                )
                counts[key] += 1
                record_event(err)
        if lnode is None:
            lc = idx.lin_committed.get((run_id, pos))
            lnode = (
                lc if (lc is not None and lc["prefix_hash"] == ph and lc["prefix_synced"]) else None
            )
        if tnode is None:
            tc = idx.tree_committed.get((run_id, pos))
            tnode = (
                tc if (tc is not None and tc["prefix_hash"] == ph and tc["prefix_synced"]) else None
            )
        if lnode is not None and tnode is not None:
            counts["comparable_positions"] += 1
            diff = compare_node_pair(
                lnode, tnode, expected_layers=expected_layers, require_route=require_route
            )
            if diff is None:
                counts["exact_positions"] += 1
            else:
                record_event(diff)
        elif lvec_s is not None or tvec_s is not None:
            counts["unpaired_speculative_nodes"] += 1


def pick_unique_spec(
    vec: list[dict[str, Any]], side: str, run_id: int, pos: int, ph: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for item in vec:
        if not item["prefix_synced"]:
            return None, {
                "verdict": "INCONCLUSIVE",
                "kind": "unsynced_prefix",
                "run": run_id,
                "logical_pos": pos,
                "prefix_hash": ph,
                "detail": f"unsynced speculative node on {side}",
            }
    first = vec[0]
    for item in vec[1:]:
        if not node_semantics_equal(first, item):
            return None, {
                "verdict": "INCONCLUSIVE",
                "kind": "duplicate_conflict",
                "run": run_id,
                "logical_pos": pos,
                "prefix_hash": ph,
                "detail": f"conflicting duplicate speculative node on {side}",
            }
    return first, None
