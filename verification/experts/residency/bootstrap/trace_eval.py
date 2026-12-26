"""Host-only causal replay over prerecorded MTHOT engine logs.

Reads expert indices, multiplicities and residency through the shared strict
trace reader. No prompt or response payload is retained. The replay is counterfactual and
does not measure or predict hardware latency: it compares ranking predictors of
the next routing round under a fixed per-layer balanced order and reports
recall of the next round's distinct selected experts.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from verification.experts.residency.adapters.mthot_reader import MthotLogReader
from verification.experts.residency.domain.models import EXPERTS_PER_LAYER as EXPERTS
from verification.experts.residency.domain.models import NUM_LAYERS as LAYERS

USED = 8


def load_rounds(path: Path) -> list[list[tuple[int, int, int]]]:
    trace = MthotLogReader().read(path)
    return [
        [(trace.indices[i], trace.occurrences[i], trace.residents[i]) for i in range(lo, hi)]
        for lo, hi in zip(trace.offsets[:-1], trace.offsets[1:], strict=True)
    ]


class DecayState:
    def __init__(self, half_rows: int) -> None:
        self.half = half_rows
        self.count = [[0] * EXPERTS for _ in range(LAYERS)]
        self.epoch = [[0] * EXPERTS for _ in range(LAYERS)]
        self.rows = [0] * LAYERS

    def observe_round(self, entries: list[tuple[int, int, int]], rows: int) -> None:
        per_layer = [collections.defaultdict(int) for _ in range(LAYERS)]
        for idx, occ, _ in entries:
            per_layer[idx // EXPERTS][idx % EXPERTS] += occ
        for il in range(LAYERS):
            base = self.rows[il]
            # MTHOT has no intra-round row order; treat occurrences at round's final row.
            row_abs = base + rows - 1
            epoch = row_abs // self.half
            counts = self.count[il]
            epochs = self.epoch[il]
            for e, occ in per_layer[il].items():
                if epochs[e] != epoch:
                    shift = epoch - epochs[e]
                    counts[e] = 0 if shift >= 32 else (counts[e] >> shift)
                    epochs[e] = epoch
                counts[e] += occ
            self.rows[il] = base + rows

    def layer_order(self, il: int) -> list[int]:
        rows = self.rows[il]
        if rows == 0:
            return list(range(EXPERTS))
        now = (rows - 1) // self.half
        scores: list[tuple[int, int]] = []
        counts = self.count[il]
        epochs = self.epoch[il]
        for e in range(EXPERTS):
            c = counts[e]
            if c:
                shift = max(0, now - epochs[e])
                s = 0 if shift >= 32 else c >> shift
                if s:
                    scores.append((-s, e))
        scores.sort()
        seen = {e for _, e in scores}
        return [e for _, e in scores] + [e for e in range(EXPERTS) if e not in seen]


def balanced_order(state: DecayState) -> list[int]:
    orders = [state.layer_order(il) for il in range(LAYERS)]
    out: list[int] = []
    rank = 0
    while len(out) < LAYERS * EXPERTS:
        for il in range(LAYERS):
            out.append(il * EXPERTS + orders[il][rank])
        rank += 1
    return out


def rows_of_round(entries: list[tuple[int, int, int]]) -> int:
    total = sum(occ for _, occ, _ in entries)
    if total % (LAYERS * USED) != 0:
        raise ValueError("round occurrences not divisible by layers*used")
    return total // (LAYERS * USED)


def evaluate(path: Path) -> dict:
    rounds = load_rounds(path)
    if len(rounds) < 2:
        raise ValueError("need at least two MTHOT rounds")
    windows = {"first16": range(min(16, len(rounds) - 1)), "all": range(len(rounds) - 1)}
    modes = ("freq", "decay16", "decay32", "decay64", "last")
    recalls: dict[str, dict[str, dict[int, list[float]]]] = {
        m: {w: {k: [] for k in (64, 128, 256, 598)} for w in windows} for m in modes
    }
    resident_rates: list[float] = []
    cold_distinct: list[int] = []
    total_rows = 0
    states = {
        "freq": DecayState(1 << 30),
        "decay16": DecayState(16),
        "decay32": DecayState(32),
        "decay64": DecayState(64),
    }
    last_set: set[int] = set()
    for r, entries in enumerate(rounds):
        rows = rows_of_round(entries)
        total_rows += rows
        occ = sum(o for _, o, _ in entries)
        resident = sum(o for _, o, flag in entries if flag)
        resident_rates.append(resident / max(1, occ))
        cold_distinct.append(len({idx for idx, _, flag in entries if flag == 0}))
        if r > 0:
            target = {idx for idx, _, _ in entries}
            for m, current in states.items():
                order = balanced_order(current)
                top = {}
                for k in (64, 128, 256, 598):
                    top[k] = set(order[:k])
                for wname, rng in windows.items():
                    if r - 1 in rng:
                        for k in (64, 128, 256, 598):
                            recalls[m][wname][k].append(len(top[k] & target) / max(1, len(target)))
            # last-round predictor ignores per-layer decay: repeated last set first.
            last_order: list[int] = []
            seen: set[int] = set()
            for il in range(LAYERS):
                for e in range(EXPERTS):
                    idx = il * EXPERTS + e
                    if idx in last_set:
                        last_order.append(idx)
                        seen.add(idx)
            last_order.extend(idx for idx in range(LAYERS * EXPERTS) if idx not in seen)
            for wname, rng in windows.items():
                if r - 1 in rng:
                    for k in (64, 128, 256, 598):
                        recalls["last"][wname][k].append(
                            len(set(last_order[:k]) & target) / max(1, len(target))
                        )
        # Score the prediction before learning this round, never a second
        # time from an older round. Inputs contain per-round counts only.
        for state in states.values():
            state.observe_round(entries, rows)
        last_set = {idx for idx, _, _ in entries}
    out_modes: dict[str, dict[str, dict[str, float]]] = {}
    for m in modes:
        out_modes[m] = {}
        for wname in windows:
            out_modes[m][wname] = {}
            for k in (64, 128, 256, 598):
                vals = recalls[m][wname][k]
                out_modes[m][wname][f"recall_{k}"] = (
                    round(sum(vals) / len(vals), 4) if vals else 0.0
                )
    n = len(resident_rates)
    return {
        "is_counterfactual": True,
        "metric": "next-round distinct expert recall under per-layer balanced rank order (routing match only, not cache hits or speed)",
        "rounds": len(rounds),
        "total_rows": total_rows,
        "mean_resident_occ_rate": round(sum(resident_rates) / n, 4),
        "first16_resident_occ_rate": round(sum(resident_rates[:16]) / max(1, min(16, n)), 4),
        "first16_mean_cold_distinct": round(sum(cold_distinct[:16]) / max(1, min(16, n)), 2),
        "all_mean_cold_distinct": round(sum(cold_distinct) / n, 2),
        "predictors": out_modes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    results = {}
    for path in args.logs:
        results[path.name] = evaluate(path)
    text = json.dumps(results, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
