"""Compare the residency tables consumed by two independent model runs."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import zip_longest

_VISIBLE = {
    "init": ("cached", "set_fnv", "slot_fnv"),
    "shrink": ("seq", "req", "cached", "set_fnv", "slot_fnv"),
    "loan_begin": ("seq", "req", "entries", "batches", "loan_fnv", "cached", "coming", "set_fnv"),
    "reset": ("seq", "next_req", "cached", "coming", "set_fnv"),
    "epoch": (
        "seq",
        "req",
        "step",
        "pos",
        "rows",
        "cached",
        "coming",
        "loan",
        "swap_land",
        "swap_disp",
        "set_fnv",
        "slot_fnv",
        "coming_fnv",
    ),
    "summary": ("epochs", "final_cached", "final_set_fnv"),
}


def _number(value: str) -> int:
    if not value.isascii() or not value.isdigit() or len(value) > 20:
        raise ValueError("Invalid residency counter")
    return int(value)


def _visible(kind: str, key: str, value: str):
    if key.endswith("_fnv"):
        if len(value) != 16 or not all(ch in "0123456789abcdef" for ch in value):
            raise ValueError("Invalid residency digest")
        return value
    if key == "loan" or (key == "cached" and kind == "shrink"):
        left, _, right = value.partition("/" if key == "loan" else "->")
        a, b = _number(left), _number(right)
        if (key == "loan" and a > b) or (key == "cached" and a < b):
            raise ValueError("Inconsistent residency transition")
        return [a, b]
    return _number(value)


def read_trace(lines: Iterable[str]) -> list[dict]:
    records = []
    epochs = 0
    closed = False
    for line in lines:
        if not line.startswith("MTRES "):
            continue
        data = {}
        for pair in line.split()[1:]:
            key, separator, value = pair.partition("=")
            if not separator or not key or key in data or not value:
                raise ValueError("Malformed residency trace")
            data[key] = value
        kind = data.get("kind")
        if kind not in _VISIBLE or not set(_VISIBLE[kind]).issubset(data):
            raise ValueError("Missing or invalid residency event")
        if closed or (kind == "init") != (not records):
            raise ValueError("Unexpected residency trace boundary")
        visible = {key: _visible(kind, key, data[key]) for key in _VISIBLE[kind]}
        if kind == "epoch":
            epochs += 1
            if not visible["rows"] or visible["seq"] != epochs:
                raise ValueError("Missing or duplicated verification step")
        if kind == "summary":
            if epochs != visible["epochs"] or not epochs:
                raise ValueError("Incomplete verification history")
            closed = True
        records.append({"kind": kind, **visible})
    if not closed:
        raise ValueError("Missing residency trace summary")
    return records


def compare_traces(reference: Iterable[str], candidate: Iterable[str]) -> dict:
    a, b = read_trace(reference), read_trace(candidate)
    common = 0
    mismatch = None
    for left, right in zip_longest(a, b):
        if left != right:
            mismatch = {"reference": left, "candidate": right}
            break
        if left["kind"] == "epoch":
            common += 1
    return {
        "scope": "residency_digests_only",
        "reference_steps": a[-1]["epochs"],
        "candidate_steps": b[-1]["epochs"],
        "matching_initial_steps": common,
        "first_mismatch": mismatch,
    }
