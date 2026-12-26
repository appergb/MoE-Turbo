"""Offline verification for the divergence vertical slice, CLI comparator, and reversible patch."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from inference.speculation.divergence import compare
from verification.setup.pinned_sources import check_roundtrip
from verification.state_probe.live import branch_capture

ROOT = Path(__file__).resolve().parents[3]
SLICE_DIR = ROOT / "inference/speculation/divergence"
VERIFY_DIR = ROOT / "verification/speculation/divergence"
PATCH_PATH = ROOT / "upstream/patches/branch-divergence.patch"

EXPECTED_PATCH_FILES = [
    "engine/src/poly/engine.cpp",
    "engine/src/poly/engine.hpp",
    "engine/src/poly/qwen4.cpp",
    "engine/src/poly/qwen4.cu",
    "engine/src/poly/wide_mmvq.cu",
]


def _make_layer(
    layer: int = 0,
    *,
    gdn: int | None = None,
    include_route: bool = True,
    include_kvk: bool | None = None,
    include_qsa: bool | None = None,
    route_ids: list[int] | None = None,
    route_ih: str = "1111111111111111",
    route_wh: str = "2222222222222222",
    out_h: str = "cccccccccccccccc",
) -> dict[str, Any]:
    is_gdn = (0 if (layer % 4 == 3) else 1) if gdn is None else gdn
    ids = route_ids if route_ids is not None else [2, 4, 6, 8, 10, 12, 14, 16]
    rec: dict[str, Any] = {
        "l": layer,
        "gdn": is_gdn,
        "attn": {"n": 4, "h": "aaaaaaaaaaaaaaaa", "l2": 5.0, "sum": 10.0, "max": 4.0, "nf": 0},
        "ffn_in": {"n": 4, "h": "bbbbbbbbbbbbbbbb", "l2": 1.3, "sum": 2.5, "max": 1.0, "nf": 0},
        "out": {"n": 4, "h": out_h, "l2": 2.3, "sum": 1.75, "max": 2.0, "nf": 0},
    }
    if (is_gdn == 0) if include_kvk is None else include_kvk:
        rec["kvk"] = {"n": 4, "h": "dddddddddddddddd"}
    if (is_gdn == 0) if include_qsa is None else include_qsa:
        rec["qsa"] = {"n": 4, "h": "eeeeeeeeeeeeeeee", "min": 0, "max": 3, "bad": 0}
    if include_route:
        rec["route"] = {"k": len(ids), "ih": route_ih, "sh": route_ih, "wh": route_wh, "ids": ids}
    return rec


def _make_layers(count: int = 40, *, include_route: bool = True) -> list[dict[str, Any]]:
    return [_make_layer(i, include_route=include_route) for i in range(count)]


def _make_node(
    *,
    run: int = 0,
    round_seq: int = 1,
    pos0: int = 3,
    win_n: int = 2,
    win_row: int = 0,
    logical_pos: int = 3,
    token: int = 40,
    prefix_hash: str = "0123456789abcdef",
    prefix_synced: int | bool = 1,
    branched: int = 0,
    committed: int = 1,
    has_pick: int | bool = 1,
    argmax_tok: int = 70,
    top1_logit_bits: str = "3f666666",
    layers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "run": run,
        "round": round_seq,
        "pos0": pos0,
        "win_n": win_n,
        "win_row": win_row,
        "logical_pos": logical_pos,
        "token": token,
        "prefix_hash": prefix_hash,
        "prefix_synced": prefix_synced,
        "branched": branched,
        "committed": committed,
        "has_pick": has_pick,
        "argmax_tok": argmax_tok,
        "top1_logit_bits": top1_logit_bits,
        "layers": copy.deepcopy(layers) if layers is not None else _make_layers(40),
    }


def _make_base_pair() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    layers40 = _make_layers(40)
    lin = [
        _make_node(
            round_seq=1,
            pos0=3,
            win_n=2,
            win_row=0,
            logical_pos=3,
            token=40,
            prefix_hash="0000000000000011",
            argmax_tok=41,
            layers=layers40,
        ),
        _make_node(
            round_seq=1,
            pos0=3,
            win_n=2,
            win_row=1,
            logical_pos=4,
            token=41,
            prefix_hash="0000000000000012",
            argmax_tok=42,
            layers=layers40,
        ),
        _make_node(
            round_seq=2,
            pos0=5,
            win_n=2,
            win_row=0,
            logical_pos=5,
            token=42,
            prefix_hash="0000000000000013",
            argmax_tok=43,
            layers=layers40,
        ),
        _make_node(
            round_seq=2,
            pos0=5,
            win_n=2,
            win_row=1,
            logical_pos=6,
            token=43,
            prefix_hash="0000000000000014",
            argmax_tok=44,
            layers=layers40,
        ),
    ]
    tree = [
        _make_node(
            round_seq=1,
            pos0=3,
            win_n=4,
            win_row=0,
            logical_pos=3,
            token=40,
            prefix_hash="0000000000000011",
            branched=1,
            committed=1,
            argmax_tok=41,
            layers=layers40,
        ),
        _make_node(
            round_seq=1,
            pos0=3,
            win_n=4,
            win_row=1,
            logical_pos=4,
            token=50,
            prefix_hash="1111111111111111",
            branched=1,
            committed=0,
            argmax_tok=60,
            layers=layers40,
        ),
        _make_node(
            round_seq=1,
            pos0=3,
            win_n=4,
            win_row=3,
            logical_pos=4,
            token=41,
            prefix_hash="0000000000000012",
            branched=1,
            committed=1,
            argmax_tok=42,
            layers=layers40,
        ),
        _make_node(
            round_seq=2,
            pos0=5,
            win_n=4,
            win_row=0,
            logical_pos=5,
            token=42,
            prefix_hash="0000000000000013",
            branched=1,
            committed=1,
            argmax_tok=43,
            layers=layers40,
        ),
        _make_node(
            round_seq=2,
            pos0=5,
            win_n=4,
            win_row=3,
            logical_pos=6,
            token=43,
            prefix_hash="0000000000000014",
            branched=1,
            committed=1,
            argmax_tok=44,
            layers=layers40,
        ),
    ]
    return lin, tree


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(rec) + "\n" for rec in records), encoding="utf-8")
    return path


def _run_cli(
    lin_path: Path, tree_path: Path, *extra: str, json_out: Path | None = None
) -> tuple[int, str, dict[str, Any] | None]:
    cmd = [
        sys.executable,
        "-m",
        "inference.speculation.divergence.compare",
        str(lin_path),
        str(tree_path),
        *extra,
    ]
    if json_out is not None:
        cmd.extend(["--json", str(json_out)])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    payload = (
        json.loads(json_out.read_text(encoding="utf-8"))
        if json_out is not None and json_out.exists()
        else None
    )
    return proc.returncode, proc.stdout + proc.stderr, payload


def test_cpp20_contracts_and_cli_comparator_parity(tmp_path: Path) -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("A compatible C++ compiler is required")
    binary = tmp_path / "divergence_contract"
    compile_cmd = [
        compiler,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-Wshadow",
        f"-I{ROOT}",
        str(VERIFY_DIR / "contract.cpp"),
        "-o",
        str(binary),
    ]
    proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C++20 compile failed:\n{proc.stderr}"

    run_proc = subprocess.run(
        [str(binary), str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert run_proc.returncode == 0, (
        f"Contract binary failed:\n{run_proc.stdout}\n{run_proc.stderr}"
    )

    exact_json = tmp_path / "exact_report.json"
    rc, out, exact_report = _run_cli(
        tmp_path / "lin_exact.jsonl", tmp_path / "tree_exact.jsonl", json_out=exact_json
    )
    assert rc == 0, f"CLI exact compare failed:\n{out}"
    assert exact_report is not None
    assert exact_report["verdict"] == "PASS"
    assert exact_report["found"] is False
    assert exact_report["comparable_positions"] == 2
    assert exact_report["exact_positions"] == 2

    diff_json = tmp_path / "diff_report.json"
    rc, out, diff_report = _run_cli(
        tmp_path / "lin_diff.jsonl", tmp_path / "tree_diff.jsonl", json_out=diff_json
    )
    assert rc == 1, f"CLI diff compare expected rc=1, got {rc}:\n{out}"
    assert diff_report is not None
    assert diff_report["verdict"] == "DIVERGENCE"
    assert diff_report["found"] is True
    assert diff_report["logical_pos"] == 4
    assert diff_report["layer"] == 0
    assert diff_report["kind"] == "moe_route_ids"
    assert diff_report["category"] == "routing"
    assert diff_report["upstream_ffn_in_equal"] is True
    assert diff_report["route_id_mismatches"] == 1
    assert diff_report["tree_branched"] is True
    assert diff_report["main_path_pair"] is True

    manifest_lines = [
        json.loads(line)
        for line in (tmp_path / "parity_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) >= 30
    expected_rc_by_verdict = {"PASS": 0, "DIVERGENCE": 1, "INCONCLUSIVE": 2}
    for item in manifest_lines:
        extra: list[str] = []
        if not item["main_only"]:
            extra.append("--all-nodes")
        if item["expected_layers"] != 40:
            extra.extend(["--expected-layers", str(item["expected_layers"])])
        if not item["require_route"]:
            extra.append("--allow-dense-layers")
        if item["require_tree"]:
            extra.append("--require-tree")
        if item["pos_min"] is not None:
            extra.extend(["--pos-min", str(item["pos_min"])])
        if item["pos_max"] is not None:
            extra.extend(["--pos-max", str(item["pos_max"])])
        report_json = tmp_path / f"py_parity_{item['name']}.json"
        rc, out, py_rep = _run_cli(
            Path(item["lin"]), Path(item["tree"]), *extra, json_out=report_json
        )
        assert rc == expected_rc_by_verdict[item["verdict"]], (
            f"parity rc mismatch for {item['name']}: py rc={rc} cpp verdict={item['verdict']}\n{out}"
        )
        assert py_rep is not None
        for key in (
            "verdict",
            "kind",
            "category",
            "run",
            "logical_pos",
            "layer",
            "comparable_positions",
            "exact_positions",
            "tree_branched_positions",
            "prefix_mismatched_positions",
            "missing_linear_positions",
            "missing_tree_positions",
            "unsynced_positions",
            "duplicate_conflicts",
            "unpaired_speculative_nodes",
        ):
            assert py_rep[key] == item[key], (
                f"C++/Python parity mismatch on {item['name']}.{key}: py={py_rep[key]!r} cpp={item[key]!r}"
            )


@pytest.mark.parametrize(
    ("case_name", "expected_verdict", "expected_kind", "expected_rc"),
    [
        ("ok", "PASS", "none", 0),
        ("two-runs-aligned", "PASS", "none", 0),
        ("empty-tree", "INCONCLUSIVE", "empty_capture", 2),
        ("empty-lin", "INCONCLUSIVE", "empty_capture", 2),
        ("uncommitted-only", "INCONCLUSIVE", "empty_capture", 2),
        ("all-unsynced", "INCONCLUSIVE", "unsynced_prefix", 2),
        ("partial-unsynced", "INCONCLUSIVE", "unsynced_prefix", 2),
        ("bad-prefix", "INCONCLUSIVE", "prefix_mismatch", 2),
        ("same-prefix-diff-token", "INCONCLUSIVE", "prefix_mismatch", 2),
        ("no-layers", "INCONCLUSIVE", "missing_layers", 2),
        ("missing-layer-39-both", "INCONCLUSIVE", "missing_layers", 2),
        ("missing-same-39-one-pair", "INCONCLUSIVE", "missing_layers", 2),
        ("missing-layer-7-both", "INCONCLUSIVE", "missing_layers", 2),
        ("asymmetric-layers", "INCONCLUSIVE", "missing_layers", 2),
        ("gdn-mismatch", "INCONCLUSIVE", "missing_layers", 2),
        ("duplicate-layer-id", "INCONCLUSIVE", "duplicate_conflict", 2),
        ("no-route-tree", "INCONCLUSIVE", "missing_field", 2),
        ("no-route-lin", "INCONCLUSIVE", "missing_field", 2),
        ("missing-route-both", "INCONCLUSIVE", "missing_field", 2),
        ("missing-attn", "INCONCLUSIVE", "missing_field", 2),
        ("missing-ffn-in", "INCONCLUSIVE", "missing_field", 2),
        ("missing-out", "INCONCLUSIVE", "missing_field", 2),
        ("asymmetric-kvk", "INCONCLUSIVE", "missing_field", 2),
        ("asymmetric-qsa", "INCONCLUSIVE", "missing_field", 2),
        ("duplicate-diff-tree", "INCONCLUSIVE", "duplicate_conflict", 2),
        ("duplicate-diff-lin", "INCONCLUSIVE", "duplicate_conflict", 2),
        ("duplicate-identical-tree", "INCONCLUSIVE", "duplicate_conflict", 2),
        ("cross-duplicate", "INCONCLUSIVE", "duplicate_conflict", 2),
        ("missing-row", "INCONCLUSIVE", "missing_row", 2),
        ("single-valid", "INCONCLUSIVE", "missing_row", 2),
        ("extra-tree-row", "INCONCLUSIVE", "missing_row", 2),
        ("missing-pos-4-both", "INCONCLUSIVE", "missing_row", 2),
        ("uncommitted-both", "INCONCLUSIVE", "missing_row", 2),
        ("wrong-prefix-after-gap", "INCONCLUSIVE", "missing_row", 2),
        ("numeric-after-gap", "INCONCLUSIVE", "missing_row", 2),
        ("missing-first-range", "INCONCLUSIVE", "missing_row", 2),
        ("missing-last-range", "INCONCLUSIVE", "missing_row", 2),
        ("no-pick-tree", "INCONCLUSIVE", "missing_pick", 2),
        ("no-pick-both", "INCONCLUSIVE", "missing_pick", 2),
        ("missing-top1-bits", "INCONCLUSIVE", "missing_pick", 2),
        ("pick-logit-bits", "DIVERGENCE", "logit_top1_bits", 1),
        ("pick-bits-alias", "DIVERGENCE", "logit_top1_bits", 1),
        ("pick-argmax", "DIVERGENCE", "logit_argmax", 1),
        ("run-skew-disjoint", "INCONCLUSIVE", "run_mismatch", 2),
        ("run-skew-split-round", "INCONCLUSIVE", "run_mismatch", 2),
        ("partial-run-skew", "INCONCLUSIVE", "run_mismatch", 2),
        ("run-010", "INCONCLUSIVE", "run_mismatch", 2),
        ("run-101", "INCONCLUSIVE", "run_mismatch", 2),
        ("position-reversed", "INCONCLUSIVE", "malformed_record", 2),
        ("invalid-branch-row", "INCONCLUSIVE", "malformed_record", 2),
        ("missing-node-metadata", "INCONCLUSIVE", "malformed_record", 2),
        ("conflicting-top1-keys", "INCONCLUSIVE", "malformed_record", 2),
        ("missing-run-field", "INCONCLUSIVE", "malformed_record", 2),
    ],
)
def test_negative_and_verdict_cases_never_falsely_pass(
    tmp_path: Path, case_name: str, expected_verdict: str, expected_kind: str, expected_rc: int
) -> None:
    lin, tree = _make_base_pair()
    kw: dict[str, Any] = {}
    cli_extra: list[str] = []

    if case_name == "two-runs-aligned":
        for rec in lin[2:]:
            rec["run"] = 1
        for rec in tree[3:]:
            rec["run"] = 1
    elif case_name == "empty-tree":
        tree = []
    elif case_name == "empty-lin":
        lin = []
    elif case_name == "uncommitted-only":
        tree = [n for n in tree if not n["committed"]]
    elif case_name == "all-unsynced":
        for n in tree:
            n["prefix_synced"] = False
    elif case_name == "partial-unsynced":
        tree[-1]["prefix_synced"] = False
    elif case_name == "bad-prefix":
        for n in tree:
            n["prefix_hash"] = "0000000000000000"
    elif case_name == "same-prefix-diff-token":
        tree[0]["token"] += 1
    elif case_name == "no-layers":
        for n in tree:
            n["layers"] = []
    elif case_name == "missing-layer-39-both":
        for n in lin + tree:
            n["layers"].pop()
    elif case_name == "missing-same-39-one-pair":
        lin[-1]["layers"].pop()
        tree[-1]["layers"].pop()
    elif case_name == "missing-layer-7-both":
        for n in lin + tree:
            n["layers"].pop(7)
    elif case_name == "asymmetric-layers":
        tree[0]["layers"].pop()
    elif case_name == "gdn-mismatch":
        tree[0]["layers"][0]["gdn"] = 0
    elif case_name == "duplicate-layer-id":
        tree[0]["layers"].append(copy.deepcopy(tree[0]["layers"][0]))
    elif case_name == "no-route-tree":
        for n in tree:
            for layer in n["layers"]:
                layer.pop("route", None)
    elif case_name == "no-route-lin":
        lin[0]["layers"][0].pop("route", None)
    elif case_name == "missing-route-both":
        for n in lin + tree:
            n["layers"][0].pop("route", None)
    elif case_name == "missing-attn":
        tree[0]["layers"][0].pop("attn", None)
    elif case_name == "missing-ffn-in":
        tree[0]["layers"][0].pop("ffn_in", None)
    elif case_name == "missing-out":
        tree[0]["layers"][0].pop("out", None)
    elif case_name == "asymmetric-kvk":
        tree[0]["layers"][3].pop("kvk", None)
    elif case_name == "asymmetric-qsa":
        tree[0]["layers"][3].pop("qsa", None)
    elif case_name == "duplicate-diff-tree":
        dup = copy.deepcopy(tree[0])
        dup["token"] += 1
        tree.append(dup)
    elif case_name == "duplicate-diff-lin":
        dup = copy.deepcopy(lin[0])
        dup["token"] += 1
        lin.append(dup)
    elif case_name == "duplicate-identical-tree":
        tree.append(copy.deepcopy(tree[0]))
    elif case_name == "cross-duplicate":
        lin.extend([{**copy.deepcopy(rec), "run": 1} for rec in lin])
        tree.extend([{**copy.deepcopy(rec), "run": 1} for rec in tree])
    elif case_name == "missing-row":
        tree = tree[:-1]
    elif case_name == "single-valid":
        tree = tree[:1]
    elif case_name == "extra-tree-row":
        lin = lin[:1]
    elif case_name in ("missing-pos-4-both", "wrong-prefix-after-gap", "numeric-after-gap"):
        if case_name == "wrong-prefix-after-gap":
            tree[3]["prefix_hash"] = "0000000001112000"
        if case_name == "numeric-after-gap":
            tree[3]["layers"][0]["attn"]["h"] = "0000000001112222"
        lin = [n for n in lin if n["logical_pos"] != 4]
        tree = [n for n in tree if n["logical_pos"] != 4]
    elif case_name == "uncommitted-both":
        lin[1]["committed"] = 0
        tree[2]["committed"] = 0
    elif case_name == "missing-first-range":
        kw = {"pos_min": 3, "pos_max": 7}
        cli_extra = ["--pos-min", "3", "--pos-max", "7"]
        lin = [n for n in lin if n["logical_pos"] != 3]
        tree = [n for n in tree if n["logical_pos"] != 3]
    elif case_name == "missing-last-range":
        kw = {"pos_min": 3, "pos_max": 7}
        cli_extra = ["--pos-min", "3", "--pos-max", "7"]
        lin = [n for n in lin if n["logical_pos"] != 6]
        tree = [n for n in tree if n["logical_pos"] != 6]
    elif case_name == "no-pick-tree":
        for n in tree:
            n["has_pick"] = False
    elif case_name == "no-pick-both":
        for n in lin + tree:
            n["has_pick"] = False
    elif case_name == "missing-top1-bits":
        tree[0].pop("top1_logit_bits", None)
    elif case_name == "pick-logit-bits":
        tree[0]["top1_logit_bits"] = "00000000"
    elif case_name == "pick-bits-alias":
        tree[0].pop("top1_logit_bits", None)
        tree[0]["top1_bits"] = "00000000"
    elif case_name == "pick-argmax":
        tree[0]["argmax_tok"] = 999
    elif case_name == "run-skew-disjoint":
        for n in tree:
            n["run"] = 27
    elif case_name == "run-skew-split-round":
        tree[-1]["run"] = 123
    elif case_name == "partial-run-skew":
        extra = copy.deepcopy(tree[0])
        extra["run"] = 1
        extra["round"] = 3
        tree.append(extra)
    elif case_name == "run-010":
        lin[1]["run"] = 1
        tree[2]["run"] = 1
    elif case_name == "run-101":
        for idx in (0, 2, 3):
            lin[idx]["run"] = 1
        for idx in (0, 3, 4):
            tree[idx]["run"] = 1
    elif case_name == "position-reversed":
        tree.reverse()
    elif case_name == "invalid-branch-row":
        tree[2]["win_row"] = tree[2]["win_n"] + 1
    elif case_name == "missing-node-metadata":
        for k in ("pos0", "win_n", "win_row", "round", "branched"):
            tree[2].pop(k, None)
    elif case_name == "conflicting-top1-keys":
        tree[0]["top1_bits"] = "00000000"
    elif case_name == "missing-run-field":
        tree[0].pop("run", None)

    summary = compare.compare_captures(lin, tree, main_path_only=True, **kw)
    assert summary.verdict == expected_verdict, f"{case_name}: got {summary}"
    assert summary.kind == expected_kind, f"{case_name}: got {summary}"
    assert summary.found is (expected_verdict == "DIVERGENCE")

    lin_path = _write_jsonl(tmp_path / f"{case_name}_lin.jsonl", lin)
    tree_path = _write_jsonl(tmp_path / f"{case_name}_tree.jsonl", tree)
    json_out = tmp_path / f"{case_name}_report.json"
    rc, out, payload = _run_cli(lin_path, tree_path, *cli_extra, json_out=json_out)
    assert rc == expected_rc, f"{case_name}: rc={rc} expected={expected_rc}\n{out}"
    assert payload is not None
    assert payload["verdict"] == expected_verdict
    assert payload["kind"] == expected_kind


def test_malformed_jsonl_file_reports_inconclusive(tmp_path: Path) -> None:
    lin, _ = _make_base_pair()
    lin_path = _write_jsonl(tmp_path / "lin.jsonl", lin)
    broken_tree = tmp_path / "broken_tree.jsonl"
    broken_tree.write_text('{"run": 0, "logical_pos": 3\n', encoding="utf-8")
    report_path = tmp_path / "broken_report.json"

    rc, out, payload = _run_cli(lin_path, broken_tree, json_out=report_path)
    assert rc == 2, f"truncated jsonl must exit 2, got {rc}:\n{out}"
    assert payload is not None
    assert payload["verdict"] == "INCONCLUSIVE"
    assert payload["kind"] == "malformed_record"


def test_real_world_tree_compatibility_short_fixtures_and_precedence(tmp_path: Path) -> None:
    # 1. Explicit short fixture (expected_layers=2, dense layers via require_route=False) + multi-round segmentation
    dense_layers = _make_layers(2, include_route=False)
    lin_multi = [
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=2,
            win_row=0,
            logical_pos=16384,
            token=10,
            prefix_hash="h0",
            argmax_tok=11,
            layers=dense_layers,
        ),
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=2,
            win_row=1,
            logical_pos=16385,
            token=11,
            prefix_hash="h1",
            argmax_tok=12,
            layers=dense_layers,
        ),
        _make_node(
            round_seq=2,
            pos0=16386,
            win_n=2,
            win_row=0,
            logical_pos=16386,
            token=12,
            prefix_hash="h2",
            argmax_tok=13,
            layers=dense_layers,
        ),
    ]
    tree_single = [
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=5,
            win_row=0,
            logical_pos=16384,
            token=10,
            prefix_hash="h0",
            branched=1,
            committed=1,
            argmax_tok=11,
            layers=dense_layers,
        ),
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=5,
            win_row=1,
            logical_pos=16385,
            token=99,
            prefix_hash="h_rej",
            branched=1,
            committed=0,
            argmax_tok=100,
            layers=dense_layers,
        ),
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=5,
            win_row=3,
            logical_pos=16385,
            token=11,
            prefix_hash="h1",
            branched=1,
            committed=1,
            argmax_tok=12,
            layers=dense_layers,
        ),
        _make_node(
            round_seq=1,
            pos0=16384,
            win_n=5,
            win_row=4,
            logical_pos=16386,
            token=12,
            prefix_hash="h2",
            branched=1,
            committed=1,
            argmax_tok=13,
            layers=dense_layers,
        ),
    ]
    # Production default (40 layers, route required) rejects 2-layer dense fixture.
    res_prod = compare.compare_captures(lin_multi, tree_single, main_path_only=True)
    assert res_prod.verdict == "INCONCLUSIVE" and res_prod.kind == "missing_field"

    # Explicit unit fixture parameters pass cleanly.
    res_main = compare.compare_captures(
        lin_multi, tree_single, main_path_only=True, expected_layers=2, require_route=False
    )
    assert res_main.verdict == "PASS" and res_main.exact_positions == 3
    res_all = compare.compare_captures(
        lin_multi, tree_single, main_path_only=False, expected_layers=2, require_route=False
    )
    assert res_all.verdict == "PASS" and res_all.unpaired_speculative_nodes == 1

    # 2. Short capture with unequal tails:
    #    - Default fails INCONCLUSIVE(missing_row) at 16387
    #    - Explicit complete [16384, 16387) passes
    #    - Earlier divergence at 16385 wins over trailing missing tail at 16387
    tree_extra = copy.deepcopy(tree_single)
    tree_extra.append(
        _make_node(
            round_seq=2,
            pos0=16387,
            win_n=4,
            win_row=0,
            logical_pos=16387,
            token=13,
            prefix_hash="h3",
            branched=1,
            committed=1,
            argmax_tok=14,
            layers=dense_layers,
        )
    )
    res_unbounded = compare.compare_captures(
        lin_multi, tree_extra, main_path_only=True, expected_layers=2, require_route=False
    )
    assert res_unbounded.verdict == "INCONCLUSIVE"
    assert res_unbounded.kind == "missing_row"
    assert res_unbounded.exact_positions == 3
    assert res_unbounded.missing_linear_positions == 1

    lin_p = _write_jsonl(tmp_path / "short_lin.jsonl", lin_multi)
    tree_p = _write_jsonl(tmp_path / "short_tree.jsonl", tree_extra)
    rc, out, payload = _run_cli(
        lin_p,
        tree_p,
        "--expected-layers",
        "2",
        "--allow-dense-layers",
        "--pos-min",
        "16384",
        "--pos-max",
        "16387",
        json_out=tmp_path / "scoped.json",
    )
    assert rc == 0, f"scoped short capture failed:\n{out}"
    assert payload is not None and payload["verdict"] == "PASS" and payload["exact_positions"] == 3

    tree_extra_div = copy.deepcopy(tree_extra)
    tree_extra_div[2]["layers"][0]["out"]["h"] = "ffffffffffffffff"
    res_div = compare.compare_captures(
        lin_multi, tree_extra_div, main_path_only=True, expected_layers=2, require_route=False
    )
    assert res_div.verdict == "DIVERGENCE"
    assert res_div.kind == "layer_out_numeric"
    assert res_div.logical_pos == 16385
    assert res_div.missing_linear_positions == 1

    # 3. Post-prefix fork after verified common prefix -> DIVERGENCE(prefix_mismatch)
    tree_fork = copy.deepcopy(tree_single)
    tree_fork[2]["prefix_hash"] = "h1_fork"
    tree_fork[2]["token"] = 19
    tree_fork[3]["prefix_hash"] = "h2_fork"
    res_fork = compare.compare_captures(
        lin_multi, tree_fork, main_path_only=True, expected_layers=2, require_route=False
    )
    assert res_fork.verdict == "DIVERGENCE"
    assert res_fork.kind == "prefix_mismatch"
    assert res_fork.logical_pos == 16385
    assert res_fork.exact_positions == 1

    # 4. Conflicting duplicate uncommitted nodes across rounds in --all-nodes -> INCONCLUSIVE(duplicate_conflict)
    tree_bad_spec = copy.deepcopy(tree_single)
    tree_bad_spec.extend(
        [
            _make_node(
                round_seq=2,
                pos0=16385,
                win_n=4,
                win_row=0,
                logical_pos=16385,
                token=99,
                prefix_hash="h_rej",
                branched=1,
                committed=0,
                argmax_tok=777,
                layers=dense_layers,
            ),
            _make_node(
                round_seq=2,
                pos0=16385,
                win_n=4,
                win_row=2,
                logical_pos=16387,
                token=13,
                prefix_hash="h3",
                branched=1,
                committed=1,
                argmax_tok=14,
                layers=dense_layers,
            ),
        ]
    )
    res_bad_spec = compare.compare_captures(
        lin_multi, tree_bad_spec, main_path_only=False, expected_layers=2, require_route=False
    )
    assert res_bad_spec.verdict == "INCONCLUSIVE"
    assert res_bad_spec.kind == "duplicate_conflict"


@pytest.mark.parametrize(
    ("case_name", "expected_verdict", "expected_kind", "expected_rc", "expected_branched"),
    [
        ("self-both-linear", "PASS", "none", 0, 0),
        ("strict-valid", "PASS", "none", 0, 4),
        ("strict-commit-only", "PASS", "none", 0, 4),
        ("strict-partial-branch-run", "PASS", "none", 0, 2),
        ("strict-unbounded", "INCONCLUSIVE", "missing_range", 2, 4),
        ("strict-tree-not-activated", "INCONCLUSIVE", "missing_tree_branch", 2, 0),
        ("strict-both-tree", "INCONCLUSIVE", "non_linear_reference", 2, 0),
        ("strict-uncommitted-branch-only", "INCONCLUSIVE", "missing_tree_branch", 2, 0),
        ("strict-second-run-unbranched", "INCONCLUSIVE", "missing_tree_branch", 2, 2),
        ("strict-two-runs-both-branched", "PASS", "none", 0, 4),
        ("strict-last-round-missing", "INCONCLUSIVE", "missing_row", 2, 2),
        ("strict-both-same-truncated", "INCONCLUSIVE", "missing_row", 2, 1),
        ("default-last-window-uncommitted", "INCONCLUSIVE", "missing_row", 2, 2),
        ("strict-last-window-uncommitted", "INCONCLUSIVE", "missing_row", 2, 2),
        ("qsa-bad-one-default", "INCONCLUSIVE", "invalid_qsa_remap", 2, 4),
        ("qsa-bad-one-strict", "INCONCLUSIVE", "invalid_qsa_remap", 2, 4),
        ("qsa-bad-both-default", "INCONCLUSIVE", "invalid_qsa_remap", 2, 4),
        ("qsa-legitimate-strict", "DIVERGENCE", "qsa_sel_routing", 1, 4),
        ("token-flip-strict", "DIVERGENCE", "logit_argmax", 1, 4),
        ("top1-flip-strict", "DIVERGENCE", "logit_top1_bits", 1, 4),
        ("strict-linear-diff-rejected", "INCONCLUSIVE", "missing_tree_branch", 2, 0),
    ],
)
def test_strict_tree_mode_and_qsa_invalid_remap(
    tmp_path: Path,
    case_name: str,
    expected_verdict: str,
    expected_kind: str,
    expected_rc: int,
    expected_branched: int,
) -> None:
    lin, tree = _make_base_pair()
    require_tree = True
    pos_min: int | None = 3
    pos_max: int | None = 7

    if case_name == "self-both-linear":
        tree = copy.deepcopy(lin)
        require_tree = False
    elif case_name == "strict-commit-only":
        tree = [n for n in tree if n["committed"]]
    elif case_name == "strict-partial-branch-run":
        tree = [copy.deepcopy(lin[0]), copy.deepcopy(lin[1]), tree[3], tree[4]]
    elif case_name == "strict-unbounded":
        pos_min = None
        pos_max = None
    elif case_name == "strict-tree-not-activated":
        tree = copy.deepcopy(lin)
    elif case_name == "strict-both-tree":
        lin = copy.deepcopy(tree)
    elif case_name == "strict-uncommitted-branch-only":
        tree = copy.deepcopy(lin)
        extra_out = _make_node(
            round_seq=3,
            pos0=7,
            win_n=4,
            win_row=0,
            logical_pos=7,
            token=44,
            prefix_hash="0000000000000015",
            branched=1,
            committed=1,
            argmax_tok=45,
            layers=lin[0]["layers"],
        )
        tree.append(extra_out)
    elif case_name in ("strict-second-run-unbranched", "strict-two-runs-both-branched"):
        pos_min, pos_max = 3, 5
        lin_r1 = [copy.deepcopy(lin[0]), copy.deepcopy(lin[1])]
        for r in lin_r1:
            r["run"] = 1
            r["round"] = 3
        tree_r1 = [copy.deepcopy(tree[0]), copy.deepcopy(tree[2])]
        for r in tree_r1:
            r["run"] = 1
            r["round"] = 3
            if case_name == "strict-second-run-unbranched":
                r["branched"] = 0
                r["win_n"] = 2
        if case_name == "strict-second-run-unbranched":
            tree_r1[0]["win_row"] = 0
            tree_r1[1]["win_row"] = 1
        lin = lin[:2] + lin_r1
        tree = tree[:3] + tree_r1
    elif case_name == "strict-last-round-missing":
        lin = lin[:2]
        tree = tree[:3]
    elif case_name == "strict-both-same-truncated":
        lin = lin[:1]
        tree = tree[:1]
    elif case_name in ("default-last-window-uncommitted", "strict-last-window-uncommitted"):
        for rec in lin + tree:
            if rec["round"] == 2:
                rec["committed"] = 0
        if case_name == "default-last-window-uncommitted":
            require_tree = False
            pos_min = None
            pos_max = None
    elif case_name in ("qsa-bad-one-default", "qsa-bad-one-strict", "qsa-bad-both-default"):
        tree[0]["layers"][3]["qsa"]["h"] = "1345678933456789"
        tree[0]["layers"][3]["qsa"]["bad"] = 1
        if case_name == "qsa-bad-both-default":
            lin[0]["layers"][3]["qsa"] = copy.deepcopy(tree[0]["layers"][3]["qsa"])
        if case_name != "qsa-bad-one-strict":
            require_tree = False
            pos_min = None
            pos_max = None
    elif case_name == "qsa-legitimate-strict":
        tree[0]["layers"][3]["qsa"]["h"] = "1345678933456789"
    elif case_name == "token-flip-strict":
        tree[0]["argmax_tok"] = 2
    elif case_name == "top1-flip-strict":
        tree[0]["top1_logit_bits"] = "41000042"
    elif case_name == "strict-linear-diff-rejected":
        tree = copy.deepcopy(lin)
        tree[0]["argmax_tok"] = 999

    summary = compare.compare_captures(
        lin, tree, main_path_only=True, require_tree=require_tree, pos_min=pos_min, pos_max=pos_max
    )
    assert summary.verdict == expected_verdict, f"{case_name}: got {summary}"
    assert summary.kind == expected_kind, f"{case_name}: got {summary}"
    assert summary.tree_branched_positions == expected_branched, f"{case_name}: got {summary}"

    lin_p = _write_jsonl(tmp_path / f"{case_name}_lin.jsonl", lin)
    tree_p = _write_jsonl(tmp_path / f"{case_name}_tree.jsonl", tree)
    extra: list[str] = []
    if require_tree:
        extra.append("--require-tree")
    if pos_min is not None:
        extra.extend(["--pos-min", str(pos_min)])
    if pos_max is not None:
        extra.extend(["--pos-max", str(pos_max)])
    rc, out, payload = _run_cli(lin_p, tree_p, *extra, json_out=tmp_path / f"{case_name}.json")
    assert rc == expected_rc, f"{case_name}: rc={rc} expected={expected_rc}\n{out}"
    assert payload is not None
    assert payload["verdict"] == expected_verdict
    assert payload["kind"] == expected_kind
    assert payload["tree_branched_positions"] == expected_branched


def test_slice_hygiene_and_clean_architecture() -> None:
    headers = sorted(
        p for p in SLICE_DIR.rglob("*") if p.is_file() and p.suffix in (".hpp", ".inc")
    )
    assert len(headers) >= 8
    for hdr in headers:
        raw = hdr.read_bytes()
        assert b"\r" not in raw, f"CR found in {hdr}"
        rel = hdr.relative_to(SLICE_DIR).as_posix()
        text = raw.decode("utf-8")
        if rel.startswith("domain/"):
            assert "adapters/" not in text and "diagnostics/" not in text and "policy/" not in text
            assert "cuda_runtime" not in text
        if rel.startswith("policy/"):
            assert "adapters/" not in text and "diagnostics/" not in text
            assert "cuda_runtime" not in text

    # Keep compare.py concise and modular (split layer_checks.py + stream_checks.py).
    assert len((SLICE_DIR / "compare.py").read_text(encoding="utf-8").splitlines()) < 500


def test_patch_applies_to_registered_predecessors():
    check_roundtrip(PATCH_PATH.resolve(), tuple(EXPECTED_PATCH_FILES))


def test_branch_capture_keeps_the_configured_arithmetic_and_limits_output():
    key = "MOE_TURBO_BRANCH_DIVERGE"
    assert key not in environment(Plan(), {key: "capture=elsewhere"})
    env = environment(Plan(experiments=["diverge-native"]), {})
    assert env[key] == "conv_fma_sym=1,q80_mma=native"
    branch_capture(env, "control-25", 16384, 12)
    assert env[key] == (
        "conv_fma_sym=1,q80_mma=native,capture=.work/state-probe/control-25/branches.jsonl,"
        "pos_min=16384,max_rounds=12"
    )
    with pytest.raises(ValueError):
        Plan(experiments=["diverge-conv", "diverge-mma"])
    for name, rounds in (("../r", 1), ("x,capture=elsewhere", 1), ("a", 0), ("a", 257)):
        with pytest.raises(ValueError):
            branch_capture({}, name, 16384, rounds)
