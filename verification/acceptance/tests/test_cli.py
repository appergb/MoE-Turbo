"""End-to-end CLI tests for verification.acceptance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from verification.acceptance.cli import run_cli

from .fixtures import make_config, make_plan, make_ready, make_sample, write_jsonl


def test_cli_evaluate_pass_fail_incomplete_and_json_out(tmp_path: Path) -> None:
    ok_file = write_jsonl(
        tmp_path / "ok.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1, input_tokens=2048, output_tokens=128, prefill_ms=500.0, decode_ms=640.0),
            make_sample(run=1, index=2, input_tokens=2048, output_tokens=128, prefill_ms=500.0, decode_ms=640.0),
        ],
    )
    out_json = tmp_path / "out.json"
    rc_pass = run_cli(
        [
            "evaluate",
            str(ok_file),
            "--min-repeats",
            "2",
            "--min-prefill-tps",
            "3000",
            "--min-decode-tps",
            "150",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc_pass == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["verdict"] == "pass"
    assert data["single_decode"]["overall"]["decode_tps"]["total_tokens_per_s"] == 200.0

    # Default min_repeats=10 -> incomplete (exit 2)
    rc_inc = run_cli(["evaluate", str(ok_file)])
    assert rc_inc == 2

    # Missing file -> incomplete (exit 2)
    rc_missing = run_cli(["evaluate", str(tmp_path / "nonexistent.jsonl")])
    assert rc_missing == 2

    # Threshold failure -> fail (exit 1)
    rc_fail = run_cli(["evaluate", str(ok_file), "--min-repeats", "2", "--min-decode-tps", "500"])
    assert rc_fail == 1


def test_cli_module_entrypoint_compare(tmp_path: Path) -> None:
    base = write_jsonl(
        tmp_path / "base.jsonl",
        [
            make_config(plan=make_plan(strategy="baseline", draft="off", window=1)),
            make_ready(),
            make_sample(run=0, index=1, input_label="x1", output_label="y1", prefill_ms=1000.0, decode_ms=1000.0),
        ],
    )
    cand = write_jsonl(
        tmp_path / "cand.jsonl",
        [
            make_config(plan=make_plan(strategy="doorbell", draft="mtp", window=4)),
            make_ready(),
            make_sample(run=0, index=1, input_label="x1", output_label="y1", prefill_ms=500.0, decode_ms=500.0),
        ],
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "verification.acceptance",
            "compare",
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--min-repeats",
            "1",
            "--print-json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["command"] == "compare"
    assert payload["verdict"] == "pass"
    assert payload["determinism"]["matched_pairs"] == 1
