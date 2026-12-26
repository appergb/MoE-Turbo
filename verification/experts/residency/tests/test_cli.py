"""End-to-end CLI, dependency injection, honesty, and error-handling tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from verification.experts.residency.cli import run_cli
from verification.experts.residency.domain.models import TraceData

from .fixtures import (
    build_trace_from_rounds,
    make_synthetic_workload_rounds,
    write_mthot_log,
)


def _write_default_40_layer_log(path: Path, secret: str) -> Path:
    rounds = make_synthetic_workload_rounds(
        24,
        seed=11,
        num_layers=40,
        experts_per_layer=256,
        top_k=8,
        rows_per_round=2,
        hot_set_size=14,
        shift_at=14,
    )
    return write_mthot_log(
        path,
        rounds,
        prefix_fn=lambda r: "[stderr] " if r % 3 == 0 else "",
        noise_before=[f"PROMPT_TEXT: {secret}"],
    )


def test_cli_all_subcommands_json_and_text_honesty(tmp_path: Path, capsys):
    secret = "TOP_SECRET_PROMPT_STRING_999"
    log_path = _write_default_40_layer_log(tmp_path / "trace.log", secret)

    # 1. observe (--print-json + --json-out)
    obs_json_path = tmp_path / "obs.json"
    rc = run_cli(
        [
            "observe",
            str(log_path),
            "--range",
            "0:24",
            "--warmup",
            "4",
            "--json-out",
            str(obs_json_path),
            "--print-json",
        ]
    )
    assert rc == 0
    obs = json.loads(capsys.readouterr().out)
    assert obs["kind"] == "observed_trace"
    assert obs["is_counterfactual"] is False
    assert obs["window"]["evaluated_rounds"] == 20
    assert obs_json_path.is_file()
    raw_obs_text = obs_json_path.read_text(encoding="utf-8")
    assert secret not in raw_obs_text
    assert "tok/s" not in raw_obs_text.lower() or "not measured" in raw_obs_text.lower()

    # 2. replay (human text summary)
    rc = run_cli(
        [
            "replay",
            str(log_path),
            "--warmup",
            "4",
            "--scope",
            "global",
            "--budget",
            "640",
            "--half-life",
            "64",
            "--duplicate-discount",
            "50",
            "--trades",
            "32",
            "--ranker",
            "cpp-async",
        ]
    )
    assert rc == 0
    rep_out = capsys.readouterr().out
    assert "COUNTERFACTUAL CAUSAL REPLAY" in rep_out
    assert "Real Observed Reference" in rep_out
    assert secret not in rep_out

    # 3. sweep (--print-json)
    rc = run_cli(
        [
            "sweep",
            str(log_path),
            "--warmup",
            "4",
            "--scope",
            "per-layer",
            "--per-layer-budget",
            "16",
            "--half-lives",
            "64,128",
            "--discounts",
            "0,100",
            "--trades-list",
            "0,32",
            "--baseline-half-life",
            "128",
            "--baseline-discount",
            "0",
            "--baseline-trades",
            "32",
            "--print-json",
        ]
    )
    assert rc == 0
    swp = json.loads(capsys.readouterr().out)
    assert swp["kind"] == "counterfactual_sweep"
    assert swp["is_counterfactual"] is True
    assert swp["observed_reference"]["is_counterfactual"] is False
    assert len(swp["entries"]) == 8
    assert sum(1 for e in swp["entries"] if e["is_baseline"]) == 1

    # 4. predict (--print-json)
    rc = run_cli(
        [
            "predict",
            str(log_path),
            "--warmup",
            "4",
            "--scope",
            "per-layer",
            "--per-layer-budget",
            "8",
            "--target",
            "cold-prefetch",
            "--predictors",
            "recency-ewma,last-round,markov",
            "--print-json",
        ]
    )
    assert rc == 0
    prd = json.loads(capsys.readouterr().out)
    assert prd["kind"] == "counterfactual_prediction"
    assert prd["is_counterfactual"] is True
    assert [r["predictor"] for r in prd["results"]] == [
        "recency-ewma",
        "last-round",
        "markov",
    ]


def test_cli_returns_exit_code_2_on_corrupt_or_invalid_args(tmp_path: Path, capsys):
    corrupt = tmp_path / "bad.log"
    corrupt.write_bytes(b"MTHOT 0,1,1 5,1,9\n")
    assert run_cli(["observe", str(corrupt)]) == 2
    assert "resident flag" in capsys.readouterr().err

    missing = tmp_path / "missing.log"
    assert run_cli(["observe", str(missing)]) == 2
    assert "not found" in capsys.readouterr().err

    valid = _write_default_40_layer_log(tmp_path / "ok.log", "x")
    assert run_cli(["observe", str(valid), "--range", "10:5"]) == 2
    assert run_cli(["replay", str(valid), "--budget", "400", "--init-mode", "warmup-observed"]) == 2
    assert run_cli(["replay", str(valid), "--scope", "per-layer", "--budget", "401"]) == 2


def test_cli_dependency_injection_with_fake_ports(capsys):
    rounds = make_synthetic_workload_rounds(
        6, seed=3, num_layers=40, experts_per_layer=256, top_k=8, rows_per_round=1
    )
    fake_trace = build_trace_from_rounds(rounds)
    written_reports: list[dict[str, Any]] = []

    class FakeReader:
        def read(self, path: Path, *, max_line_bytes: int) -> TraceData:
            assert max_line_bytes > 0
            return fake_trace

    class FakeWriter:
        def write_json(self, path: Path, report: dict[str, Any]) -> None:
            written_reports.append(report)

        def render_summary(self, report: dict[str, Any]) -> str:
            return f"RENDERED:{report['kind']}:{report['window']['evaluated_rounds']}"

    rc = run_cli(
        ["observe", "virtual.log", "--warmup", "1"],
        reader=FakeReader(),
        writer=FakeWriter(),
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == "RENDERED:observed_trace:5"
    assert written_reports == []
