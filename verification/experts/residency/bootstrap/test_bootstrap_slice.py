"""Offline contracts, patch roundtrip, and trace-replay hygiene for the
post-prefill expert residency bootstrap ordering slice."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SLICE = ROOT / "inference/experts/residency/bootstrap"
VERIFY = ROOT / "verification/experts/residency/bootstrap"
PATCH = ROOT / "upstream/patches/residency-bootstrap.patch"
WORK = ROOT / ".work/bootstrap-contract"
ENGINE_FILES = ("engine/src/poly/engine.cpp", "engine/src/poly/engine.hpp")


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def test_vertical_slice_layout_and_hygiene() -> None:
    for rel in ("policy.hpp", "runtime.hpp"):
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        text = path.read_text("utf-8")
        assert "\r\n" not in text, f"{rel} must use LF line endings"
        assert text.startswith("#pragma once"), f"{rel} must start with #pragma once"
        assert "cuda_runtime.h" not in text, f"host header {rel} must not include cuda_runtime.h"
        assert "__global__" not in text, f"host header {rel} must not contain device kernels"
    policy = (SLICE / "policy.hpp").read_text("utf-8")
    for needle in (
        "MOE_TURBO_RESIDENCY_BOOTSTRAP",
        "half_rows",
        "min_rows",
        "kMaxStateBytes",
        "kCellBytes",
    ):
        assert needle in policy, f"missing policy marker: {needle}"
    runtime = (SLICE / "runtime.hpp").read_text("utf-8")
    for needle in (
        "begin_prompt",
        "end_prompt",
        "abort_prompt",
        "observe_layer",
        "reorder_loan_entries",
        "render_report",
        "planned_moved",
        "applied_first_batch",
    ):
        assert needle in runtime, f"missing runtime marker: {needle}"
    assert "#include <cuda" not in runtime + policy and '#include "cuda' not in runtime + policy


@pytest.mark.parametrize(
    ("label", "flags"),
    [
        ("cpp20", ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]),
        ("cpp17", ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]),
        (
            "asan-ubsan",
            [
                "-std=c++17",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
            ],
        ),
    ],
)
def test_contract_cpp(label: str, flags: list[str]) -> None:
    cc = _compiler()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"contract-{label}-", dir=WORK) as td:
        exe = Path(td) / f"contract_{label}"
        build = subprocess.run(
            [cc, *flags, "-I", str(ROOT), str(VERIFY / "contract.cpp"), "-o", str(exe)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build.returncode == 0, f"{label} build failed:\n{build.stdout}{build.stderr}"
        run = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
        assert run.returncode == 0, f"{label} run failed:\n{run.stdout}{run.stderr}"
        assert "residency_bootstrap_contract: PASS" in run.stdout


def test_trace_eval_is_private_and_causal(tmp_path: Path) -> None:
    # Synthetic MTHOT-only fixture: non-MTHOT lines (including private-looking text)
    # must be ignored and never emitted; repeated recent experts should rank first.
    log = tmp_path / "synthetic.log"

    def mthot(round_idx: int, resident: int) -> str:
        parts = []
        for layer in range(40):
            for k in range(8):
                idx = layer * 256 + k
                parts.append(f"{idx},1,{resident if (layer + k + round_idx) % 3 else 1 - resident}")
        return "MTHOT " + " ".join(parts) + "\n"

    lines = [
        "prompt_secret_should_not_be_read\r\n",
        mthot(0, 0),
        mthot(1, 1),
        "trailing private answer text\n",
    ]
    log.write_text("".join(lines), encoding="utf-8")
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "verification.experts.residency.bootstrap.trace_eval",
            str(log),
            "--json-out",
            str(out),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text("utf-8"))
    assert "synthetic.log" in payload
    entry = payload["synthetic.log"]
    assert entry["is_counterfactual"] is True
    assert entry["rounds"] == 2 and entry["total_rows"] == 2
    assert "prompt_secret" not in out.read_text("utf-8")
    for pred in entry["predictors"].values():
        assert "recall_64" in pred["all"]


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/residency-bootstrap.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == list(ENGINE_FILES)
    for needle in (
        'include "inference/experts/residency/bootstrap/runtime.hpp"',
        "residency_bootstrap_ = std::make_unique",
        "residency_bootstrap_->begin_prompt",
        "residency_bootstrap_->observe_layer",
        "residency_bootstrap_->reorder_loan_entries",
        "b->end_prompt()",
        "b->abort_prompt()",
        "residency_bootstrap_->reset_request",
        "residency_bootstrap_->note_failure",
        "residency_bootstrap_->report",
        "BootstrapReadAbortGuard",
        "BootstrapEndPromptGuard",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text, "environment parsing belongs to the slice policy only"
    assert text.count("observe_layer(") == 3, "three prefill count-loop observation hooks expected"
    assert text.count("reorder_loan_entries(") == 1


def test_patch_forward_reverse_against_ordered_sources() -> None:
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH, ENGINE_FILES)
    assert PATCH.read_text(encoding="utf-8").count("bootstrap_read_guard.completed = true") == 2


def test_return_order_is_exclusive_and_explicit() -> None:
    from inference.execute.polystrata import environment
    from inference.placement.features import LOAN_ORDER
    from inference.placement.plan import Plan

    key = "MOE_TURBO_RESIDENCY_BOOTSTRAP"
    assert key not in environment(Plan(), {key: "1"})
    assert (
        len(
            {
                environment(Plan(experiments=[name, "residency-epoch"]), {})[key]
                for name in LOAN_ORDER
            }
        )
        == 4
    )
    with pytest.raises(ValueError, match="one expert return order"):
        Plan(experiments=["loan-recent", "loan-observe"])


def test_trace_learns_from_every_previous_round_exactly_once(tmp_path: Path, monkeypatch):
    from verification.experts.residency.bootstrap import trace_eval

    def row(e):
        return "MTHOT " + " ".join(
            f"{layer * 256 + e + i},1,0" for layer in range(40) for i in range(8)
        )

    p = tmp_path / "signal.log"
    p.write_text("\n".join([row(0), row(32), row(32)]), encoding="utf-8")
    observed = []
    original = trace_eval.DecayState.observe_round

    def trace_pass(self, entries, rows):
        if self.half == 16:
            observed.append((entries[0][0], rows))
        original(self, entries, rows)

    monkeypatch.setattr(trace_eval.DecayState, "observe_round", trace_pass)
    trace_eval.evaluate(p)
    assert observed == [(0, 1), (32, 1), (32, 1)]
