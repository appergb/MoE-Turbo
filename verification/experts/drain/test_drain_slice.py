"""Offline policy/concurrency contracts, parity source syntax check and patch
roundtrip for the cold-expert drain scheduler slice."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import LOCKED_ENGINE, check_roundtrip
from windows.launch.composition import Application

ROOT = Path(__file__).resolve().parents[3]
SLICE = ROOT / "inference/experts/drain"
VERIFY = ROOT / "verification/experts/drain"
PATCH = ROOT / "upstream/patches/cold-drain.patch"
WORK = ROOT / ".work/tests/cold-drain"
ENGINE_FILES = ("engine/src/poly/cpu_experts.cpp",)


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, (
        f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}{proc.stderr}"
    )
    return proc.stdout + proc.stderr


def test_vertical_slice_layout_and_hygiene() -> None:
    for rel in ("policy.hpp", "plan.hpp", "runtime.hpp"):
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use LF line endings"
        assert raw.decode("utf-8").startswith("#pragma once")
        text = raw.decode("utf-8")
        assert "cuda_runtime.h" not in text
        assert "#include <chrono" not in text, f"{rel} must not time tasks"
    policy = (SLICE / "policy.hpp").read_text("utf-8")
    for needle in (
        "MOE_TURBO_COLD_DRAIN",
        "Mode::Observe",
        "fine=",
        "slow_div",
        "tail_factor",
        "legacy_claim_env",
        "trace",
        "slow_claims",
    ):
        assert needle in policy, f"missing policy marker: {needle}"
    plan = (SLICE / "plan.hpp").read_text("utf-8")
    for needle in (
        "make_plan",
        "choose_chunk",
        "claim_units",
        "fetch_add",
        "tail_units",
        "slow_chunk",
        "gu_unit_span",
        "down_unit_span",
    ):
        assert needle in plan, f"missing plan marker: {needle}"
    runtime = (SLICE / "runtime.hpp").read_text("utf-8")
    for needle in (
        "CoreTopology",
        "GetCurrentProcessorNumberEx",
        "run_worker",
        "run_units",
        "note_claim",
        "note_worker",
    ):
        assert needle in runtime, f"missing runtime marker: {needle}"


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
def test_policy_and_stress_contract(label: str, flags: list[str]) -> None:
    cc = _compiler()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"contract-{label}-", dir=WORK) as td:
        exe = Path(td) / f"contract_{label}"
        _run(
            [cc, *flags, "-pthread", "-I", str(SLICE), str(VERIFY / "contract.cpp"), "-o", str(exe)]
        )
        out = _run([str(exe)])
        assert "cold_drain_contract: PASS" in out


def test_parity_source_syntax_against_pinned_headers() -> None:
    engine = LOCKED_ENGINE
    if not (engine / "src/poly/cpu_experts.hpp").is_file():
        pytest.skip("Pinned engine headers not present")
    cc = _compiler()
    _run(
        [
            cc,
            "-std=c++20",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-I",
            str(ROOT),
            "-I",
            str(engine / "include"),
            "-I",
            str(engine / "src/poly"),
            "-I",
            str(SLICE),
            str(VERIFY / "parity.cpp"),
        ]
    )


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/cold-drain.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == list(ENGINE_FILES)
    for needle in (
        'include "inference/experts/drain/runtime.hpp"',
        "drain_probe = wave && moe_turbo::drain::probe_enabled()",
        "make_plan(drain_cfg",
        "note_plan(drain_plan, drain_active)",
        "gu_rows = [&](int slot, int r0, int r1, int units)",
        "down_rows = [&](int r0, int r1)",
        "moe_turbo::drain::run_units(workers, drain_plan, gu_rows, down_rows)",
        "leftp[u].store(drain_plan.gu.units_per_run",
        "fetch_sub(units, std::memory_order_acq_rel)",
        "wave_dispatches.fetch_add(1",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text, "environment parsing belongs to the slice policy only"
    assert "chrono" not in text and "steady_clock" not in text, "no timers in the hot path"
    assert text.count("const auto gu_rows =") == 1
    assert text.count("const auto down_rows =") == 1


def test_patch_reverse_on_the_pinned_cpu_expert_path():
    check_roundtrip(PATCH, ENGINE_FILES)


def test_cpu_drain_is_opt_in_and_diagnostics_are_separate(tmp_path):
    key = "MOE_TURBO_COLD_DRAIN"
    assert key not in environment(Plan(), {key: "1"})
    plan = Plan(experiments=["cold-wave", "cold-drain"])
    assert environment(plan, {})[key] == "1"
    trace = Plan(experiments=["drain-trace", "cold-wave", "drain-fine"])
    assert environment(trace, {})[key] == "1,fine=4,trace=1"
    assert Application(tmp_path).instrumentation(trace) == "drain-trace"
    assert Application(tmp_path).instrumentation(plan) is None
    with pytest.raises(ValueError, match="requires cold-wave"):
        Plan(experiments=["cold-drain"])
    with pytest.raises(ValueError, match="one CPU tail"):
        Plan(experiments=["cold-wave", "cold-drain", "drain-fine"])
    with pytest.raises(ValueError, match="same-layer prefetch"):
        Plan(experiments=["cold-wave", "cold-drain", "stripe-prefetch"])
    with pytest.raises(ValueError, match="runahead"):
        Plan(experiments=["cold-wave", "cold-drain", "cold-next"])
    with pytest.raises(ValueError, match="worker_tail"):
        Plan(experiments=["cold-wave", "cold-drain"], worker_tail=1)
