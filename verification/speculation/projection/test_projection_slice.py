"""Offline contracts, CUDA front-end syntax, and reversible hook checks for
the speculative-verification Q8 projection prefetch slice."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLICE = ROOT / "inference/speculation/projection"
VERIFY = ROOT / "verification/speculation/projection"
PATCH = ROOT / "upstream/patches/verify-q8.patch"
WORK = ROOT / ".work/verify-q8"
ENGINE_FILES = (
    "engine/src/poly/engine.cpp",
    "engine/src/poly/engine.hpp",
    "engine/src/poly/kernels.cu",
    "engine/src/poly/qwen4.cpp",
)


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def test_vertical_slice_layout_and_hygiene() -> None:
    for rel in (
        "verify_q8_types.hpp",
        "verify_q8_policy.hpp",
        "verify_q8_api.hpp",
        "verify_q8_prefetch.cuh",
    ):
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        text = path.read_text("utf-8")
        assert "\r\n" not in text, f"{rel} must use LF line endings"
        assert text.startswith("#pragma once"), f"{rel} must start with #pragma once"
        if rel.endswith(".hpp"):
            assert "cuda_runtime.h" not in text, (
                f"host header {rel} must not include cuda_runtime.h"
            )
            assert "__global__" not in text, f"host header {rel} must not contain device kernels"
    cuh = (SLICE / "verify_q8_prefetch.cuh").read_text("utf-8")
    for needle in (
        "prefetch.global.L2",
        "bell_wait",
        "verify_q8_bell_add",
        "verify_q8_prefetch_only",
    ):
        assert needle in cuh, f"missing kernel marker: {needle}"
    dev = (VERIFY / "verify_q8_device_check.cu").read_text("utf-8")
    for needle in (
        "verify_q8_bell_add",
        "verify_q8_prefetch_only",
        "mmvq_multi",
        "ExpertBell",
        "--require-speedup",
        "kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 15}",
    ):
        assert needle in dev, f"device check missing coverage marker: {needle}"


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
            [
                cc,
                *flags,
                "-I",
                str(SLICE),
                str(VERIFY / "contract.cpp"),
                "-pthread",
                "-o",
                str(exe),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build.returncode == 0, f"{label} build failed:\n{build.stdout}{build.stderr}"
        run = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
        assert run.returncode == 0, f"{label} run failed:\n{run.stdout}{run.stderr}"
        assert "verify_q8_projection_contract: PASS" in run.stdout


def test_cuda_compile_stub_sm89() -> None:
    if shutil.which("clang++") is None:
        pytest.skip("clang++ not available")
    proc = subprocess.run(
        [sys.executable, str(VERIFY / "compile_stub_check.py")],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"compile_stub_check failed:\n{proc.stdout}{proc.stderr}"
    assert "[PASS] verify-q8 CUDA stub host syntax/instantiation check" in proc.stdout
    assert "[PASS] verify-q8 CUDA stub device-sm89 syntax/instantiation check" in proc.stdout


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/verify-q8.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == list(ENGINE_FILES)
    for needle in (
        'include "inference/speculation/projection/verify_q8_types.hpp"',
        'include "inference/speculation/projection/verify_q8_policy.hpp"',
        'include "inference/speculation/projection/verify_q8_prefetch.cuh"',
        "verify_q8_report_telemetry",
        "verify_q8_bell_add",
        "verify_q8_pending_",
        "build_prefetch_desc",
        "note_hit",
        "note_fallback",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text, "environment parsing belongs to the slice policy only"
    assert "next_layer(il)" not in text
    assert text.count("verify_q8_bell_add(") == 1, "one bell_add hook site expected"


def test_ordered_projection_patch_can_be_reversed() -> None:
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH, ENGINE_FILES)


def test_verify_prefetch_does_not_conflict_with_alternate_bell_paths() -> None:
    from inference.execute.polystrata import environment
    from inference.placement.plan import Plan

    flag = "MOE_TURBO_VERIFY_Q8"
    assert flag not in environment(Plan(), {flag: "1"})
    for key, budget in (("verify-q8", 24), ("verify-q8-8", 8), ("verify-q8-16", 16)):
        got = environment(Plan(experiments=[key]), {})
        assert got[flag] == "1" and got[flag + "_BUDGET_MIB"] == str(budget)
        for conflict in ("bell-fan", "bell-staged", "bell-profile"):
            with pytest.raises(ValueError, match="original Bell"):
                Plan(experiments=[key, conflict])
    with pytest.raises(ValueError, match="one Q8 prefetch"):
        Plan(experiments=["verify-q8", "verify-q8-8"])


def test_hint_spacing_is_opt_in_and_independent_of_grid_and_budget():
    from inference.execute.polystrata import environment
    from inference.placement.plan import Plan

    key = "MOE_TURBO_PROJECTION_SPACING"
    assert key not in environment(Plan(), {key: "32"})
    for stride in ("32", "64"):
        option = "projection-step-" + stride
        with pytest.raises(ValueError, match="Q8 prefetch budget"):
            Plan(experiments=[option])
        plan = Plan(experiments=["verify-q8", "projection-ctas-8", option])
        assert environment(plan, {})[key] == stride
    with pytest.raises(ValueError, match="one projection spacing"):
        Plan(experiments=["verify-q8", "projection-step-64", "projection-step-32"])


def test_parallel_hints_require_one_explicit_budget_and_a_valid_grid():
    from inference.execute.polystrata import environment
    from inference.placement.plan import Plan

    key = "MOE_TURBO_VERIFY_Q8_GRID"
    assert key not in environment(Plan(), {key: "8"})
    for blocks in (2, 4, 8, 16):
        grid = f"projection-ctas-{blocks}"
        with pytest.raises(ValueError, match="Q8 prefetch budget"):
            Plan(experiments=[grid])
        env = environment(Plan(experiments=["verify-q8-16", grid]), {})
        assert env[key] == str(blocks) and env["MOE_TURBO_VERIFY_Q8_BUDGET_MIB"] == "16"
    with pytest.raises(ValueError, match="one projection grid"):
        Plan(experiments=["verify-q8", "projection-ctas-2", "projection-ctas-4"])
