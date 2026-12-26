"""Offline contracts, CUDA syntax, and reversible hook checks for the residual GR slice."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip

ROOT = Path(__file__).resolve().parents[3]
SLICE = ROOT / "inference/prefill/residual"
VERIFY = ROOT / "verification/prefill/residual"
PATCH = ROOT / "upstream/patches/residual-prefill.patch"
WORK = ROOT / ".work/residual-probe"
ENGINE_FILES = ("qwen4.cpp", "qwen4.cu", "qwen4.hpp")


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def test_vertical_slice_layout_and_hygiene() -> None:
    expected = ("policy.hpp", "exact_gr_api.hpp", "exact_gr.cuh", "orchestration.hpp")
    for rel in expected:
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        text = path.read_text("utf-8")
        assert "\r\n" not in text, f"{rel} must use LF line endings"
        assert text.startswith("#pragma once"), f"{rel} must start with #pragma once"
        if not rel.endswith(".cuh"):
            assert "cuda_runtime.h" not in text, (
                f"host header {rel} must not include cuda_runtime.h"
            )
            assert "__global__" not in text, f"host header {rel} must not contain device kernels"
    api = (SLICE / "exact_gr_api.hpp").read_text("utf-8")
    for name in (
        "write_norm_grouped_2048",
        "norm_q8act_2048",
        "silu_q8act_256",
        "gate_mean_vector_2048",
        "gate_mean_recompute_scalar_2048",
        "gate_mean_recompute_vector_2048",
    ):
        assert name in api, f"missing api declaration: {name}"
    orch = (SLICE / "orchestration.hpp").read_text("utf-8")
    assert "Qwen4::try_gr_residual_up_q8" in orch
    assert "Qwen4::try_gr_residual_exact" in orch
    cuh = (SLICE / "exact_gr.cuh").read_text("utf-8")
    assert re.search(r"\bbool\s+norm_q8act_2048\s*\(", cuh)
    assert not re.search(r"\binline\s+bool\s+norm_q8act_2048\s*\(", cuh), (
        "cross-TU host wrappers must have external linkage"
    )
    dev = (VERIFY / "residual_device_check.cu").read_text("utf-8")
    for needle in (
        "gdn_pair",
        "compare_dev_bits",
        "norm_q8act_2048",
        "silu_q8act_256",
        "gate_mean_recompute_scalar_2048",
        "gate_mean_recompute_vector_2048",
        "q4_gr_write_norm_quant",
        "q4_gr_gate_mean_quant",
        "prepare_q8_act",
        "mul_q8_prepared",
        "--require-speedup",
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
            [cc, *flags, str(VERIFY / "contract.cpp"), "-pthread", "-o", str(exe)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build.returncode == 0, f"{label} build failed:\n{build.stdout}{build.stderr}"
        run = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
        assert run.returncode == 0, f"{label} run failed:\n{run.stdout}{run.stderr}"
        assert "ALL RESIDUAL CONTRACT TESTS PASSED" in run.stdout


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
    assert "[PASS] residual CUDA stub host syntax/instantiation check" in proc.stdout
    assert "[PASS] residual CUDA stub device-sm89 syntax/instantiation check" in proc.stdout
    assert "[PASS] residual orchestration host syntax check" in proc.stdout


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/residual-prefill.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == [
        "engine/src/poly/qwen4.cpp",
        "engine/src/poly/qwen4.cu",
        "engine/src/poly/qwen4.hpp",
    ]
    for needle in (
        'include "inference/prefill/residual/exact_gr.cuh"',
        'include "inference/prefill/residual/orchestration.hpp"',
        "write_norm_grouped_2048",
        "gate_mean_vector_2048",
        "try_gr_residual_exact",
        "try_gr_residual_up_q8",
        "rsd::has_mode(rsd::kModeNormGrouped)",
        "rsd::has_mode(rsd::kModeGateVector)",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text, "environment parsing belongs to the slice policy only"
    assert text.count("try_gr_residual_exact(") == 2, "one declaration and one hook site expected"
    assert text.count("try_gr_residual_up_q8(") == 3, (
        "declaration and two gr_finish hook sites expected"
    )


def test_locked_patch_applies_and_reverses():
    check_roundtrip(PATCH, tuple(f"engine/src/poly/{name}" for name in ENGINE_FILES))
    check_roundtrip(
        ROOT / "upstream/patches/residual-observations.patch", ("engine/src/poly/engine.cpp",)
    )


@pytest.mark.parametrize(
    ("option", "mask"),
    [("gr-norm", "1"), ("gr-quant", "2"), ("gr-up", "4"), ("gr-mean", "8"), ("gr-all", "15")],
)
def test_residual_uses_exactly_one_opt_in_mode(option, mask):
    name = "MOE_TURBO_GR_PREFILL"
    assert name not in environment(Plan(), {name: "15"})
    assert environment(Plan(experiments=[option]), {})[name] == mask
    with pytest.raises(ValueError, match="one GR prefill"):
        Plan(experiments=["gr-mma", option])
    with pytest.raises(ValueError, match="one GR prefill"):
        Plan(experiments=[option, "gr-up" if option != "gr-up" else "gr-all"])
