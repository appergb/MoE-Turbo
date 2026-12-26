"""Offline C++ contracts, CUDA syntax, and reversible gather hook checks."""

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
SLICE = ROOT / "inference/prefill/gather"
VERIFY = ROOT / "verification/prefill/gather"
PATCH = ROOT / "upstream/patches/prefill-gather.patch"
WORK = ROOT / ".work/gather-probe"


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def test_vertical_slice_layout_and_hygiene() -> None:
    expected = [
        "domain/types.hpp",
        "domain/ports.hpp",
        "adapters/env_config.hpp",
        "eligibility/gate.hpp",
        "reorder/token_sorter.hpp",
        "telemetry/tracker.hpp",
        "runtime.hpp",
        "kernels.cuh",
    ]
    for rel in expected:
        assert (SLICE / rel).is_file(), f"missing slice header: {rel}"

    bare_minmax = re.compile(r"(?<!\()std::(?:min|max)\s*(?:<[^>]+>)?\s*\(")
    for rel in expected:
        text = (SLICE / rel).read_text("utf-8")
        assert "\r\n" not in text, f"{rel} must use LF line endings"
        assert bare_minmax.search(text) is None, (
            f"{rel} contains Windows NOMINMAX-unsafe bare std::min/std::max"
        )
        if rel.endswith(".hpp"):
            assert "cuda_runtime.h" not in text, (
                f"host header {rel} must not include cuda_runtime.h"
            )
            assert "__global__" not in text, f"host header {rel} must not contain device kernels"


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
        (
            "tsan",
            [
                "-std=c++17",
                "-O1",
                "-g",
                "-fsanitize=thread",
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
        assert "ALL PREFILL GATHER CONTRACT TESTS PASSED" in run.stdout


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
    assert "[PASS] gather CUDA stub host syntax/instantiation check" in proc.stdout
    assert "[PASS] gather CUDA stub device-sm89 syntax/instantiation check" in proc.stdout


def test_patch_applies_cleanly_forward_and_reverse() -> None:
    assert PATCH.is_file(), "missing upstream/patches/prefill-gather.patch"
    patch_bytes = PATCH.read_bytes()
    assert b"\r\n" not in patch_bytes, "patch must use LF line endings"

    assert patch_bytes.count(b"try_build_monotonic_csr(") == 2
    assert b"try_launch_cuda_moe_gather_add(" in patch_bytes
    check_roundtrip(PATCH, ("engine/src/poly/engine.cpp", "engine/src/poly/kernels.cu"))


def test_gather_uses_only_selected_mode():
    key = "MOE_TURBO_PREFILL_GATHER"
    assert key not in environment(Plan(), {key: "1"})
    for mode in ("cs", "l2", "order", "reverse", "narrow"):
        assert "trace=1" in environment(Plan(experiments=[f"gather-{mode}"]), {})[key]
    with pytest.raises(ValueError, match="one prefill gather"):
        Plan(experiments=["gather-order", "gather-cs"])
