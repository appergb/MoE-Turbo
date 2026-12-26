"""Offline verification suite for Decode expert residency VRAM reclaim."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

from verification.setup.pinned_sources import check_roundtrip

ROOT = pathlib.Path(__file__).resolve().parents[3]
VERIFY_DIR = ROOT / "verification/experts/reclaim"
PATCH_PATH = ROOT / "upstream/patches/residency-reclaim.patch"

PATCH_TARGETS = (
    "dense_tc.hpp",
    "dense_tc.cu",
    "qwen4_kernels.hpp",
    "qwen4_qsa_select.cu",
    "engine.hpp",
    "engine.cpp",
    "qwen4.hpp",
    "qwen4.cpp",
    "qwen4.cu",
)


def _run_contract(std: str, extra_flags: list[str], tmp_path: pathlib.Path) -> None:
    if not shutil.which("clang++"):
        pytest.skip("The CMake residency_reclaim_contract target covers native MSVC builds")
    exe = tmp_path / f"contract_{std}_{len(extra_flags)}"
    cmd = [
        "clang++",
        f"-std={std}",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_flags,
        f"-I{ROOT}",
        str(VERIFY_DIR / "contract.cpp"),
        "-o",
        str(exe),
    ]
    build = subprocess.run(cmd, check=False, text=True, capture_output=True)
    assert build.returncode == 0, f"Compile failed ({std} {extra_flags}):\n{build.stderr}"
    run = subprocess.run([str(exe)], check=False, text=True, capture_output=True)
    assert run.returncode == 0, (
        f"Contract failed ({std} {extra_flags}):\n{run.stdout}\n{run.stderr}"
    )
    assert "ALL CHECKS PASSED" in run.stdout


@pytest.mark.parametrize(
    ("std", "flags"),
    [
        ("c++17", []),
        ("c++20", []),
        ("c++17", ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
        ("c++17", ["-fsanitize=thread", "-fno-omit-frame-pointer"]),
    ],
)
def test_contract_builds_and_passes(std: str, flags: list[str], tmp_path: pathlib.Path) -> None:
    _run_contract(std, flags, tmp_path)


def test_compile_stub_and_header_hygiene() -> None:
    if not shutil.which("clang++"):
        pytest.skip("clang++ required for the Windows macro stress test")
    res = subprocess.run(
        [sys.executable, str(VERIFY_DIR / "compile_stub_check.py")],
        check=False,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"compile_stub_check failed:\n{res.stdout}\n{res.stderr}"
    assert "PASS" in res.stdout


def test_reclaim_patch_roundtrip() -> None:
    assert b"\r" not in PATCH_PATH.read_bytes()
    check_roundtrip(PATCH_PATH, tuple(f"engine/src/poly/{name}" for name in PATCH_TARGETS))


def test_cuda_device_check_source_hygiene() -> None:
    cu = VERIFY_DIR / "reclaim_device_check.cu"
    raw = cu.read_bytes()
    assert b"\r\n" not in raw, "CRLF found in reclaim_device_check.cu"
    text = raw.decode("utf-8")
    assert "cudaGraphInstantiateWithFlags" in text
    assert "cuMemMap" in text
    assert "EXACT_0_ULP" in text
    assert "ResidencyReclaimRuntime" in text
    assert "size_t(128) << 20" in text
