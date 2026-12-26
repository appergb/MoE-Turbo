"""Offline verification suite for the inference/prefill/streaming vertical slice."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLICE_DIR = ROOT / "inference/prefill/streaming"
VERIFY_DIR = ROOT / "verification/prefill/streaming"
PATCH_PATH = ROOT / "upstream/patches/prefill-streaming.patch"
WORK = ROOT / ".work/prefill-streaming-lab"


def _compiler() -> str:
    for candidate in ("clang++", "c++", "g++"):
        found = shutil.which(candidate)
        if found:
            return found
    pytest.skip("No C++ compiler found")


def test_slice_hygiene_and_clean_architecture() -> None:
    headers = sorted(SLICE_DIR.rglob("*.hpp"))
    assert len(headers) >= 7
    forbidden_includes = (
        "#include <cuda",
        '#include "cuda',
        "#include <hip",
        "#include <windows.h>",
        "#include <Windows.h>",
    )
    bare_minmax = re.compile(r"(?<!\()\bstd::(min|max)\b")

    for hdr in headers:
        raw = hdr.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {hdr}"
        txt = raw.decode("utf-8")
        code_lines = [line.split("//", 1)[0] for line in txt.splitlines()]
        code_only = "\n".join(code_lines)
        for bad in forbidden_includes:
            assert bad not in code_only, f"Forbidden header {bad!r} in pure host slice {hdr}"
        assert not bare_minmax.search(code_only), (
            f"Bare std::min/std::max (NOMINMAX hazard) in {hdr}"
        )


def test_contract_cpp_standards_and_sanitizers() -> None:
    cxx = _compiler()
    WORK.mkdir(parents=True, exist_ok=True)
    src = VERIFY_DIR / "contract.cpp"
    with tempfile.TemporaryDirectory(prefix="contract-", dir=WORK) as td:
        tmp = Path(td)
        configs = [
            ("cpp17", ["-std=c++17", "-O2"]),
            ("cpp20", ["-std=c++20", "-O2"]),
            ("asan-ubsan", ["-std=c++17", "-O1", "-g", "-fsanitize=address,undefined"]),
            ("tsan", ["-std=c++17", "-O1", "-g", "-fsanitize=thread"]),
        ]
        for name, flags in configs:
            exe = tmp / f"contract_{name}"
            cmd = [
                cxx,
                *flags,
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-pthread",
                "-I",
                str(ROOT),
                str(src),
                "-o",
                str(exe),
            ]
            build = subprocess.run(cmd, text=True, capture_output=True, check=False)
            if build.returncode != 0 and name in ("asan-ubsan", "tsan"):
                pytest.skip(f"{name} runtime unavailable on host toolchain: {build.stderr.strip()}")
            assert build.returncode == 0, f"{name} compile failed:\n{build.stdout}{build.stderr}"
            run = subprocess.run(
                [str(exe)], text=True, capture_output=True, check=False, timeout=60
            )
            assert run.returncode == 0, f"{name} run failed:\n{run.stdout}{run.stderr}"
            assert "[PASS] prefill/streaming contract suite passed" in run.stdout


def test_compile_stub_check() -> None:
    proc = subprocess.run(
        [sys.executable, str(VERIFY_DIR / "compile_stub_check.py")],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"compile_stub_check failed:\n{proc.stdout}{proc.stderr}"


def test_applies_to_ordered_sources():
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH_PATH, ("engine/src/poly/engine.cpp",))
    check_roundtrip(PATCH_PATH.with_name("stream-parity.patch"), ("engine/src/poly/engine.cpp",))
    assert "cuda_backend.inc" in PATCH_PATH.read_text(encoding="utf-8")


def test_transfer_selection():
    from inference.execute.polystrata import environment
    from inference.placement.features import STREAMING
    from inference.placement.plan import Plan

    key = "MOE_TURBO_PREFILL_STREAMING"
    assert key not in environment(Plan(), {key: "1"})
    for flag, value in STREAMING.items():
        plan = Plan(experiments=[flag, "stream-trace"])
        assert environment(plan, {})[key] == value + ",trace=1"
        assert environment(Plan(experiments=[flag]), {})[key] == value

    with pytest.raises(ValueError, match="prefill staging"):
        Plan(experiments=["stream-experts", "aggregate-ring"])
    with pytest.raises(ValueError, match="prefill staging"):
        Plan(experiments=["stream-compact", "stream-no-kick"])
