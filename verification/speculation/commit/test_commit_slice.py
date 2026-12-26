"""Offline contract, patch-hygiene, and round-trip apply tests for DFlash2 branch commit alignment."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLICE_DIR = ROOT / "inference/speculation/commit"
CONTRACT_CPP = Path(__file__).resolve().parent / "contract.cpp"
PATCH_PATH = ROOT / "upstream/patches/branch-commit.patch"

EXPECTED_HEADERS = (
    "domain/types.hpp",
    "domain/ports.hpp",
    "policy/commit_validator.hpp",
    "policy/commit_policy.hpp",
    "diagnostics/slot_audit.hpp",
    "diagnostics/commit_tracker.hpp",
    "adapters/env_config.hpp",
    "adapters/cuda_before.inc",
    "adapters/cuda_after.inc",
    "runtime.hpp",
)

EXPECTED_PATCHED_FILES = (
    "engine/src/poly/main.cpp",
    "engine/src/poly/qwen4.cpp",
    "engine/src/poly/qwen4.cu",
    "engine/src/poly/qwen4_kernels.hpp",
    "engine/src/poly/qwen4_qsa_idx_f16.cu",
    "engine/src/poly/engine.cpp",
)


def _find_cxx() -> str:
    for candidate in ("clang++", "g++", "c++"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    pytest.skip("No C++20 host compiler found in PATH")
    raise AssertionError("unreachable")


def _extract_patched_files(patch_text: str) -> list[str]:
    files: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("diff --git a/"):
            rest = line[len("diff --git a/") :]
            rel = rest.split(" b/", 1)[0]
            files.append(rel)
    return files


def test_commit_headers_and_cpp20_contracts(tmp_path: Path) -> None:
    for rel in EXPECTED_HEADERS:
        hdr = SLICE_DIR / rel
        assert hdr.is_file(), f"Missing commit slice header: {hdr}"
        assert b"\r" not in hdr.read_bytes(), f"CRLF found in header: {hdr}"

    cxx = _find_cxx()
    binary = tmp_path / "branch_commit_contract"
    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-Wshadow",
        f"-I{ROOT}",
        str(CONTRACT_CPP),
        "-o",
        str(binary),
    ]
    proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C++20 compile failed:\n{proc.stderr}"

    run_proc = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0, (
        f"Contract binary failed:\n{run_proc.stdout}\n{run_proc.stderr}"
    )
    assert "PASSED" in run_proc.stdout


def test_patch_format_and_scope() -> None:
    assert PATCH_PATH.is_file(), f"Missing patch: {PATCH_PATH}"
    raw = PATCH_PATH.read_bytes()
    assert raw, "branch-commit.patch is empty"
    assert b"\r" not in raw, "branch-commit.patch must use LF line endings only"

    text = raw.decode("utf-8")
    patched = tuple(_extract_patched_files(text))
    assert patched == EXPECTED_PATCHED_FILES, f"Unexpected patch file list: {patched}"

    assert "inference/speculation/commit/runtime.hpp" in text
    assert "q4_conv4_dot_ordered" in text
    assert "UNIFORM_COMMITTED" in text
    assert "validate_tree_commit" in text
    assert "p.idx[i] < 0 || p.idx[i] >= win_" in text
    for f in ("cuda_before.inc", "cuda_after.inc"):
        assert text.count("adapters/" + f) == 1
    pre = (SLICE_DIR / "adapters/cuda_before.inc").read_text(encoding="utf-8")
    assert pre.index("kv_ring() != 0") < pre.index("cudaMemcpy(")
    assert "should_run_engine_audit" in pre


def test_commit_hooks_against_ordered_sources() -> None:
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH_PATH, EXPECTED_PATCHED_FILES)


def test_audit_controls_are_opt_in_mutually_exclusive_and_diagnostic(tmp_path):
    from inference.execute.polystrata import environment
    from inference.placement.features import COMMIT_MODES
    from inference.placement.plan import Plan
    from windows.launch.composition import Application

    key = "MOE_TURBO_BRANCH_COMMIT"
    assert key not in environment(Plan(), {key: "1"})
    app = Application(tmp_path)
    for mode in COMMIT_MODES:
        plan = Plan(experiments=[mode])
        assert "trace=1" in environment(plan, {})[key]
        assert app.instrumentation(plan) == mode
    with pytest.raises(ValueError, match="one commit"):
        Plan(experiments=["commit-trace", "commit-audit"])
