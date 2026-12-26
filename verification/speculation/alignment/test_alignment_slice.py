"""Offline contract and patch-hygiene tests for DFlash2 branch numerical alignment."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLICE_DIR = ROOT / "inference/speculation/alignment"
CONTRACT_CPP = Path(__file__).resolve().parent / "contract.cpp"
PATCH_PATH = ROOT / "upstream/patches/branch-alignment.patch"

EXPECTED_PATCHED_FILES = (
    "engine/src/poly/cpu_experts.cpp",
    "engine/src/poly/main.cpp",
    "engine/src/poly/qwen4.cpp",
    "engine/src/poly/qwen4.cu",
    "engine/src/poly/qwen4_kernels.hpp",
    "engine/src/poly/qwen4_qsa_select.cu",
    "engine/src/poly/wide_mmvq.cu",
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


def test_alignment_headers_and_cpp20_contracts(tmp_path: Path) -> None:
    expected_headers = (
        "domain/types.hpp",
        "domain/ports.hpp",
        "policy/alignment_policy.hpp",
        "diagnostics/round_tracker.hpp",
        "adapters/env_config.hpp",
        "runtime.hpp",
    )
    for rel in expected_headers:
        hdr = SLICE_DIR / rel
        assert hdr.is_file(), f"Missing alignment slice header: {hdr}"
        assert b"\r" not in hdr.read_bytes(), f"CRLF found in header: {hdr}"

    cxx = _find_cxx()
    binary = tmp_path / "branch_alignment_contract"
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
    assert raw, "branch-alignment.patch is empty"
    assert b"\r" not in raw, "branch-alignment.patch must use LF line endings only"

    text = raw.decode("utf-8")
    patched = tuple(_extract_patched_files(text))
    assert patched == EXPECTED_PATCHED_FILES, f"Unexpected patch file list: {patched}"

    assert "q4_attn_prep_f16_tree" in text
    assert "UNIFORM_COMMITTED" in text
    assert "inference/speculation/alignment/runtime.hpp" in text


def test_patch_round_trip_on_ordered_sources() -> None:
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH_PATH, EXPECTED_PATCHED_FILES)


def test_alignment_is_scoped_to_one_process_and_one_diagnostic_setting() -> None:
    from inference.execute.polystrata import environment
    from inference.placement.features import ALIGNMENT_MODES
    from inference.placement.plan import Plan

    key = "MOE_TURBO_BRANCH_ALIGN"
    inherited = {key: "cpu_q5k=opt"}
    assert key not in environment(Plan(), inherited)
    settings = set()
    for mode in ALIGNMENT_MODES:
        plan = Plan(experiments=[mode, "branch-probe"])
        values = environment(plan, inherited)
        settings.add(values[key])
        assert "probe=1" in values["MOE_TURBO_BRANCH_VERIFY"]
    assert len(settings) == len(ALIGNMENT_MODES)
    with pytest.raises(ValueError, match="one branch alignment mode"):
        Plan(experiments=["align-trace", "align-no-qsa"])
