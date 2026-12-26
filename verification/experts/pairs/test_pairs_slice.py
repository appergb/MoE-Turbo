"""Offline policy/concurrency contract, emulator bitwise parity, parity source
syntax check and patch roundtrip for the exact-m2 pairs dispatch slice."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from verification.setup.pinned_sources import LOCKED_ENGINE, check_roundtrip

ROOT = Path(__file__).resolve().parents[3]
SLICE = ROOT / "inference/experts/compute/pairs"
VERIFY = ROOT / "verification/experts/pairs"
PATCH = ROOT / "upstream/patches/cold-pairs.patch"
ENGINE_FILES = ("engine/src/poly/cpu_experts.cpp",)


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, (
        f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}{proc.stderr}"
    )
    return proc.stdout + proc.stderr


def test_vertical_slice_layout_and_hygiene() -> None:
    for rel in ("policy.hpp", "runtime.hpp"):
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use LF line endings"
        text = raw.decode("utf-8")
        assert text.startswith("#pragma once")
        assert "cuda_runtime.h" not in text
        assert "#include <chrono" not in text
        assert "steady_clock" not in text
    policy = (SLICE / "policy.hpp").read_text("utf-8")
    for needle in (
        "MOE_TURBO_COLD_PAIRS",
        "Mode::Observe",
        "gu=0|1",
        "down=0|1",
        "trace_enabled",
        "snapshot",
    ):
        assert needle in policy, f"missing policy marker: {needle}"
    runtime = (SLICE / "runtime.hpp").read_text("utf-8")
    for needle in (
        "gu_m2_batch_dispatch",
        "q6k_down_m2_batch_dispatch",
        "run_q4k(",
        "run_q6k(",
        "active_for(true)",
        "q5k_rowdot_baseline",
        "would_gu_calls",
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
def test_policy_and_concurrency_contract(label: str, flags: list[str], tmp_path: Path) -> None:
    cc = _compiler()
    exe = tmp_path / f"contract_{label}"
    _run([cc, *flags, "-pthread", "-I", str(SLICE), str(VERIFY / "contract.cpp"), "-o", str(exe)])
    out = _run([str(exe)])
    assert "cold_pairs_contract: PASS" in out


def test_emulator_batch_parity_and_stress(tmp_path: Path) -> None:
    if not (LOCKED_ENGINE / "include").is_dir():
        pytest.skip("Pinned engine headers required")
    cc = _compiler()
    exe = tmp_path / "batch_parity"
    _run(
        [
            cc,
            "-std=c++20",
            "-O1",
            "-fno-strict-aliasing",
            "-pthread",
            "-DMOE_TURBO_Q4K_EMU=1",
            "-DMOE_TURBO_Q6K_EMU=1",
            "-I",
            str(ROOT / "inference/experts/compute"),
            "-I",
            str(ROOT / "inference/experts/compute/q6k"),
            "-I",
            str(SLICE),
            "-I",
            str(LOCKED_ENGINE / "include"),
            str(ROOT / "verification/experts/compute/q4k_emu_avx2.cpp"),
            str(ROOT / "verification/experts/compute/q4k_emu_avxvnni.cpp"),
            str(ROOT / "verification/experts/compute/q6k/q6k_emu_avx2.cpp"),
            str(ROOT / "verification/experts/compute/q6k/q6k_emu_avxvnni.cpp"),
            str(VERIFY / "batch_parity.cpp"),
            "-o",
            str(exe),
        ]
    )
    out = _run([str(exe)])
    assert "pairs_batch_parity: PASS" in out
    assert "0 failed" in out, out


def test_parity_source_syntax_against_locked_headers() -> None:
    engine = LOCKED_ENGINE
    if not (engine / "src/poly/cpu_experts.hpp").is_file():
        pytest.skip("Pinned engine headers required")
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
            str(ROOT / "inference/experts/compute"),
            "-I",
            str(ROOT / "inference/experts/compute/q6k"),
            "-I",
            str(SLICE),
            str(VERIFY / "parity.cpp"),
        ]
    )


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/cold-pairs.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == list(ENGINE_FILES)
    for needle in (
        'include "inference/experts/compute/pairs/runtime.hpp"',
        "pairs_probe = moe_turbo::pairs::probe_enabled()",
        "pairs_gu_layer_ok",
        "pairs_down_layer_ok",
        "moe_turbo::pairs::gu_m2_batch_dispatch",
        "moe_turbo::pairs::q6k_down_m2_batch_dispatch",
        "pairs_batched",
        "pairs_fused",
        "run_q6k(",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text
    assert "chrono" not in text and "steady_clock" not in text
    assert text.count("gu_m2_batch_dispatch(") == 1
    assert text.count("q6k_down_m2_batch_dispatch(") == 1


def test_patch_in_production_order() -> None:
    check_roundtrip(PATCH, ENGINE_FILES)
