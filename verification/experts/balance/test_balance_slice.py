"""Offline contracts, emulator parity/stress and patch roundtrip for the
cold-expert single-token fused gate+up balance slice."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLICE = ROOT / "inference/experts/balance"
COMPUTE = ROOT / "inference/experts/compute"
VERIFY = ROOT / "verification/experts/balance"
PATCH = ROOT / "upstream/patches/cold-balance.patch"
WORK = ROOT / ".work/balance-lab/tests"
ENGINE_FILES = (
    "engine/src/poly/cpu_experts.cpp",
    "engine/src/poly/cpu_iq_avx2_8row.cpp",
    "engine/src/poly/cpu_iq_avxvnni_8row.cpp",
)


def _compiler() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("C++ compiler not found")


def _engine_include() -> Path:
    candidates = []
    if os.environ.get("POLY_ENGINE_INCLUDE"):
        candidates.append(Path(os.environ["POLY_ENGINE_INCLUDE"]))
    candidates += [
        ROOT / ".work/upstream/polystrata/engine/include",
        ROOT / ".work/polystrata/engine/include",
    ]
    for candidate in candidates:
        if (candidate / "strata/quant/isa.hpp").is_file():
            return candidate
    pytest.skip("strata engine include tree not found")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, (
        f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}{proc.stderr}"
    )
    return proc.stdout + proc.stderr


def test_vertical_slice_layout_and_hygiene() -> None:
    for rel in ("policy.hpp", "runtime.hpp", "fused_gu.hpp", "fused_gu.inc"):
        path = SLICE / rel
        assert path.is_file(), f"missing slice file: {rel}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use LF line endings"
    for rel in ("policy.hpp", "runtime.hpp", "fused_gu.hpp"):
        assert (SLICE / rel).read_text("utf-8").startswith("#pragma once")
    policy = (SLICE / "policy.hpp").read_text("utf-8")
    for needle in (
        "MOE_TURBO_COLD_BALANCE",
        "Mode::Observe",
        "types=",
        "q4k",
        "q5k",
        "would_fuse_calls",
        "fallback_shape",
        "down=",
        "would_down_calls",
        "parse_config",
    ):
        assert needle in policy, f"missing policy marker: {needle}"
    runtime = (SLICE / "runtime.hpp").read_text("utf-8")
    for needle in (
        "gu_pair_dispatch",
        "active_for(false)",
        "use_vnni",
        "use_avx2",
        "would_fuse_rows",
        "fused_gu_avxvnni",
        "fused_gu_avx2",
        "down_row_tile_dispatch",
    ):
        assert needle in runtime, f"missing runtime marker: {needle}"
    kernel = (SLICE / "fused_gu.inc").read_text("utf-8")
    for needle in (
        "MOE_TURBO_BALANCE_NAME",
        "bal_fused_gu_impl",
        "bal_pair_prefetch",
        "MOE_TURBO_BALANCE_NAME(fused_gu)",
        "qk_decode_block",
        "bal_fused_gu_pf",
    ):
        assert needle in kernel, f"missing kernel marker: {needle}"
    assert "#include <cuda" not in policy + runtime and '#include "cuda' not in policy + runtime
    assert "__global__" not in kernel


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
def test_policy_contract(label: str, flags: list[str]) -> None:
    cc = _compiler()
    inc = _engine_include()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"contract-{label}-", dir=WORK) as td:
        exe = Path(td) / f"contract_{label}"
        _run(
            [
                cc,
                *flags,
                "-pthread",
                "-I",
                str(SLICE),
                "-I",
                str(COMPUTE),
                "-I",
                str(inc),
                str(VERIFY / "contract.cpp"),
                "-o",
                str(exe),
            ]
        )
        assert "cold_balance_contract: PASS" in _run([str(exe)])


def test_emulator_parity_and_stress() -> None:
    cc = _compiler()
    inc = _engine_include()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parity-", dir=WORK) as td:
        exe = Path(td) / "fused_gu_parity"
        common = [
            cc,
            "-std=c++20",
            "-O1",
            "-fno-strict-aliasing",
            "-pthread",
            "-DMOE_TURBO_Q4K_EMU=1",
            "-I",
            str(COMPUTE),
            "-I",
            str(SLICE),
            "-I",
            str(VERIFY),
            "-I",
            str(inc),
            str(VERIFY / "balance_emu_avx2.cpp"),
            str(VERIFY / "balance_emu_avxvnni.cpp"),
            str(VERIFY / "fused_gu_parity.cpp"),
        ]
        _run([*common, "-o", str(exe)])
        out = _run([str(exe), "--threads=24", "--iters=512"])
        assert "fused_gu_parity: PASS" in out
        assert re.search(r"fused_gu_parity: \d+ cases, \d+ stress calls .* 0 failed", out), out

        # Quick sanitizer pass over the exact emulator sources.
        san = Path(td) / "fused_gu_parity_asan"
        _run(
            [
                cc,
                "-std=c++20",
                "-O0",
                "-g",
                "-fno-strict-aliasing",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-pthread",
                "-DMOE_TURBO_Q4K_EMU=1",
                "-I",
                str(COMPUTE),
                "-I",
                str(SLICE),
                "-I",
                str(VERIFY),
                "-I",
                str(inc),
                str(VERIFY / "balance_emu_avx2.cpp"),
                str(VERIFY / "balance_emu_avxvnni.cpp"),
                str(VERIFY / "fused_gu_parity.cpp"),
                "-o",
                str(san),
            ]
        )
        out = _run([str(san), "--threads=2", "--iters=1"])
        assert "fused_gu_parity: PASS" in out


def test_q6k_rowtile_emulator_parity() -> None:
    cc = _compiler()
    inc = _engine_include()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="q6k-tile-", dir=WORK) as td:
        exe = Path(td) / "q6k_rowtile_parity"
        _run(
            [
                cc,
                "-std=c++20",
                "-O0",
                "-fno-strict-aliasing",
                "-pthread",
                "-DMOE_TURBO_Q6K_EMU=1",
                "-I",
                str(COMPUTE / "q6k"),
                "-I",
                str(inc),
                str(ROOT / "verification/experts/compute/q6k/q6k_emu_avx2.cpp"),
                str(ROOT / "verification/experts/compute/q6k/q6k_emu_avxvnni.cpp"),
                str(VERIFY / "q6k_rowtile_parity.cpp"),
                "-o",
                str(exe),
            ]
        )
        out = _run([str(exe)])
        assert "q6k_rowtile_parity: 60 cases, 0 failed" in out, out


def test_patch_shape_and_hooks() -> None:
    assert PATCH.is_file(), "missing upstream/patches/cold-balance.patch"
    raw = PATCH.read_bytes()
    assert b"\r\n" not in raw, "patch must use LF line endings"
    text = raw.decode("utf-8")
    files = re.findall(r"^\+\+\+ b/(.+)$", text, flags=re.MULTILINE)
    assert files == list(ENGINE_FILES)
    for needle in (
        'include "inference/experts/balance/runtime.hpp"',
        "balance_probe = moe_turbo::balance::probe_enabled()",
        "balance_layer_ok",
        "balance_fused",
        "moe_turbo::balance::gu_pair_dispatch",
        "balance_row_tile",
        "moe_turbo::balance::down_row_tile_dispatch",
        "row_step = balance_row_tile ? 16 : 4",
        "float o[16][kUses]",
        'include "inference/experts/balance/fused_gu.inc"',
        "MOE_TURBO_BALANCE_NAME(name) name##_avx2",
        "MOE_TURBO_BALANCE_NAME(name) name##_avxvnni",
    ):
        assert needle in text, f"missing patch marker: {needle}"
    assert "getenv(" not in text, "environment parsing belongs to the slice policy only"
    assert text.count("balance_fused") >= 2
    assert text.count("gu_pair_dispatch(") == 1


def test_patch_roundtrip():
    from verification.setup.pinned_sources import check_roundtrip

    check_roundtrip(PATCH, ENGINE_FILES)


def test_balance_uses_explicit_controls_and_diagnostic_flags():
    from inference.execute.polystrata import environment
    from inference.placement.features import BALANCE
    from inference.placement.plan import Plan

    key = "MOE_TURBO_COLD_BALANCE"
    trace = key + "_TRACE"
    defaults = environment(Plan(), {key: "1", trace: "1"})
    assert key not in defaults and trace not in defaults
    for flag, mode in BALANCE.items():
        planned = environment(Plan(experiments=[flag]), {})
        assert planned[key] == mode and trace not in planned
        assert environment(Plan(experiments=[flag, "balance-trace"]), {})[trace] == "1"
    with pytest.raises(ValueError, match="balance mode"):
        Plan(experiments=["balance-pair", "balance-probe"])
