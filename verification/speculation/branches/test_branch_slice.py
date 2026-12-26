"""Offline contract, patch-integrity, and PolyTreeSpec ABI tests for sparse single-branch verification."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import LOCKED_ENGINE, check_roundtrip

ROOT = pathlib.Path(__file__).resolve().parents[3]
BRANCH_SRC = ROOT / "inference/speculation/branches"
BRANCH_TEST_CPP = ROOT / "verification/speculation/branches/contract.cpp"
PATCH_PATH = ROOT / "upstream/patches/branch-verification.patch"
PROBE_PATCH_PATH = ROOT / "upstream/patches/branch-probe.patch"
EXPECTED_PATCHED_FILES = (
    "engine/src/poly/dflash2_poly.cu",
    "engine/src/poly/dflash2_poly.hpp",
    "engine/src/poly/main.cpp",
    "engine/src/poly/qwen4.cpp",
    "engine/src/poly/qwen4.cu",
    "engine/src/poly/qwen4.hpp",
    "engine/src/poly/qwen4_kernels.hpp",
)
EXPECTED_PROBE_PATCH_FILES = (
    "engine/src/poly/dflash2_poly.cu",
    "engine/src/poly/dflash2_poly.hpp",
    "engine/src/poly/engine.hpp",
    "engine/src/poly/main.cpp",
    "engine/src/poly/qwen4.cpp",
    "engine/src/poly/qwen4.hpp",
)


def _find_cxx() -> str | None:
    for cand in ("clang++", "g++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def test_branch_policy_is_opt_in_and_single_valued():
    key = "MOE_TURBO_BRANCH_VERIFY"
    assert key not in environment(Plan(), {key: "1,trace=1"})
    assert environment(Plan(experiments=["branch-verify"]), {})[key] == "1,trace=1"
    assert "min_alt=0.05" in environment(Plan(experiments=["branch-stress"]), {})[key]
    assert "probe=1" in environment(Plan(experiments=["branch-probe"]), {})[key]
    assert "replace_only=1" in environment(Plan(experiments=["branch-tuned"]), {})[key]
    for other in ("branch-stress", "branch-probe", "branch-tuned"):
        with pytest.raises(ValueError, match="one branch"):
            Plan(experiments=["branch-verify", other])


def test_branch_headers_are_all_hpp_for_prepare_auto_overlay() -> None:
    """upstream/prepare.py copies `inference/speculation/**/*.hpp`; ensure zero non-hpp source drift."""
    files = [p for p in BRANCH_SRC.rglob("*") if p.is_file()]
    assert files, "inference/speculation/branches must contain headers"
    assert all(p.suffix == ".hpp" for p in files), f"non-.hpp files found: {files}"
    expected = {
        "domain/types.hpp",
        "domain/ports.hpp",
        "adapters/env_config.hpp",
        "eligibility/gate.hpp",
        "topology/single_branch.hpp",
        "planner/tail_replacer.hpp",
        "telemetry/tracker.hpp",
        "runtime.hpp",
    }
    actual = {p.relative_to(BRANCH_SRC).as_posix() for p in files}
    assert expected.issubset(actual), f"missing expected vertical slice files: {expected - actual}"


def test_cpp_contract_and_qsa_gdn_ple_kv_simulation() -> None:
    cxx = _find_cxx()
    if cxx is None:
        pytest.skip("no C++ compiler available")
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "branch_contract"
        compile_cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            f"-I{ROOT}",
            str(BRANCH_TEST_CPP),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
        assert comp.returncode == 0, f"compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
        assert run.returncode == 0, f"contract failed:\n{run.stdout}\n{run.stderr}"
        assert "ALL " in run.stdout and "PASSED" in run.stdout


def test_poly_tree_abi_parity_with_locked_engine() -> None:
    """Verify BranchPlan / PolyTreeSpec array bounds and layout match locked PolyStrata poly_tree.hpp."""
    cxx = _find_cxx()
    poly_tree_hdr = LOCKED_ENGINE / "src/poly/poly_tree.hpp"
    if cxx is None or not poly_tree_hdr.exists():
        pytest.skip("compiler or locked engine poly_tree.hpp unavailable")

    probe = r"""
#include "poly_tree.hpp"
#include "inference/speculation/branches/runtime.hpp"
#include <cstdio>
#include <stdexcept>

int main() {
    using namespace moe_turbo::speculation::branches;
    static_assert(sizeof(strata::poly::PolyTreeSpec) == 160);
    static_assert(kMaxTreeNodes == 8);
    // Compare build_canonical_topology against upstream rebuild_poly_tree_dfs on all fork depths 0..2.
    for (int f = 0; f <= 2; ++f) {
        const int s_len = 4;
        const int b_len = 3;
        const int32_t s_tok[4] = {10, 11, 12, 13};
        const float s_p[4] = {0.48f, 0.80f, 0.75f, 0.65f};
        const int32_t b_tok[3] = {20, 21, 22};
        const float b_p[3] = {0.36f, 0.82f, 0.70f};
        BranchPlan bp{};
        build_canonical_topology(s_len, b_len, f, s_tok, s_p, b_tok, b_p, bp);

        int8_t r_par[8] = {-1, 0, 1, 2, 3, static_cast<int8_t>(f), 5, 6};
        int32_t r_tok[8] = {1, 10, 11, 12, 13, 20, 21, 22};
        float r_prob[8] = {};
        r_prob[0] = 1.0f;
        for (int i = 1; i <= 4; ++i) r_prob[i] = r_prob[i - 1] * s_p[i - 1];
        r_prob[5] = r_prob[f] * b_p[0];
        r_prob[6] = r_prob[5] * b_p[1];
        r_prob[7] = r_prob[6] * b_p[2];
        strata::poly::PolyTreeSpec ref{};
        int32_t out_tok[7] = {};
        float out_p[7] = {};
        strata::poly::rebuild_poly_tree_dfs(8, r_par, r_tok, r_prob, ref, out_tok, out_p);
        if (ref.n != bp.selected_nodes || ref.is_linear != 0) throw std::runtime_error("n/is_linear mismatch");
        for (int i = 0; i < 7; ++i) {
            if (out_tok[i] != bp.out_draft_tokens[i]) throw std::runtime_error("draft token order mismatch");
        }
        for (int b = 0; b < 8; ++b) {
            if (ref.parent[b] != bp.out_parent[b]) throw std::runtime_error("parent mismatch");
            if (ref.depth[b] != bp.out_depth[b]) throw std::runtime_error("depth mismatch");
            if (ref.branch_slot[b] != bp.out_branch_slot[b]) throw std::runtime_error("branch_slot mismatch");
            if (ref.mask[b] != bp.out_mask[b]) throw std::runtime_error("mask mismatch");
            for (int d = 0; d < 8; ++d)
                if (ref.anc[b][d] != bp.out_anc[b][d]) throw std::runtime_error("anc mismatch");
            for (int k = 0; k < 3; ++k) {
                if (ref.gdn_anc[b][k] != bp.out_gdn_anc[b][k]) throw std::runtime_error("gdn_anc mismatch");
                if (ref.ple_anc[b][k] != bp.out_ple_anc[b][k]) throw std::runtime_error("ple_anc mismatch");
            }
        }
    }
    std::printf("poly_tree_abi_parity: PASS\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "abi_probe.cpp"
        exe = pathlib.Path(td) / "abi_probe"
        src.write_text(probe, encoding="utf-8")
        comp = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                f"-I{ROOT}",
                f"-I{LOCKED_ENGINE / 'src/poly'}",
                str(src),
                "-o",
                str(exe),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, f"ABI probe compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
        assert run.returncode == 0, f"ABI probe failed:\n{run.stdout}\n{run.stderr}"


def test_patch_applies_and_reverses_cleanly_on_locked_engine() -> None:
    """Reproduce the locked inputs even when the installed engine already has later patches."""
    assert PATCH_PATH.exists(), "upstream/patches/branch-verification.patch missing"
    patch_text = PATCH_PATH.read_bytes().decode("utf-8")
    assert "\r\n" not in patch_text, "patch must use LF line endings"
    assert "MOE_TURBO_BRANCH_VERIFY" not in patch_text or "branch_verify_enabled" in patch_text
    assert "branch_verify_enabled()" in patch_text, (
        "patch must gate engine behavior on default-OFF switch"
    )

    touched = [
        line.split(" b/", 1)[1]
        for line in patch_text.splitlines()
        if line.startswith("diff --git a/")
    ]
    assert tuple(sorted(touched)) == EXPECTED_PATCHED_FILES, (
        f"unexpected patch file list: {touched}"
    )

    check_roundtrip(PATCH_PATH, EXPECTED_PATCHED_FILES)


def test_branch_probe_patch_roundtrip() -> None:
    """Verify upstream/patches/branch-probe.patch applies and reverses cleanly on the locked engine."""
    assert PROBE_PATCH_PATH.exists(), "upstream/patches/branch-probe.patch missing"
    patch_text = PROBE_PATCH_PATH.read_bytes().decode("utf-8")
    assert "\r\n" not in patch_text, "branch-probe.patch must use LF line endings"
    assert "force_branch_probe" in patch_text, "probe patch must wire stress-probe mode"
    assert "last_branch_tree_status" in patch_text, "probe patch must wire eligibility diagnostic status"

    touched = [
        line.split(" b/", 1)[1]
        for line in patch_text.splitlines()
        if line.startswith("diff --git a/")
    ]
    assert tuple(sorted(touched)) == EXPECTED_PROBE_PATCH_FILES, (
        f"unexpected branch-probe.patch file list: {touched}"
    )

    check_roundtrip(PROBE_PATCH_PATH, EXPECTED_PROBE_PATCH_FILES)
