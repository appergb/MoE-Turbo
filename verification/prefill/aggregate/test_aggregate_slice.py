"""Offline contract, 0-ULP FP32 parity, sanitizer, ABI parity, and patch integrity tests
for Exact-Order Async Sub-Batch Ring Staging (`MOE_TURBO_AGG_ASYNC_RING=1`)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

from verification.setup.pinned_sources import LOCKED_ENGINE, check_roundtrip

ROOT = pathlib.Path(__file__).resolve().parents[3]
AGG_SRC = ROOT / "inference/prefill/aggregate"
AGG_TEST_CPP = ROOT / "verification/prefill/aggregate/contract.cpp"
PATCH_PATH = ROOT / "upstream/patches/aggregate-transfer.patch"
EXPECTED_PATCHED_FILES = (
    "engine/src/poly/engine.cpp",
    "engine/src/poly/engine.hpp",
)


def _find_cxx() -> str | None:
    for cand in ("clang++", "g++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def test_aggregate_headers_are_all_hpp_and_follow_vertical_slice() -> None:
    """Ensure vertical slice stays pure header-only .hpp with Clean Architecture layers."""
    files = [p for p in AGG_SRC.rglob("*") if p.is_file()]
    assert files, "inference/prefill/aggregate must contain headers"
    assert all(p.suffix == ".hpp" for p in files), f"non-.hpp files found: {files}"
    expected = {
        "domain/types.hpp",
        "domain/ports.hpp",
        "adapters/env_config.hpp",
        "eligibility/gate.hpp",
        "eligibility/headroom.hpp",
        "planner/exact_chunk_planner.hpp",
        "pipeline/async_ring_scheduler.hpp",
        "pipeline/residual_window.hpp",
        "telemetry/tracker.hpp",
        "runtime.hpp",
    }
    actual = {p.relative_to(AGG_SRC).as_posix() for p in files}
    assert expected == actual, (
        f"unexpected vertical slice layout: extra={actual - expected}, missing={expected - actual}"
    )


def test_cpp_contract_exactness_and_concurrency() -> None:
    cxx = _find_cxx()
    if cxx is None:
        pytest.skip("no C++ compiler available")
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "agg_contract"
        compile_cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-pthread",
            f"-I{ROOT}",
            str(AGG_TEST_CPP),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
        assert comp.returncode == 0, f"compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
        assert run.returncode == 0, f"contract failed:\n{run.stdout}\n{run.stderr}"
        assert "ALL " in run.stdout and "PASSED" in run.stdout


@pytest.mark.parametrize("sanitizer", ["address,undefined", "thread"])
def test_cpp_contract_under_sanitizers(sanitizer: str) -> None:
    cxx = _find_cxx()
    if cxx is None:
        pytest.skip("no C++ compiler available")
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / f"agg_contract_{sanitizer.replace(',', '_')}"
        compile_cmd = [
            cxx,
            "-std=c++20",
            "-O1",
            "-g",
            f"-fsanitize={sanitizer}",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-pthread",
            f"-I{ROOT}",
            str(AGG_TEST_CPP),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
        if comp.returncode != 0:
            pytest.skip(
                f"sanitizer {sanitizer} unavailable with {cxx}: {comp.stderr.strip()[:200]}"
            )
        run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
        assert run.returncode == 0, (
            f"sanitizer ({sanitizer}) run failed:\n{run.stdout}\n{run.stderr}"
        )
        assert "ALL " in run.stdout and "PASSED" in run.stdout


def test_cuda_moe_agg_abi_parity_with_locked_engine() -> None:
    """Verify ExactOrderChunkPlanner & EligibilityGate match locked_engine's cuda_moe_agg.hpp constants & helpers."""
    cxx = _find_cxx()
    agg_hdr = LOCKED_ENGINE / "src/poly/cuda_moe_agg.hpp"
    if cxx is None or not agg_hdr.exists():
        pytest.skip("compiler or the pinned engine cuda_moe_agg.hpp unavailable")

    probe = r"""
#include "cuda_moe_agg.hpp"
#include "inference/prefill/aggregate/runtime.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    using namespace moe_turbo::prefill::aggregate;
    namespace sp = strata::poly;

    static_assert(kMaxRingSlots == sp::kCudaAggRingStageMax);
    static_assert(kDefaultRingSlots == sp::kCudaAggRingStageDefault);
    static_assert(kDefaultCapMib == sp::kCudaAggRingStageCapAutoMib);
    static_assert(kMinCapMib == sp::kCudaAggRingStageCapMinMib);
    static_assert(kMaxCapMib == sp::kCudaAggRingStageCapMaxMib);

    // Check slot stride, per_slot, and stage cap parity across multiple configurations.
    const size_t kMiB = size_t(1) << 20;
    const size_t gu_step = 1536000u;
    const size_t d_bytes = 765952u;
    const size_t tail = 256u;
    for (int k : {2, 3, 4}) {
        for (size_t sb : {128u * kMiB, 192u * kMiB, 256u * kMiB, 384u * kMiB}) {
            const size_t s1 = sp::cuda_agg_ring_slot_stride(sb, k);
            const size_t s2 = compute_slot_stride(sb, k);
            if (s1 != s2) throw std::runtime_error("slot_stride mismatch");
            const int p1 = sp::cuda_agg_ring_per_slot(s1, gu_step, d_bytes, tail);
            const int p2 = compute_per_slot(s2, gu_step, d_bytes, tail);
            if (p1 != p2) throw std::runtime_error("per_slot mismatch");
        }
    }

    // Check stage_cap_bytes parity with cuda_agg_capped_stage_bytes.
    EligibilityGate gate;
    const Config cfg = parse_env_config("1");
    for (int cap_mib : {64, 128, 192, 256, 512}) {
        const size_t wide = 562u * kMiB;
        const size_t narrow = 128u * kMiB;
        const size_t ref = sp::cuda_agg_capped_stage_bytes(wide, narrow, size_t(cap_mib) << 20, 3,
                                                           gu_step + d_bytes, tail);
        StageCapRequest req{};
        req.cuda_backend = true;
        req.cuda_agg_plan_ok = true;
        req.all_cached = false;
        req.has_upload_stream = true;
        req.nonblocking_mirror_active = false;
        req.win_outer_or_single = true;
        req.engine_ring_stage = 3;
        req.engine_ring_cap_mib = cap_mib;
        req.natural_wide_bytes = wide;
        req.narrow_bytes = narrow;
        req.max_expert_bytes = gu_step + d_bytes;
        req.tail_bytes = tail;
        const StageCapResult got = gate.resolve_stage_cap(cfg, req);
        if (got.target_stage_bytes != ref) throw std::runtime_error("stage_cap_bytes parity mismatch");
    }

    // Feed real strata::poly::plan_cuda_agg_subbatches output (21,166-token skewed distribution)
    // directly into ExactOrderChunkPlanner and verify 100% exactness!
    std::vector<sp::CudaAggExpertEntry> entries;
    entries.push_back({0, 17500, 0});  // heavy expert (> 2 * 8192 -> 3 slices)
    for (int e = 1; e < 256; ++e) {
        const int cnt = e < 200 ? (950 - e * 4) : 35;  // 56 tail experts -> oversized tail subbatch > 29!
        entries.push_back({e, cnt, 0});
    }
    const auto poly_sbs = sp::plan_cuda_agg_subbatches(entries, 8192);
    std::vector<SubbatchSpec> specs;
    specs.reserve(poly_sbs.size());
    for (const auto& sb : poly_sbs) {
        SubbatchSpec sp_sb{};
        sp_sb.total_rows = sb.total_rows;
        sp_sb.max_rows = sb.max_rows;
        for (const auto& sl : sb.slices) {
            sp_sb.slices.push_back({sl.expert_id, sl.row_offset, sl.len});
        }
        specs.push_back(std::move(sp_sb));
    }
    ExactOrderChunkPlanner planner;
    const RingPlan plan = planner.plan(specs, 29, 14, 2);
    std::string err;
    if (!verify_plan_exactness(specs, 29, plan, &err)) {
        throw std::runtime_error("plan exactness failed: " + err);
    }
    if (plan.heavy_dedup_saved < 2) throw std::runtime_error("expected heavy expert dedup");
    if (plan.segmented_subbatches < 1) throw std::runtime_error("expected oversized tail subbatch segmentation");
    std::printf("cuda_moe_agg_abi_parity: PASS (chunks=%zu, sbs=%d, seg=%d, dedup=%d)\n",
                plan.chunks.size(), plan.total_subbatches, plan.segmented_subbatches, plan.heavy_dedup_saved);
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
                "-pthread",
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
        assert "PASS" in run.stdout


def test_patch_applies_and_reverses_cleanly_on_locked_engine() -> None:
    """Verify upstream/patches/aggregate-transfer.patch applies cleanly onto the pinned engine with zero drift."""
    assert PATCH_PATH.exists(), "upstream/patches/aggregate-transfer.patch missing"
    patch_text = PATCH_PATH.read_bytes().decode("utf-8")
    assert "\r\n" not in patch_text, "patch must use LF line endings"
    assert "async_ring_enabled()" in patch_text, (
        "patch must gate engine behavior on default-OFF switch"
    )
    assert "inference/prefill/aggregate/runtime.hpp" in patch_text, (
        "patch must include vertical slice root"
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


def test_frozen_placement_headroom_patch():
    check_roundtrip(ROOT / "upstream/patches/frozen-headroom.patch", EXPECTED_PATCHED_FILES)


def test_compact_residual_window_patch_and_explicit_opt_in():
    from inference.execute.polystrata import environment
    from inference.placement.plan import Plan

    check_roundtrip(ROOT / "upstream/patches/residual-window.patch", EXPECTED_PATCHED_FILES)
    flag = "MOE_TURBO_RESIDUAL_SPILL"
    assert flag not in environment(Plan(), {flag: "1"})
    plan = Plan(
        experiments=["residual-spill"], resident=1024, expert_swaps=0, aggregate_tokens=16384
    )
    assert environment(plan, {})[flag] == "1"
