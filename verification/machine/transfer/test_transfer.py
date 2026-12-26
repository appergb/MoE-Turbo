"""Offline GPU-free unit tests for windows.machine.transfer."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from inference.placement.plan import Machine
from windows.machine.measure import transfer_summary
from windows.machine.transfer import (
    DEFAULT_SAFETY_FACTOR,
    EXIT_CUDA_UNAVAILABLE,
    MIB,
    QWEN4_CHUNK_BYTES,
    QWEN4_NOMINAL_EXPERT_BYTES,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    CommandResult,
    ExecutableTransferCalibrator,
    TransferError,
    TransferUnavailableError,
    TransferValidationError,
    estimate_transfer_us,
    fit_linear_transfer,
    load_cached_calibration,
    matches_machine,
    parse_calibration_dict,
    parse_calibration_json,
    physical_vram_bandwidth_gb_s,
    prefetchable_blocks,
    save_calibration_json,
    summarize_prefetch_paths,
)
from windows.machine.transfer.__main__ import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[3]


def _latency(p50: float, p95: float, *, count: int = 20) -> dict:
    return {
        "count": count,
        "min": round(p50 * 0.96, 3),
        "mean": round(p50 * 1.01, 3),
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "p99": round(p95 * 1.02, 3),
        "max": round(p95 * 1.04, 3),
    }


def _zero_latency() -> dict:
    return {"count": 0, "min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}


def _make_path(
    name: str,
    family: str,
    *,
    timing_source: str,
    cache_mode: str,
    payload_bytes: int,
    bus_factor: int,
    working_set_bytes: int,
    cuda_p50: float,
    cuda_p95: float,
    wall_p50: float,
    wall_p95: float,
    status: str = "ok",
    skip_reason: str = "",
    l2_bypass_verified: bool = True,
) -> dict:
    effective = payload_bytes * bus_factor
    if status == "skipped":
        return {
            "name": name,
            "family": family,
            "status": "skipped",
            "skip_reason": skip_reason or "unavailable",
            "timing_source": timing_source,
            "cache_mode": cache_mode,
            "payload_bytes": payload_bytes,
            "bus_traffic_factor": bus_factor,
            "effective_bytes": effective,
            "working_set_bytes": 0,
            "l2_bypass_verified": False,
            "warmup": 0,
            "samples": 0,
            "bytes_verified": False,
            "digest_hex": "",
            "latency_us": _zero_latency(),
            "host_wall_us": _zero_latency(),
            "cuda_event_us": _zero_latency(),
            "host_overhead_p50_us": 0.0,
            "bandwidth_gb_s": 0.0,
            "bandwidth_p95_gb_s": 0.0,
            "payload_gb_s": 0.0,
        }
    cuda_lat = _latency(cuda_p50, cuda_p95)
    wall_lat = _latency(wall_p50, wall_p95)
    primary = wall_lat if timing_source == "host_wall_e2e" else cuda_lat
    return {
        "name": name,
        "family": family,
        "status": status,
        "skip_reason": skip_reason,
        "timing_source": timing_source,
        "cache_mode": cache_mode,
        "payload_bytes": payload_bytes,
        "bus_traffic_factor": bus_factor,
        "effective_bytes": effective,
        "working_set_bytes": working_set_bytes,
        "l2_bypass_verified": l2_bypass_verified,
        "warmup": 3,
        "samples": 20,
        "bytes_verified": True,
        "digest_hex": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "latency_us": primary,
        "host_wall_us": wall_lat,
        "cuda_event_us": cuda_lat,
        "host_overhead_p50_us": round(max(0.0, wall_p50 - cuda_p50), 3),
        "bandwidth_gb_s": round(effective / (primary["p50"] * 1000.0), 3),
        "bandwidth_p95_gb_s": round(effective / (primary["p95"] * 1000.0), 3),
        "payload_gb_s": round(payload_bytes / (primary["p50"] * 1000.0), 3),
    }


def synthetic_report_dict(*, synthetic: bool = True, include_uva: bool = True) -> dict:
    """Explicit synthetic calibration fixture (NOT real hardware measurements)."""
    paths = [
        _make_path(
            "pinned_h2d_2mib",
            "pinned_h2d",
            timing_source="cuda_event",
            cache_mode="dma_pinned",
            payload_bytes=2 * MIB,
            bus_factor=1,
            working_set_bytes=32 * MIB,
            cuda_p50=180.0,
            cuda_p95=195.0,
            wall_p50=205.0,
            wall_p95=225.0,
        ),
        _make_path(
            "pinned_h2d_sustained",
            "pinned_h2d",
            timing_source="cuda_event",
            cache_mode="dma_pinned",
            payload_bytes=32 * MIB,
            bus_factor=1,
            working_set_bytes=32 * MIB,
            cuda_p50=2680.0,
            cuda_p95=2760.0,
            wall_p50=2710.0,
            wall_p95=2790.0,
        ),
        _make_path(
            "pageable_h2d_2mib",
            "pageable_h2d",
            timing_source="host_wall_e2e",
            cache_mode="host_staged_pageable",
            payload_bytes=2 * MIB,
            bus_factor=1,
            working_set_bytes=32 * MIB,
            cuda_p50=200.0,
            cuda_p95=220.0,
            wall_p50=420.0,
            wall_p95=470.0,
        ),
        _make_path(
            "pageable_h2d_sustained",
            "pageable_h2d",
            timing_source="host_wall_e2e",
            cache_mode="host_staged_pageable",
            payload_bytes=32 * MIB,
            bus_factor=1,
            working_set_bytes=32 * MIB,
            cuda_p50=3100.0,
            cuda_p95=3250.0,
            wall_p50=6200.0,
            wall_p95=6600.0,
        ),
        _make_path(
            "vram_d2d_sustained",
            "vram_d2d",
            timing_source="cuda_event",
            cache_mode="d2d_ring_l2_bypass",
            payload_bytes=64 * MIB,
            bus_factor=2,
            working_set_bytes=128 * MIB,
            cuda_p50=560.0,
            cuda_p95=580.0,
            wall_p50=590.0,
            wall_p95=615.0,
        ),
        _make_path(
            "vram_d2d_2mib",
            "vram_d2d",
            timing_source="cuda_event",
            cache_mode="d2d_ring_l2_bypass",
            payload_bytes=2 * MIB,
            bus_factor=2,
            working_set_bytes=128 * MIB,
            cuda_p50=22.0,
            cuda_p95=25.0,
            wall_p50=45.0,
            wall_p95=52.0,
        ),
    ]
    if include_uva:
        paths.extend(
            [
                _make_path(
                    "mapped_uva_read_2mib",
                    "mapped_uva_read",
                    timing_source="cuda_event",
                    cache_mode="ld_cv_system_bypass",
                    payload_bytes=2 * MIB,
                    bus_factor=1,
                    working_set_bytes=32 * MIB,
                    cuda_p50=210.0,
                    cuda_p95=230.0,
                    wall_p50=235.0,
                    wall_p95=260.0,
                ),
                _make_path(
                    "mapped_uva_read_sustained",
                    "mapped_uva_read",
                    timing_source="cuda_event",
                    cache_mode="ld_cv_system_bypass",
                    payload_bytes=32 * MIB,
                    bus_factor=1,
                    working_set_bytes=32 * MIB,
                    cuda_p50=3150.0,
                    cuda_p95=3280.0,
                    wall_p50=3185.0,
                    wall_p95=3320.0,
                ),
            ]
        )
    else:
        paths.extend(
            [
                _make_path(
                    "mapped_uva_read_2mib",
                    "mapped_uva_read",
                    timing_source="cuda_event",
                    cache_mode="ld_cv_system_bypass",
                    payload_bytes=2 * MIB,
                    bus_factor=1,
                    working_set_bytes=0,
                    cuda_p50=0.0,
                    cuda_p95=0.0,
                    wall_p50=0.0,
                    wall_p95=0.0,
                    status="skipped",
                    skip_reason="device_cannot_map_host_memory",
                ),
                _make_path(
                    "mapped_uva_read_sustained",
                    "mapped_uva_read",
                    timing_source="cuda_event",
                    cache_mode="ld_cv_system_bypass",
                    payload_bytes=32 * MIB,
                    bus_factor=1,
                    working_set_bytes=0,
                    cuda_p50=0.0,
                    cuda_p95=0.0,
                    wall_p50=0.0,
                    wall_p95=0.0,
                    status="skipped",
                    skip_reason="device_cannot_map_host_memory",
                ),
            ]
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_name": SCHEMA_NAME,
        "benchmark_version": "1.0.0",
        "synthetic": synthetic,
        "device": {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4070 Laptop GPU",
            "uuid": "GPU-01234567-89ab-cdef-fedc-ba9876543210",
            "luid": "1122334455667788",
            "pci_bus_id": "0000:01:00.0",
            "compute_capability": "8.9",
            "sm_count": 36,
            "l2_cache_bytes": 32 * MIB,
            "total_vram_bytes": 8188 * MIB,
            "free_vram_before_bytes": 6800 * MIB,
            "free_vram_after_bytes": 6800 * MIB,
            "memory_bus_width_bits": 128,
            "memory_clock_khz": 8001000,
            "async_engine_count": 2,
            "driver_model": "wddm",
            "integrated": False,
            "can_map_host_memory": include_uva,
            "unified_addressing": True,
            "cuda_runtime_version": 12080,
            "cuda_driver_version": 12080,
        },
        "budget": {
            "vram_budget_bytes": 256 * MIB,
            "pinned_budget_bytes": 32 * MIB,
            "pageable_budget_bytes": 32 * MIB,
            "peak_vram_allocated_bytes": 128 * MIB + 8192,
            "peak_pinned_allocated_bytes": 32 * MIB,
            "peak_pageable_allocated_bytes": 32 * MIB,
            "vram_reserve_headroom_bytes": 256 * MIB,
            "vram_released": True,
            "pinned_released": True,
        },
        "sampling": {
            "warmup_iterations": 3,
            "measured_iterations": 20,
            "chunk_bytes": 2 * MIB,
            "sustained_h2d_bytes": 32 * MIB,
            "vram_d2d_copy_bytes": 64 * MIB,
            "vram_d2d_working_set_bytes": 128 * MIB,
            "vram_d2d_l2_ratio": 4.0,
            "vram_d2d_l2_bypass_verified": True,
        },
        "overhead": {
            "total_wall_ms": 510.5,
            "setup_ms": 90.0,
            "warmup_ms": 40.0,
            "measure_ms": 270.0,
            "verify_ms": 95.5,
            "teardown_ms": 15.0,
        },
        "paths": paths,
        "all_verified": True,
    }


def _sample_machine(**overrides) -> Machine:
    base = {
        "name": "Windows 11 26100",
        "gpu": "NVIDIA GeForce RTX 4070 Laptop GPU",
        "total_mib": 8188,
        "free_mib": 6800,
        "ram_mib": 32496,
        "available_mib": 24000,
        "physical_cores": 24,
        "logical_cores": 32,
        "driver": "621.47",
        "architecture": "8.9",
        "cpu": "Intel Core i9-13900HX",
    }
    base.update(overrides)
    return Machine(**base)


def test_benchmark_environment_only_includes_verified_transfer_measurements():
    sample = parse_calibration_dict(synthetic_report_dict(synthetic=False))
    summary = transfer_summary(sample)
    assert summary == {
        "pinned_h2d_2mib_p50_us": 180.0,
        "pinned_h2d_2mib_p95_us": 195.0,
        "pinned_h2d_gb_s": 12.52,
        "pageable_h2d_2mib_p50_us": 420.0,
        "pageable_h2d_2mib_p95_us": 470.0,
        "pageable_h2d_gb_s": 5.412,
        "mapped_uva_read_2mib_p50_us": 210.0,
        "mapped_uva_read_2mib_p95_us": 230.0,
        "mapped_uva_read_gb_s": 10.652,
        "vram_d2d_gb_s": pytest.approx(239.675),
    }
    skipped = parse_calibration_dict(synthetic_report_dict(synthetic=False, include_uva=False))
    assert transfer_summary(skipped) == {k: v for k, v in summary.items() if "uva" not in k}
    with pytest.raises(ValueError, match="Unverified"):
        transfer_summary(parse_calibration_dict(synthetic_report_dict()))


def test_parse_valid_full_and_uva_skipped_reports():
    cal = parse_calibration_dict(synthetic_report_dict(include_uva=True))
    assert cal.schema_version == 1
    assert cal.all_verified is True
    assert cal.device.compute_capability == "8.9"
    assert len(cal.paths) == 8
    assert cal.path("pinned_h2d_2mib").latency_us.p50_us == pytest.approx(180.0)
    assert cal.path("vram_d2d_sustained").bus_traffic_factor == 2

    cal_no_uva = parse_calibration_dict(synthetic_report_dict(include_uva=False))
    assert cal_no_uva.all_verified is True
    uva = cal_no_uva.path("mapped_uva_read_2mib")
    assert uva is not None and uva.status == "skipped"
    assert uva.skip_reason == "device_cannot_map_host_memory"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(schema_name="wrong.schema"),
        lambda d: d["budget"].update(peak_vram_allocated_bytes=d["budget"]["vram_budget_bytes"] + 1),
        lambda d: d["budget"].update(vram_released=False),
        lambda d: d["budget"].update(pinned_released=False),
        lambda d: d["paths"][0].update(bytes_verified=False),
        lambda d: d["paths"][0].update(digest_hex="not-hex"),
        lambda d: d["paths"][0]["latency_us"].update(p95=100.0),  # p95 < p50
        lambda d: d["paths"][2].update(timing_source="cuda_event"),  # pageable must be e2e
        lambda d: d["paths"][4].update(bus_traffic_factor=1, effective_bytes=64 * MIB),  # d2d!=2
        lambda d: d["paths"][0].update(bandwidth_gb_s=999.0),  # inconsistent bandwidth
        lambda d: d["paths"][0].update(bandwidth_p95_gb_s=999.0),  # inconsistent p95 bw
        lambda d: d["paths"].append(copy.deepcopy(d["paths"][0])),  # duplicate path name
        lambda d: d.update(all_verified=False),
    ],
)
def test_validation_rejects_corrupted_or_unverified_reports(mutator):
    raw = synthetic_report_dict()
    mutator(raw)
    with pytest.raises(TransferValidationError):
        parse_calibration_dict(raw)


def test_validation_rejects_nan_infinity_and_bool_as_number():
    raw_text = json.dumps(synthetic_report_dict()).replace("510.5", "NaN")
    with pytest.raises(TransferValidationError):
        parse_calibration_json(raw_text)

    raw_bool = synthetic_report_dict()
    raw_bool["device"]["sm_count"] = True
    with pytest.raises(TransferValidationError):
        parse_calibration_dict(raw_bool)


def test_validation_blocks_l2_replay_masquerading_as_physical_vram():
    # Claiming status="ok" / l2_bypass_verified=True when working_set (64 MiB) < 4 * L2 (128 MiB).
    raw = synthetic_report_dict()
    d2d = raw["paths"][4]
    assert d2d["name"] == "vram_d2d_sustained"
    d2d["payload_bytes"] = 32 * MIB
    d2d["effective_bytes"] = 64 * MIB
    d2d["working_set_bytes"] = 64 * MIB
    d2d["bandwidth_gb_s"] = round(64 * MIB / (d2d["latency_us"]["p50"] * 1000.0), 3)
    d2d["bandwidth_p95_gb_s"] = round(64 * MIB / (d2d["latency_us"]["p95"] * 1000.0), 3)
    d2d["payload_gb_s"] = round(32 * MIB / (d2d["latency_us"]["p50"] * 1000.0), 3)
    with pytest.raises(TransferValidationError, match="4x L2"):
        parse_calibration_dict(raw)

    # Explicitly marking degraded_l2_resident + l2_bypass_verified=False is accepted cleanly,
    # AND physical_vram_bandwidth_gb_s refuses to return it as physical VRAM bandwidth.
    raw["sampling"]["vram_d2d_copy_bytes"] = 32 * MIB
    raw["sampling"]["vram_d2d_working_set_bytes"] = 64 * MIB
    raw["sampling"]["vram_d2d_l2_ratio"] = 2.0
    raw["sampling"]["vram_d2d_l2_bypass_verified"] = False
    for p in raw["paths"]:
        if p["family"] == "vram_d2d":
            p["status"] = "degraded_l2_resident"
            p["skip_reason"] = "working_set_below_4x_l2"
            p["cache_mode"] = "d2d_l2_unverified"
            p["working_set_bytes"] = 64 * MIB
            p["l2_bypass_verified"] = False
    cal = parse_calibration_dict(raw)
    assert physical_vram_bandwidth_gb_s(cal) is None
    summary = summarize_prefetch_paths(cal, overlap_us=600.0)
    assert summary.vram_d2d_physical_gb_s is None
    assert "physical_vram_d2d_unverified_or_skipped" in summary.warnings


def test_linear_model_and_prefetchable_blocks_for_qwen4():
    cal = parse_calibration_dict(synthetic_report_dict())

    model = fit_linear_transfer(cal, family="pinned_h2d", quantile="p50")
    # 2 MiB -> 180 us, 32 MiB -> 2680 us => startup = 40/3 us, marginal = 12.582912 GB/s.
    assert model.startup_us == pytest.approx(40.0 / 3.0, rel=1e-4)
    assert model.marginal_gb_s == pytest.approx(12.582912, rel=1e-4)
    assert estimate_transfer_us(QWEN4_CHUNK_BYTES, cal, family="pinned_h2d", quantile="p50") == (
        pytest.approx(180.0, rel=1e-4)
    )

    est_2mib = prefetchable_blocks(
        600.0, QWEN4_CHUNK_BYTES, cal, family="pinned_h2d", quantile="p50"
    )
    assert est_2mib.effective_budget_us == pytest.approx(450.0)
    assert est_2mib.blocks == 2
    assert est_2mib.coalesced_blocks == 2
    assert est_2mib.feasible is True
    assert "synthetic_calibration_fixture" in est_2mib.warnings

    est_qwen = prefetchable_blocks(
        620.0, QWEN4_NOMINAL_EXPERT_BYTES, cal, family="pinned_h2d", quantile="p50"
    )
    assert est_qwen.blocks == 3
    assert est_qwen.coalesced_blocks == 3

    # Including host submit/sync overhead (+25 us/block) increases per-block cost.
    est_with_host = prefetchable_blocks(
        620.0,
        QWEN4_NOMINAL_EXPERT_BYTES,
        cal,
        family="pinned_h2d",
        quantile="p50",
        include_host_overhead=True,
    )
    assert est_with_host.per_block_us == pytest.approx(est_qwen.per_block_us + 25.0, rel=1e-4)
    assert est_with_host.blocks == 2

    # Summary compares pinned vs pageable vs UVA and physical VRAM D2D.
    summary = summarize_prefetch_paths(
        cal, overlap_us=1000.0, block_bytes=QWEN4_NOMINAL_EXPERT_BYTES
    )
    assert summary.pinned_h2d_p50 is not None and summary.pageable_h2d_p50 is not None
    assert summary.mapped_uva_read_p50 is not None
    assert summary.pinned_over_pageable_speedup is not None
    assert summary.pinned_over_pageable_speedup > 2.0
    assert summary.vram_d2d_physical_gb_s == pytest.approx(239.674, rel=1e-2)
    assert summary.vram_over_pinned_h2d_ratio is not None
    assert summary.vram_over_pinned_h2d_ratio > 15.0

    # Zero overlap yields 0 blocks cleanly.
    est_zero = prefetchable_blocks(0.0, QWEN4_NOMINAL_EXPERT_BYTES, cal)
    assert est_zero.blocks == 0 and est_zero.feasible is False


def test_matches_machine_with_real_placement_machine_dataclass():
    cal_live = parse_calibration_dict(synthetic_report_dict(synthetic=False))
    cal_syn = parse_calibration_dict(synthetic_report_dict(synthetic=True))
    host = _sample_machine()

    assert matches_machine(cal_live, host) is True
    assert matches_machine(cal_syn, host) is False
    assert matches_machine(cal_live, _sample_machine(architecture="8.6")) is False
    assert matches_machine(cal_live, _sample_machine(total_mib=16384)) is False
    assert matches_machine(cal_live, _sample_machine(gpu="RTX 5090")) is False


def test_runner_adapter_dependency_injection_and_cache(tmp_path: Path):
    exe = tmp_path / "machine_transfer.exe"
    exe.write_bytes(b"stub")

    raw_live = json.dumps(synthetic_report_dict(synthetic=False))
    recorded_cmds: list[list[str]] = []

    class FakeRunner:
        def __init__(self, result: CommandResult) -> None:
            self._result = result

        def run(self, args, *, timeout_s: float) -> CommandResult:
            recorded_cmds.append(list(args))
            assert timeout_s > 0
            return self._result

    adapter = ExecutableTransferCalibrator(
        exe, runner=FakeRunner(CommandResult(0, raw_live, ""))
    )
    cal = adapter.measure(device=0, warmup=2, samples=10, pinned_budget_mib=16, skip_uva=True)
    assert cal.all_verified is True
    assert "--skip-uva" in recorded_cmds[0]
    assert "--pinned-budget-mib" in recorded_cmds[0]

    # CUDA unavailable exit code -> TransferUnavailableError.
    no_cuda = ExecutableTransferCalibrator(
        exe, runner=FakeRunner(CommandResult(EXIT_CUDA_UNAVAILABLE, "", "no CUDA device"))
    )
    with pytest.raises(TransferUnavailableError, match="no CUDA"):
        no_cuda.measure()

    # Non-zero runtime error -> TransferError.
    failing = ExecutableTransferCalibrator(
        exe, runner=FakeRunner(CommandResult(1, "", "byte verification failed"))
    )
    with pytest.raises(TransferError, match="byte verification"):
        failing.measure()

    # Missing executable -> TransferUnavailableError.
    missing = ExecutableTransferCalibrator(tmp_path / "missing.exe")
    with pytest.raises(TransferUnavailableError):
        missing.measure()

    # Cache refuses synthetic fixtures, accepts non-synthetic and validates against Machine.
    cache_path = tmp_path / "transfer_calibration.json"
    with pytest.raises(TransferValidationError, match="synthetic"):
        save_calibration_json(cache_path, json.dumps(synthetic_report_dict(synthetic=True)))
    save_calibration_json(cache_path, raw_live)
    assert load_cached_calibration(cache_path, _sample_machine()) is not None
    assert load_cached_calibration(cache_path, _sample_machine(architecture="7.5")) is None


def test_cli_validate_analyze_and_missing_run(tmp_path: Path, capsys):
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(synthetic_report_dict()), encoding="utf-8")

    assert cli_main(["validate", str(report_file)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True and val_out["schema_version"] == 1

    assert (
        cli_main(
            [
                "analyze",
                str(report_file),
                "--overlap-us",
                "620",
                "--block-bytes",
                str(QWEN4_NOMINAL_EXPERT_BYTES),
                "--safety-factor",
                str(DEFAULT_SAFETY_FACTOR),
                "--json",
            ]
        )
        == 0
    )
    ana_out = json.loads(capsys.readouterr().out)
    assert ana_out["pinned_h2d_p50"]["blocks"] == 3
    assert ana_out["vram_d2d_physical_gb_s"] > 200.0

    # Invalid file -> exit 1.
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{\"schema_version\": 999}", encoding="utf-8")
    assert cli_main(["validate", str(bad_file)]) == 1
    capsys.readouterr()

    # Missing executable -> exit 3 (CUDA / binary unavailable).
    assert cli_main(["run", "--exe", str(tmp_path / "no_such_exe")]) == EXIT_CUDA_UNAVAILABLE
    capsys.readouterr()


def test_cpp_core_json_and_python_parser_parity(tmp_path: Path):
    """Compile and run verification/machine/transfer/contract.cpp without CUDA and verify
    that its emitted versioned JSON passes Python strict validation and matches prefetch math."""
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("No host C++ compiler available for offline contract parity check")

    exe = tmp_path / "transfer_contract"
    contract_cpp = REPO_ROOT / "verification" / "machine" / "transfer" / "contract.cpp"
    compile_proc = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            f"-I{REPO_ROOT}",
            str(contract_cpp),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, compile_proc.stderr

    # Run all C++ offline contract assertions.
    run_proc = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0, run_proc.stderr

    # Emit synthetic JSON from C++ serialize_report_json and validate with Python parser.
    emit_proc = subprocess.run(
        [str(exe), "--emit-synthetic-json"], capture_output=True, text=True, check=False
    )
    assert emit_proc.returncode == 0, emit_proc.stderr
    cal = parse_calibration_json(emit_proc.stdout, require_verified=True)
    assert cal.synthetic is True
    assert cal.device.name == 'Synthetic "RTX" Test GPU'
    assert cal.device.uuid == "GPU-01234567-89ab-cdef-fedc-ba9876543210"
    assert cal.device.luid == "1122334455667788"

    # Cross-check C++ contract math against Python analyze.py on identical inputs.
    est = prefetchable_blocks(
        620.0, QWEN4_NOMINAL_EXPERT_BYTES, cal, family="pinned_h2d", quantile="p50"
    )
    assert est.blocks == 3 and est.coalesced_blocks == 3
