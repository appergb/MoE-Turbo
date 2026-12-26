"""Minimal analytical helpers turning transfer calibrations into prefetch budgets."""

from __future__ import annotations

import math

from ..adapter import pci_bus
from .models import (
    DEFAULT_SAFETY_FACTOR,
    MIB,
    QWEN4_NOMINAL_EXPERT_BYTES,
    LinearTransferModel,
    PathComparison,
    PathMeasurement,
    PrefetchEstimate,
    TransferCalibration,
)
from .ports import MachineIdentityLike


def _select_family_endpoints(
    calibration: TransferCalibration, family: str, *, allow_degraded: bool = False
) -> tuple[PathMeasurement, PathMeasurement, tuple[str, ...]]:
    candidates = [
        p
        for p in calibration.family_paths(family)
        if p.bytes_verified and (p.status == "ok" or (allow_degraded and p.status != "skipped"))
    ]
    if not candidates:
        raise ValueError(f"No usable measurements available for transfer family {family!r}")
    ordered = sorted(candidates, key=lambda p: p.payload_bytes)
    warnings: list[str] = []
    if any(p.status == "degraded_l2_resident" for p in ordered):
        warnings.append("vram_d2d_working_set_below_4x_l2")
    if family == "pageable_h2d":
        warnings.append("pageable_h2d_blocks_host_thread_during_staging")
    return ordered[0], ordered[-1], tuple(warnings)


def fit_linear_transfer(
    calibration: TransferCalibration,
    *,
    family: str = "pinned_h2d",
    quantile: str = "p95",
    include_host_overhead: bool = False,
    allow_degraded: bool = False,
) -> LinearTransferModel:
    """Fit Hockney alpha-beta (startup_us + us_per_byte * bytes) for a path family."""
    small, large, warnings = _select_family_endpoints(
        calibration, family, allow_degraded=allow_degraded
    )
    small_us = small.latency_us.quantile(quantile)
    large_us = large.latency_us.quantile(quantile)
    if small_us <= 0.0 or large_us <= 0.0:
        raise ValueError(f"Non-positive latency for family {family!r} quantile {quantile!r}")

    if large.payload_bytes > small.payload_bytes and large_us > small_us:
        slope = (large_us - small_us) / float(large.payload_bytes - small.payload_bytes)
        intercept = small_us - slope * float(small.payload_bytes)
        if intercept >= 0.0:
            startup_us = intercept
            us_per_byte = slope
        else:
            startup_us = 0.0
            us_per_byte = large_us / float(large.payload_bytes)
    else:
        startup_us = 0.0
        us_per_byte = large_us / float(large.payload_bytes)

    extra_host = 0.0
    if include_host_overhead and small.timing_source == "cuda_event":
        extra_host = max(0.0, small.host_overhead_p50_us)

    marginal_gb_s = 1.0 / (us_per_byte * 1000.0) if us_per_byte > 0.0 else 0.0
    return LinearTransferModel(
        family=family,
        quantile=quantile,
        startup_us=startup_us,
        us_per_byte=us_per_byte,
        marginal_gb_s=marginal_gb_s,
        small_payload_bytes=small.payload_bytes,
        small_latency_us=small_us,
        large_payload_bytes=large.payload_bytes,
        large_latency_us=large_us,
        extra_host_overhead_us=extra_host,
        warnings=warnings,
    )


def estimate_transfer_us(
    block_bytes: int,
    calibration: TransferCalibration,
    *,
    family: str = "pinned_h2d",
    quantile: str = "p95",
    include_host_overhead: bool = False,
) -> float:
    """Estimate single-block transfer duration in microseconds."""
    if block_bytes <= 0:
        raise ValueError("block_bytes must be positive")
    model = fit_linear_transfer(
        calibration,
        family=family,
        quantile=quantile,
        include_host_overhead=include_host_overhead,
    )
    return (model.startup_us + model.extra_host_overhead_us) + model.us_per_byte * float(
        block_bytes
    )


def prefetchable_blocks(
    overlap_us: float,
    block_bytes: int,
    calibration: TransferCalibration,
    *,
    family: str = "pinned_h2d",
    quantile: str = "p95",
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    include_host_overhead: bool = False,
) -> PrefetchEstimate:
    """Compute how many expert weight blocks fit inside an overlap window.

    Uses the calibrated Hockney linear model (matching core.hpp's
    estimate_prefetch_blocks) and applies the conservative safety factor
    aligned with inference/experts/pipeline.hpp (default 0.75).
    """
    if not math.isfinite(overlap_us) or overlap_us < 0.0:
        raise ValueError("overlap_us must be finite and non-negative")
    if block_bytes <= 0:
        raise ValueError("block_bytes must be positive")
    if not math.isfinite(safety_factor) or not 0.0 < safety_factor <= 1.0:
        raise ValueError("safety_factor must be within (0, 1]")

    model = fit_linear_transfer(
        calibration,
        family=family,
        quantile=quantile,
        include_host_overhead=include_host_overhead,
    )
    startup = model.startup_us + model.extra_host_overhead_us
    payload_us = model.us_per_byte * float(block_bytes)
    per_block_us = startup + payload_us
    effective_budget_us = overlap_us * safety_factor

    blocks = (
        math.floor(effective_budget_us / per_block_us)
        if effective_budget_us >= per_block_us
        else 0
    )
    coalesced = (
        math.floor((effective_budget_us - startup) / payload_us)
        if effective_budget_us >= startup + payload_us and payload_us > 0.0
        else 0
    )
    utilization = (blocks * per_block_us / overlap_us) if overlap_us > 0.0 else 0.0

    warnings = list(model.warnings)
    if calibration.synthetic:
        warnings.append("synthetic_calibration_fixture")

    return PrefetchEstimate(
        family=family,
        quantile=quantile,
        overlap_us=overlap_us,
        safety_factor=safety_factor,
        effective_budget_us=effective_budget_us,
        block_bytes=block_bytes,
        startup_us=startup,
        marginal_gb_s=model.marginal_gb_s,
        per_block_us=per_block_us,
        blocks=blocks,
        coalesced_blocks=coalesced,
        utilization=utilization,
        feasible=blocks >= 1,
        warnings=tuple(warnings),
    )


def physical_vram_bandwidth_gb_s(calibration: TransferCalibration) -> float | None:
    """Return verified physical VRAM D2D bandwidth (GB/s), or None if L2 bypass is unverified."""
    d2d = calibration.path("vram_d2d_sustained")
    if d2d is None or d2d.status != "ok" or not d2d.l2_bypass_verified or not d2d.bytes_verified:
        return None
    return d2d.bandwidth_gb_s


def summarize_prefetch_paths(
    calibration: TransferCalibration,
    *,
    overlap_us: float,
    block_bytes: int = QWEN4_NOMINAL_EXPERT_BYTES,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    include_host_overhead: bool = False,
) -> PathComparison:
    """Compare pinned H2D, pageable H2D, conditional UVA read, and verified VRAM D2D."""
    warnings: list[str] = []
    if calibration.synthetic:
        warnings.append("synthetic_calibration_fixture")

    def maybe(family: str, quantile: str) -> PrefetchEstimate | None:
        try:
            return prefetchable_blocks(
                overlap_us,
                block_bytes,
                calibration,
                family=family,
                quantile=quantile,
                safety_factor=safety_factor,
                include_host_overhead=include_host_overhead,
            )
        except ValueError:
            return None

    pinned_p50 = maybe("pinned_h2d", "p50")
    pinned_p95 = maybe("pinned_h2d", "p95")
    pageable_p50 = maybe("pageable_h2d", "p50")
    pageable_p95 = maybe("pageable_h2d", "p95")
    uva_p50 = maybe("mapped_uva_read", "p50")
    uva_p95 = maybe("mapped_uva_read", "p95")

    if uva_p50 is None:
        uva_path = calibration.path("mapped_uva_read_sustained") or calibration.path(
            "mapped_uva_read_2mib"
        )
        reason = uva_path.skip_reason if uva_path and uva_path.skip_reason else "unavailable"
        warnings.append(f"mapped_uva_read_unavailable:{reason}")

    vram_gb_s = physical_vram_bandwidth_gb_s(calibration)
    if vram_gb_s is None:
        warnings.append("physical_vram_d2d_unverified_or_skipped")

    pinned_speedup = None
    if pinned_p50 and pageable_p50 and pinned_p50.per_block_us > 0.0:
        pinned_speedup = pageable_p50.per_block_us / pinned_p50.per_block_us

    vram_ratio = None
    pinned_sustained = calibration.path("pinned_h2d_sustained")
    if (
        vram_gb_s is not None
        and pinned_sustained is not None
        and pinned_sustained.usable
        and pinned_sustained.bandwidth_gb_s > 0.0
    ):
        vram_ratio = vram_gb_s / pinned_sustained.bandwidth_gb_s

    return PathComparison(
        block_bytes=block_bytes,
        overlap_us=overlap_us,
        safety_factor=safety_factor,
        pinned_h2d_p50=pinned_p50,
        pinned_h2d_p95=pinned_p95,
        pageable_h2d_p50=pageable_p50,
        pageable_h2d_p95=pageable_p95,
        mapped_uva_read_p50=uva_p50,
        mapped_uva_read_p95=uva_p95,
        vram_d2d_physical_gb_s=vram_gb_s,
        pinned_over_pageable_speedup=pinned_speedup,
        vram_over_pinned_h2d_ratio=vram_ratio,
        warnings=tuple(warnings),
    )


def _normalize_gpu_name(name: str) -> str:
    return " ".join(name.lower().split())


def matches_machine(
    calibration: TransferCalibration, host: MachineIdentityLike
) -> bool:
    """Check whether a non-synthetic calibration belongs to the probed Machine."""
    if calibration.synthetic or not calibration.all_verified:
        return False
    if not host.architecture or host.total_mib <= 0:
        return False
    if bus := getattr(host, "gpu_bus_id", ""):
        expected = pci_bus(bus)
        if not expected or pci_bus(calibration.device.pci_bus_id) != expected:
            return False
    if calibration.device.compute_capability != host.architecture:
        return False
    cal_mib = calibration.device.total_vram_bytes / MIB
    if abs(cal_mib - float(host.total_mib)) > 128.0:
        return False
    host_name = _normalize_gpu_name(host.gpu)
    cal_name = _normalize_gpu_name(calibration.device.name)
    if not host_name or not cal_name:
        return False
    return host_name == cal_name or host_name in cal_name or cal_name in host_name
