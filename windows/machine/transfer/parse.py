"""Strict parser and validator for versioned CUDA transfer calibration JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..cache import unique_fields
from .models import (
    L2_BYPASS_MULTIPLIER,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    VALID_FAMILIES,
    VALID_STATUSES,
    VALID_TIMING_SOURCES,
    CalibrationOverhead,
    DeviceIdentity,
    LatencySummary,
    MemoryBudget,
    PathMeasurement,
    SamplingSpec,
    TransferCalibration,
)
from .ports import TransferValidationError

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _reject_json_constant(token: str) -> Any:
    raise TransferValidationError(f"Non-finite JSON constant not allowed: {token}")


def _require_mapping(obj: Any, path: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise TransferValidationError(f"{path}: expected JSON object")
    return obj


def _require_bool(obj: dict[str, Any], key: str, path: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise TransferValidationError(f"{path}.{key}: expected boolean")
    return obj[key]


def _require_int(
    obj: dict[str, Any], key: str, path: str, *, minimum: int | None = None
) -> int:
    if key not in obj:
        raise TransferValidationError(f"{path}.{key}: missing integer")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TransferValidationError(f"{path}.{key}: expected integer")
    if minimum is not None and val < minimum:
        raise TransferValidationError(f"{path}.{key}: must be >= {minimum}, got {val}")
    return val


def _require_float(
    obj: dict[str, Any], key: str, path: str, *, minimum: float | None = None
) -> float:
    if key not in obj:
        raise TransferValidationError(f"{path}.{key}: missing number")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TransferValidationError(f"{path}.{key}: expected finite number")
    out = float(val)
    if not math.isfinite(out):
        raise TransferValidationError(f"{path}.{key}: non-finite number")
    if minimum is not None and out < minimum:
        raise TransferValidationError(f"{path}.{key}: must be >= {minimum}, got {out}")
    return out


def _require_str(
    obj: dict[str, Any], key: str, path: str, *, non_empty: bool = False
) -> str:
    if key not in obj or not isinstance(obj[key], str):
        raise TransferValidationError(f"{path}.{key}: expected string")
    val = obj[key]
    if non_empty and not val.strip():
        raise TransferValidationError(f"{path}.{key}: must not be empty")
    return val


def _parse_latency(raw: Any, path: str, *, require_samples: bool) -> LatencySummary:
    obj = _require_mapping(raw, path)
    count = _require_int(obj, "count", path, minimum=1 if require_samples else 0)
    min_us = _require_float(obj, "min", path, minimum=0.0)
    mean_us = _require_float(obj, "mean", path, minimum=0.0)
    p50_us = _require_float(obj, "p50", path, minimum=0.0)
    p95_us = _require_float(obj, "p95", path, minimum=0.0)
    p99_us = _require_float(obj, "p99", path, minimum=0.0)
    max_us = _require_float(obj, "max", path, minimum=0.0)

    eps = 1e-3  # 1 ns tolerance for 3-decimal-place JSON rounding
    if count > 0:
        if not (min_us <= p50_us + eps and p50_us <= p95_us + eps
                and p95_us <= p99_us + eps and p99_us <= max_us + eps):
            raise TransferValidationError(
                f"{path}: non-monotonic percentiles "
                f"(min={min_us}, p50={p50_us}, p95={p95_us}, p99={p99_us}, max={max_us})"
            )
        if not (min_us - eps <= mean_us <= max_us + eps):
            raise TransferValidationError(
                f"{path}: mean ({mean_us}) outside [min={min_us}, max={max_us}]"
            )
    return LatencySummary(
        count=count,
        min_us=min_us,
        mean_us=mean_us,
        p50_us=p50_us,
        p95_us=p95_us,
        p99_us=p99_us,
        max_us=max_us,
    )


def _parse_device(raw: Any) -> DeviceIdentity:
    obj = _require_mapping(raw, "device")
    total_vram = _require_int(obj, "total_vram_bytes", "device", minimum=1)
    free_before = _require_int(obj, "free_vram_before_bytes", "device", minimum=0)
    free_after = _require_int(obj, "free_vram_after_bytes", "device", minimum=0)
    if free_before > total_vram or free_after > total_vram:
        raise TransferValidationError("device: free_vram exceeds total_vram_bytes")
    return DeviceIdentity(
        index=_require_int(obj, "index", "device", minimum=0),
        name=_require_str(obj, "name", "device", non_empty=True),
        uuid=_require_str(obj, "uuid", "device", non_empty=True),
        luid=_require_str(obj, "luid", "device"),
        pci_bus_id=_require_str(obj, "pci_bus_id", "device"),
        compute_capability=_require_str(obj, "compute_capability", "device", non_empty=True),
        sm_count=_require_int(obj, "sm_count", "device", minimum=1),
        l2_cache_bytes=_require_int(obj, "l2_cache_bytes", "device", minimum=0),
        total_vram_bytes=total_vram,
        free_vram_before_bytes=free_before,
        free_vram_after_bytes=free_after,
        memory_bus_width_bits=_require_int(obj, "memory_bus_width_bits", "device", minimum=0),
        memory_clock_khz=_require_int(obj, "memory_clock_khz", "device", minimum=0),
        async_engine_count=_require_int(obj, "async_engine_count", "device", minimum=0),
        driver_model=_require_str(obj, "driver_model", "device", non_empty=True),
        integrated=_require_bool(obj, "integrated", "device"),
        can_map_host_memory=_require_bool(obj, "can_map_host_memory", "device"),
        unified_addressing=_require_bool(obj, "unified_addressing", "device"),
        cuda_runtime_version=_require_int(obj, "cuda_runtime_version", "device", minimum=0),
        cuda_driver_version=_require_int(obj, "cuda_driver_version", "device", minimum=0),
    )


def _parse_budget(raw: Any) -> MemoryBudget:
    obj = _require_mapping(raw, "budget")
    vram_budget = _require_int(obj, "vram_budget_bytes", "budget", minimum=0)
    pinned_budget = _require_int(obj, "pinned_budget_bytes", "budget", minimum=0)
    pageable_budget = _require_int(obj, "pageable_budget_bytes", "budget", minimum=0)
    peak_vram = _require_int(obj, "peak_vram_allocated_bytes", "budget", minimum=0)
    peak_pinned = _require_int(obj, "peak_pinned_allocated_bytes", "budget", minimum=0)
    peak_pageable = _require_int(obj, "peak_pageable_allocated_bytes", "budget", minimum=0)
    headroom = _require_int(obj, "vram_reserve_headroom_bytes", "budget", minimum=0)
    vram_released = _require_bool(obj, "vram_released", "budget")
    pinned_released = _require_bool(obj, "pinned_released", "budget")

    if peak_vram > vram_budget:
        raise TransferValidationError(
            f"budget: peak_vram_allocated_bytes ({peak_vram}) > vram_budget_bytes ({vram_budget})"
        )
    if peak_pinned > pinned_budget:
        raise TransferValidationError(
            f"budget: peak_pinned_allocated_bytes ({peak_pinned}) > "
            f"pinned_budget_bytes ({pinned_budget})"
        )
    if peak_pageable > pageable_budget:
        raise TransferValidationError(
            f"budget: peak_pageable_allocated_bytes ({peak_pageable}) > "
            f"pageable_budget_bytes ({pageable_budget})"
        )
    if not vram_released or not pinned_released:
        raise TransferValidationError("budget: device or pinned buffers were not released")

    return MemoryBudget(
        vram_budget_bytes=vram_budget,
        pinned_budget_bytes=pinned_budget,
        pageable_budget_bytes=pageable_budget,
        peak_vram_allocated_bytes=peak_vram,
        peak_pinned_allocated_bytes=peak_pinned,
        peak_pageable_allocated_bytes=peak_pageable,
        vram_reserve_headroom_bytes=headroom,
        vram_released=vram_released,
        pinned_released=pinned_released,
    )


def _parse_sampling(raw: Any, device: DeviceIdentity) -> SamplingSpec:
    obj = _require_mapping(raw, "sampling")
    warmup = _require_int(obj, "warmup_iterations", "sampling", minimum=1)
    measured = _require_int(obj, "measured_iterations", "sampling", minimum=1)
    chunk_bytes = _require_int(obj, "chunk_bytes", "sampling", minimum=1)
    sustained_h2d = _require_int(obj, "sustained_h2d_bytes", "sampling", minimum=0)
    d2d_copy = _require_int(obj, "vram_d2d_copy_bytes", "sampling", minimum=0)
    d2d_ws = _require_int(obj, "vram_d2d_working_set_bytes", "sampling", minimum=0)
    l2_ratio = _require_float(obj, "vram_d2d_l2_ratio", "sampling", minimum=0.0)
    l2_verified = _require_bool(obj, "vram_d2d_l2_bypass_verified", "sampling")

    if d2d_ws != 2 * d2d_copy:
        raise TransferValidationError(
            f"sampling: vram_d2d_working_set_bytes ({d2d_ws}) != 2 * vram_d2d_copy_bytes"
        )
    if (
        device.l2_cache_bytes > 0
        and l2_verified
        and d2d_ws < L2_BYPASS_MULTIPLIER * device.l2_cache_bytes
    ):
        raise TransferValidationError(
            "sampling: vram_d2d_l2_bypass_verified is true despite working_set < 4x L2 cache"
        )
    return SamplingSpec(
        warmup_iterations=warmup,
        measured_iterations=measured,
        chunk_bytes=chunk_bytes,
        sustained_h2d_bytes=sustained_h2d,
        vram_d2d_copy_bytes=d2d_copy,
        vram_d2d_working_set_bytes=d2d_ws,
        vram_d2d_l2_ratio=l2_ratio,
        vram_d2d_l2_bypass_verified=l2_verified,
    )


def _parse_overhead(raw: Any) -> CalibrationOverhead:
    obj = _require_mapping(raw, "overhead")
    return CalibrationOverhead(
        total_wall_ms=_require_float(obj, "total_wall_ms", "overhead", minimum=0.0),
        setup_ms=_require_float(obj, "setup_ms", "overhead", minimum=0.0),
        warmup_ms=_require_float(obj, "warmup_ms", "overhead", minimum=0.0),
        measure_ms=_require_float(obj, "measure_ms", "overhead", minimum=0.0),
        verify_ms=_require_float(obj, "verify_ms", "overhead", minimum=0.0),
        teardown_ms=_require_float(obj, "teardown_ms", "overhead", minimum=0.0),
    )


def _parse_path(
    raw: Any, index: int, device: DeviceIdentity, *, require_verified: bool
) -> PathMeasurement:
    where = f"paths[{index}]"
    obj = _require_mapping(raw, where)
    name = _require_str(obj, "name", where, non_empty=True)
    family = _require_str(obj, "family", where, non_empty=True)
    status = _require_str(obj, "status", where, non_empty=True)
    skip_reason = _require_str(obj, "skip_reason", where)
    timing_source = _require_str(obj, "timing_source", where, non_empty=True)
    cache_mode = _require_str(obj, "cache_mode", where, non_empty=True)

    if family not in VALID_FAMILIES:
        raise TransferValidationError(f"{where}.family: unknown family {family!r}")
    if status not in VALID_STATUSES:
        raise TransferValidationError(f"{where}.status: unknown status {status!r}")
    if timing_source not in VALID_TIMING_SOURCES:
        raise TransferValidationError(f"{where}.timing_source: unknown source {timing_source!r}")

    payload_bytes = _require_int(obj, "payload_bytes", where, minimum=0)
    bus_factor = _require_int(obj, "bus_traffic_factor", where, minimum=1)
    effective_bytes = _require_int(obj, "effective_bytes", where, minimum=0)
    working_set_bytes = _require_int(obj, "working_set_bytes", where, minimum=0)
    l2_bypass = _require_bool(obj, "l2_bypass_verified", where)
    warmup = _require_int(obj, "warmup", where, minimum=0)
    samples = _require_int(obj, "samples", where, minimum=0)
    bytes_verified = _require_bool(obj, "bytes_verified", where)
    digest_hex = _require_str(obj, "digest_hex", where)

    executed = status != "skipped"
    latency = _parse_latency(obj.get("latency_us"), f"{where}.latency_us", require_samples=executed)
    host_wall = _parse_latency(
        obj.get("host_wall_us"), f"{where}.host_wall_us", require_samples=executed
    )
    cuda_event = _parse_latency(
        obj.get("cuda_event_us"), f"{where}.cuda_event_us", require_samples=executed
    )
    host_overhead = _require_float(obj, "host_overhead_p50_us", where, minimum=0.0)
    bw_gb_s = _require_float(obj, "bandwidth_gb_s", where, minimum=0.0)
    bw_p95_gb_s = _require_float(obj, "bandwidth_p95_gb_s", where, minimum=0.0)
    payload_gb_s = _require_float(obj, "payload_gb_s", where, minimum=0.0)

    if effective_bytes != payload_bytes * bus_factor:
        raise TransferValidationError(
            f"{where}: effective_bytes ({effective_bytes}) != payload_bytes * bus_traffic_factor"
        )
    if family == "vram_d2d" and bus_factor != 2:
        raise TransferValidationError(f"{where}: vram_d2d must have bus_traffic_factor == 2")
    if family != "vram_d2d" and bus_factor != 1:
        raise TransferValidationError(f"{where}: {family} must have bus_traffic_factor == 1")
    if family == "pageable_h2d" and timing_source != "host_wall_e2e":
        raise TransferValidationError(
            f"{where}: pageable_h2d must use timing_source='host_wall_e2e'"
        )

    if not executed:
        if not skip_reason.strip():
            raise TransferValidationError(f"{where}: skipped path must provide skip_reason")
    else:
        if payload_bytes <= 0:
            raise TransferValidationError(f"{where}: executed path must have payload_bytes > 0")
        if samples != latency.count:
            raise TransferValidationError(
                f"{where}: samples ({samples}) != latency_us.count ({latency.count})"
            )
        if require_verified and not bytes_verified:
            raise TransferValidationError(f"{where}: executed path failed byte verification")
        if bytes_verified and (len(digest_hex) != 32 or not set(digest_hex) <= _HEX_CHARS):
            raise TransferValidationError(
                f"{where}.digest_hex: expected 32 hex characters when bytes_verified is true"
            )
        if latency.p50_us <= 0.0:
            raise TransferValidationError(f"{where}: latency_us.p50 must be > 0")
        expected_source = host_wall if timing_source == "host_wall_e2e" else cuda_event
        if abs(latency.p50_us - expected_source.p50_us) > 0.005:
            raise TransferValidationError(
                f"{where}: latency_us.p50 does not match {timing_source}"
            )
        # Anti-L2-replay check: disallow claiming physical VRAM bandwidth when working_set < 4x L2.
        if (
            family == "vram_d2d"
            and device.l2_cache_bytes > 0
            and working_set_bytes < L2_BYPASS_MULTIPLIER * device.l2_cache_bytes
            and (l2_bypass or status == "ok")
        ):
            raise TransferValidationError(
                f"{where}: vram_d2d working_set ({working_set_bytes}) < 4x L2 "
                f"({device.l2_cache_bytes}); cannot report status='ok' or "
                "l2_bypass_verified=true"
            )
        # Bandwidth consistency cross-check against effective_bytes / p50 and p95 latency.
        expected_bw = effective_bytes / (latency.p50_us * 1000.0)
        if abs(bw_gb_s - expected_bw) > max(0.05, expected_bw * 0.01):
            raise TransferValidationError(
                f"{where}: bandwidth_gb_s ({bw_gb_s}) inconsistent with "
                f"effective_bytes/p50 ({expected_bw:.3f})"
            )
        if latency.p95_us > 0.0:
            expected_p95_bw = effective_bytes / (latency.p95_us * 1000.0)
            if abs(bw_p95_gb_s - expected_p95_bw) > max(0.05, expected_p95_bw * 0.01):
                raise TransferValidationError(
                    f"{where}: bandwidth_p95_gb_s ({bw_p95_gb_s}) inconsistent with "
                    f"effective_bytes/p95 ({expected_p95_bw:.3f})"
                )
        expected_payload_bw = payload_bytes / (latency.p50_us * 1000.0)
        if abs(payload_gb_s - expected_payload_bw) > max(0.05, expected_payload_bw * 0.01):
            raise TransferValidationError(
                f"{where}: payload_gb_s ({payload_gb_s}) inconsistent with "
                f"payload_bytes/p50 ({expected_payload_bw:.3f})"
            )

    return PathMeasurement(
        name=name,
        family=family,
        status=status,
        skip_reason=skip_reason,
        timing_source=timing_source,
        cache_mode=cache_mode,
        payload_bytes=payload_bytes,
        bus_traffic_factor=bus_factor,
        effective_bytes=effective_bytes,
        working_set_bytes=working_set_bytes,
        l2_bypass_verified=l2_bypass,
        warmup=warmup,
        samples=samples,
        bytes_verified=bytes_verified,
        digest_hex=digest_hex,
        latency_us=latency,
        host_wall_us=host_wall,
        cuda_event_us=cuda_event,
        host_overhead_p50_us=host_overhead,
        bandwidth_gb_s=bw_gb_s,
        bandwidth_p95_gb_s=bw_p95_gb_s,
        payload_gb_s=payload_gb_s,
    )


def parse_calibration_dict(
    raw: Any, *, require_verified: bool = True
) -> TransferCalibration:
    """Validate and decode a deserialized calibration JSON object."""
    root = _require_mapping(raw, "root")
    schema_version = _require_int(root, "schema_version", "root")
    if schema_version != SCHEMA_VERSION:
        raise TransferValidationError(
            f"Unsupported transfer calibration schema_version: {schema_version} "
            f"(expected {SCHEMA_VERSION})"
        )
    schema_name = _require_str(root, "schema_name", "root", non_empty=True)
    if schema_name != SCHEMA_NAME:
        raise TransferValidationError(
            f"Unexpected schema_name: {schema_name!r} (expected {SCHEMA_NAME!r})"
        )
    benchmark_version = _require_str(root, "benchmark_version", "root", non_empty=True)
    synthetic = _require_bool(root, "synthetic", "root")

    device = _parse_device(root.get("device"))
    budget = _parse_budget(root.get("budget"))
    sampling = _parse_sampling(root.get("sampling"), device)
    overhead = _parse_overhead(root.get("overhead"))

    raw_paths = root.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise TransferValidationError("paths: expected non-empty array")
    seen_names: set[str] = set()
    paths: list[PathMeasurement] = []
    for idx, entry in enumerate(raw_paths):
        parsed = _parse_path(entry, idx, device, require_verified=require_verified)
        if parsed.name in seen_names:
            raise TransferValidationError(f"paths[{idx}]: duplicate path name {parsed.name!r}")
        seen_names.add(parsed.name)
        paths.append(parsed)

    all_verified = _require_bool(root, "all_verified", "root")
    executed = [p for p in paths if p.status != "skipped"]
    expected_all_verified = bool(executed) and all(p.bytes_verified for p in executed)
    if all_verified != expected_all_verified:
        raise TransferValidationError(
            f"all_verified ({all_verified}) disagrees with executed path flags "
            f"({expected_all_verified})"
        )
    if require_verified and not all_verified:
        raise TransferValidationError("Calibration report is not fully byte-verified")

    return TransferCalibration(
        schema_version=schema_version,
        schema_name=schema_name,
        benchmark_version=benchmark_version,
        synthetic=synthetic,
        device=device,
        budget=budget,
        sampling=sampling,
        overhead=overhead,
        paths=tuple(paths),
        all_verified=all_verified,
    )


def parse_calibration_json(
    text: str, *, require_verified: bool = True
) -> TransferCalibration:
    """Parse raw JSON text with strict rejection of NaN/Infinity and schema violations."""
    try:
        raw = json.loads(
            text, parse_constant=_reject_json_constant, object_pairs_hook=unique_fields
        )
    except TransferValidationError:
        raise
    except ValueError as exc:
        raise TransferValidationError(f"Malformed calibration JSON: {exc}") from exc
    return parse_calibration_dict(raw, require_verified=require_verified)


def load_calibration_file(
    path: Path, *, require_verified: bool = True
) -> TransferCalibration:
    """Read and strictly validate a calibration JSON file from disk."""
    return parse_calibration_json(
        path.read_text(encoding="utf-8-sig"), require_verified=require_verified
    )
