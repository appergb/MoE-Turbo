"""Immutable domain value objects for CUDA transfer bandwidth calibration."""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = 1
SCHEMA_NAME = "moe_turbo.machine.transfer"

MIB = 1024 * 1024
QWEN4_NOMINAL_EXPERT_BYTES = 1_769_472  # 1.6875 MiB (docs/architecture/INFERENCE.md)
QWEN4_CHUNK_BYTES = 2 * MIB  # 2 MiB latency calibration chunk
DEFAULT_SAFETY_FACTOR = 0.75  # Matches inference/experts/pipeline.hpp Window::permits
L2_BYPASS_MULTIPLIER = 4

VALID_FAMILIES = frozenset({"pinned_h2d", "pageable_h2d", "vram_d2d", "mapped_uva_read"})
VALID_STATUSES = frozenset({"ok", "degraded_l2_resident", "skipped"})
VALID_TIMING_SOURCES = frozenset({"cuda_event", "host_wall_e2e"})


@dataclass(frozen=True)
class DeviceIdentity:
    index: int
    name: str
    uuid: str
    luid: str
    pci_bus_id: str
    compute_capability: str
    sm_count: int
    l2_cache_bytes: int
    total_vram_bytes: int
    free_vram_before_bytes: int
    free_vram_after_bytes: int
    memory_bus_width_bits: int
    memory_clock_khz: int
    async_engine_count: int
    driver_model: str
    integrated: bool
    can_map_host_memory: bool
    unified_addressing: bool
    cuda_runtime_version: int
    cuda_driver_version: int


@dataclass(frozen=True)
class MemoryBudget:
    vram_budget_bytes: int
    pinned_budget_bytes: int
    pageable_budget_bytes: int
    peak_vram_allocated_bytes: int
    peak_pinned_allocated_bytes: int
    peak_pageable_allocated_bytes: int
    vram_reserve_headroom_bytes: int
    vram_released: bool
    pinned_released: bool


@dataclass(frozen=True)
class SamplingSpec:
    warmup_iterations: int
    measured_iterations: int
    chunk_bytes: int
    sustained_h2d_bytes: int
    vram_d2d_copy_bytes: int
    vram_d2d_working_set_bytes: int
    vram_d2d_l2_ratio: float
    vram_d2d_l2_bypass_verified: bool


@dataclass(frozen=True)
class CalibrationOverhead:
    total_wall_ms: float
    setup_ms: float
    warmup_ms: float
    measure_ms: float
    verify_ms: float
    teardown_ms: float


@dataclass(frozen=True)
class LatencySummary:
    count: int
    min_us: float
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    max_us: float

    def quantile(self, name: str) -> float:
        if name == "p50":
            return self.p50_us
        if name == "p95":
            return self.p95_us
        if name == "p99":
            return self.p99_us
        if name == "mean":
            return self.mean_us
        if name == "min":
            return self.min_us
        if name == "max":
            return self.max_us
        raise ValueError(f"Unsupported latency quantile: {name!r}")


@dataclass(frozen=True)
class PathMeasurement:
    name: str
    family: str
    status: str
    skip_reason: str
    timing_source: str
    cache_mode: str
    payload_bytes: int
    bus_traffic_factor: int
    effective_bytes: int
    working_set_bytes: int
    l2_bypass_verified: bool
    warmup: int
    samples: int
    bytes_verified: bool
    digest_hex: str
    latency_us: LatencySummary
    host_wall_us: LatencySummary
    cuda_event_us: LatencySummary
    host_overhead_p50_us: float
    bandwidth_gb_s: float
    bandwidth_p95_gb_s: float
    payload_gb_s: float

    @property
    def usable(self) -> bool:
        return self.status == "ok" and self.bytes_verified


@dataclass(frozen=True)
class TransferCalibration:
    schema_version: int
    schema_name: str
    benchmark_version: str
    synthetic: bool
    device: DeviceIdentity
    budget: MemoryBudget
    sampling: SamplingSpec
    overhead: CalibrationOverhead
    paths: tuple[PathMeasurement, ...]
    all_verified: bool

    def path(self, name: str) -> PathMeasurement | None:
        for item in self.paths:
            if item.name == name:
                return item
        return None

    def family_paths(self, family: str) -> tuple[PathMeasurement, ...]:
        return tuple(item for item in self.paths if item.family == family)


@dataclass(frozen=True)
class LinearTransferModel:
    family: str
    quantile: str
    startup_us: float
    us_per_byte: float
    marginal_gb_s: float
    small_payload_bytes: int
    small_latency_us: float
    large_payload_bytes: int
    large_latency_us: float
    extra_host_overhead_us: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrefetchEstimate:
    family: str
    quantile: str
    overlap_us: float
    safety_factor: float
    effective_budget_us: float
    block_bytes: int
    startup_us: float
    marginal_gb_s: float
    per_block_us: float
    blocks: int
    coalesced_blocks: int
    utilization: float
    feasible: bool
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "quantile": self.quantile,
            "overlap_us": round(self.overlap_us, 3),
            "safety_factor": self.safety_factor,
            "effective_budget_us": round(self.effective_budget_us, 3),
            "block_bytes": self.block_bytes,
            "startup_us": round(self.startup_us, 3),
            "marginal_gb_s": round(self.marginal_gb_s, 3),
            "per_block_us": round(self.per_block_us, 3),
            "blocks": self.blocks,
            "coalesced_blocks": self.coalesced_blocks,
            "utilization": round(self.utilization, 4),
            "feasible": self.feasible,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PathComparison:
    block_bytes: int
    overlap_us: float
    safety_factor: float
    pinned_h2d_p50: PrefetchEstimate | None
    pinned_h2d_p95: PrefetchEstimate | None
    pageable_h2d_p50: PrefetchEstimate | None
    pageable_h2d_p95: PrefetchEstimate | None
    mapped_uva_read_p50: PrefetchEstimate | None
    mapped_uva_read_p95: PrefetchEstimate | None
    vram_d2d_physical_gb_s: float | None
    pinned_over_pageable_speedup: float | None
    vram_over_pinned_h2d_ratio: float | None
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "block_bytes": self.block_bytes,
            "overlap_us": round(self.overlap_us, 3),
            "safety_factor": self.safety_factor,
            "pinned_h2d_p50": self.pinned_h2d_p50.as_dict() if self.pinned_h2d_p50 else None,
            "pinned_h2d_p95": self.pinned_h2d_p95.as_dict() if self.pinned_h2d_p95 else None,
            "pageable_h2d_p50": self.pageable_h2d_p50.as_dict() if self.pageable_h2d_p50 else None,
            "pageable_h2d_p95": self.pageable_h2d_p95.as_dict() if self.pageable_h2d_p95 else None,
            "mapped_uva_read_p50": (
                self.mapped_uva_read_p50.as_dict() if self.mapped_uva_read_p50 else None
            ),
            "mapped_uva_read_p95": (
                self.mapped_uva_read_p95.as_dict() if self.mapped_uva_read_p95 else None
            ),
            "vram_d2d_physical_gb_s": (
                round(self.vram_d2d_physical_gb_s, 3)
                if self.vram_d2d_physical_gb_s is not None
                else None
            ),
            "pinned_over_pageable_speedup": (
                round(self.pinned_over_pageable_speedup, 3)
                if self.pinned_over_pageable_speedup is not None
                else None
            ),
            "vram_over_pinned_h2d_ratio": (
                round(self.vram_over_pinned_h2d_ratio, 3)
                if self.vram_over_pinned_h2d_ratio is not None
                else None
            ),
            "warnings": list(self.warnings),
        }
