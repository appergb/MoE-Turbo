"""Pure domain models and invariant validators for real-weight CPU cold-expert tests.

This module performs zero I/O and holds no prompt text, generated text, or credentials.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_KIND = "cpu_cold_expert_real_weight_manifest"
COMPARE_REPORT_KIND = "cpu_cold_expert_real_weight_comparison"
DEFAULT_SEED = 20260435


@dataclass(frozen=True)
class ModelContractSpec:
    """Validated routed-expert shape contract (defaults to Qwen4-35B-A3B)."""

    num_layers: int = 40
    experts_per_layer: int = 256
    n_embd: int = 2048
    n_ff: int = 512
    top_k: int = 8
    allowed_quant_types: tuple[str, ...] = ("Q4_K", "Q5_K", "Q6_K")

    def validate(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.experts_per_layer < 1:
            raise ValueError(f"experts_per_layer must be >= 1, got {self.experts_per_layer}")
        if self.n_embd < 256 or self.n_embd % 256 != 0:
            raise ValueError(f"n_embd must be a positive multiple of 256, got {self.n_embd}")
        if self.n_ff < 256 or self.n_ff % 256 != 0:
            raise ValueError(f"n_ff must be a positive multiple of 256, got {self.n_ff}")
        if not (1 <= self.top_k <= self.experts_per_layer):
            raise ValueError(f"top_k must be in 1..{self.experts_per_layer}, got {self.top_k}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "experts_per_layer": self.experts_per_layer,
            "n_embd": self.n_embd,
            "n_ff": self.n_ff,
            "top_k": self.top_k,
            "allowed_quant_types": list(self.allowed_quant_types),
        }


@dataclass(frozen=True)
class TraceSourceSummary:
    """Non-sensitive structural summary of an MTHOT trace source."""

    source_name: str
    trace_sha256: str
    mthot_rounds: int
    total_entries: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "trace_sha256": self.trace_sha256,
            "mthot_rounds": self.mthot_rounds,
            "total_entries": self.total_entries,
        }


@dataclass(frozen=True)
class AssumptionItem:
    """Explicit assumption or limitation attached to manifests and reports."""

    id: str
    statement: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "statement": self.statement}


@dataclass(frozen=True)
class ExpertEntry:
    """One cold expert in a sampled (round, layer) with exact MTHOT multiplicity."""

    idx: int
    expert: int
    multiplicity: int

    def to_dict(self) -> dict[str, int]:
        return {
            "idx": self.idx,
            "expert": self.expert,
            "multiplicity": self.multiplicity,
        }


@dataclass(frozen=True)
class JobSpec:
    """One synthetic row-to-expert assignment entry fed to cpu_experts()."""

    row: int
    idx: int
    expert: int

    def to_dict(self) -> dict[str, int]:
        return {
            "row": self.row,
            "idx": self.idx,
            "expert": self.expert,
        }


@dataclass(frozen=True)
class ManifestCase:
    """Single fixed (source, round, layer) CPU cold-expert benchmark case."""

    case_id: str
    source_name: str
    round_index: int
    layer: int
    rows: int
    profile: str
    activation_seed: int
    unique_experts: int
    total_jobs: int
    max_multiplicity: int
    experts: tuple[ExpertEntry, ...]
    jobs: tuple[JobSpec, ...]

    def validate(self, contract: ModelContractSpec) -> None:
        if not self.case_id:
            raise ValueError("ManifestCase.case_id must be non-empty")
        if not (0 <= self.layer < contract.num_layers):
            raise ValueError(
                f"{self.case_id}: layer {self.layer} out of 0..{contract.num_layers - 1}"
            )
        if not (1 <= self.rows <= 16):
            raise ValueError(f"{self.case_id}: rows {self.rows} out of supported 1..16")
        if not self.experts:
            raise ValueError(f"{self.case_id}: experts must be non-empty")

        base_idx = self.layer * contract.experts_per_layer
        expected_mult: dict[int, int] = {}
        for entry in self.experts:
            if entry.expert < 0 or entry.expert >= contract.experts_per_layer:
                raise ValueError(f"{self.case_id}: expert {entry.expert} out of range")
            if entry.idx != base_idx + entry.expert:
                raise ValueError(
                    f"{self.case_id}: idx {entry.idx} != layer*E+expert ({base_idx + entry.expert})"
                )
            if not (1 <= entry.multiplicity <= self.rows):
                raise ValueError(
                    f"{self.case_id}: multiplicity {entry.multiplicity} outside 1..{self.rows}"
                )
            if entry.idx in expected_mult:
                raise ValueError(f"{self.case_id}: duplicate expert idx {entry.idx}")
            expected_mult[entry.idx] = entry.multiplicity

        if self.unique_experts != len(self.experts):
            raise ValueError(f"{self.case_id}: unique_experts mismatch")
        if self.total_jobs != sum(expected_mult.values()):
            raise ValueError(f"{self.case_id}: total_jobs mismatch")
        if self.max_multiplicity != max(expected_mult.values()):
            raise ValueError(f"{self.case_id}: max_multiplicity mismatch")
        if len(self.jobs) != self.total_jobs:
            raise ValueError(f"{self.case_id}: jobs length mismatch")

        prev_row = 0
        row_seen: list[set[int]] = [set() for _ in range(self.rows)]
        seen_mult: dict[int, int] = {}
        for job in self.jobs:
            if not (0 <= job.row < self.rows):
                raise ValueError(f"{self.case_id}: job row {job.row} out of range")
            if job.row < prev_row:
                raise ValueError(
                    f"{self.case_id}: jobs must be sorted by non-decreasing row for cpu_experts()"
                )
            prev_row = job.row
            if job.idx not in expected_mult:
                raise ValueError(f"{self.case_id}: job idx {job.idx} not in experts")
            if job.expert != job.idx - base_idx:
                raise ValueError(f"{self.case_id}: job expert disagrees with idx")
            if job.idx in row_seen[job.row]:
                raise ValueError(f"{self.case_id}: duplicate expert idx {job.idx} in row {job.row}")
            row_seen[job.row].add(job.idx)
            if len(row_seen[job.row]) > contract.top_k:
                raise ValueError(
                    f"{self.case_id}: row {job.row} has {len(row_seen[job.row])} jobs > top_k"
                )
            seen_mult[job.idx] = seen_mult.get(job.idx, 0) + 1

        if seen_mult != expected_mult:
            raise ValueError(f"{self.case_id}: per-expert job counts disagree with multiplicity")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "source_name": self.source_name,
            "round_index": self.round_index,
            "layer": self.layer,
            "rows": self.rows,
            "profile": self.profile,
            "activation_seed": self.activation_seed,
            "unique_experts": self.unique_experts,
            "total_jobs": self.total_jobs,
            "max_multiplicity": self.max_multiplicity,
            "experts": [e.to_dict() for e in self.experts],
            "jobs": [j.to_dict() for j in self.jobs],
        }


@dataclass(frozen=True)
class Manifest:
    """Privacy-safe deterministic manifest containing ONLY idx/multiplicity/job-row."""

    model_contract: ModelContractSpec
    seed: int
    target_rows: tuple[int, ...]
    selection_policy: str
    sources: tuple[TraceSourceSummary, ...]
    assumptions: tuple[AssumptionItem, ...]
    cases: tuple[ManifestCase, ...]
    schema_version: int = MANIFEST_SCHEMA_VERSION
    kind: str = MANIFEST_KIND

    def validate(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if self.kind != MANIFEST_KIND:
            raise ValueError(f"unsupported kind: {self.kind!r}")
        self.model_contract.validate()
        if not self.cases:
            raise ValueError("manifest must contain at least one case")
        seen_ids: set[str] = set()
        for case in self.cases:
            if case.case_id in seen_ids:
                raise ValueError(f"duplicate case_id: {case.case_id}")
            seen_ids.add(case.case_id)
            case.validate(self.model_contract)

    def unique_layer_expert_count(self) -> int:
        pairs = {(c.layer, e.expert) for c in self.cases for e in c.experts}
        return len(pairs)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "is_model_tps_estimate": False,
            "model_contract": self.model_contract.to_dict(),
            "generation": {
                "seed": self.seed,
                "target_rows": list(self.target_rows),
                "selection_policy": self.selection_policy,
                "total_cases": len(self.cases),
                "deduplicated_unique_experts": self.unique_layer_expert_count(),
            },
            "sources": [s.to_dict() for s in self.sources],
            "assumptions": [a.to_dict() for a in self.assumptions],
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass(frozen=True)
class CompareArm:
    """One independent-process benchmark configuration to compare."""

    arm_id: str
    label: str
    threads: int
    pin_workers: str = "none"
    warm_next: bool = False
    env: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.arm_id:
            raise ValueError("CompareArm.arm_id must be non-empty")
        if self.threads < 1 or self.threads > 256:
            raise ValueError(f"arm {self.arm_id}: threads must be in 1..256, got {self.threads}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "label": self.label,
            "threads": self.threads,
            "pin_workers": self.pin_workers,
            "warm_next": self.warm_next,
            "env": dict(sorted(self.env.items())),
        }


@dataclass(frozen=True)
class BenchProcessResult:
    """Raw output of executing one real_weight_cpu_bench subprocess."""

    arm_id: str
    command: tuple[str, ...]
    exit_code: int
    stdout_text: str
    stderr_text: str
    wall_seconds: float


@dataclass(frozen=True)
class CaseResultRecord:
    """Parsed JSONL case_result record emitted by real_weight_cpu_bench."""

    case_id: str
    source_name: str
    round_index: int
    profile: str
    layer: int
    rows: int
    cache_regime: str
    gate_quant: str
    up_quant: str
    down_quant: str
    fused_gate_up: bool
    jobs: int
    unique: int
    max_multiplicity: int
    reuse_factor: float
    wave_eligible: bool
    expert_bytes: int
    unique_weight_bytes: int
    job_weight_bytes: int
    median_us: float
    min_us: float
    mean_us: float
    p95_us: float
    max_us: float
    unique_gb_per_s: float
    output_sha256: str
    output_bytes: int
    all_finite: bool
    nonzero: bool
    iters_bitwise_identical: bool


@dataclass(frozen=True)
class ArmRunOutput:
    """Validated structured output of one independent benchmark arm."""

    arm: CompareArm
    wall_seconds: float
    session_meta: dict[str, Any]
    case_results: tuple[CaseResultRecord, ...]
    session_summary: dict[str, Any]


@dataclass(frozen=True)
class ParityMismatch:
    """Bitwise SHA-256 mismatch between a candidate arm and the reference arm."""

    arm_id: str
    case_id: str
    cache_regime: str
    expected_sha256: str
    actual_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "arm_id": self.arm_id,
            "case_id": self.case_id,
            "cache_regime": self.cache_regime,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
        }


@dataclass(frozen=True)
class CompareReport:
    """Multi-process comparison report with mandatory byte-for-byte parity gate."""

    reference_arm_id: str
    all_arms_bitwise_equal: bool
    parity_mismatches: tuple[ParityMismatch, ...]
    arms: tuple[dict[str, Any], ...]
    by_regime_rows: tuple[dict[str, Any], ...]
    assumptions_and_limitations: tuple[AssumptionItem, ...]
    kind: str = COMPARE_REPORT_KIND

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "is_model_tps_estimate": False,
            "scope_disclaimer": (
                "Isolated CPU cold-expert real-weight microbenchmark comparison across "
                "independent OS processes; NOT end-to-end model decode tok/s."
            ),
            "reference_arm_id": self.reference_arm_id,
            "all_arms_bitwise_equal": self.all_arms_bitwise_equal,
            "parity_mismatch_count": len(self.parity_mismatches),
            "parity_mismatches": [m.to_dict() for m in self.parity_mismatches],
            "arms": list(self.arms),
            "by_regime_rows": list(self.by_regime_rows),
            "assumptions_and_limitations": [a.to_dict() for a in self.assumptions_and_limitations],
        }
