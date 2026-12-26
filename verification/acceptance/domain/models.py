"""Immutable domain value objects for acceptance verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Verdict = Literal["pass", "fail", "incomplete"]
Severity = Literal["reject", "incomplete", "limitation"]

EXIT_CODES: dict[Verdict, int] = {
    "pass": 0,
    "fail": 1,
    "incomplete": 2,
}

# Hardware fields that define static machine identity (volatile free_mib / available_mib excluded).
STATIC_HARDWARE_FIELDS: tuple[str, ...] = (
    "name",
    "gpu",
    "total_mib",
    "ram_mib",
    "physical_cores",
    "logical_cores",
    "driver",
    "architecture",
    "cpu",
)

# Plan fields that define the execution strategy / policy cohort.
POLICY_PLAN_FIELDS: tuple[str, ...] = (
    "context",
    "draft",
    "window",
    "threads",
    "concurrency",
    "prompt_batch",
    "prefill_pipeline",
    "reserve_mib",
    "kv",
    "kv_blocks",
    "kv_stage_above",
    "ple_direct",
    "pin_mib",
    "prefix_mib",
    "expert_swaps",
    "strategy",
    "resident",
    "vram_pool",
    "kv_whole",
    "chunked_kv",
    "exact_sampling",
    "fixed_costs",
    "force_window",
    "draft_cut",
    "diagnostic",
    "pin_workers",
    "compact_index",
    "draft_screen",
)

# Upstream PolyStrata StrataEngine.trace_events deque maxlen.
UPSTREAM_TRACE_DEQUE_MAXLEN = 4096


@dataclass(frozen=True)
class Issue:
    code: str
    severity: Severity
    message: str
    source: str | None = None
    line: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.source is not None:
            payload["source"] = self.source
        if self.line is not None:
            payload["line"] = self.line
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True)
class HardwareIdentity:
    static_fields: dict[str, Any]
    free_mib: int | None
    available_mib: int | None
    extra_fields: dict[str, Any] = field(default_factory=dict)

    def signature(self) -> tuple[tuple[str, Any], ...]:
        return tuple((key, self.static_fields.get(key)) for key in STATIC_HARDWARE_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.static_fields)
        if self.free_mib is not None:
            out["free_mib"] = self.free_mib
        if self.available_mib is not None:
            out["available_mib"] = self.available_mib
        if self.extra_fields:
            out["extra"] = dict(self.extra_fields)
        return out


@dataclass(frozen=True)
class PolicySignature:
    plan: dict[str, Any]
    effort: str | None
    seed: int | None

    def key(self) -> tuple[tuple[str, Any], ...]:
        items: list[tuple[str, Any]] = [
            (field_name, self.plan.get(field_name)) for field_name in sorted(self.plan)
        ]
        items.append(("__effort__", self.effort))
        return tuple(items)

    def concurrency(self) -> int:
        raw = self.plan.get("concurrency", 1)
        return raw if isinstance(raw, int) and not isinstance(raw, bool) else 1

    def prefix_mib(self) -> int:
        raw = self.plan.get("prefix_mib", 0)
        return raw if isinstance(raw, int) and not isinstance(raw, bool) else 0

    def diagnostic(self) -> bool:
        return bool(self.plan.get("diagnostic", False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": dict(self.plan),
            "effort": self.effort,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class ConfigIdentity:
    model: str
    binary: str
    hardware: HardwareIdentity
    policy: PolicySignature
    weights_sha256: str | None = None
    draft_sha256: str | None = None
    sampling: dict[str, Any] | None = None
    environment: dict[str, Any] = field(default_factory=dict)
    synthetic: bool = False
    line: int = 1

    def model_key(self) -> tuple[str, str | None, str | None]:
        return (self.model, self.weights_sha256, self.draft_sha256)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "binary": self.binary,
            "hardware": self.hardware.to_dict(),
            "policy": self.policy.to_dict(),
        }
        if self.weights_sha256 is not None:
            payload["weights_sha256"] = self.weights_sha256
        if self.draft_sha256 is not None:
            payload["draft_sha256"] = self.draft_sha256
        if self.sampling is not None:
            payload["sampling"] = dict(self.sampling)
        if self.environment:
            payload["environment"] = dict(self.environment)
        if self.synthetic:
            payload["synthetic"] = True
        return payload


@dataclass(frozen=True)
class ReadyInfo:
    elapsed_s: float
    capacity: int
    slots: int
    line: int


@dataclass(frozen=True)
class SampleRow:
    source: str
    line: int
    phase: Literal["warmup", "measured", "replay"]
    case: str
    run: int
    input_tokens: int
    index: int
    finish: str
    prompt_tokens: int
    output_tokens: int
    reused: int
    read: int
    prefill_ms: float
    decode_ms: float
    accepted: int
    offered: int
    expert_hits: int
    expert_requests: int
    input_sha256: str
    output_sha256: str
    limit: int
    wall_ms: float
    ttft_ms: float | None
    gap_p50_ms: float | None
    gap_p95_ms: float | None
    gap_p99_ms: float | None
    prefill_tps: float | None
    decode_tps: float | None
    observed_tps: float | None
    error: str | None = None
    status: str | None = None
    recall: dict[str, Any] | None = None
    grammar_id: str | None = None
    concurrency: int | None = None
    slot: int | None = None
    concurrent_group: str | None = None
    wall_start_ms: float | None = None
    wall_end_ms: float | None = None
    group_wall_ms: float | None = None
    replay_source_phase: str | None = None
    temperature: float | None = None
    seed: int | None = None


@dataclass(frozen=True)
class TokensRow:
    source: str
    line: int
    index: int
    stage: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class TraceEvent:
    source: str
    line: int
    kind: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class SummaryRow:
    source: str
    line: int
    case: str
    input_tokens: int
    runs: int
    failed: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class ParsedReport:
    source: str
    total_lines: int
    config: ConfigIdentity | None
    ready: ReadyInfo | None
    samples: tuple[SampleRow, ...]
    tokens: tuple[TokensRow, ...]
    traces: tuple[TraceEvent, ...]
    trace_batches: int
    trace_batch_sizes: tuple[int, ...]
    summaries: tuple[SummaryRow, ...]
    progress_count: int
    issues: tuple[Issue, ...]


@dataclass(frozen=True)
class AcceptanceOptions:
    min_output_tokens: int = 64
    min_cold_input_tokens: int = 256
    min_repeats: int = 10
    min_warmup: int = 3
    require_warmup: bool = False
    min_prefill_tps: float | None = None
    min_decode_tps: float | None = None
    target_input_length: int | None = None
    allow_eos_mix: bool = False
    strict_cold_plan: bool = False
    check_determinism: bool = True
    max_record_bytes: int = 64 * 1024 * 1024
    require_token_ids: bool = False
    production_only: bool = False

    def validate(self) -> None:
        if self.min_output_tokens < 2:
            raise ValueError("--min-output-tokens must be at least 2")
        if self.min_cold_input_tokens < 1:
            raise ValueError("--min-cold-input-tokens must be positive")
        if self.min_repeats < 1:
            raise ValueError("--min-repeats must be positive")
        if self.min_warmup < 0:
            raise ValueError("--min-warmup must be non-negative")
        if self.min_prefill_tps is not None and self.min_prefill_tps <= 0:
            raise ValueError("--min-prefill-tps must be positive")
        if self.min_decode_tps is not None and self.min_decode_tps <= 0:
            raise ValueError("--min-decode-tps must be positive")
        if self.target_input_length is not None and self.target_input_length < 1:
            raise ValueError("--target-input-length must be positive")
        if self.max_record_bytes < 1024:
            raise ValueError("--max-record-bytes must be at least 1024")


@dataclass(frozen=True)
class AcceptanceReport:
    schema_version: str
    command: Literal["evaluate"]
    verdict: Verdict
    exit_code: int
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "command": self.command,
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            **self.payload,
        }


@dataclass(frozen=True)
class ComparisonReport:
    schema_version: str
    command: Literal["compare"]
    verdict: Verdict
    exit_code: int
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "command": self.command,
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            **self.payload,
        }
