"""Immutable domain value objects for capability acceptance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

AbilityVerdict = Literal["pass", "fail", "incomplete"]
DomainName = Literal[
    "multi_turn_code",
    "repo_cross_file",
    "zh_reasoning",
    "strict_tools",
]

EXIT_CODES: dict[AbilityVerdict, int] = {
    "pass": 0,
    "fail": 1,
    "incomplete": 2,
}


@dataclass(frozen=True)
class AbilityIssue:
    code: str
    severity: Literal["fail", "incomplete", "warning"]
    message: str
    task_id: str | None = None
    turn_index: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.turn_index is not None:
            payload["turn_index"] = self.turn_index
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True)
class CorpusSpec:
    """Fixed, ordered whitelist of whole repository files forming one natural corpus."""

    id: str
    description: str
    files: tuple[str, ...]
    min_tokens: int = 16384


@dataclass(frozen=True)
class CorpusFileSnapshot:
    rel_path: str
    sha256: str
    line_count: int
    byte_count: int
    content: str


@dataclass(frozen=True)
class CorpusManifest:
    corpus_id: str
    corpus_sha256: str
    files: tuple[CorpusFileSnapshot, ...]
    rendered_tokens: int | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "corpus_id": self.corpus_id,
            "corpus_sha256": self.corpus_sha256,
            "file_count": len(self.files),
            "total_lines": sum(f.line_count for f in self.files),
            "total_bytes": sum(f.byte_count for f in self.files),
            "rendered_tokens": self.rendered_tokens,
            "files": [
                {
                    "path": f.rel_path,
                    "sha256": f.sha256,
                    "lines": f.line_count,
                    "bytes": f.byte_count,
                }
                for f in self.files
            ],
        }


@dataclass(frozen=True)
class RepetitionReport:
    flagged: bool
    reasons: tuple[str, ...]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "flagged": self.flagged,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class StaticCodeCheck:
    """Static AST/structural requirements for a Python code block (NEVER executed)."""

    required_classes: tuple[str, ...] = ()
    required_functions: tuple[str, ...] = ()
    required_methods: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_properties: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_params: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_bases: dict[str, str] = field(default_factory=dict)
    required_raises_in: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_calls_in: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_with_in: tuple[str, ...] = ()
    required_generators: tuple[str, ...] = ()
    required_dict_keys_in: dict[str, tuple[str, ...]] = field(default_factory=dict)
    required_names_referenced: tuple[str, ...] = ()
    require_bool_guard_in: tuple[str, ...] = ()
    require_changed_from_prev_turn: bool = False


@dataclass(frozen=True)
class ToolCallExpectation:
    """Expected strict tool call(s) on a turn."""

    name: str
    expected_args: dict[str, Any]
    unordered_list_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnSpec:
    """One turn in a single-turn or multi-turn capability task."""

    turn_id: str
    user_prompt: str | None  # None means continue immediately after tool results
    max_tokens: int = 1024
    tool_choice: str | dict[str, Any] | None = None
    parallel_tools: bool = True
    expected_json: dict[str, Any] | None = None
    json_float_tol: float = 1e-4
    required_nonempty_str_fields: tuple[str, ...] = ()
    static_code: StaticCodeCheck | None = None
    expected_tool_calls: tuple[ToolCallExpectation, ...] = ()
    expect_no_tool_calls: bool = False
    allow_length_finish: bool = False
    tool_responder: Callable[[str, dict[str, Any]], Any] | None = None


@dataclass(frozen=True)
class TaskSpec:
    """Definition of one reproducible, auto-graded capability task."""

    id: str
    domain: DomainName
    title: str
    description: str
    system_prompt: str | None
    turns: tuple[TurnSpec, ...]
    tools: tuple[dict[str, Any], ...] = ()
    corpus: CorpusSpec | None = None
    benchmark_eligible: bool = False
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolCallRecord:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}


@dataclass(frozen=True)
class TurnObservation:
    """Raw output and timing observed on one executed turn (separate from grading)."""

    turn_index: int
    turn_id: str
    text: str
    reasoning: str
    tool_calls: tuple[ToolCallRecord, ...]
    finish: str
    prompt_tokens: int
    output_tokens: int
    reused: int
    read: int
    prefill_ms: float
    decode_ms: float
    wall_ms: float
    reasoning_tokens: int = 0
    input_sha256: str | None = None
    output_sha256: str | None = None
    output_token_ids: tuple[int, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class TurnGrade:
    turn_index: int
    turn_id: str
    passed: bool
    checks: dict[str, Any]
    repetition: RepetitionReport
    issues: tuple[AbilityIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "turn_id": self.turn_id,
            "passed": self.passed,
            "checks": dict(self.checks),
            "repetition": self.repetition.to_dict(),
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    domain: DomainName
    title: str
    passed: bool
    status: Literal["pass", "fail", "error"]
    turn_grades: tuple[TurnGrade, ...]
    corpus_manifest: dict[str, Any] | None
    timing_summary: dict[str, Any]
    issues: tuple[AbilityIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "title": self.title,
            "passed": self.passed,
            "status": self.status,
            "corpus": self.corpus_manifest,
            "turns": [g.to_dict() for g in self.turn_grades],
            "timing_non_gate": dict(self.timing_summary),
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass(frozen=True)
class SuiteReport:
    schema_version: str
    command: str
    verdict: AbilityVerdict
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
