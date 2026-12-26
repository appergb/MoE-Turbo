"""Abstract ports for Clean Architecture dependency inversion."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol, Self

from verification.reference.streams import IssueLog

from .models import ContinuationCase, FrozenSuite, LogitRow, VariantProvenance


class SuiteCodecPort(Protocol):
    """Port for verified Qwen4 template rendering, tokenization, and assistant parsing."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def vocab_sha256(self) -> str: ...

    @property
    def encoder_sha256(self) -> str: ...

    @property
    def template_encoder_sha256(self) -> str: ...

    def special_token_id(self, name: str) -> int: ...

    def render_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        effort: str = "off",
    ) -> list[int]: ...

    def render_tokens_and_labels(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        effort: str = "off",
    ) -> tuple[list[int], list[int], int]: ...

    def parse_assistant(self, body_ids: list[int]) -> dict[str, Any]: ...

    def decode(self, ids: int | list[int]) -> str: ...


class LogitSourcePort(Protocol):
    """Streaming source of verified full-vocab logit rows in strictly increasing key order."""

    @property
    def variant_name(self) -> str: ...

    @property
    def source_path(self) -> Path: ...

    def provenance(self) -> VariantProvenance | None: ...

    def integrity_errors(self) -> tuple[str, ...]: ...

    def iter_rows(
        self,
        issues: IssueLog,
        *,
        suite: FrozenSuite | None = None,
        only_samples: set[str] | None = None,
    ) -> Iterator[LogitRow]: ...


class LogitBackendPort(Protocol):
    """Context-managed execution backend that writes raw float32 logits for one case."""

    def provenance(self) -> VariantProvenance: ...

    def capture_case_to_raw(self, case: ContinuationCase, destination_tmp: Path) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc: object) -> None: ...


class ReportPresenterPort(Protocol):
    """Port for writing JSON reports and rendering human-readable summaries."""

    def write_json(self, path: Path, report: Mapping[str, Any]) -> None: ...

    def format_summary(self, report: Mapping[str, Any]) -> str: ...
