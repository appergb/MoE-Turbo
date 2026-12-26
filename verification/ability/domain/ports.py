"""Ports (abstract interfaces) enforcing Dependency Inversion in verification.ability."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from serving.generation.ports import Action, Completion

from .models import CorpusFileSnapshot


class ReplyPort(Protocol):
    """Minimal reply contract satisfied directly by moe_turbo.model.Reply."""

    text: str
    reasoning: str
    tool_calls: tuple[Action, ...]
    finish: str
    stats: Completion
    reasoning_tokens: int

    def message(self) -> dict[str, Any]: ...


class ChatSessionPort(Protocol):
    """Minimal multi-turn session contract satisfied directly by moe_turbo.chat.Chat."""

    messages: list[dict[str, Any]]

    def send(self, content: Any = None, **options: Any) -> ReplyPort: ...

    def tool_result(self, call: Action, content: Any) -> dict[str, Any]: ...


class ChatModelPort(Protocol):
    """Minimal loaded-model contract satisfied directly by moe_turbo.model.Model."""

    id: str
    capacity: int

    def chat(
        self,
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **options: Any,
    ) -> ChatSessionPort: ...

    def close(self) -> None: ...


class SourceReaderPort(Protocol):
    """Whitelist-enforced read-only source file loader."""

    def read_whitelisted(self, rel_path: str) -> CorpusFileSnapshot: ...


class ReportWriterPort(Protocol):
    """Output presentation adapter for JSON files and human terminal summaries."""

    def write_json(self, path: Path, report: dict[str, Any]) -> None: ...

    def render_summary(self, report: dict[str, Any]) -> str: ...
