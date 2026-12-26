"""Abstract ports for Clean Architecture dependency inversion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .models import ParsedReport


class ReportReader(Protocol):
    def read(self, path: Path, *, max_record_bytes: int) -> ParsedReport: ...


class ReportWriter(Protocol):
    def write_json(self, path: Path, report: dict[str, Any]) -> None: ...
    def render_summary(self, report: dict[str, Any]) -> str: ...
