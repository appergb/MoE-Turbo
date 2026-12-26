"""Ports (dependency inversion boundaries) for verification.experts.residency."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .models import TraceData


class TraceReader(Protocol):
    """Read and strictly validate MTHOT records from a log source."""

    def read(self, path: Path, *, max_line_bytes: int) -> TraceData: ...


class ReportWriter(Protocol):
    """Serialize structured reports to JSON and concise human-readable summaries."""

    def write_json(self, path: Path, report: dict[str, Any]) -> None: ...

    def render_summary(self, report: dict[str, Any]) -> str: ...
