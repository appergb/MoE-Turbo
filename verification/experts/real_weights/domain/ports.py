"""Dependency inversion boundaries (ports) for verification.experts.real_weights."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from verification.experts.residency.domain.models import TraceData

from .models import BenchProcessResult, CompareArm, CompareReport, Manifest


class TraceReaderPort(Protocol):
    """Read strictly validated MTHOT records without retaining non-MTHOT text."""

    def read(self, path: Path, *, max_line_bytes: int = ...) -> TraceData: ...


class ManifestStorePort(Protocol):
    """Persist and load deterministic JSON manifests."""

    def write_manifest(self, path: Path, manifest: Manifest) -> None: ...

    def read_json(self, path: Path) -> dict[str, Any]: ...


class BenchProcessPort(Protocol):
    """Launch one real_weight_cpu_bench run in a fresh, isolated OS process."""

    def run_arm(
        self,
        arm: CompareArm,
        *,
        bench_bin: Path,
        model_path: Path,
        manifest_path: Path,
        extra_args: Sequence[str],
        jsonl_out: Path | None = None,
        timeout_seconds: float | None = None,
    ) -> BenchProcessResult: ...


class ReportWriterPort(Protocol):
    """Write structured JSON reports and render concise human-readable tables."""

    def write_json(self, path: Path, payload: dict[str, Any]) -> None: ...

    def render_compare_summary(self, report: CompareReport) -> str: ...
