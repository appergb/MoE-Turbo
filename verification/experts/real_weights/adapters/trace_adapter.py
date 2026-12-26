"""Adapter reusing verification.experts.residency.adapters.MthotLogReader directly."""

from __future__ import annotations

from pathlib import Path

from verification.experts.residency.adapters.mthot_reader import MthotLogReader
from verification.experts.residency.domain.models import TraceData


class ResidencyMthotAdapter:
    """Thin dependency-inversion adapter wrapping the existing ``MthotLogReader``."""

    def __init__(self, *, num_layers: int = 40, experts_per_layer: int = 256) -> None:
        self._inner = MthotLogReader(
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
        )

    def read(self, path: Path, *, max_line_bytes: int = 16 * 1024 * 1024) -> TraceData:
        return self._inner.read(path, max_line_bytes=max_line_bytes)
