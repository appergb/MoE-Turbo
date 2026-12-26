"""Manifest generation vertical slice (MTHOT trace -> privacy-safe fixed manifest)."""

from __future__ import annotations

from .row_assign import assign_cold_jobs
from .selector import SelectionConfig, select_cases_from_trace
from .service import ManifestBuildService, build_default_assumptions

__all__ = [
    "ManifestBuildService",
    "SelectionConfig",
    "assign_cold_jobs",
    "build_default_assumptions",
    "select_cases_from_trace",
]
