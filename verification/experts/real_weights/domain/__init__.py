"""Pure domain models and ports for CPU cold-expert real-weight verification."""

from __future__ import annotations

from .models import (
    ArmRunOutput,
    AssumptionItem,
    BenchProcessResult,
    CaseResultRecord,
    CompareArm,
    CompareReport,
    ExpertEntry,
    JobSpec,
    Manifest,
    ManifestCase,
    ModelContractSpec,
    ParityMismatch,
    TraceSourceSummary,
)
from .ports import (
    BenchProcessPort,
    ManifestStorePort,
    ReportWriterPort,
    TraceReaderPort,
)

__all__ = [
    "ArmRunOutput",
    "AssumptionItem",
    "BenchProcessPort",
    "BenchProcessResult",
    "CaseResultRecord",
    "CompareArm",
    "CompareReport",
    "ExpertEntry",
    "JobSpec",
    "Manifest",
    "ManifestCase",
    "ManifestStorePort",
    "ModelContractSpec",
    "ParityMismatch",
    "ReportWriterPort",
    "TraceReaderPort",
    "TraceSourceSummary",
]
