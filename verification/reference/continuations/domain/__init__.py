"""Pure domain layer for multi-position teacher-forcing continuation comparisons."""

from __future__ import annotations

from .metrics import MetricsBucket, compare_position_logits
from .models import (
    MAX_SCORED_POSITIONS,
    MIN_SCORED_POSITIONS,
    REQUIRED_DOMAINS,
    SCHEMA_VERSION,
    SUITE_ID,
    ComparabilityWarning,
    ContinuationCase,
    ContinuationThresholds,
    FrozenSuite,
    LogitRow,
    PositionMetric,
    VariantProvenance,
    canonical_json_sha256,
    token_ids_sha256,
)
from .ports import (
    LogitBackendPort,
    LogitSourcePort,
    ReportPresenterPort,
    SuiteCodecPort,
)
from .provenance import assess_comparability
from .verifier import run_continuation_comparison

__all__ = [
    "MAX_SCORED_POSITIONS",
    "MIN_SCORED_POSITIONS",
    "REQUIRED_DOMAINS",
    "SCHEMA_VERSION",
    "SUITE_ID",
    "ComparabilityWarning",
    "ContinuationCase",
    "ContinuationThresholds",
    "FrozenSuite",
    "LogitBackendPort",
    "LogitRow",
    "LogitSourcePort",
    "MetricsBucket",
    "PositionMetric",
    "ReportPresenterPort",
    "SuiteCodecPort",
    "VariantProvenance",
    "assess_comparability",
    "canonical_json_sha256",
    "compare_position_logits",
    "run_continuation_comparison",
    "token_ids_sha256",
]
