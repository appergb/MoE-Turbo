"""Frozen four-domain continuation suite definitions and materialization services."""

from __future__ import annotations

from .definitions import CASE_SPECS, CaseSpec, verify_reference_correctness
from .service import (
    DEFAULT_SUITE_PATH,
    build_suite_from_codec,
    load_frozen_suite,
    materialize_cases,
    verify_suite_against_codec,
)

__all__ = [
    "CASE_SPECS",
    "DEFAULT_SUITE_PATH",
    "CaseSpec",
    "build_suite_from_codec",
    "load_frozen_suite",
    "materialize_cases",
    "verify_reference_correctness",
    "verify_suite_against_codec",
]
