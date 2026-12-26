"""Independent-process experiment matrix runner and bitwise parity verifier."""

from __future__ import annotations

from .matrix import VALID_PRESETS, build_preset_arms, load_arms_from_json
from .service import MatrixCompareService
from .verifier import JsonlParseError, parse_jsonl_output, verify_and_compare

__all__ = [
    "VALID_PRESETS",
    "JsonlParseError",
    "MatrixCompareService",
    "build_preset_arms",
    "load_arms_from_json",
    "parse_jsonl_output",
    "verify_and_compare",
]
