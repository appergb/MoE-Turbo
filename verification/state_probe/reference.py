"""Export a probe capture as a ``verification.reference`` strict state record.

The exported JSONL line can be fed directly to
``python -m verification.reference states`` with the same canonical JSON state
comparison rules as the rest of the quality verification slice.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .capture import Capture, CaptureError, capture_categories

DIGEST_RE = re.compile(r"^[0-9a-fA-F]{64}$")
EXPORTED_CATEGORIES = (
    "gdn",
    "conv",
    "qsa_index_tail",
    "ple",
    "draft_hidden",
    "router",
    "qsa",
    "kv",
)


def reference_state_record(
    capture: Capture,
    *,
    sample_id: str,
    input_sha256: str,
) -> dict[str, Any]:
    if not sample_id or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string")
    if not DIGEST_RE.fullmatch(input_sha256):
        raise ValueError("input_sha256 must be 64 hexadecimal characters")
    if capture.problems:
        raise CaptureError("; ".join(capture.problems))
    categories = capture_categories(capture)
    states = {name: categories[name] for name in EXPORTED_CATEGORIES if name in categories}
    if not states:
        raise CaptureError("capture has no exportable state categories")
    return {
        "sample_id": sample_id,
        "position": capture.position,
        "input_sha256": input_sha256.lower(),
        "states": states,
    }


def write_reference_state_record(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
