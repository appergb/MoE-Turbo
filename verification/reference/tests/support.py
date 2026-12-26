"""Small deterministic fixture builders shared by verification tests."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

VOCAB_SHA = hashlib.sha256(b"official-qwen4-vocab").hexdigest()


def digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def write_expected(path: Path, sample_ids: Iterable[str]) -> Path:
    path.write_text("".join(f"{sample_id}\n" for sample_id in sample_ids), encoding="utf-8")
    return path


def logits_base64(values: list[float], dtype: str = "float32") -> dict[str, Any]:
    formats = {"float16": "e", "float32": "f", "float64": "d"}
    raw = struct.pack(f"<{len(values)}{formats[dtype]}", *values)
    return {
        "encoding": "base64",
        "dtype": dtype,
        "data": base64.b64encode(raw).decode("ascii"),
        "count": len(values),
    }


def logit_record(
    sample_id: str,
    position: int,
    values: list[float],
    *,
    input_sha256: str | None = None,
    vocab_sha256: str = VOCAB_SHA,
    vocab_size: int | None = None,
    layer: int | None = None,
    dtype: str = "float32",
    as_list: bool = False,
    **overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample_id,
        "position": position,
        "input_sha256": input_sha256 or digest(f"input:{sample_id}:{position}"),
        "vocab_size": len(values) if vocab_size is None else vocab_size,
        "vocab_sha256": vocab_sha256,
        "logits": list(values) if as_list else logits_base64(values, dtype),
    }
    if layer is not None:
        record["layer"] = layer
    record.update(overrides)
    return record


def token_record(
    sample_id: str,
    tokens: list[int],
    *,
    states: dict[str, Any] | None = None,
    finish_reason: str | None = "stop",
    input_sha256: str | None = None,
    temperature: Any = 0,
    **overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample_id,
        "input_sha256": input_sha256 or digest(f"input:{sample_id}"),
        "vocab_size": 248320,
        "vocab_sha256": VOCAB_SHA,
        "temperature": temperature,
        "tokens": tokens,
        "finish_reason": finish_reason,
    }
    if states is not None:
        record["states"] = states
    if temperature is None:
        record.pop("temperature", None)
    record.update(overrides)
    return record


def state_record(
    sample_id: str,
    states: dict[str, Any],
    *,
    position: int | None = None,
    layer: int | None = None,
    input_sha256: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample_id,
        "input_sha256": input_sha256 or digest(f"input:{sample_id}:{position}:{layer}"),
        "states": states,
    }
    if position is not None:
        record["position"] = position
    if layer is not None:
        record["layer"] = layer
    record.update(overrides)
    return record


def task_record(
    task_id: str,
    domain: str,
    success: bool,
    *,
    input_sha256: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {"task_id": task_id, "domain": domain, "success": success}
    if input_sha256 is not None:
        record["input_sha256"] = input_sha256
    record.update(overrides)
    return record
