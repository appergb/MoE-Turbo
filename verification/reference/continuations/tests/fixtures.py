"""Synthetic test fixtures for the continuations verification slice."""

from __future__ import annotations

import array
import base64
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verification.reference.continuations.adapters.raw_store import (
    RawContinuationWriter,
    write_raw_bytes_atomically,
)
from verification.reference.continuations.domain.models import (
    SCHEMA_VERSION,
    ContinuationCase,
    FrozenSuite,
    VariantProvenance,
    canonical_json_sha256,
    token_ids_sha256,
)


def sha256_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def make_synthetic_suite(vocab_size: int = 16, positions_per_task: int = 24) -> FrozenSuite:
    """Create a small valid four-domain synthetic suite (24..128 positions per task)."""
    vocab_sha = sha256_label(f"synthetic-vocab-{vocab_size}")
    encoder_sha = sha256_label("synthetic-encoder")
    template_sha = sha256_label("synthetic-template")
    specs = (
        ("code_case", "code", 6),
        ("logic_case", "logic", 7),
        ("tool_case", "tool", 8),
        ("zh_case", "zh", 5),
    )
    cases: list[ContinuationCase] = []
    for idx, (sample_id, domain, prompt_len) in enumerate(specs):
        prompt_ids = tuple(((idx * 3 + i) % vocab_size) for i in range(prompt_len))
        target_ids = tuple(
            ((idx * 5 + j + 1) % vocab_size) for j in range(positions_per_task)
        )
        full_ids = prompt_ids + target_ids
        input_ids = full_ids[:-1]
        case = ContinuationCase(
            sample_id=sample_id,
            domain=domain,
            description=f"Synthetic {domain} case",
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            input_ids=input_ids,
            eval_from=len(prompt_ids) - 1,
            eval_count=len(target_ids),
            vocab_size=vocab_size,
            vocab_sha256=vocab_sha,
            prompt_sha256=token_ids_sha256(prompt_ids),
            target_sha256=token_ids_sha256(target_ids),
            input_sha256=token_ids_sha256(input_ids),
            full_sha256=token_ids_sha256(full_ids),
        )
        case.validate()
        cases.append(case)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": "synthetic-continuations-v1",
        "reasoning_effort": "off",
        "vocab_size": vocab_size,
        "vocab_sha256": vocab_sha,
        "encoder_sha256": encoder_sha,
        "template_encoder_sha256": template_sha,
        "cases": [case.as_dict() for case in cases],
    }
    suite = FrozenSuite(
        schema_version=SCHEMA_VERSION,
        suite_id="synthetic-continuations-v1",
        suite_sha256=canonical_json_sha256(payload),
        reasoning_effort="off",
        vocab_size=vocab_size,
        vocab_sha256=vocab_sha,
        encoder_sha256=encoder_sha,
        template_encoder_sha256=template_sha,
        cases=tuple(cases),
    )
    suite.validate()
    return suite


def make_provenance(
    suite: FrozenSuite,
    *,
    variant: str,
    model_family: str = "official",
    weights_group: str = "official_bf16",
    weights_sha256: str | None = None,
    precision: str = "bf16",
    compute_dtype: str = "bfloat16",
    kv_dtype: str = "none",
    backend: str = "transformers_cpu",
    capture_mode: str = "single_forward_logits_to_keep",
    runtime_flags: Mapping[str, Any] | None = None,
    provenance_verified: bool = True,
    synthetic: bool = False,
) -> VariantProvenance:
    return VariantProvenance(
        variant=variant,
        model_family=model_family,
        repo=f"test/{model_family}",
        revision="0" * 40,
        weights_group=weights_group,
        weights_sha256=weights_sha256 or sha256_label(f"weights-{weights_group}"),
        precision=precision,
        compute_dtype=compute_dtype,
        kv_dtype=kv_dtype,
        backend=backend,
        capture_mode=capture_mode,
        executable_sha256=None,
        suite_id=suite.suite_id,
        suite_sha256=suite.suite_sha256,
        encoder_sha256=suite.encoder_sha256,
        template_encoder_sha256=suite.template_encoder_sha256,
        vocab_size=suite.vocab_size,
        vocab_sha256=suite.vocab_sha256,
        reasoning_effort=suite.reasoning_effort,
        runtime_flags=dict(runtime_flags or {}),
        provenance_verified=provenance_verified,
        synthetic=synthetic,
        source_format="raw_f32",
        captured_at_utc="2026-01-01T00:00:00+00:00",
    )


def pack_f32_rows(rows: Sequence[Sequence[float]]) -> bytes:
    flat = array.array("f", (float(v) for row in rows for v in row))
    if sys.byteorder != "little":
        flat.byteswap()
    return flat.tobytes()


def deterministic_row(
    case: ContinuationCase,
    step_index: int,
    *,
    target_boost: float = 4.0,
    perturbation: float = 0.0,
    flip_top1: bool = False,
) -> list[float]:
    v = case.vocab_size
    target = case.target_ids[step_index]
    row = [
        math.sin((step_index + 1) * 0.37 + col * 0.61) + perturbation * ((col % 3) - 1)
        for col in range(v)
    ]
    row[target] = target_boost
    if flip_top1:
        alt = (target + 1) % v
        row[alt] = target_boost + 1.5
    return row


def write_raw_capture(
    out_dir: Path,
    suite: FrozenSuite,
    provenance: VariantProvenance,
    *,
    row_fn: Callable[[ContinuationCase, int], Sequence[float]] | None = None,
    only: Sequence[str] | None = None,
) -> Path:
    writer = RawContinuationWriter(out_dir, provenance)
    writer.prepare_directory(overwrite=True)
    selected = set(only) if only is not None else None
    for case in suite.cases:
        if selected is not None and case.sample_id not in selected:
            continue
        rows = [
            row_fn(case, step) if row_fn is not None else deterministic_row(case, step)
            for step in range(case.eval_count)
        ]
        tmp = writer.temp_path_for(case.sample_id)
        write_raw_bytes_atomically(pack_f32_rows(rows), tmp)
        writer.finalize_sample(case, tmp, elapsed_s=0.01)
    return out_dir


def write_reference_jsonl(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    provenance: VariantProvenance | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, allow_nan=False) for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if provenance is not None:
        sidecar = path.with_suffix(path.suffix + ".provenance.json")
        sidecar.write_text(json.dumps(provenance.as_dict(), indent=2), encoding="utf-8")
    return path


def encode_f32_base64(values: Sequence[float]) -> dict[str, Any]:
    raw = pack_f32_rows([values])
    return {
        "encoding": "base64",
        "dtype": "float32",
        "data": base64.b64encode(raw).decode("ascii"),
    }
