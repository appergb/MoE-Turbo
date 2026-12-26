"""Build, load, verify, and materialize the frozen four-domain continuation suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..domain.models import (
    MAX_SCORED_POSITIONS,
    MIN_SCORED_POSITIONS,
    SCHEMA_VERSION,
    SUITE_ID,
    ContinuationCase,
    FrozenSuite,
    canonical_json_sha256,
    token_ids_sha256,
)
from ..domain.ports import SuiteCodecPort
from .definitions import CASE_SPECS, EXPECTED_TOOL_ARGUMENTS, verify_reference_correctness

DEFAULT_SUITE_PATH = Path(__file__).resolve().parents[1] / "suite.json"


def build_suite_from_codec(codec: SuiteCodecPort) -> FrozenSuite:
    """Render and validate the frozen suite using the verified Qwen4 codec port."""
    verify_reference_correctness()
    think_open = codec.special_token_id("<think>")
    think_close = codec.special_token_id("</think>")
    im_end = codec.special_token_id("<|im_end|>")

    cases: list[ContinuationCase] = []
    for spec in sorted(CASE_SPECS, key=lambda item: item.sample_id):
        user_msg = {"role": "user", "content": spec.user_prompt}
        tools = list(spec.tools) if spec.tools is not None else None
        prompt_ids = codec.render_prompt([user_msg], tools=tools, effort=spec.reasoning_effort)
        full_ids, labels, ignore_index = codec.render_tokens_and_labels(
            [user_msg, spec.assistant_message],
            tools=tools,
            effort=spec.reasoning_effort,
        )
        trainable_indices = [idx for idx, label in enumerate(labels) if label != ignore_index]
        if not trainable_indices:
            raise ValueError(f"{spec.sample_id}: encoder produced no trainable continuation tokens")
        first_trainable = trainable_indices[0]
        last_trainable = trainable_indices[-1]
        if trainable_indices != list(range(first_trainable, last_trainable + 1)):
            raise ValueError(f"{spec.sample_id}: trainable continuation tokens are not contiguous")
        if full_ids[:first_trainable] != prompt_ids:
            raise ValueError(
                f"{spec.sample_id}: rendered prompt_ids do not match assistant prefix bit-for-bit"
            )
        target_ids = full_ids[first_trainable : last_trainable + 1]
        if target_ids[-1] != im_end:
            raise ValueError(f"{spec.sample_id}: continuation must terminate with <|im_end|>")
        if not MIN_SCORED_POSITIONS <= len(target_ids) <= MAX_SCORED_POSITIONS:
            raise ValueError(
                f"{spec.sample_id}: scored position count {len(target_ids)} outside "
                f"[{MIN_SCORED_POSITIONS}, {MAX_SCORED_POSITIONS}]"
            )
        parsed = codec.parse_assistant([think_open, think_close, *target_ids])
        if spec.domain == "tool":
            expected_calls = [{"name": "schedule_rollout", "arguments": EXPECTED_TOOL_ARGUMENTS}]
            if parsed.get("tool_calls") != expected_calls or parsed.get("content") is not None:
                raise ValueError(f"{spec.sample_id}: parsed tool continuation mismatch: {parsed!r}")
        else:
            if parsed.get("content") != spec.assistant_message["content"]:
                raise ValueError(f"{spec.sample_id}: parsed continuation text mismatch")

        full_seq = tuple(prompt_ids + target_ids)
        input_ids = full_seq[:-1]
        case = ContinuationCase(
            sample_id=spec.sample_id,
            domain=spec.domain,
            description=spec.description,
            prompt_ids=tuple(prompt_ids),
            target_ids=tuple(target_ids),
            input_ids=input_ids,
            eval_from=len(prompt_ids) - 1,
            eval_count=len(target_ids),
            vocab_size=codec.vocab_size,
            vocab_sha256=codec.vocab_sha256,
            prompt_sha256=token_ids_sha256(prompt_ids),
            target_sha256=token_ids_sha256(target_ids),
            input_sha256=token_ids_sha256(input_ids),
            full_sha256=token_ids_sha256(full_seq),
        )
        case.validate()
        cases.append(case)

    payload_without_digest = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": SUITE_ID,
        "reasoning_effort": "off",
        "vocab_size": codec.vocab_size,
        "vocab_sha256": codec.vocab_sha256,
        "encoder_sha256": codec.encoder_sha256,
        "template_encoder_sha256": codec.template_encoder_sha256,
        "cases": [case.as_dict() for case in cases],
    }
    suite = FrozenSuite(
        schema_version=SCHEMA_VERSION,
        suite_id=SUITE_ID,
        suite_sha256=canonical_json_sha256(payload_without_digest),
        reasoning_effort="off",
        vocab_size=codec.vocab_size,
        vocab_sha256=codec.vocab_sha256,
        encoder_sha256=codec.encoder_sha256,
        template_encoder_sha256=codec.template_encoder_sha256,
        cases=tuple(cases),
    )
    suite.validate()
    return suite


def load_frozen_suite(path: Path = DEFAULT_SUITE_PATH) -> FrozenSuite:
    """Load and validate a frozen continuation suite JSON without needing the tokenizer."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return FrozenSuite.from_dict(data)


def verify_suite_against_codec(suite: FrozenSuite, codec: SuiteCodecPort) -> FrozenSuite:
    """Verify that the frozen suite reproduces bit-for-bit under the live verified codec."""
    rebuilt = build_suite_from_codec(codec)
    if rebuilt != suite:
        raise ValueError(
            "Frozen continuation suite differs from live verified Qwen4Codec rendering "
            f"({suite.suite_sha256} vs {rebuilt.suite_sha256})"
        )
    return rebuilt


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def materialize_cases(suite: FrozenSuite, destination: Path) -> Path:
    """Write frozen suite metadata, expected sample list, and per-case .ids files."""
    suite.validate()
    destination.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        destination / "suite.json",
        json.dumps(suite.as_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    input_lines: list[str] = []
    for case in suite.cases:
        _atomic_write_text(
            destination / f"{case.sample_id}.ids",
            " ".join(str(tok) for tok in case.input_ids),
            encoding="ascii",
        )
        row: dict[str, Any] = {
            "sample_id": case.sample_id,
            "domain": case.domain,
            "eval_from": case.eval_from,
            "eval_count": case.eval_count,
            "vocab_size": case.vocab_size,
            "vocab_sha256": case.vocab_sha256,
            "prompt_sha256": case.prompt_sha256,
            "target_sha256": case.target_sha256,
            "input_sha256": case.input_sha256,
            "full_sha256": case.full_sha256,
            "input_ids": list(case.input_ids),
            "target_ids": list(case.target_ids),
        }
        input_lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
    _atomic_write_text(destination / "inputs.jsonl", "\n".join(input_lines) + "\n")
    _atomic_write_text(
        destination / "expected.txt",
        "\n".join(case.sample_id for case in suite.cases) + "\n",
    )
    return destination / "suite.json"
