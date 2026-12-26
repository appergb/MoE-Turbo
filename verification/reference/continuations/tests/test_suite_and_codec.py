"""Tests for the frozen four-domain continuation suite and real Qwen4Codec alignment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from verification.reference.continuations import (
    MAX_SCORED_POSITIONS,
    MIN_SCORED_POSITIONS,
    REQUIRED_DOMAINS,
    cli,
)
from verification.reference.continuations.cases.definitions import verify_reference_correctness
from verification.reference.continuations.cases.service import (
    DEFAULT_SUITE_PATH,
    load_frozen_suite,
    materialize_cases,
    verify_suite_against_codec,
)
from verification.reference.continuations.composition import ContinuationsCompositionRoot
from verification.reference.continuations.domain.models import token_ids_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ENCODER_DIR = PROJECT_ROOT / ".runtime" / "model" / "encoder"


def test_frozen_suite_offline_validity_domains_and_position_bounds() -> None:
    verify_reference_correctness()
    suite = load_frozen_suite(DEFAULT_SUITE_PATH)
    assert len(suite.cases) == 4
    assert tuple(sorted(case.domain for case in suite.cases)) == REQUIRED_DOMAINS
    for case in suite.cases:
        assert MIN_SCORED_POSITIONS <= case.eval_count <= MAX_SCORED_POSITIONS
        assert case.eval_from == len(case.prompt_ids) - 1
        assert len(case.input_ids) == case.eval_from + case.eval_count
        assert case.position_input_sha256(0) == case.prompt_sha256
        assert case.position_input_sha256(case.eval_count - 1) == case.input_sha256
        assert case.expected_raw_bytes() == case.eval_count * case.vocab_size * 4


def test_frozen_suite_matches_verified_qwen4_codec_bit_for_bit() -> None:
    if not ENCODER_DIR.is_dir():
        pytest.skip(".runtime/model/encoder not present locally")
    root = ContinuationsCompositionRoot(PROJECT_ROOT)
    suite = load_frozen_suite(DEFAULT_SUITE_PATH)
    codec = root.codec()
    rebuilt = verify_suite_against_codec(suite, codec)
    assert rebuilt.suite_sha256 == suite.suite_sha256
    assert suite.vocab_size == 248_320
    im_end = codec.special_token_id("<|im_end|>")
    for case in suite.cases:
        assert case.target_ids[-1] == im_end


def test_materialize_cases_and_cli_prepare_verify_suite(tmp_path: Path) -> None:
    suite = load_frozen_suite(DEFAULT_SUITE_PATH)
    out_dir = tmp_path / "cases"
    written = materialize_cases(suite, out_dir)
    assert written == out_dir / "suite.json"
    assert load_frozen_suite(written) == suite

    expected_lines = (out_dir / "expected.txt").read_text(encoding="utf-8").splitlines()
    assert expected_lines == [case.sample_id for case in suite.cases]

    input_rows = [
        json.loads(line)
        for line in (out_dir / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(input_rows) == len(suite.cases)
    for case, row in zip(suite.cases, input_rows, strict=True):
        ids_from_file = [
            int(tok) for tok in (out_dir / f"{case.sample_id}.ids").read_text("ascii").split()
        ]
        assert tuple(ids_from_file) == case.input_ids
        assert token_ids_sha256(ids_from_file) == case.input_sha256
        assert row["eval_from"] == case.eval_from
        assert row["eval_count"] == case.eval_count

    assert cli.main(["verify-suite", "--offline"]) == 0
    if ENCODER_DIR.is_dir():
        assert cli.main(["verify-suite", "--root", str(PROJECT_ROOT)]) == 0
        prep_dir = tmp_path / "cli-cases"
        assert cli.main(["prepare", "--root", str(PROJECT_ROOT), "--out", str(prep_dir)]) == 0
        assert (prep_dir / "suite.json").is_file()
