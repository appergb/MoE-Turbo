from __future__ import annotations

from pathlib import Path

from verification.reference.streams import ComparisonSpec
from verification.reference.strict import run_states
from verification.state_probe.capture import load_capture
from verification.state_probe.reference import reference_state_record, write_reference_state_record

from .fixtures import mutate_state, write_capture

INPUT_SHA = "a" * 64


def _export(directory: Path, path: Path, sample_id: str = "sample-1") -> Path:
    record = reference_state_record(
        load_capture(directory), sample_id=sample_id, input_sha256=INPUT_SHA
    )
    path.unlink(missing_ok=True)
    write_reference_state_record(path, record)
    return path


def test_export_is_accepted_by_reference_states(tmp_path: Path) -> None:
    ref_dir = write_capture(tmp_path / "ref")
    cand_dir = write_capture(tmp_path / "cand")
    ref_jsonl = _export(ref_dir, tmp_path / "ref.jsonl")
    cand_jsonl = _export(cand_dir, tmp_path / "cand.jsonl")
    report = run_states(
        {"reference": ref_jsonl, "candidate": cand_jsonl},
        [ComparisonSpec("engine", "reference", "candidate")],
        required_states=("gdn", "conv", "kv", "qsa_index_tail", "router", "qsa"),
    )
    assert report["verdict"] == "pass"
    assert report["exit_code"] == 0
    assert report["comparisons"][0]["entries_checked"] == 7


def test_export_detects_state_difference(tmp_path: Path) -> None:
    ref_dir = write_capture(tmp_path / "ref")
    cand_dir = write_capture(tmp_path / "cand")
    mutate_state(cand_dir, byte_offset=12 * 4)
    ref_jsonl = _export(ref_dir, tmp_path / "ref.jsonl")
    cand_jsonl = _export(cand_dir, tmp_path / "cand.jsonl")
    report = run_states(
        {"reference": ref_jsonl, "candidate": cand_jsonl},
        [ComparisonSpec("engine", "reference", "candidate")],
        required_states=("gdn", "conv", "kv"),
    )
    assert report["verdict"] == "fail"
    assert report["exit_code"] == 1
    assert report["comparisons"][0]["first_mismatch"]["state"] == "gdn"


def test_export_cli(tmp_path: Path) -> None:
    from verification.state_probe.cli import main

    directory = write_capture(tmp_path / "cap")
    out = tmp_path / "states.jsonl"
    code = main(
        [
            "export-states",
            str(directory),
            "--sample-id",
            "s1",
            "--input-sha256",
            INPUT_SHA,
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.read_text().count("\n") == 1
