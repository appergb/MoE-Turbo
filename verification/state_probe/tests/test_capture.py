from __future__ import annotations

import json
from pathlib import Path

import pytest

from verification.state_probe.capture import (
    CaptureError,
    capture_categories,
    capture_summary,
    load_capture,
)
from verification.state_probe.compare import validate_capture_report

from .fixtures import DEFAULT_LAYOUT, mutate_state, write_capture


def test_load_and_digest_capture(tmp_path: Path) -> None:
    directory = write_capture(tmp_path / "capture")
    capture = load_capture(directory)
    assert capture.position == 5
    assert capture.checkpoint_dtype == "f32"
    assert capture.events_enabled and len(capture.events) == 6
    assert capture.problems == ()
    assert [s.kind for s in capture.sections] == ["ple_hist", "conv", "gdn_recurrent"]
    assert [s.kind for s in capture.extra_sections] == ["ple_prev_tokens", "qsa_index_tail"]
    categories = capture_categories(capture)
    assert categories["gdn"]["dtype"] == "f32"
    assert categories["gdn"]["floats"] == 16
    assert categories["conv"]["floats"] == 4
    assert categories["qsa_index_tail"]["bytes"] == 12
    assert categories["ple"]["prev_tokens"]["bytes"] == 8
    assert categories["kv"]["sha256"] == categories["kv"]["sha256"]
    router = categories["router"]
    assert len(router) == 4
    assert router[0]["layer"] == 0
    assert router[0]["position"] == 3
    assert router[0]["ids"] == [3, 17, 200]
    qsa = categories["qsa"]
    assert len(qsa) == 2
    assert qsa[0]["blocks"] == [0, 2, 5]
    # Changing a state byte changes only the slice that owns it.
    before = categories["gdn"]["sha256"]
    mutate_state(directory, byte_offset=12 * 4 + 3)
    after = capture_categories(load_capture(directory))
    assert after["gdn"]["sha256"] != before
    assert after["conv"]["sha256"] == categories["conv"]["sha256"]


def test_manifest_gap_is_rejected(tmp_path: Path) -> None:
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout["sections"][1]["offset_floats"] = 9  # gap at float 8
    write_capture(tmp_path / "gap", layout=layout)
    with pytest.raises(CaptureError, match="gap or overlap"):
        load_capture(tmp_path / "gap")


def test_manifest_overlap_is_rejected(tmp_path: Path) -> None:
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout["sections"][1]["offset_floats"] = 7
    write_capture(tmp_path / "overlap", layout=layout)
    with pytest.raises(CaptureError, match="gap or overlap"):
        load_capture(tmp_path / "overlap")


def test_manifest_bound_is_rejected(tmp_path: Path) -> None:
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout["extra_sections"][1]["bytes"] = 999
    write_capture(tmp_path / "bounds", layout=layout)
    with pytest.raises(CaptureError, match="exceeds"):
        load_capture(tmp_path / "bounds")


def test_state_and_rows_size_mismatch(tmp_path: Path) -> None:
    directory = write_capture(tmp_path / "size")
    (directory / "state.bin").write_bytes(b"short")
    with pytest.raises(CaptureError, match="state file is"):
        load_capture(directory)
    directory = write_capture(tmp_path / "size2")
    (directory / "rows.bin").write_bytes(b"short")
    with pytest.raises(CaptureError, match="rows file is"):
        load_capture(directory)


def test_meta_validation(tmp_path: Path) -> None:
    write_capture(tmp_path / "badpos", position=5, rows_bytes=bytes(40))
    path = tmp_path / "badpos" / "meta.json"
    meta = json.loads(path.read_text())
    meta["position"] = 6
    path.write_text(json.dumps(meta))
    with pytest.raises(CaptureError, match="rows_bytes"):
        load_capture(tmp_path / "badpos")

    write_capture(tmp_path / "badfmt", meta_overrides={"format": "other"})
    with pytest.raises(CaptureError, match="version 1"):
        load_capture(tmp_path / "badfmt")

    write_capture(tmp_path / "badtype", meta_overrides={"position": True})
    with pytest.raises(CaptureError, match="position"):
        load_capture(tmp_path / "badtype")


def test_non_f32_state_is_flagged_not_silently_compared(tmp_path: Path) -> None:
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    directory = write_capture(
        tmp_path / "packed",
        layout=layout,
        meta_overrides={
            "checkpoint_dtype": "bf16",
            "checkpoint_packed": True,
            "state_bytes": 72 + 20,
        },
    )
    # Rewrite files to match the packed manifest sizes.
    (directory / "state.bin").write_bytes(bytes(72 + 20))
    capture = load_capture(directory)
    assert capture.problems
    report = validate_capture_report(capture)
    assert report["verdict"] == "incomplete"
    assert "gdn" not in report["categories"]
    assert "kv" in report["categories"]


def test_events_validation_and_overflow(tmp_path: Path) -> None:
    good = write_capture(tmp_path / "ev")
    capture = load_capture(good)
    assert capture.events[0].canonical()["ids"]

    bad_line = '{"type":"router","layer":0,"position":1,"ids":[1],"weight_bits":["xyz"]}\n'
    write_capture(tmp_path / "badev", events_text=bad_line)
    with pytest.raises(CaptureError, match="weight bits"):
        load_capture(tmp_path / "badev")

    write_capture(tmp_path / "count", events_text="", meta_overrides={"event_count": 1})
    with pytest.raises(CaptureError, match="line count"):
        load_capture(tmp_path / "count")

    write_capture(tmp_path / "overflow", event_overflow=True)
    capture = load_capture(tmp_path / "overflow")
    assert any("overflow" in problem for problem in capture.problems)
    assert validate_capture_report(capture)["verdict"] == "incomplete"

    write_capture(tmp_path / "badeventtype", events_text='{"type":"bad"}\n')
    with pytest.raises(CaptureError, match="unknown type"):
        load_capture(tmp_path / "badeventtype")


def test_manifest_no_pointer_or_timestamp_metadata(tmp_path: Path) -> None:
    directory = write_capture(tmp_path / "clean")
    meta = json.loads((directory / "meta.json").read_text())
    text = json.dumps(meta).lower()
    for forbidden in ("pointer", "time", "timestamp", "address", "0x7f"):
        assert forbidden not in text
    summary = capture_summary(load_capture(directory))
    assert summary["extra_sections"][0]["offset_bytes"] == 0
    assert summary["extra_sections"][1]["offset_bytes"] == 8
    assert summary["state_sections"][1]["offset_floats"] == 8


def test_extra_section_gap_and_overflow(tmp_path: Path) -> None:
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout["extra_sections"][1]["offset_bytes"] = 6
    write_capture(tmp_path / "gap", layout=layout)
    with pytest.raises(CaptureError, match="gap or overlap"):
        load_capture(tmp_path / "gap")
