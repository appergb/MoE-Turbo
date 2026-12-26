from __future__ import annotations

import json
from pathlib import Path

from verification.state_probe.cli import main
from verification.state_probe.compare import compare_directories

from .fixtures import (
    DEFAULT_LAYOUT,
    default_events,
    mutate_rows,
    mutate_state,
    write_capture,
)


def test_identical_captures_pass(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    report = compare_directories(ref, cand, required=("qsa_index_tail", "router", "qsa"))
    assert report["verdict"] == "pass"
    assert report["exit_code"] == 0
    statuses = {item["name"]: item["status"] for item in report["categories"]}
    assert statuses["gdn"] == "equal"
    assert statuses["conv"] == "equal"
    assert statuses["qsa_index_tail"] == "equal"
    assert statuses["kv"] == "equal"
    assert statuses["router"] == "equal"
    assert statuses["qsa"] == "equal"
    assert report["first_mismatch"] is None


def test_gdn_difference_reports_layer_and_offset(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    mutate_state(cand, byte_offset=(12 + 5) * 4 + 2, xor=0x10)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert report["exit_code"] == 1
    assert report["first_mismatch"]["category"] == "gdn"
    assert report["first_mismatch"]["layer_key"] == "L0P0"
    assert report["first_mismatch"]["byte_offset"] == 5 * 4 + 2
    assert report["categories"][0]["name"] == "gdn"
    assert report["categories"][0]["status"] == "different"


def test_conv_difference_is_attributed_to_conv(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    mutate_state(cand, byte_offset=8 * 4 + 1)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "conv"
    assert report["first_mismatch"]["layer_key"] == "L0P0"
    assert report["first_mismatch"]["byte_offset"] == 1


def test_qsa_index_tail_difference(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    mutate_state(cand, byte_offset=(28 * 4) + 8 + 4)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "qsa_index_tail"
    assert report["first_mismatch"]["layer_key"] == "L1P0"
    assert report["first_mismatch"]["byte_offset"] == 4


def test_ple_difference(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    mutate_state(cand, byte_offset=28 * 4 + 1)
    report = compare_directories(ref, cand, required=("ple",))
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "ple"


def test_kv_rows_difference(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", position=5, row_bytes=8, row_piece_rows=2)
    cand = write_capture(tmp_path / "cand", position=5, row_bytes=8, row_piece_rows=2)
    mutate_rows(cand, byte_offset=20)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    mismatch = report["first_mismatch"]
    assert mismatch["category"] == "kv"
    assert mismatch["byte_offset"] == 20
    assert mismatch["row_piece_index"] == 1
    assert mismatch["byte_in_piece"] == 4


def test_router_sequence_difference(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand_events = default_events()
    cand_events[1]["ids"] = [3, 18, 200]
    cand = write_capture(tmp_path / "cand", events=cand_events)
    report = compare_directories(ref, cand, required=("router",))
    assert report["verdict"] == "fail"
    mismatch = report["first_mismatch"]
    assert mismatch["category"] == "router"
    assert mismatch["event_key"] is not None
    assert mismatch["event_key"]["layer"] == 1


def test_qsa_selection_difference(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref")
    cand_events = default_events()
    cand_events[5]["blocks"] = [0, 1, 5]
    cand = write_capture(tmp_path / "cand", events=cand_events)
    report = compare_directories(ref, cand, required=("qsa",))
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "qsa"


def test_missing_required_event_category_is_incomplete(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", events_enabled=False)
    cand = write_capture(tmp_path / "cand", events_enabled=False)
    report = compare_directories(ref, cand, required=("router",))
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2
    assert any(
        item["name"] == "router" and item["status"] == "missing" for item in report["categories"]
    )


def test_empty_event_journal_does_not_satisfy_required_event_category(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", events_enabled=True, events=[])
    cand = write_capture(tmp_path / "cand", events_enabled=True, events=[])
    report = compare_directories(ref, cand, required=("router", "qsa"))
    assert report["verdict"] == "incomplete"
    statuses = {item["name"]: item["status"] for item in report["categories"]}
    assert statuses["router"] == "missing"
    assert statuses["qsa"] == "missing"
    # Snapshot-only comparison still passes when event categories are not required.
    report = compare_directories(ref, cand)
    assert report["verdict"] == "pass"


def test_events_mode_mismatch_is_failure(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", events_enabled=False)
    cand = write_capture(tmp_path / "cand", events_enabled=True)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert any(m["field"] == "events_enabled" for m in report["compatibility"]["mismatches"])


def test_position_or_storage_mismatch_is_failure(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", position=5)
    cand = write_capture(tmp_path / "cand", position=6, rows_bytes=bytes(48))
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert report["compatibility"]["ok"] is False

    ref = write_capture(tmp_path / "ref2")
    cand = write_capture(tmp_path / "cand2", row_format_tag="different")
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert any(m["field"] == "row_format_tag" for m in report["compatibility"]["mismatches"])


def test_packed_checkpoint_is_incomplete(tmp_path: Path) -> None:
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
    (directory / "state.bin").write_bytes(bytes(72 + 20))
    report = compare_directories(directory, directory)
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2


def test_capture_problems_make_incomplete(tmp_path: Path) -> None:
    ref = write_capture(tmp_path / "ref", event_overflow=True)
    cand = write_capture(tmp_path / "cand", event_overflow=True)
    report = compare_directories(ref, cand)
    assert report["verdict"] == "incomplete"


def test_cli_exit_codes_and_json_output(tmp_path: Path, capsys) -> None:
    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    out = tmp_path / "report.json"
    code = main(["compare", str(ref), str(cand), "--json-out", str(out)])
    assert code == 0
    assert json.loads(out.read_text())["verdict"] == "pass"
    stdout = capsys.readouterr().out
    assert "verdict=pass" in stdout

    mutate_state(cand, byte_offset=12 * 4)
    code = main(["compare", str(ref), str(cand)])
    assert code == 1
    assert "verdict=fail" in capsys.readouterr().out

    code = main(["compare", str(ref), str(tmp_path / "missing")])
    assert code == 2


def test_different_geometry_missing_category(tmp_path: Path) -> None:
    # A capture with only ple_hist lacks gdn/conv, so required categories are incomplete.
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout["sections"] = [
        {"kind": "ple_hist", "layer": 1, "pass": 0, "offset_floats": 0, "floats": 28}
    ]
    layout["extra_sections"] = []
    layout["extra_bytes"] = 0
    ref = write_capture(tmp_path / "ref", layout=layout, events_enabled=False)
    report = compare_directories(ref, ref)
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2


def test_last_sampled_token_must_agree_even_when_all_state_is_identical(tmp_path: Path):
    from verification.workloads.run import token_digest

    ref = write_capture(tmp_path / "ref")
    cand = write_capture(tmp_path / "cand")
    for root, token in ((ref, 5), (cand, 7)):
        (root / "input.ids").write_text("1,2", "utf-8")
        (root / "stdout.txt").write_text(str(token), "utf-8")
        (root / "run.json").write_text(
            json.dumps(
                {
                    "input": 2,
                    "tokens": 1,
                    "limit": 1,
                    "model": "test",
                    "plan": {},
                    "weights_sha256": "a" * 64,
                    "binary": "b" * 64,
                    "input_sha256": token_digest([1, 2]),
                    "output_sha256": token_digest([token]),
                }
            ),
            "utf-8",
        )
    report = compare_directories(ref, cand)
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["field"] == "output_sha256"
    assert report["first_mismatch"]["first_different_output_token_1based"] == 1
    (cand / "stdout.txt").write_text("5", "utf-8")
    assert compare_directories(ref, cand)["verdict"] == "incomplete"
    (cand / "run.json").unlink()
    assert compare_directories(ref, cand)["verdict"] == "incomplete"
