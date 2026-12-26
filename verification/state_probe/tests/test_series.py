import json
from pathlib import Path

import pytest

from verification.state_probe.series import run_series
from verification.workloads.run import token_digest

from .fixtures import mutate_rows, write_capture


def record(path: Path, *, binary="b", events=True):
    folder = write_capture(path, events_enabled=events)
    (folder / "input.ids").write_text("1,2,3,4,5", encoding="ascii")
    (folder / "stdout.txt").write_text("6", encoding="ascii")
    item = {
        "input": 5,
        "tokens": 1,
        "limit": 1,
        "model": "test",
        "plan": {"kv": "fp16"},
        "weights_sha256": "a" * 64,
        "binary": binary * 64,
        "input_sha256": token_digest([1, 2, 3, 4, 5]),
        "output_sha256": token_digest([6]),
        "seed": 42,
        "temperature": 0,
    }
    (folder / "run.json").write_text(json.dumps(item), encoding="utf-8")
    return folder


def test_identical_tokens_do_not_hide_an_intermittent_kv_difference(tmp_path):
    baseline = record(tmp_path / "ref")

    def capture(index):
        folder = record(tmp_path / str(index))
        if index == 2:
            mutate_rows(folder, byte_offset=17)
        return folder

    result = run_series(baseline, 3, capture, events=True)
    assert result["verdict"] == "fail" and result["matches"] == 2
    assert [r["verdict"] for r in result["trials"]] == ["pass", "fail", "pass"]
    assert result["trials"][1]["differences"]["kv"]["byte_offset"] == 17
    assert result["trials"][0]["state"] == result["reference_state"]
    assert len({r["output_sha256"] for r in result["trials"]}) == 1
    assert str(tmp_path) not in json.dumps(result)


def test_replay_needs_independent_complete_captures(tmp_path):
    ref = record(tmp_path / "ref")
    same = record(tmp_path / "copy")
    for path in (ref, same):
        with pytest.raises(ValueError, match="independent"):
            run_series(ref, 2, lambda _index, p=path: p, events=True)
    with pytest.raises(ValueError, match="At least one"):
        run_series(ref, 0, lambda _index: same, events=True)
    (same / "run.json").unlink()
    result = run_series(ref, 1, lambda _index: same, events=True)
    assert result["verdict"] == "incomplete"
    assert result["matches"] == 0


def test_cross_build_comparison_cannot_mix_binaries_inside_one_series(tmp_path):
    ref = record(tmp_path / "ref", events=False)

    def capture(index):
        return record(tmp_path / str(index), binary="c" if index == 1 else "d", events=False)

    result = run_series(ref, 2, capture, events=False)
    assert result["verdict"] == "incomplete" and result["matches"] == 1
    assert result["trials"][1]["issue"] == "execution_identity_changed"
