from __future__ import annotations

from pathlib import Path

from verification.state_probe.cli import main
from verification.state_probe.session import (
    SessionFormatError,
    SessionHasher,
    compare_sessions,
    parse_session,
)

from .fixtures import write_session_file


def test_session_hasher_known_vectors() -> None:
    values = {}
    for sample in (b"", b"abc", b"x" * 32, b"\0" * 100):
        h = SessionHasher()
        if len(sample) > 5:
            h.update(sample[:5])
            h.update(sample[5:])
        else:
            h.update(sample)
        values[len(sample)] = f"{h.digest():016x}"
    assert values[0] == "3fdf455f9dcf1e62"
    assert values[3] == "c6286258a8ea2c6a"
    assert values[32] == "e2df261fc2ec30eb"
    assert values[100] == "c6c5e6b9ba5fc1cf"
    h = SessionHasher(0x504F4C5953455353)
    h.update(b"POLYSES1")
    h.update(b"POLYSES1")
    assert f"{h.digest():016x}" == "169d3d4cf2d5bd7d"


def test_parse_and_compare_identical_sessions(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    cand = write_session_file(tmp_path / "cand.poly")
    session = parse_session(ref)
    assert session.hash_ok
    assert session.tokens == (10, 11, 12, 13)
    assert session.mark_positions == (3, 4)
    assert session.row_bytes == 8 and session.state_bytes == 12
    assert session.rows_bytes == 32
    report = compare_sessions(ref, cand)
    assert report["verdict"] == "pass"


def test_session_state_difference(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    marks_bad = [
        (3, bytes(range(12))),
        (4, bytes((7 if i == 2 else i * 3) & 0xFF for i in range(12))),
    ]
    cand = write_session_file(tmp_path / "cand.poly", marks=marks_bad)
    report = compare_sessions(ref, cand)
    assert report["verdict"] == "fail"
    mismatch = report["first_mismatch"]
    assert mismatch["category"] == "checkpoint_state"
    assert mismatch["index"] == 1
    assert mismatch["byte_offset"] == 2


def test_session_rows_difference(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    rows_bad = bytearray((i * 5 + 2) & 0xFF for i in range(32))
    rows_bad[17] ^= 0xFF
    cand = write_session_file(tmp_path / "cand.poly", rows=bytes(rows_bad))
    report = compare_sessions(ref, cand)
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "rows"
    assert report["first_mismatch"]["byte_offset"] == 17


def test_session_token_difference(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    cand = write_session_file(tmp_path / "cand.poly", tokens=[10, 11, 99, 13])
    report = compare_sessions(ref, cand)
    assert report["verdict"] == "fail"
    assert report["first_mismatch"]["category"] == "tokens"
    assert report["first_mismatch"]["index"] == 2


def test_session_bad_hash_is_incomplete(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    cand = write_session_file(tmp_path / "cand.poly", corrupt_hash=True)
    report = compare_sessions(ref, cand)
    assert report["verdict"] == "incomplete"
    assert report["exit_code"] == 2


def test_session_bad_magic(tmp_path: Path) -> None:
    path = write_session_file(tmp_path / "bad.poly", corrupt_magic=True)
    try:
        parse_session(path)
    except SessionFormatError as exc:
        assert "magic" in str(exc)
    else:
        raise AssertionError("bad magic was accepted")


def test_session_cli(tmp_path: Path) -> None:
    ref = write_session_file(tmp_path / "ref.poly")
    cand = write_session_file(tmp_path / "cand.poly")
    assert main(["session-compare", str(ref), str(cand)]) == 0
    out = tmp_path / "session.json"
    assert main(["session-inspect", str(ref), "--json-out", str(out)]) == 0
    assert '"hash_ok": true' in out.read_text()
