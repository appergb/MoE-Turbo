"""Tests for streaming MTHOT log parsing, privacy, and corruption rejection."""

from __future__ import annotations

from pathlib import Path

import pytest

from verification.experts.residency.adapters import MthotLogReader
from verification.experts.residency.domain.models import CorruptTraceError

from .fixtures import write_mthot_log


def test_reader_parses_clean_prefixed_crlf_and_ignores_non_mthot(tmp_path: Path):
    secret = "CONFIDENTIAL_USER_PROMPT_SHOULD_NEVER_BE_SAVED"
    rounds = [
        [(0, 1, 1), (5, 3, 0), (256, 2, 1), (10239, 1, 0)],
        [(1, 4, 0), (257, 1, 1)],
    ]
    log_path = tmp_path / "mixed.log"
    write_mthot_log(
        log_path,
        rounds,
        prefix_fn=lambda r: "[2026-12-26 01:00:00] stderr: " if r == 0 else "progress_done",
        noise_before=[
            f"USER_PROMPT: {secret}",
            "INFO: MOE_TURBO_TRACE_HOT=1 enables MTHOT logging",
            "MTHOT_DEBUG=1 ignored header line",
        ],
        noise_between=lambda _: ["strata-poly: kv_blocks=1024"],
        crlf=True,
    )

    trace = MthotLogReader().read(log_path)
    assert trace.num_rounds == 2
    assert trace.metadata.mthot_rounds == 2
    assert trace.metadata.prefixed_mthot_lines == 2
    assert trace.metadata.ignored_non_mthot_lines == 5
    assert trace.metadata.total_entries == 6
    assert list(trace.indices) == [0, 5, 256, 10239, 1, 257]
    assert list(trace.occurrences) == [1, 3, 2, 1, 4, 1]
    assert list(trace.residents) == [1, 0, 1, 0, 0, 1]
    # Privacy: non-MTHOT prompt text is nowhere in parsed metadata or representation
    assert secret not in repr(trace)
    assert secret not in str(trace.metadata.to_dict())


def test_reader_trace_sha256_invariant_to_stderr_noise_and_prefixes(tmp_path: Path):
    rounds = [[(0, 2, 1), (260, 1, 0)], [(1, 1, 0), (512, 5, 1)]]
    clean = write_mthot_log(tmp_path / "clean.log", rounds)
    noisy = write_mthot_log(
        tmp_path / "noisy.log",
        rounds,
        prefix_fn=lambda r: f"[stderr-{r}] ",
        noise_before=["random prompt text", "another log line"],
        crlf=True,
    )
    reader = MthotLogReader()
    t_clean = reader.read(clean)
    t_noisy = reader.read(noisy)
    assert t_clean.metadata.trace_sha256 == t_noisy.metadata.trace_sha256


def test_reader_ignores_non_utf8_bytes_in_non_mthot_lines(tmp_path: Path):
    log_path = tmp_path / "binary_noise.log"
    log_path.write_bytes(b"\xff\xfe\x00 binary junk\nMTHOT 0,1,1 256,2,0\n")
    trace = MthotLogReader().read(log_path)
    assert trace.num_rounds == 1
    assert trace.metadata.ignored_non_mthot_lines == 1


@pytest.mark.parametrize(
    ("raw_bytes", "expected_fragment"),
    [
        (b"MTHOT\n", "empty MTHOT"),
        (b"MTHOT   \n", "empty MTHOT"),
        (b"MTHOT 0,1\n", "malformed MTHOT tuple"),
        (b"MTHOT 0,1,1,0\n", "malformed MTHOT tuple"),
        (b"MTHOT -1,1,1\n", "non-numeric"),
        (b"MTHOT 0,+1,1\n", "non-numeric"),
        (b"MTHOT 0,abc,1\n", "non-numeric"),
        (b"MTHOT 0,0,1\n", "invalid occurrence"),
        (b"MTHOT 0,1,2\n", "resident flag must be 0 or 1"),
        (b"MTHOT 10240,1,1\n", "out of range"),
        (b"MTHOT 5,1,1 5,2,0\n", "duplicate"),
        (b"MTHOT 256,1,1 10,1,0\n", "non-ascending"),
        (b"MTHOT 0,1,1 5,1,0MTHOT 0,1,1\n", "non-numeric"),
        (b"[stderr] MTHOT 0,1,1 [SECRET_INTERLEAVED_WARNING]\n", "malformed MTHOT tuple"),
        (b"MTHOT 0,1,1\x00\n", "non-numeric"),
        (b"no mthot lines here at all\n", "no valid MTHOT records"),
    ],
)
def test_reader_rejects_corrupted_or_interleaved_lines_without_leaking_text(
    tmp_path: Path, raw_bytes: bytes, expected_fragment: str
):
    log_path = tmp_path / "corrupt.log"
    log_path.write_bytes(raw_bytes)
    with pytest.raises(CorruptTraceError) as exc_info:
        MthotLogReader().read(log_path)
    msg = str(exc_info.value)
    assert expected_fragment in msg
    assert "SECRET_INTERLEAVED_WARNING" not in msg


def test_reader_rejects_overlong_line(tmp_path: Path):
    log_path = tmp_path / "huge.log"
    log_path.write_bytes(b"MTHOT " + b"0,1,1 " * 200 + b"\n")
    with pytest.raises(CorruptTraceError, match="max_line_bytes"):
        MthotLogReader().read(log_path, max_line_bytes=128)
