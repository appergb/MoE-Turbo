from __future__ import annotations

import json
import math
import struct

import pytest

from verification.state_probe.capture import CaptureError
from verification.state_probe.compare import compare_directories
from verification.state_probe.differences import section_error

from .fixtures import DEFAULT_LAYOUT, write_capture


def test_first_mismatch_is_lowest_numeric_layer_not_lexicographic(tmp_path):
    layout = json.loads(json.dumps(DEFAULT_LAYOUT))
    layout.update(n_layer=12, n_gdn_slots=2)
    slot = layout["sections"].pop()
    layout["sections"].extend(
        [
            {**slot, "layer": 10, "floats": 8},
            {**slot, "layer": 2, "offset_floats": 20, "floats": 8},
        ]
    )
    a = [1.0] * 28
    b = a.copy()
    b[12], b[20] = 1.25, 0.75
    ref = write_capture(tmp_path / "a", layout=layout, state_floats=a)
    alt = write_capture(tmp_path / "b", layout=layout, state_floats=b)
    report = compare_directories(ref, alt)
    assert report["verdict"] == "fail"
    first = report["first_mismatch"]
    assert first["layer_key"] == "L2P0"
    details = first["first_section_error"]
    assert details["elements"] == details["finite_pairs"] == 8
    assert details["changed_finite_pairs"] == 1 and details["max_absolute"] == 0.25
    assert details["rms"] == details["relative_l2"] == math.sqrt(0.0625 / 8)


def test_signed_zero_is_equal_numerically_and_still_fails_bitwise(tmp_path):
    ref = write_capture(tmp_path / "a", state_floats=[0.0] * 28)
    alt = write_capture(tmp_path / "b", state_floats=[0.0] * 27 + [-0.0])
    report = compare_directories(ref, alt)
    assert report["verdict"] == "fail"
    error = report["first_mismatch"]["first_section_error"]
    assert error["changed_finite_pairs"] == error["max_absolute"] == 0
    assert error["relative_l2"] is None


def test_half_precision_slice_counts_nonfinite_values_across_chunks(tmp_path):
    x, y = tmp_path / "x", tmp_path / "y"
    x.write_bytes(b"abc" + bytes(65536) + struct.pack("<4e", 3, 0, math.inf, math.nan))
    y.write_bytes(b"d" + bytes(65536) + struct.pack("<4e", 1, 1, 0, math.nan))
    error = section_error(x, y, 3, 1, 65544, dtype="f16")
    assert error["elements"] == 32772 and error["finite_pairs"] == 32770
    assert error["changed_finite_pairs"] == 2 and error["max_absolute"] == 2
    assert error["reference_nonfinite"] == 2 and error["candidate_nonfinite"] == 1
    assert error["relative_l2"] == math.sqrt(5 / 9)
    json.dumps(error, allow_nan=False)
    with pytest.raises(CaptureError, match="Truncated"):
        section_error(x, y, 3, 1, 65546, dtype="f16")
    with pytest.raises(CaptureError, match="Invalid"):
        section_error(x, y, 3, 1, 65543, dtype="f16")
