"""Malformed bandwidth caches must never promote a heavy laptop layout."""

import json
from pathlib import Path

import pytest

from inference.placement.plan import Machine, recommend
from windows.machine.measure import calibrated

HOST = Machine(
    "Windows",
    "NVIDIA GeForce RTX 4070 Laptop GPU",
    8188,
    7948,
    32496,
    27226,
    24,
    32,
    "621.47",
    "8.9",
    "i9",
    memory_modules=2,
    memory_mt_s=5600,
)
RECORD = {
    "cpu": HOST.cpu,
    "ram_mib": HOST.ram_mib,
    "transfer_rate": HOST.memory_mt_s,
    "threads": 16,
    "isa": ["avx2", "vnni"],
    "read_gb_s": {"1": 22.0, "16": 53.285},
}


def write(root: Path, changes):
    path = root / ".runtime/calibration.json"
    path.parent.mkdir()
    path.write_text(json.dumps({**RECORD, **changes}))
    return path


@pytest.mark.parametrize(
    "changes",
    [
        {"read_gb_s": {"16": "53.3"}},
        {"read_gb_s": {"16": float("nan")}},
        {"read_gb_s": {"16": float("inf")}},
        {"read_gb_s": {"16": True}},
        {"read_gb_s": {"16": 0}},
        {"read_gb_s": {"0": 55.0}},
        {"read_gb_s": {"32": 55.0}},
        {"threads": True},
        {"threads": 16.8},
        {"isa": {"avx2": False, "vnni": False}},
        {"cpu": "different"},
        {"read_gb_s": {}},
    ],
)
def test_corrupt_ram_calibration_cannot_enable_the_large_mirror(tmp_path, changes):
    path = write(tmp_path, changes)
    raw = path.read_bytes()
    host = calibrated(tmp_path, HOST)
    assert host == HOST
    plan = recommend(host, 32768, native_storage=True)
    assert plan.bulk_pin_mib == plan.ple_warm_mib == 0
    assert path.read_bytes() == raw


def test_valid_ram_calibration_can_enable_native_recommendation(tmp_path):
    write(tmp_path, {})
    host = calibrated(tmp_path, HOST)
    assert host.bandwidth_threads == 16 and host.bandwidth_gbs == 53.285
    assert recommend(host, 32768, native_storage=True).bulk_pin_mib == 4096
