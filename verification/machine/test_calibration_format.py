"""Keep the Python result shape and reject ambiguous device report fields."""

import json

import pytest

from verification.machine.test_calibration_cache import bandwidth_source
from verification.machine.test_memory_cache import HOST
from verification.machine.transfer.test_transfer import synthetic_report_dict
from windows.machine import measure, transfer


def test_python_result_retains_integer_thread_counts_and_float_rates(tmp_path, monkeypatch):
    bandwidth_source(tmp_path, monkeypatch, '{"1":15,"8":48,"16":50}')
    result = measure.calibrate(tmp_path, HOST)
    assert result["read_gb_s"] == {1: 15.0, 8: 48.0, 16: 50.0}
    assert all(type(v) is float for v in result["read_gb_s"].values())
    assert measure.calibrated(tmp_path, HOST).bandwidth_threads == 8


@pytest.mark.parametrize("field", ["synthetic", "pci_bus_id", "all_verified"])
def test_duplicate_device_fields_never_overwrite_the_previous_measurement(tmp_path, field):
    cache = transfer.default_cache_path(tmp_path)
    raw = json.dumps(synthetic_report_dict(synthetic=False))
    transfer.save_calibration_json(cache, raw)
    before = cache.read_bytes()
    marker = f'"{field}":'
    duplicate = raw.replace(marker, marker + " null, " + marker, 1)
    with pytest.raises(transfer.TransferValidationError):
        transfer.save_calibration_json(cache, duplicate)
    assert cache.read_bytes() == before
