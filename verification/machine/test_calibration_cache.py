"""Calibration is accepted only when its thread curve and physical measurements agree."""

import json
from pathlib import Path

import pytest

from inference.placement.plan import recommend
from verification.machine.test_memory_cache import HOST, RECORD
from verification.machine.transfer.test_transfer import synthetic_report_dict
from windows.machine import measure
from windows.machine.transfer import save_calibration_json


@pytest.mark.parametrize(
    "rates",
    [
        '{"1":54,"16":2}',
        '{"16":2,"016":55}',
        '{"16":55,"16":55}',
        '{"16":2,"+16":55}',
        '{"16":2,"１６":55}',
        '{"16":2," 16":55}',
        '{"16":2,"1_6":55}',
        '{"16":2,"33":55}',
    ],
)
def test_ram_cache_rejects_ambiguous_thread_counts_and_incorrect_knees(tmp_path, rates):
    path = tmp_path / ".runtime/calibration.json"
    path.parent.mkdir()
    row = {**RECORD, "read_gb_s": "placeholder"}
    path.write_text(json.dumps(row).replace('"placeholder"', rates))
    before = path.read_bytes()
    host = measure.calibrated(tmp_path, HOST)
    assert host == HOST
    assert recommend(host, 32768, native_storage=True).bulk_pin_mib == 0
    assert path.read_bytes() == before


def bandwidth_source(tmp_path, monkeypatch, rates):
    exe = tmp_path / "build/contracts/machine_bandwidth.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"existing")
    raw = '{"avx2":1,"vnni":1,"avx512":0,"avx512vnni":0,"read_gb_s":' + rates + "}"
    monkeypatch.setattr(measure, "_query", lambda *args: raw)


@pytest.mark.parametrize(
    "rates",
    [
        '{"16":55,"016":2}',
        '{"16":55,"16":2}',
        '{"16":NaN,"1":2}',
        '{"16":Infinity}',
        '{"0":55}',
        '{"64":35}',
        '{"1":true}',
        '{"16":"53"}',
    ],
)
def test_invalid_new_ram_measurement_never_replaces_prior_cache(tmp_path, monkeypatch, rates):
    bandwidth_source(tmp_path, monkeypatch, rates)
    path = tmp_path / ".runtime/calibration.json"
    path.parent.mkdir()
    path.write_text(json.dumps(RECORD))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        measure.calibrate(tmp_path, HOST)
    assert path.read_bytes() == before


def test_earliest_96_percent_sample_is_reproduced_exactly(tmp_path, monkeypatch):
    bandwidth_source(tmp_path, monkeypatch, '{"16":50,"8":48,"1":30}')
    assert measure.calibrate(tmp_path, HOST)["threads"] == 8
    host = measure.calibrated(tmp_path, HOST)
    assert host.bandwidth_threads == 8 and host.bandwidth_gbs == 50


@pytest.mark.parametrize("gpu", [False, True])
def test_interrupted_cache_publication_keeps_original_and_cleans_staging(
    tmp_path, monkeypatch, gpu
):
    bandwidth_source(tmp_path, monkeypatch, '{"16":50,"8":48,"1":30}')
    dest = tmp_path / ".runtime" / ("transfer_calibration.json" if gpu else "calibration.json")
    dest.parent.mkdir()
    dest.write_text("old")
    sibling = dest.with_suffix(".json.tmp")
    sibling.write_text("unrelated file")

    def fail(self, target):
        assert target == dest and self.parent == dest.parent
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(KeyboardInterrupt):
        if gpu:
            save_calibration_json(dest, json.dumps(synthetic_report_dict(synthetic=False)))
        else:
            measure.calibrate(tmp_path, HOST)
    assert dest.read_text() == "old"
    assert sibling.read_text() == "unrelated file"
    assert set(dest.parent.iterdir()) == {dest, sibling}
