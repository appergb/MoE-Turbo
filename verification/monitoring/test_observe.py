from __future__ import annotations

import sys
import types

import pytest

from windows.machine import observe
from windows.machine.observe import (
    HISTORY_SAMPLES,
    RETENTION_SECONDS,
    WindowsSensors,
    _PdhReader,
    disk_capacity,
    gpu_sample,
    pdh_counters,
    throughput_mib,
)


def host():
    return types.SimpleNamespace(gpu="RTX 4070", cpu="Test CPU", architecture="8.9")


def test_gpu_sample_parses_numbers_and_rejects_nonfinite():
    line = "100,200,30,50,60,80,1800,7001,4,8"
    sample = gpu_sample(line)
    assert sample == {
        "vram_used": 100.0,
        "vram_total": 200.0,
        "utilization": 30.0,
        "temp_c": 50.0,
        "watts": 60.0,
        "limit_w": 80.0,
        "clock_mhz": 1800.0,
        "memory_mhz": 7001.0,
        "gen": 4.0,
        "lanes": 8.0,
    }
    assert gpu_sample("1,2") == {}
    bad = gpu_sample("nan,inf,N/A,1,2,3,4,5,6,7")
    assert bad["vram_used"] is None
    assert bad["vram_total"] is None
    assert bad["utilization"] is None


def test_disk_capacity_uses_work_volume_and_leaves_blank_on_failure(monkeypatch, tmp_path):
    usage = types.SimpleNamespace(total=100 * (1 << 30), used=25 * (1 << 30), free=75 * (1 << 30))
    seen = []
    monkeypatch.setattr(
        observe.shutil,
        "disk_usage",
        lambda path: seen.append(path) or usage,
    )
    data = disk_capacity(tmp_path / "work")
    assert data == {"disk_total": 100.0, "disk_used": 25.0}
    assert seen and seen[0] == (tmp_path / "work").resolve().anchor

    def broken(path):
        raise OSError("not ready")

    monkeypatch.setattr(observe.shutil, "disk_usage", broken)
    assert disk_capacity(tmp_path) == {}


def test_pdh_counters_and_throughput_conversion():
    read, write = pdh_counters("D:\\MoE-Turbo")
    assert read == r"\LogicalDisk(D:)\Disk Read Bytes/sec"
    assert write == r"\LogicalDisk(D:)\Disk Write Bytes/sec"
    fallback_read, _ = pdh_counters("/tmp")
    assert fallback_read == r"\LogicalDisk(_Total)\Disk Read Bytes/sec"
    assert throughput_mib(1024 * 1024) == 1.0
    assert throughput_mib(0) == 0.0
    assert throughput_mib(-1) is None
    assert throughput_mib(float("nan")) is None
    assert throughput_mib(True) is None
    assert throughput_mib("1024") is None


class FakePdhFunction:
    def __init__(self, function):
        self.function = function
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.function(*args)


class FakePdh:
    def __init__(self, status=0, value=2 * 1024 * 1024):
        self.paths = []
        self.closed = False
        self.PdhOpenQueryW = FakePdhFunction(self.open_query)
        self.PdhAddEnglishCounterW = FakePdhFunction(self.add_counter)
        self.PdhCollectQueryData = FakePdhFunction(self.collect)
        self.PdhGetFormattedCounterValue = FakePdhFunction(self.formatted)
        self.PdhCloseQuery = FakePdhFunction(self.close_query)
        self.status = status
        self.value = value

    @staticmethod
    def open_query(source, user, pointer):
        pointer._obj.value = 123
        return 0

    def add_counter(self, query, path, user, pointer):
        self.paths.append(path)
        pointer._obj.value = 456
        return 0

    @staticmethod
    def collect(query):
        return 0

    def formatted(self, counter, fmt, kind, pointer):
        if self.status:
            return self.status
        pointer._obj.CStatus = 0
        pointer._obj.doubleValue = self.value
        return 0

    def close_query(self, query):
        self.closed = True
        return 0


def test_pdh_reader_measures_rates_and_fails_blank(monkeypatch):
    fake = FakePdh()
    monkeypatch.setattr(
        observe.ctypes,
        "windll",
        types.SimpleNamespace(pdh=fake),
        raising=False,
    )
    reader = _PdhReader(pdh_counters("D:\\work"))
    assert reader.sample() == {"disk_read": 2.0, "disk_write": 2.0}
    assert fake.paths == [
        r"\LogicalDisk(D:)\Disk Read Bytes/sec",
        r"\LogicalDisk(D:)\Disk Write Bytes/sec",
    ]
    reader.close()
    assert fake.closed

    failing = FakePdh(status=0xC0000BC6)
    monkeypatch.setattr(
        observe.ctypes,
        "windll",
        types.SimpleNamespace(pdh=failing),
        raising=False,
    )
    blank = _PdhReader(pdh_counters("D:\\work"))
    assert blank.sample() == {}
    blank.close()


def test_history_retains_fifteen_minutes():
    assert RETENTION_SECONDS == 900
    assert HISTORY_SAMPLES >= 450

    class FastSensors(WindowsSensors):
        def __init__(self, *args, **kwargs):
            self.count = 0
            super().__init__(*args, **kwargs)

        def _sample(self):
            self.count += 1
            if self.count == HISTORY_SAMPLES + 10:
                self._stop.set()
            return {"at": self.count * observe.SAMPLE_SECONDS}

    sensors = FastSensors(host(), start=False, interval=0)
    try:
        sensors._run()
        samples = sensors.snapshot()["samples"]
        assert len(samples) == HISTORY_SAMPLES
        assert samples[-1]["at"] - samples[0]["at"] == RETENTION_SECONDS
        assert samples[0]["at"] == 11 * observe.SAMPLE_SECONDS
    finally:
        sensors.close()


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows blank behavior")
def test_sensor_sample_leaves_unavailable_readings_out(monkeypatch, tmp_path):
    sensors = WindowsSensors(host(), work=tmp_path, start=False)
    try:
        sample = sensors._sample()
        assert "at" in sample
        assert "disk_total" in sample and "disk_used" in sample
        assert "disk_read" not in sample
        assert "disk_write" not in sample
        assert sample.get("unavailable") is True
    finally:
        sensors.close()
