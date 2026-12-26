"""Logical CUDA zero and the physical adapter must agree before promoting measurements."""

import ctypes
import json
import sys
from types import SimpleNamespace

import pytest

from verification.machine.test_memory_cache import HOST
from verification.machine.transfer.test_transfer import synthetic_report_dict
from windows.machine import measure, observe, probe, transfer

FIRST = "00000000:01:00.0"
SECOND = "00000000:0A:00.0"


def smi(bus, free=4000):
    return f"{HOST.gpu}, {HOST.total_mib}, {free}, {HOST.driver}, {HOST.architecture}, {bus}"


def simulate(monkeypatch, rows, *, visible=None, selected="0000:0a:00.0", driver_ok=True):
    machine = {
        "system": "Windows",
        "cpu": HOST.cpu,
        "ram": HOST.ram_mib,
        "available": HOST.available_mib,
        "cores": HOST.physical_cores,
        "threads": HOST.logical_cores,
        "ram_types": [34, 34],
        "rate": HOST.memory_mt_s,
        "adapters": ["fallback"],
    }

    def query(command, *args):
        if command == "powershell.exe":
            return json.dumps(machine)
        assert command == "nvidia-smi"
        return "\n".join(rows if "pci.bus_id" in args[0] else [r.rsplit(",", 1)[0] for r in rows])

    class Driver:
        @staticmethod
        def cuInit(flags):
            assert flags == 0 and (len(rows) != 1 or visible is not None)
            return 0 if driver_ok else 1

        @staticmethod
        def cuDeviceGet(pointer, index):
            assert index == 0
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 5
            return 0

        @staticmethod
        def cuDeviceGetPCIBusId(buf, size, device):
            assert size >= 13 and device == 5
            buf.value = selected.encode("ascii")
            return 0

    monkeypatch.setattr(probe, "sys", SimpleNamespace(platform="win32", maxsize=sys.maxsize))
    monkeypatch.setattr(probe, "_query", query)
    monkeypatch.setattr(
        probe, "cpu_sets", lambda: SimpleNamespace(efficiency=(), last_level_caches=0, numa_nodes=0)
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: Driver(), raising=False)
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    return probe.probe()


@pytest.mark.parametrize("mask", [None, "0", "1,0", "GPU-test"])
def test_default_cuda_device_not_smi_order_controls_free_memory_and_transfer_matching(
    monkeypatch, mask
):
    host = simulate(monkeypatch, [smi(FIRST), smi(SECOND, 7400)], visible=mask)
    assert host.gpu == HOST.gpu and host.free_mib == 7400 and host.gpu_bus_id == SECOND
    raw = synthetic_report_dict(synthetic=False)
    assert not transfer.matches_machine(transfer.parse_calibration_dict(raw), host)
    raw["device"]["pci_bus_id"] = "0000:0a:00.0"
    assert transfer.matches_machine(transfer.parse_calibration_dict(raw), host)


def test_one_physical_gpu_needs_no_extra_driver_call(monkeypatch):
    host = simulate(monkeypatch, [smi(FIRST)])
    assert host.gpu_bus_id == FIRST and host.free_mib == 4000


@pytest.mark.parametrize(
    ("rows", "mask", "ok"),
    [
        ([smi(FIRST)], "-1", False),
        ([smi(FIRST)], "", False),
        ([smi(FIRST), smi(SECOND)], None, False),
        ([smi(FIRST), smi(FIRST)], "0", True),
        ([smi(FIRST)], "0", True),
        ([smi(SECOND), smi(SECOND)], None, True),
        ([smi("N/A")], None, True),
        ([smi(FIRST, "N/A")], None, True),
    ],
)
def test_unavailable_or_ambiguous_adapter_never_uses_another_card(monkeypatch, rows, mask, ok):
    host = simulate(monkeypatch, rows, visible=mask, driver_ok=ok)
    assert host.architecture == "" and host.total_mib == 0 and host.gpu == "fallback"


def test_same_model_different_bus_cannot_reuse_cache_and_missing_identity_fails_closed(tmp_path):
    raw = synthetic_report_dict(synthetic=False)
    cache = transfer.default_cache_path(tmp_path)
    transfer.save_calibration_json(cache, json.dumps(raw))
    host = SimpleNamespace(**HOST.__dict__)
    host.gpu_bus_id = SECOND
    assert transfer.load_cached_calibration(cache, host) is None
    host.gpu_bus_id = FIRST
    assert transfer.load_cached_calibration(cache, host) is not None
    raw["device"]["pci_bus_id"] = ""
    assert not transfer.matches_machine(transfer.parse_calibration_dict(raw), host)


def test_invalid_utf8_gpu_cache_is_a_miss_and_preserved(tmp_path):
    cache = transfer.default_cache_path(tmp_path)
    cache.parent.mkdir()
    cache.write_bytes(b"\xff\x00\xfe")
    assert transfer.load_cached_calibration(cache, HOST) is None
    assert cache.read_bytes() == b"\xff\x00\xfe"


def test_power_and_monitor_follow_the_selected_adapter(monkeypatch, tmp_path):
    host = SimpleNamespace(**HOST.__dict__)
    host.gpu_bus_id = SECOND
    queries = []

    def power(program, *args):
        if program != "nvidia-smi":
            raise OSError
        queries.append(args)
        return "115" if "enforced.power.limit" in args[0] else "140, 115, 45, 1, 4, 8, 8, 400"

    monkeypatch.setattr(measure, "_query", power)
    assert measure.environment(host, tmp_path)["gpu_tgp_w"] == 115
    assert len(queries) == 2 and all(SECOND in args for args in queries)

    def sample(args, **kwargs):
        assert SECOND in args
        return "400, 8000, 35, 45, 40, 115, 2020, 8100, 4, 8"

    monkeypatch.setattr(observe.subprocess, "check_output", sample)
    sensors = observe.WindowsSensors(host, tmp_path, start=False)
    try:
        assert sensors._sample()["vram_used"] == 400
    finally:
        sensors.close()
