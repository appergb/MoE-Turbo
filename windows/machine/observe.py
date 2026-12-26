"""Low-rate sampling is independent of token delivery and the number of viewers."""

from __future__ import annotations

import csv
import ctypes
import math
import ntpath
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

RETENTION_SECONDS = 900
SAMPLE_SECONDS = 2.0
HISTORY_SAMPLES = int(RETENTION_SECONDS / SAMPLE_SECONDS) + 1
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
PDH_FMT_DOUBLE = 0x00000200


class _Memory(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("commit_limit", ctypes.c_uint64),
        ("commit_free", ctypes.c_uint64),
        ("address_space", ctypes.c_uint64),
        ("address_free", ctypes.c_uint64),
        ("extended", ctypes.c_uint64),
    ]


class _PdhCounterValue(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint32),
        ("doubleValue", ctypes.c_double),
    ]


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def gpu_sample(line):
    keys = (
        "vram_used",
        "vram_total",
        "utilization",
        "temp_c",
        "watts",
        "limit_w",
        "clock_mhz",
        "memory_mhz",
        "gen",
        "lanes",
    )
    fields = next(csv.reader([line], skipinitialspace=True))
    if len(fields) != len(keys):
        return {}
    return dict(zip(keys, map(_number, fields), strict=True))


def disk_capacity(work=None) -> dict:
    """Capacity of the volume holding the workspace in GiB; blank on failure."""
    try:
        path = Path(work) if work is not None else Path.cwd()
        anchor = path.resolve().anchor or Path.cwd().anchor
        if not anchor:
            return {}
        usage = shutil.disk_usage(anchor)
        total = float(usage.total)
        used = float(getattr(usage, "used", total - float(usage.free)))
        if not math.isfinite(total) or total <= 0:
            return {}
        if not math.isfinite(used) or used < 0:
            return {}
        return {
            "disk_total": round(total / GIB, 3),
            "disk_used": round(min(used, total) / GIB, 3),
        }
    except Exception:  # noqa: BLE001 - failed readings stay blank
        return {}


def pdh_counters(work=None) -> tuple[str, str]:
    """PDH LogicalDisk rate counters for the drive containing ``work``."""
    raw = str(work) if work is not None else str(Path.cwd())
    drive, _ = ntpath.splitdrive(raw)
    instance = drive.upper() if drive else "_Total"
    return (
        rf"\LogicalDisk({instance})\Disk Read Bytes/sec",
        rf"\LogicalDisk({instance})\Disk Write Bytes/sec",
    )


def throughput_mib(value) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        return None
    return round(value / MIB, 3)


class _PdhReader:
    """Small PDH adapter for measured disk throughput; failures return no fields."""

    def __init__(self, paths):
        self._paths = tuple(paths)
        self._pdh = None
        self._query = None
        self._counters = []

    def _open(self) -> bool:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        try:
            pdh = windll.pdh
            declarations = (
                (
                    pdh.PdhOpenQueryW,
                    [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)],
                    ctypes.c_uint32,
                ),
                (
                    pdh.PdhAddEnglishCounterW,
                    [
                        ctypes.c_void_p,
                        ctypes.c_wchar_p,
                        ctypes.c_size_t,
                        ctypes.POINTER(ctypes.c_void_p),
                    ],
                    ctypes.c_uint32,
                ),
                (pdh.PdhCollectQueryData, [ctypes.c_void_p], ctypes.c_uint32),
                (
                    pdh.PdhGetFormattedCounterValue,
                    [
                        ctypes.c_void_p,
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                        ctypes.POINTER(_PdhCounterValue),
                    ],
                    ctypes.c_uint32,
                ),
                (pdh.PdhCloseQuery, [ctypes.c_void_p], ctypes.c_uint32),
            )
        except (AttributeError, OSError):
            return False
        for fn, argtypes, restype in declarations:
            try:
                fn.argtypes = argtypes
                fn.restype = restype
            except AttributeError:
                pass
        query = ctypes.c_void_p()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0 or not query.value:
            return False
        counters = []
        for path in self._paths:
            counter = ctypes.c_void_p()
            if (
                pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) != 0
                or not counter.value
            ):
                pdh.PdhCloseQuery(query)
                return False
            counters.append(counter)
        if pdh.PdhCollectQueryData(query) != 0:
            pdh.PdhCloseQuery(query)
            return False
        self._pdh, self._query, self._counters = pdh, query, counters
        return True

    def sample(self) -> dict:
        if self._pdh is None and not self._open():
            return {}
        pdh, query = self._pdh, self._query
        try:
            if pdh.PdhCollectQueryData(query) != 0:
                return {}
            data = {}
            for name, counter in zip(("disk_read", "disk_write"), self._counters):
                value = _PdhCounterValue()
                status = pdh.PdhGetFormattedCounterValue(
                    counter, PDH_FMT_DOUBLE, None, ctypes.byref(value)
                )
                if status != 0 or value.CStatus not in (0, 1):
                    continue
                rate = throughput_mib(value.doubleValue)
                if rate is not None:
                    data[name] = rate
            return data
        except Exception:  # noqa: BLE001 - failed readings stay blank
            self.close()
            return {}

    def close(self) -> None:
        pdh, query = self._pdh, self._query
        self._pdh = self._query = None
        self._counters = []
        if pdh is not None and query is not None:
            try:
                pdh.PdhCloseQuery(query)
            except (OSError, AttributeError, ctypes.ArgumentError):
                pass


class WindowsSensors:
    def __init__(
        self,
        machine,
        work=None,
        *,
        interval: float = SAMPLE_SECONDS,
        history: int = HISTORY_SAMPLES,
        start: bool = True,
    ):
        self._name = machine.gpu
        self._cpu = machine.cpu
        self._nvidia = bool(machine.architecture)
        self._gpu_id = getattr(machine, "gpu_bus_id", "") or "0"
        self._work = Path(work) if work is not None else Path.cwd()
        self._interval = float(interval)
        self._history = deque(maxlen=history)
        self._pdh = _PdhReader(pdh_counters(self._work))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="hardware sampler", daemon=True)
        self._previous = None
        if start:
            self._thread.start()

    def _sample(self):
        data = {"at": int(time.time())}
        unavailable = False
        kernel32 = None
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            try:
                kernel32 = windll.kernel32
            except (AttributeError, OSError):
                kernel32 = None
        if kernel32 is not None:
            try:
                memory = _Memory()
                memory.length = ctypes.sizeof(memory)
                if kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                    data.update(
                        ram_total=memory.total >> 20,
                        ram_available=memory.available >> 20,
                        commit_free=memory.commit_free >> 20,
                    )
                else:
                    unavailable = True
                idle, os_time, user = (ctypes.c_uint64() for _ in range(3))
                if kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(os_time), ctypes.byref(user)
                ):
                    current = (idle.value, os_time.value + user.value)
                    if self._previous:
                        elapsed = current[1] - self._previous[1]
                        if elapsed > 0:
                            data["cpu_pct"] = round(
                                100 * (1 - (current[0] - self._previous[0]) / elapsed), 1
                            )
                    self._previous = current
                else:
                    unavailable = True
            except Exception:  # noqa: BLE001 - failed readings stay blank
                unavailable = True
        else:
            unavailable = True
        disk = disk_capacity(self._work)
        if disk:
            data.update(disk)
        else:
            unavailable = True
        io = self._pdh.sample()
        if io:
            data.update(io)
        else:
            unavailable = True
        if self._nvidia:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        self._gpu_id,
                        "--format=csv,noheader,nounits",
                        "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
                    ],
                    encoding="ascii",
                    errors="replace",
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                parsed = gpu_sample(out.strip())
                valid = {key: value for key, value in parsed.items() if value is not None}
                if valid:
                    data.update(valid)
                if not parsed or len(valid) != len(parsed):
                    unavailable = True
            except (OSError, subprocess.SubprocessError, ValueError):
                unavailable = True
        if unavailable:
            data["unavailable"] = True
        return data

    def _run(self):
        while not self._stop.is_set():
            try:
                data = self._sample()
            except Exception:  # noqa: BLE001 - keep sampling blank rather than dying
                data = {"at": int(time.time()), "unavailable": True}
            with self._lock:
                self._history.append(data)
            self._stop.wait(self._interval)

    def snapshot(self):
        with self._lock:
            return {"gpu": self._name, "cpu": self._cpu, "samples": list(self._history)}

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=4)
        self._pdh.close()
