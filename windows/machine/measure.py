"""Capture non-identifying operating conditions outside the timed model call."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path

from inference.placement.plan import Machine
from windows.machine.cache import publish, unique_fields
from windows.machine.transfer import (
    TransferCalibration,
    default_cache_path,
    load_cached_calibration,
    physical_vram_bandwidth_gb_s,
)


def _query(*args: str) -> str:
    return subprocess.check_output(
        args, timeout=12, stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace"
    ).strip()


def _knee(rates: dict, logical_cores: int) -> int:
    if not isinstance(rates, dict) or not rates:
        raise ValueError("Missing memory bandwidth curve")
    for label, value in rates.items():
        if (
            not label.isascii()
            or not label.isdecimal()
            or label.startswith("0")
            or int(label) > logical_cores
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Invalid thread count or bandwidth sample")
    best = max(rates.values())
    return min(int(k) for k, v in rates.items() if v >= best * 0.96)


def save_bandwidth(root: Path, data: dict) -> None:
    publish(root / ".runtime/calibration.json", json.dumps(data, allow_nan=False))


def bandwidth_exe(root: Path) -> Path:
    return root / "build/contracts/machine_bandwidth.exe"


def calibrate(root: Path, host: Machine, *, persist: bool = True) -> dict:
    exe = bandwidth_exe(root)
    if not exe.is_file():
        raise FileNotFoundError("Build the machine_bandwidth target before calibration")
    result = json.loads(_query(str(exe)), object_pairs_hook=unique_fields)
    flags = ("avx2", "vnni", "avx512", "avx512vnni")
    if not isinstance(result, dict) or any(
        type(result.get(k)) is not int or result[k] not in (0, 1) for k in flags
    ):
        raise ValueError("Invalid CPU feature flags")
    rates = result.get("read_gb_s")
    knee = _knee(rates, host.logical_cores)
    data = {
        "cpu": host.cpu,
        "ram_mib": host.ram_mib,
        "transfer_rate": host.memory_mt_s,
        "read_gb_s": {int(label): float(value) for label, value in rates.items()},
        "threads": knee,
        "isa": [k for k in flags if result[k]],
    }
    if persist:
        save_bandwidth(root, data)
    return data


def cached_bandwidth(root: Path, host: Machine) -> dict | None:
    try:
        data = json.loads(
            (root / ".runtime/calibration.json").read_text("utf-8-sig"),
            object_pairs_hook=unique_fields,
        )
        if (data["cpu"], data["ram_mib"], data["transfer_rate"]) != (
            host.cpu,
            host.ram_mib,
            host.memory_mt_s,
        ):
            return None
        threads, rates, isa = data["threads"], data["read_gb_s"], data["isa"]
        if (
            type(threads) is not int
            or threads != _knee(rates, host.logical_cores)
            or not isinstance(isa, list)
            or any(not isinstance(item, str) for item in isa)
        ):
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


def calibrated(root: Path, host: Machine) -> Machine:
    from dataclasses import replace

    data = cached_bandwidth(root, host)
    if data is None:
        return host
    return replace(
        host,
        bandwidth_gbs=max(data["read_gb_s"].values()),
        bandwidth_threads=data["threads"],
        isa=tuple(data["isa"]),
    )


def transfer_summary(sample: TransferCalibration) -> dict:
    if sample.synthetic or not sample.all_verified:
        raise ValueError("Unverified device calibration")
    info = {}
    for item in sample.paths:
        if not item.usable or item.family == "vram_d2d":
            continue
        if item.name.endswith("_2mib") and item.payload_bytes == 2 << 20:
            info[item.name + "_p50_us"] = item.latency_us.p50_us
            info[item.name + "_p95_us"] = item.latency_us.p95_us
        elif item.name.endswith("_sustained"):
            info[item.family + "_gb_s"] = item.payload_gb_s
    vram = physical_vram_bandwidth_gb_s(sample)
    if vram is not None:
        info["vram_d2d_gb_s"] = vram
    return info


def environment(host: Machine, root: Path) -> dict:
    info = {}
    if host.bandwidth_gbs:
        info["ram_bandwidth_gb_s"] = host.bandwidth_gbs
    if host.architecture:
        bus = getattr(host, "gpu_bus_id", "")
        selector = ("-i", bus) if bus else ()
        measured = load_cached_calibration(default_cache_path(root), host)
        if measured is not None:
            info["transfer"] = transfer_summary(measured)
        try:
            gpu = _query(
                "nvidia-smi",
                "--query-gpu=power.max_limit,power.default_limit,temperature.gpu,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.used",
                "--format=csv,noheader,nounits",
                *selector,
            )
            maximum, default, temp, gen, ceiling, width, max_width, used = next(
                csv.reader(gpu.splitlines(), skipinitialspace=True)
            )
            for value, field in [
                (maximum, "gpu_max_power_limit_w"),
                (default, "gpu_default_power_limit_w"),
                (temp, "gpu_temp_c"),
                (used, "desktop_vram_mib"),
            ]:
                if value.replace(".", "", 1).isdigit():
                    info[field] = float(value)
            if all(v.isdigit() for v in (gen, ceiling, width, max_width)):
                info["pcie_link"] = {
                    "idle_gen": int(gen),
                    "max_gen": int(ceiling),
                    "idle_width": int(width),
                    "max_width": int(max_width),
                }
        except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
            pass
        # Older drivers can reject this field. Keep the other observations
        # even if the current enforced ceiling is unavailable.
        try:
            limit = _query(
                "nvidia-smi",
                "--query-gpu=enforced.power.limit",
                "--format=csv,noheader,nounits",
                *selector,
            ).splitlines()
            if len(limit) == 1 and limit[0].replace(".", "", 1).isdigit():
                watts = float(limit[0])
                if 0 < watts < float("inf"):
                    info["gpu_tgp_w"] = watts
                    info["gpu_tgp_source"] = "nvidia-smi.enforced.power.limit@preload"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        name = _query("powercfg", "/getactivescheme")
        if name:
            info["power_plan"] = name.partition(":")[2].strip().partition(" ")[0]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        if len(root.drive) == 2 and root.drive[0].isalpha():
            disk = json.loads(
                _query(
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                    f"Get-Partition -DriveLetter {root.drive[0]} | Get-Disk | "
                    "Select-Object FriendlyName,@{N='Bus';E={[string]$_.BusType}}| ConvertTo-Json -Compress",
                )
            )
            info["storage_bus"] = disk["Bus"]
            info["nvme_model" if disk["Bus"].lower() == "nvme" else "disk_model"] = disk[
                "FriendlyName"
            ]
    except (OSError, TypeError, KeyError, ValueError, subprocess.SubprocessError):
        pass
    return info
