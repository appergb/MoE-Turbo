from __future__ import annotations

import json
import subprocess
import sys

from inference.placement.plan import Machine
from windows.machine.adapter import select_adapter
from windows.machine.topology import cpu_sets


def _query(*args: str) -> str:
    return subprocess.check_output(args, encoding="utf-8", errors="replace", timeout=30).strip()


def probe() -> Machine:
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("The inference host requires Windows x64")
    device = json.loads(
        _query(
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
            "$os=Get-CimInstance Win32_OperatingSystem;$cpu=@(Get-CimInstance Win32_Processor);"
            "$g=@(Get-CimInstance Win32_VideoController);"
            "$m=@(Get-CimInstance Win32_PhysicalMemory -ErrorAction SilentlyContinue);"
            "@{system=$os.Caption+' '+$os.BuildNumber; cpu=$cpu[0].Name;"
            "cores=($cpu.NumberOfCores|Measure-Object -Sum).Sum;"
            "threads=($cpu.NumberOfLogicalProcessors|Measure-Object -Sum).Sum;"
            "ram=[int]($os.TotalVisibleMemorySize/1024);available=[int]($os.FreePhysicalMemory/1024);"
            "ram_types=@($m.SMBIOSMemoryType);rate=($m.ConfiguredClockSpeed|Measure-Object -Minimum).Minimum;"
            "adapters=@($g.Name)}|ConvertTo-Json -Compress",
        )
    )
    try:
        gpu = _query(
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,pci.bus_id",
            "--format=csv,noheader,nounits",
        )
        name, total, free, driver, sm, bus = select_adapter(gpu)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        name = ", ".join(device["adapters"])
        total, free, driver, sm, bus = 0, 0, "", "", ""
    layout = cpu_sets()
    return Machine(
        device["system"],
        name,
        total,
        free,
        device["ram"],
        device["available"],
        int(device["cores"]),
        int(device["threads"]),
        driver,
        sm,
        device["cpu"],
        layout.efficiency,
        layout.last_level_caches,
        layout.numa_nodes,
        tuple(sorted({int(x) for x in device["ram_types"] if x})),
        int(device["rate"] or 0),
        len(device["ram_types"]),
        gpu_bus_id=bus,
    )
