"""Identify CUDA logical device zero without assuming nvidia-smi enumeration order."""

from __future__ import annotations

import csv
import os
import re


def pci_bus(value: str) -> str:
    """NVML prints an eight-digit domain, CUDA normally prints four digits."""
    if not re.fullmatch(
        r"(?:[0-9a-f]{4}){1,2}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", value, re.IGNORECASE
    ):
        return ""
    return value.upper().zfill(16)


def _cuda_bus() -> str:
    import ctypes

    # Load only the installed Windows driver from System32.
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    if (
        driver.cuInit(0)
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetPCIBusId(bus, len(bus), device.value)
    ):
        raise OSError("Cannot identify CUDA logical device zero")
    return pci_bus(bus.value.decode("ascii"))


def select_adapter(output: str):
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not rows or mask in ("", "-1"):
        raise ValueError("No visible CUDA device")
    bus = pci_bus(rows[0][-1]) if len(rows) == 1 and mask is None and rows[0] else _cuda_bus()
    selected = [row for row in rows if len(row) == 6 and pci_bus(row[-1]) == bus]
    if not bus or len(selected) != 1:
        raise ValueError("No unique match for CUDA logical device zero")
    name, total, free, driver, sm, _ = selected[0]
    total_mib, free_mib = int(total), int(free)
    if not 0 <= free_mib <= total_mib or total_mib == 0:
        raise ValueError("Invalid adapter memory capacity")
    return name, total_mib, free_mib, driver, sm, bus
