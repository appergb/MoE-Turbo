"""Physical processor groups, cache domains and efficiency classes reported by Windows."""

from __future__ import annotations

import ctypes as c
import struct
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class CpuLayout:
    efficiency: tuple[tuple[int, int], ...] = ()
    last_level_caches: int = 0
    numa_nodes: int = 0
    usable_processors: int = 0


def decode_sets(buffer: bytes) -> CpuLayout:
    offset = 0
    cores = {}
    caches = set()
    nodes = set()
    usable = 0
    while offset < len(buffer):
        if len(buffer) - offset < 8:
            raise ValueError("Truncated processor record")
        size, kind = struct.unpack_from("<II", buffer, offset)
        if size < 8 or size > len(buffer) - offset:
            raise ValueError("Invalid processor record size")
        if kind == 0:
            if size < 20:
                raise ValueError("Missing CPU set flags")
            group, _, core, cache, numa, efficiency, flags = struct.unpack_from(
                "<H6B", buffer, offset + 12
            )
            if not flags & 2 or flags & 4:
                usable += 1
                cores[group, core] = max(efficiency, cores.get((group, core), 0))
                caches.add((group, cache))
                nodes.add((group, numa))
        offset += size
    return CpuLayout(
        tuple(sorted(Counter(cores.values()).items())), len(caches), len(nodes), usable
    )


def cpu_sets() -> CpuLayout:
    try:
        query = c.WinDLL("kernel32", use_last_error=True).GetSystemCpuSetInformation
        query.argtypes = (c.c_void_p, c.c_uint32, c.POINTER(c.c_uint32), c.c_void_p, c.c_uint32)
        query.restype = c.c_int
        used = c.c_uint32()
        query(None, 0, c.byref(used), None, 0)
        for _ in range(3):
            if not 0 < used.value <= 16 * 1024 * 1024:
                break
            data = c.create_string_buffer(used.value)
            if query(data, len(data), c.byref(used), None, 0):
                return decode_sets(data.raw[: used.value])
            if used.value <= len(data):
                break
    except (AttributeError, OSError, ValueError):
        pass
    return CpuLayout()
