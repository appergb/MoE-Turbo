"""Keep the system awake for one foreground measurement, without changing the power plan."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from warnings import warn

CONTINUOUS = 0x80000000
SYSTEM_REQUIRED = 0x00000001


@contextmanager
def measurement(set_state: Callable[[int], int] | None) -> Iterator[None]:
    if set_state is None:
        yield
        return
    previous = set_state(CONTINUOUS | SYSTEM_REQUIRED)
    if not previous:
        warn("Windows declined the idle sleep request for this measurement", RuntimeWarning)
    try:
        yield
    finally:
        if previous and not set_state(previous | CONTINUOUS):
            warn("Windows could not restore the thread execution state", RuntimeWarning)


def execution_state() -> Callable[[int], int] | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes.wintypes import DWORD

    change = ctypes.WinDLL("kernel32").SetThreadExecutionState
    change.argtypes = [DWORD]
    change.restype = DWORD
    return change
