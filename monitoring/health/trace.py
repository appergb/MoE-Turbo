"""Allow-list numeric engine trace observations without passing through raw events."""

from __future__ import annotations

import math
from collections.abc import Mapping

# Only timing/counter fields the read-only panel actually displays are exposed.
# Raw TTRACE records also carry request identifiers and free-form labels; those
# must never reach the network snapshot.
TRACE_FIELDS = (
    "gpu_experts",
    "cpu_experts",
    "cpu_ms",
    "route_wait_ms",
    "stage_wait_ms",
    "htod_bytes",
)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return value


def trace_snapshot(events=()) -> dict:
    """Return the latest allow-listed numeric values from a trace event iterable."""
    result = {}
    if events is None:
        return result
    if isinstance(events, Mapping):
        events = (events,)
    try:
        iterator = iter(events)
    except TypeError:
        return result
    for event in iterator:
        if not isinstance(event, Mapping):
            continue
        for field in TRACE_FIELDS:
            if field not in event:
                continue
            value = _number(event[field])
            if value is not None:
                result[field] = value
    return result


class EngineTrace:
    """Safe snapshot adapter for an engine object or a zero-argument trace callable."""

    def __init__(self, source):
        self._source = source

    def snapshot(self) -> dict:
        try:
            source = self._source
            trace = getattr(source, "trace", None)
            if callable(trace):
                events = trace()
            elif callable(source):
                events = source()
            elif isinstance(source, (Mapping, list, tuple)):
                events = source
            else:
                events = ()
            return trace_snapshot(events)
        except Exception:  # noqa: BLE001 - telemetry failures must not affect serving
            return {}

    __call__ = snapshot
