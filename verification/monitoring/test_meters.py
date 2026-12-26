from __future__ import annotations

import json
import math

from monitoring.health.meters import HISTORY_SECONDS, Meters
from monitoring.health.trace import EngineTrace, trace_snapshot
from serving.generation.ports import Completion


class FakeClock:
    def __init__(self, mono=0.0, wall=1000.0):
        self.mono = mono
        self.wall = wall

    def now(self):
        return self.mono

    def unix(self):
        return self.wall


def completion(**overrides):
    values = {
        "finish": "stop",
        "prompt_tokens": 10,
        "output_tokens": 2,
        "reused": 2,
        "read": 2,
        "prefill_ms": 4.0,
        "decode_ms": 20.0,
        "accepted": 1,
        "offered": 2,
        "expert_hits": 1,
        "expert_requests": 4,
    }
    values.update(overrides)
    return Completion(**values)


def test_series_updates_per_token_and_reconciles_with_end():
    clock = FakeClock()
    meters = Meters(clock=clock.now, wall=clock.unix)
    meters.wait(0.5)
    observation = meters.begin()
    clock.mono = 1.0
    meters.progress(observation=observation, read=5)
    meters.progress(observation=observation, output=1)
    meters.progress(observation=observation, body=0.05)
    live = meters.snapshot()
    assert live["active"] == 1
    assert live["status"] == "busy"
    assert live["read"] == 5
    assert live["tokens"] == 1
    assert live["series"] == [(1000, 5, 1)]

    clock.wall = 1002.0
    meters.progress(observation=observation, output=1)
    clock.wall = 1003.0
    clock.mono = 1.2
    stats = completion()
    meters.end(1.2, 0.1, stats, False, observation=observation)
    snap = meters.snapshot()
    assert snap["active"] == 0
    assert snap["completed"] == 1
    assert snap["read"] == 2
    assert snap["tokens"] == 2
    assert snap["reused"] == 2
    assert snap["prefix_pct"] == 50.0
    assert sum(row[1] for row in snap["series"]) == 2
    assert sum(row[2] for row in snap["series"]) == 2
    assert snap["series"] == [(1000, 2, 1), (1001, 0, 0), (1002, 0, 1), (1003, 0, 0)]
    sample = snap["samples"][-1]
    assert sample["number"] == 1
    assert sample["input"] == 10
    assert sample["reused"] == 2
    assert sample["output"] == 2
    assert sample["queue_ms"] == 500.0
    assert sample["infer_ms"] == 1200.0
    assert sample["total_ms"] == 1700.0
    assert sample["ttft_ms"] == 100.0
    assert sample["body_ms"] == 50.0
    assert sample["prefill"] == 500.0
    assert sample["decode"] == 100.0
    assert sample["prefix"] == 20.0
    assert sample["draft"] == 50.0
    assert sample["experts"] == 25.0
    assert snap["last"]["finish"] == "stop"

    clock.wall = 1003.0 + HISTORY_SECONDS + 1
    later = meters.snapshot()
    assert later["series"] == []


def test_end_reconciles_both_directions_without_duplicating():
    clock = FakeClock()
    meters = Meters(clock=clock.now, wall=clock.unix)
    observation = meters.begin()
    meters.progress(observation=observation, read=4, output=1)
    meters.end(
        1.0,
        0.2,
        completion(prompt_tokens=8, output_tokens=3, read=3),
        False,
        observation=observation,
    )
    snap = meters.snapshot()
    assert snap["read"] == 3
    assert snap["tokens"] == 3
    assert sum(row[1] for row in snap["series"]) == 3
    assert sum(row[2] for row in snap["series"]) == 3
    assert snap["samples"][-1]["output"] == 3

    observation = meters.begin()
    meters.progress(observation=observation, read=6, output=5)
    meters.end(
        1.0,
        0.2,
        completion(prompt_tokens=8, output_tokens=2, read=1),
        False,
        observation=observation,
    )
    snap = meters.snapshot()
    assert snap["read"] == 4
    assert snap["tokens"] == 5
    assert sum(row[1] for row in snap["series"]) == 4
    assert sum(row[2] for row in snap["series"]) == 5
    assert all(row[1] >= 0 and row[2] >= 0 for row in snap["series"])


def test_cancelled_or_failed_stream_rolls_back_provisional_series():
    clock = FakeClock()
    meters = Meters(clock=clock.now, wall=clock.unix)
    observation = meters.begin()
    meters.progress(observation=observation, read=4, output=2)
    meters.end(0.5, 0.1, None, True, observation=observation)
    snap = meters.snapshot()
    assert snap["cancelled"] == 1
    assert snap["errors"] == 0
    assert snap["read"] == 0
    assert snap["tokens"] == 0
    assert all(row[1] == 0 and row[2] == 0 for row in snap["series"])

    observation = meters.begin()
    meters.progress(observation=observation, read=4, output=2)
    meters.end(0.5, None, None, False, observation=observation)
    snap = meters.snapshot()
    assert snap["errors"] == 1
    assert snap["completed"] == 0
    assert snap["read"] == 0
    assert snap["tokens"] == 0
    assert all(row[1] == 0 and row[2] == 0 for row in snap["series"])


def test_legacy_begin_end_and_queue_state():
    clock = FakeClock()
    meters = Meters(clock=clock.now, wall=clock.unix)
    meters.pending(2)
    snap = meters.snapshot()
    assert snap["queued"] == 2
    assert snap["active"] == 0
    assert snap["status"] == "online"
    observation = meters.begin()
    snap = meters.snapshot()
    assert snap["active"] == 1
    assert snap["queued"] == 1
    assert snap["status"] == "busy"
    meters.end(1.0, 0.25, completion(), False)
    snap = meters.snapshot()
    assert snap["active"] == 0
    assert snap["completed"] == 1
    assert snap["samples"][-1]["queue_ms"] == 0.0
    assert snap["samples"][-1]["infer_ms"] == 1000.0
    assert snap["samples"][-1]["total_ms"] == 1000.0
    assert snap["samples"][-1]["ttft_ms"] == 250.0
    assert snap["samples"][-1]["body_ms"] is None
    assert sum(row[1] for row in snap["series"]) == 2
    assert sum(row[2] for row in snap["series"]) == 2
    assert observation is not None
    meters.pending(0)
    meters.draining(True)
    assert meters.snapshot()["status"] == "draining"
    assert meters.snapshot()["queued"] == 0


def test_engine_trace_allow_list_blocks_strings_and_malformed_values():
    events = [
        {
            "kind": "request_done",
            "ts_ms": 123,
            "gpu_experts": 2,
            "cpu_experts": 3,
            "cpu_ms": 1.5,
            "route_wait_ms": 0.5,
            "stage_wait_ms": 0.25,
            "htod_bytes": 1_048_576,
            "req_id": "secret-request-id-xyz",
            "finish": "private path /home/user/abc",
            "prompt": "do not expose prompt text",
            "account": "secret-account-name",
            "credential": "secret-credential-value",
            "gpu_experts_extra": 99,
        },
        {
            "kind": "decode_window",
            "gpu_experts": True,
            "cpu_experts": "9",
            "cpu_ms": float("nan"),
            "route_wait_ms": float("inf"),
            "stage_wait_ms": 1.0,
            "htod_bytes": None,
            "path": "C:\\secret",
        },
        "raw string",
        {"gpu_experts": 4, "route_wait_ms": 2.0},
    ]
    values = trace_snapshot(events)
    assert values == {
        "gpu_experts": 4,
        "cpu_experts": 3,
        "cpu_ms": 1.5,
        "route_wait_ms": 2.0,
        "stage_wait_ms": 1.0,
        "htod_bytes": 1_048_576,
    }
    assert set(values) == {
        "gpu_experts",
        "cpu_experts",
        "cpu_ms",
        "route_wait_ms",
        "stage_wait_ms",
        "htod_bytes",
    }
    assert json.loads(json.dumps(values)) == values

    clock = FakeClock()
    meters = Meters(
        clock=clock.now,
        wall=clock.unix,
        trace=lambda: events,
    )
    snap = meters.snapshot()
    assert snap["engine"] == values
    blob = json.dumps(snap, ensure_ascii=False)
    for secret in (
        "secret-request-id-xyz",
        "private path /home/user/abc",
        "do not expose prompt text",
        "secret-account-name",
        "secret-credential-value",
    ):
        assert secret not in blob

    def broken():
        raise RuntimeError("sensitive path in error")

    broken_meter = Meters(clock=clock.now, wall=clock.unix, trace=broken)
    assert broken_meter.snapshot()["engine"] == {}
    no_trace = Meters(clock=clock.now, wall=clock.unix)
    assert no_trace.snapshot()["engine"] == {}

    class Source:
        def trace(self):
            return [{"gpu_experts": 7, "req_id": "hidden"}]

    assert EngineTrace(Source()).snapshot() == {"gpu_experts": 7}
    assert EngineTrace(lambda: None).snapshot() == {}
    assert EngineTrace(object()).snapshot() == {}
    attached = Meters(clock=clock.now, wall=clock.unix)
    assert attached.snapshot()["engine"] == {}
    attached.attach_trace(Source())
    assert attached.snapshot()["engine"] == {"gpu_experts": 7}
    attached.attach_trace(None)
    assert attached.snapshot()["engine"] == {}
    assert math.isfinite(values["cpu_ms"])
