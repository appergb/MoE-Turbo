from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

import pytest

from monitoring.health.meters import Meters
from serving.generation.ports import (
    Answer,
    Completion,
    Delta,
    Encoded,
    Generation,
    Projection,
)
from serving.generation.turn import Cancelled, LocalModel, Request


class FakeMedia:
    @contextmanager
    def project(self, messages, cancel):
        yield Projection(messages)

    def close(self):
        pass


class FakeDecoder:
    reasoning_tokens = 1

    def __init__(self, script):
        self.script = list(script)

    def push(self, token):
        action = self.script.pop(0)
        if callable(action):
            action()
            return []
        return action

    def finish(self, reason):
        return []


class FakeCodec:
    def __init__(self, script):
        self.script = script

    def encode_chat(self, projection, tools, effort, preserve):
        return Encoded([1, 2, 3], 0, None)

    def decoder(self, thinking, tools):
        return FakeDecoder(self.script)


class FakeExecutor:
    capacity = 32768

    def __init__(self, tokens, stats, slots=1):
        self.tokens = list(tokens)
        self.stats = stats
        self.slots = slots

    def run(self, request: Generation):
        for token in self.tokens:
            if request.cancel.is_set():
                return
            yield token
        yield self.stats

    def close(self):
        pass


def stats(**overrides):
    values = {
        "finish": "stop",
        "prompt_tokens": 3,
        "output_tokens": 3,
        "reused": 1,
        "read": 2,
        "prefill_ms": 4.0,
        "decode_ms": 30.0,
        "accepted": 1,
        "offered": 2,
        "expert_hits": 3,
        "expert_requests": 4,
    }
    values.update(overrides)
    return Completion(**values)


def make_model(script, tokens=(10, 11, 12), completion=None, slots=1):
    completion = completion or stats()
    executor = FakeExecutor(tokens, completion, slots)
    model = LocalModel(
        "test-model",
        FakeCodec(script),
        executor,
        FakeMedia(),
        Meters(),
    )
    return model, executor


def test_per_token_updates_body_latency_and_end_reconciliation():
    script = [
        [Delta("reasoning", "thinking")],
        lambda: (time.sleep(0.02), [Delta("content", "hello")])[1],
        [Delta("content", " world")],
    ]
    model, _ = make_model(
        script,
        completion=stats(output_tokens=3, read=2),
    )
    secret = "TOP-SECRET-PROMPT-CONTENT"
    request = Request(messages=[{"role": "user", "content": secret}], effort="high")
    cancel = threading.Event()
    with model.prepare(request, cancel) as turn:
        assert model.measurements.snapshot()["queued"] == 1
        stream = model.generate(turn)
        first = next(stream)
        assert isinstance(first, Delta) and first.kind == "reasoning"
        live = model.measurements.snapshot()
        assert live["active"] == 1
        assert live["queued"] == 0
        assert live["tokens"] == 1
        assert live["read"] == 3  # provisional prompt tokens
        assert sum(row[1] for row in live["series"]) == 3
        assert sum(row[2] for row in live["series"]) == 1
        rest = list(stream)
        assert any(isinstance(item, Delta) and item.kind == "content" for item in rest)
        assert isinstance(rest[-1], Answer)
    snap = model.measurements.snapshot()
    assert snap["active"] == 0
    assert snap["queued"] == 0
    assert snap["completed"] == 1
    assert snap["read"] == 2
    assert snap["tokens"] == 3
    assert snap["reused"] == 1
    assert sum(row[1] for row in snap["series"]) == 2
    assert sum(row[2] for row in snap["series"]) == 3
    sample = snap["samples"][-1]
    assert sample["input"] == 3
    assert sample["output"] == 3
    assert sample["reused"] == 1
    assert sample["prefill"] == 500.0
    assert sample["decode"] == 100.0
    assert sample["prefix"] == 33.33
    assert sample["draft"] == 50.0
    assert sample["experts"] == 75.0
    assert sample["ttft_ms"] is not None and sample["ttft_ms"] >= 0
    assert sample["body_ms"] is not None
    assert sample["body_ms"] >= sample["ttft_ms"]
    assert sample["body_ms"] >= 10.0
    assert sample["queue_ms"] >= 0.0
    assert sample["total_ms"] == round(sample["queue_ms"] + sample["infer_ms"], 2)
    assert snap["last"]["finish"] == "stop"
    serialized = json.dumps(snap, ensure_ascii=False)
    assert secret not in serialized
    assert "thinking" not in serialized
    assert "hello" not in serialized


def test_end_reconciliation_adds_missing_stats_tokens_without_double_count():
    model, _ = make_model(
        [[Delta("content", "a")]],
        tokens=(10,),
        completion=stats(prompt_tokens=5, output_tokens=3, reused=0, read=5),
    )
    request = Request(messages=[{"role": "user", "content": "x"}], effort="off")
    cancel = threading.Event()
    with model.prepare(request, cancel) as turn:
        items = list(model.generate(turn))
    assert items[-1].stats.output_tokens == 3
    snap = model.measurements.snapshot()
    assert snap["tokens"] == 3
    assert snap["read"] == 5
    assert sum(row[1] for row in snap["series"]) == 5
    assert sum(row[2] for row in snap["series"]) == 3


def test_cancelled_stream_clears_provisional_and_counts_cancellation():
    model, _ = make_model(
        [[Delta("content", "a")], [Delta("content", "b")]],
        tokens=(10, 11),
        completion=stats(output_tokens=2),
    )
    request = Request(messages=[{"role": "user", "content": "x"}], effort="off")
    cancel = threading.Event()
    with model.prepare(request, cancel) as turn:
        stream = model.generate(turn)
        first = next(stream)
        assert isinstance(first, Delta)
        assert model.measurements.snapshot()["tokens"] == 1
        cancel.set()
        with pytest.raises(Cancelled):
            next(stream)
    snap = model.measurements.snapshot()
    assert snap["active"] == 0
    assert snap["completed"] == 0
    assert snap["cancelled"] == 1
    assert snap["tokens"] == 0
    assert snap["read"] == 0
    assert all(row[1] == 0 and row[2] == 0 for row in snap["series"])


def test_legacy_measurements_begin_end_contract_remains_supported():
    class Legacy:
        def __init__(self):
            self.calls = []

        def begin(self):
            self.calls.append(("begin",))

        def end(self, seconds, first, stats, cancelled):
            self.calls.append(("end", seconds, first, stats, cancelled))

    legacy = Legacy()
    executor = FakeExecutor([10], stats(prompt_tokens=3, output_tokens=1, read=2), slots=1)
    model = LocalModel(
        "test-model", FakeCodec([[Delta("content", "ok")]]), executor, FakeMedia(), legacy
    )
    request = Request(messages=[{"role": "user", "content": "x"}], effort="off")
    with model.prepare(request, threading.Event()) as turn:
        list(model.generate(turn))
    assert legacy.calls[0] == ("begin",)
    assert legacy.calls[1][0] == "end"
    assert legacy.calls[1][1] >= 0
    assert legacy.calls[1][2] is not None
    assert legacy.calls[1][3].output_tokens == 1
    assert legacy.calls[1][4] is False


def test_queue_wait_and_pending_are_reported_under_contention():
    started = threading.Event()
    completion = stats(output_tokens=2, prompt_tokens=3, read=2)
    executor = FakeExecutor([10, 11], completion, slots=1)
    # Codec script is configured per request through a stateful decoder factory.
    turns = iter(
        [
            [[Delta("content", "a")], [Delta("content", "b")]],
            [[Delta("content", "c")], [Delta("content", "d")]],
        ]
    )

    class ScriptCodec(FakeCodec):
        def decoder(self, thinking, tools):
            return FakeDecoder(next(turns))

    model = LocalModel("test-model", ScriptCodec([]), executor, FakeMedia(), Meters())
    request = Request(messages=[{"role": "user", "content": "x"}], effort="off")
    cancel1 = threading.Event()
    result = {}

    def second_request():
        cancel2 = threading.Event()
        with model.prepare(request, cancel2) as turn2:
            started.set()
            result["items"] = list(model.generate(turn2))

    with model.prepare(request, cancel1) as turn1:
        stream = model.generate(turn1)
        assert isinstance(next(stream), Delta)
        thread = threading.Thread(target=second_request)
        thread.start()
        assert started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            snap = model.measurements.snapshot()
            if snap["active"] == 1 and snap["queued"] == 1:
                break
            time.sleep(0.005)
        else:
            pytest.fail("second request never appeared as queued")
        assert snap["queued"] == 1
        assert snap["active"] == 1
        time.sleep(0.02)
        result["first"] = list(stream)
        thread.join(timeout=3)
        assert not thread.is_alive()
    snap = model.measurements.snapshot()
    assert snap["completed"] == 2
    assert snap["active"] == 0
    assert snap["queued"] == 0
    queued_sample = snap["samples"][-1]
    assert queued_sample["queue_ms"] > 0
    assert queued_sample["total_ms"] == pytest.approx(
        queued_sample["queue_ms"] + queued_sample["infer_ms"], abs=0.02
    )
