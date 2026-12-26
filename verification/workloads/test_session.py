from threading import Barrier
from types import SimpleNamespace

import pytest

from inference.execute.polystrata import completion
from serving.generation.ports import Completion
from verification.workloads.run import summarize, timed
from verification.workloads.session import run_suite


class Encoder:
    def render(self, messages, tools, effort):
        return list(messages[0]["content"].encode())


class Engine:
    def __init__(self, slots=1):
        self.slots = slots
        self.capacity = 4096
        self.meeting = Barrier(slots)
        self.ids = []

    def run(self, req):
        self.ids.append(req.request_id)
        self.meeting.wait(timeout=1)
        yield 20
        yield 21
        repeat = req.request_id.startswith("replay-")
        n = len(req.ids)
        yield Completion("length", n, 2, n - 1 if repeat else 0, 1 if repeat else n, 10, 5)

    def drain_trace(self):
        return []


def options(**kw):
    values = {
        "repeat": 2,
        "warmup": 1,
        "replay": False,
        "tasks": ["code"],
        "lengths": [0],
        "effort": "off",
        "limit": 2,
        "seed": 42,
        "save_ids": True,
        "show": 0,
    }
    return SimpleNamespace(**(values | kw))


def test_replays_match_only_measured_inputs_and_are_never_counted_twice():
    records = []
    runs = run_suite(Engine(), Encoder(), options(replay=True), records.append, True)
    assert [r["phase"] for r in runs] == ["warmup", "measured", "replay", "measured", "replay"]
    assert runs[1]["input_sha256"] == runs[2]["input_sha256"] != runs[3]["input_sha256"]
    assert runs[2]["reused"] + 1 == runs[2]["input"]
    assert sum(r["phase"] == "trace" for r in records) == 5
    stats = summarize(runs)
    assert stats["runs"] == 2 and stats["unexpected_reuse"] == 0
    assert stats["decode_tps"] == {"n": 2, "mean": 400, "total_tokens_per_s": 400}
    assert runs[1]["decode_steps_tps"] == 200


def test_overlapping_requests_have_different_inputs_and_per_request_records():
    engine = Engine(2)
    runs = run_suite(engine, Encoder(), options(repeat=1, warmup=0), lambda _: None, False)
    left, right = runs
    assert left["concurrent_group"] == right["concurrent_group"]
    assert left["slot"] != right["slot"] and left["input_sha256"] != right["input_sha256"]
    assert max(left["wall_start_ms"], right["wall_start_ms"]) < min(
        left["wall_end_ms"], right["wall_end_ms"]
    )
    assert sorted(engine.ids) == ["measured-1", "measured-2"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"generated": None},
        {"generated": 1},
        {"prompt_tokens": 9},
        {"prompt_tokens": 10.0},
        {"decode_ms": None},
        {"prompt_ms": True},
        {"prompt_ms": float("inf")},
        {"prompt_read": None},
        {"prompt_read": 10.5},
        {"prompt_read": 8, "reused": 1},
        {"prompt_read": 10, "reused": 2},
        {"reused": False},
        {"reused": 11},
        {"finish": "nonfinite"},
    ],
)
def test_production_counters_fail_closed_on_inconsistent_or_missing_fields(overrides):
    last = {
        "generated": 2,
        "prompt_tokens": 10,
        "decode_ms": 12.4,
        "prompt_ms": 300,
        "prompt_read": 10,
        "finish": "length",
        "reused": 0,
    }
    assert completion(last, 10, 2).decode_ms == 12.4
    with pytest.raises(RuntimeError):
        completion(last | overrides, 10, 2)


def test_cold_token_accounting_cannot_mask_a_missing_read():
    class Short(Engine):
        def run(self, req):
            yield 10
            yield 11
            yield Completion("length", 3, 2, 0, 2, 50, 10)

    with pytest.raises(RuntimeError, match="Cold input"):
        timed(Short(), [10, 11, 12], 2, {})


def test_replayed_token_accounting_cannot_count_duplicate_rows():
    class DoubleCount(Engine):
        def run(self, req):
            yield 10
            yield 11
            yield Completion("length", 3, 2, 2, 3, 50, 10)

    with pytest.raises(RuntimeError, match="Cached input"):
        timed(DoubleCount(), [10, 11, 12], 2, {})
