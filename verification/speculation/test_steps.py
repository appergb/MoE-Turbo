import gzip
import json
from pathlib import Path

import pytest

from verification.speculation.steps import summarize

DATA = Path(__file__).parents[1] / "evidence" / "rtx4070-laptop"


def _records(tag="origin"):
    with gzip.open(DATA / f"step14-{tag}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def test_replay_observed_request_without_preheat_or_sampling_the_first_token_twice():
    results = []
    for tag in ("origin", "profile"):
        report = summarize(_records(tag))
        assert report == json.loads((DATA / f"timeline14-{tag}.json").read_text("utf-8"))
        assert report["diagnostic_only"] and report["cpu_gpu_overlap"]
        (request,) = report["requests"]
        assert request["index"] == 4 and request["generated"] == 1024
        assert request["startup_steps"]["steps"] == 10
        total = report["all"]
        assert total["steps"] == 261 and total["rows"] == 1393 and total["tokens"] == 1023
        assert total["cpu_experts"] == 117429 and total["gpu_experts"] == 328331
        for key in ("steps", "tokens", "rows", "cpu_experts", "gpu_experts"):
            assert sum(w[key] for w in report["by_width"].values()) == total[key]
        results.append((request["input_sha256"], request["output_sha256"]))
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "request", "nonfinite", "routes", "replay"]
)
def test_trace_cannot_be_truncated_reused_or_attributed_to_another_request(defect):
    records = _records()
    trace = next(r for r in records if r.get("after_index") == 4)
    events = trace["events"]
    step = next(e for e in events if e["kind"] == "slow_step")
    if defect == "missing":
        events.remove(step)
    elif defect == "duplicate":
        records.append(trace)
    elif defect == "request":
        step["req_id"] = "warmup-1"
    elif defect == "nonfinite":
        step["dur_ms"] = float("nan")
    elif defect == "routes":
        step["cpu_experts"] -= 1
    elif defect == "replay":
        records.append({"phase": "replay"})
    with pytest.raises(ValueError):
        summarize(records)


@pytest.mark.parametrize(
    "kind,key,value",
    [
        ("decode_window", "req_id", "warmup-1"),
        ("decode_window", "total_generated", 1024),
        ("decode_window", "cpu_experts", 0),
        ("request_done", "reused", 16384),
        ("request_done", "prompt_read", 0),
        ("request_done", "finish", "cancelled"),
    ],
)
def test_each_window_and_completion_must_match_the_original_request(kind, key, value):
    records = _records()
    trace = next(r for r in records if r.get("after_index") == 4)
    event = next(e for e in trace["events"] if e["kind"] == kind)
    assert event[key] != value
    event[key] = value
    with pytest.raises(ValueError):
        summarize(records)
