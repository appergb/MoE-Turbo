from dataclasses import replace
from pathlib import Path

from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.domain.models import TraceEvent
from verification.acceptance.evaluate.decode import measured_windows

from .fixtures import make_config, make_ready, make_sample, write_jsonl


def test_only_entire_matched_requests_count(tmp_path: Path):
    path = write_jsonl(
        tmp_path / "test.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(
                phase="measured",
                index=1,
                input_tokens=2048,
                output_tokens=100,
                limit=100,
                prefill_ms=500,
                decode_ms=500,
            ),
        ],
    )
    row = JsonlReportReader().read(path, max_record_bytes=4096).samples[0]
    window = {
        "req_id": "measured-1",
        "tokens": 50,
        "total_generated": 50,
        "steps": 20,
        "cpu_experts": 60,
        "gpu_experts": 70,
        "htod_bytes": 100,
        "dur_ms": 250,
        "draft_ms": 30,
        "verify_ms": 215,
        "commit_ms": 3,
        "host_gap_ms": 2,
        "cpu_ms": 100,
    }
    first = TraceEvent(row.source, 4, "decode_window", window)
    last = replace(first, raw={**window, "total_generated": 100})
    extra = replace(first, raw={**window, "req_id": "warmup-1"})
    report = measured_windows([row], [extra, first, last, replace(first, source="another")])
    assert report["complete"] == 1
    assert report["requests"][0]["committed_tokens_per_round"] == 2.5
    assert report["requests"][0]["ms_per_round"]["cpu_ms"] == 5
    assert report["cold_prefetch"]["route_match_rate"] is None
    assert report["cold_prefetch"]["issued"] == 0
    active = replace(
        first,
        raw={
            **window,
            "runahead_issued": 10,
            "runahead_hit": 8,
            "runahead_waste": 2,
            "runahead_read_bytes": 4096,
            "runahead_trips": 1,
        },
    )
    # Each request also has a cumulative event. Never add it to window deltas.
    noise = [
        replace(active, raw={**active.raw, "req_id": "warmup-1"}),
        replace(active, raw={**active.raw, "req_id": "replay-1"}),
        replace(active, kind="request_done"),
    ]
    cold = measured_windows([row], [active, last, *noise])["cold_prefetch"]
    assert cold == {
        "issued": 10,
        "matched": 8,
        "wasted": 2,
        "route_match_rate": 0.8,
        "hint_bytes": 4096,
        "breaker_trips": 1,
    }
    assert measured_windows([row], [active])["cold_prefetch"]["issued"] == 0
    for bad in (
        [first],
        [last, first],
        [first, first, last],
        [first, replace(last, raw={**last.raw, "cpu_ms": -1})],
    ):
        assert measured_windows([row], bad)["complete"] == 0
