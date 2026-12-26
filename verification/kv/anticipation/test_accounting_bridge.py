"""Regression check ensuring anticipation logs remain 100% compatible with traffic.py."""

from __future__ import annotations

import pytest

from verification.kv.spill.traffic import summarize


def test_kv_anticipate_line_does_not_break_traffic_summarizer() -> None:
    lines = [
        "moe-turbo: kv_read rows=8192 batch=1024 context=65536",
        "moe-turbo: kv_ahead exact=3415220 forecast=0 used_next=3415220 misses=54898274",
        (
            "moe-turbo: kv_layers requested=60 issued=60 ready=54 joined=0 wasted=6 "
            "fallback=0 peak=201326592 reads=231 bytes=3875536896 pipelined=165"
        ),
        (
            "moe-turbo: kv_cold sealed=66 restored=0 reads=8200 demanded=23413 "
            "hints=19500 used=18900 ready=18400 joined=13265 io_bytes=176128000 "
            "reused=2548 hint_reads=7400 overlapped=15000 block_bytes=8192 "
            "peak_live=553648128 staging=8426768"
        ),
        (
            "moe-turbo: kv_anticipate demanded=23413 reuse=2548 ready=18400 late_join=500 "
            "on_demand=1965 issued=19500 wasted_evict=400 wasted_inval=150 cancelled=50 "
            "io_ops=8200 io_bytes=176128000 gap_bytes=1228800 coalesced=13265 "
            "staging_peak=12582912 inflight_peak=48 hot_prot_hits=2100 hot_prot_saved=900 "
            "gate_throttles=0 exact_sub_ready=12000 exact_qkv_ready=5000 "
            "temporal_ready=900 spatial_ready=350 gap_ready=150"
        ),
    ]
    report = summarize(lines)
    cold = report["kv_cold"][0]
    assert cold["demanded"] == 23413
    assert cold["ready"] == 18400
    assert cold["late_hint_joins"] == 500
    assert cold["on_demand_blocks"] == 1965
    assert cold["ready_fraction_of_all_demand"] == pytest.approx(18400 / 23413)
    assert cold["ready_fraction_of_non_reused_demand"] == pytest.approx(18400 / (23413 - 2548))
    submitted = " qkv_submitted=5555 qkv_budget_skips=800"
    enriched = summarize([*lines[:-1], lines[-1] + submitted])
    assert enriched["kv_anticipate"][0]["qkv_budget_skips"] == 800
    for invalid in (" qkv_submitted=5000", " qkv_submitted=4000 qkv_budget_skips=800"):
        with pytest.raises(ValueError):
            summarize([*lines[:-1], lines[-1] + invalid])


def test_issued_is_never_accepted_as_ready_exceeding_used() -> None:
    bad = [
        (
            "moe-turbo: kv_cold sealed=66 restored=0 reads=100 demanded=100 "
            "hints=90 used=20 ready=90 joined=70 io_bytes=1392640 "
            "reused=0 hint_reads=90 overlapped=0 block_bytes=8192 "
            "peak_live=553648128 staging=8425744"
        )
    ]
    with pytest.raises(ValueError, match="Inconsistent cold KV accounting"):
        summarize(bad)


def test_ready_and_pending_are_distinct_even_when_one_disk_read_serves_two_destinations():
    cold = (
        "moe-turbo: kv_cold sealed=1 restored=0 reads=2 demanded=4 hints=2 used=2 ready=1 "
        "joined=1 io_bytes=24576 reused=0 hint_reads=1 overlapped=0 block_bytes=8192 "
        "peak_live=16777216 staging=4096 shared=1"
    )
    details = (
        "moe-turbo: kv_anticipate demanded=4 reuse=0 ready=1 late_join=1 on_demand=2 issued=2 "
        "wasted_evict=0 wasted_inval=0 cancelled=0 io_ops=2 io_bytes=24576 gap_bytes=0 "
        "coalesced=1 staging_peak=32768 inflight_peak=2 hot_prot_hits=0 hot_prot_saved=0 "
        "gate_throttles=0 exact_sub_ready=1 exact_qkv_ready=0 temporal_ready=0 spatial_ready=0 "
        "gap_ready=0 shared=1"
    )
    report = summarize([cold, details])
    summary = report["kv_anticipate"][0]
    assert summary["ready_fraction_of_all_demand"] == 0.25
    assert summary["ready_fraction_of_hints"] == 0.5
    assert summary["unresolved"] == 0
    pages = "moe-turbo: kv_pages recycled=1 hits=1 allocs=1 peak=8192"
    assert summarize([cold, details, pages])["kv_pages"][0]["hits"] == 1
    for broken in ("recycled=3", "hits=0", "peak=8392704", "peak=4097", "peak=0"):
        key = broken.split("=")[0]
        malformed = " ".join(broken if x.startswith(key + "=") else x for x in pages.split())
        with pytest.raises(ValueError, match="page accounting"):
            summarize([cold, details, malformed])
    with pytest.raises(ValueError, match="page accounting"):
        summarize([cold, details, pages.replace("hits=1 allocs=1", "hits=2 allocs=0")])
    with pytest.raises(ValueError, match="integrity"):
        summarize([cold, details, "moe-turbo: kv_integrity failures=1"])
    with pytest.raises(ValueError, match="corresponding"):
        summarize([cold, pages])
    for before, after in (
        ("shared=1", "shared=2"),
        ("cancelled=0", "cancelled=1"),
        ("gap_ready=0", "gap_ready=1"),
        ("io_bytes=24576", "io_bytes=4096"),
    ):
        with pytest.raises(ValueError):
            summarize([cold, details.replace(before, after)])
    with pytest.raises(ValueError, match="corresponding"):
        summarize([details])
    with pytest.raises(ValueError, match="corresponding"):
        summarize([cold, details, details])


def test_projection_claims_are_timed_separately_from_ready_hits():
    from verification.kv.spill.traffic import summarize

    preceding = "moe-turbo: kv_ahead exact=1 forecast=0 used_next=1 misses=1"
    row = "moe-turbo: kv_claim calls=13 projected=8 copied=345 wait_us=123 gather_us=789"
    assert summarize([preceding, row])["kv_claim"][0]["projected"] == 8
    extra = " early_calls=5 probe_us=150 submit_us=300"
    timed = summarize([preceding, row + extra])["kv_claim"][0]
    assert timed["early_calls"] == 5 and timed["probe_us"] == 150 and timed["submit_us"] == 300
    with pytest.raises(ValueError, match="Incomplete"):
        summarize([preceding, row + " early_calls=5"])
    with pytest.raises(ValueError, match="projection count"):
        summarize([preceding, row.replace("projected=8", "projected=14")])
