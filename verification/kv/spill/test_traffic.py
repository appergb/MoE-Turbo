import pytest

from .traffic import summarize

_SAMPLE = (
    "moe-turbo: kv_cold sealed=2 restored=0 reads=5 demanded=13 hints=4 used=3 ready=2 "
    "joined=2 io_bytes=57344 reused=7 hint_reads=3 overlapped=2 block_bytes=8192 "
    "peak_live=1234 staging=1024"
)


def test_counts_use_separate_denominators():
    result = summarize(["activity", _SAMPLE + " unrelated=data", _SAMPLE])
    assert "data" not in str(result)
    assert len(result["kv_cold"]) == 2
    row = result["kv_cold"][0]
    assert row["ready_fraction_of_hints"] == 0.5
    assert row["ready_fraction_of_non_reused_demand"] == 2 / 6
    assert row["ready_fraction_of_all_demand"] == 2 / 13
    assert row["late_hint_joins"] == 1 and row["on_demand_blocks"] == 3


def test_no_traffic_does_not_claim_perfect_hits():
    line = " ".join(
        x if "=" not in x or x.startswith("block_bytes=") else x.split("=")[0] + "=0"
        for x in _SAMPLE.split()
    )
    row = summarize([line])["kv_cold"][0]
    assert row["ready_fraction_of_non_reused_demand"] is None
    assert row["ready_fraction_of_hints"] is None
    assert row["ready_fraction_of_all_demand"] is None


@pytest.mark.parametrize(
    "line",
    [
        "moe-turbo: kv_read rows=8192 batch=1024 context=32768",
        _SAMPLE.replace("ready=2", "ready=4"),
        _SAMPLE.replace("reads=5", "reads=4"),
        _SAMPLE.replace("io_bytes=57344", "io_bytes=50000"),
        _SAMPLE.replace("reused=7", "reused=-7"),
        _SAMPLE.replace("staging=1024", ""),
        _SAMPLE + " used=3",
    ],
)
def test_inconsistent_or_partial_metrics_rejected(line):
    with pytest.raises(ValueError):
        summarize([line])


def test_layer_reads_have_their_own_denominator_and_do_not_credit_late_joins():
    line = (
        "moe-turbo: kv_layers requested=8 issued=6 ready=3 joined=2 wasted=1 fallback=0 "
        "peak=33554432 reads=9 bytes=150994944"
    )
    data = summarize([line, _SAMPLE])
    assert data["kv_layers"][0]["ready_fraction_of_hints"] == 0.5
    assert data["kv_layers"][0]["ready_fraction_of_requests"] == 3 / 8
    assert "pipelined" not in data["kv_layers"][0]
    counters = summarize([line + " pipelined=4", _SAMPLE])["kv_layers"][0]
    assert counters["pipelined"] == 4 and counters["ready"] == 3
    with pytest.raises(ValueError, match="cold layer"):
        summarize([line + " pipelined=11", _SAMPLE])
    assert data["kv_cold"][0]["io_bytes"] == 57344
    for invalid in (line.replace("ready=3", "ready=6"), line.replace("reads=9", "reads=8")):
        with pytest.raises(ValueError, match="cold layer"):
            summarize([invalid, _SAMPLE])


def test_retained_layer_views_are_distinct_from_block_hits():
    layers = (
        "moe-turbo: kv_layers requested=3 issued=2 ready=2 joined=0 wasted=0 "
        "fallback=0 peak=67108864 reads=6 bytes=100663296 pipelined=3"
    )
    reuse = "moe-turbo: kv_layer_reuse calls=12 views=2 prefix=33554432 mapped=67108864"
    report = summarize([layers, reuse, _SAMPLE])
    assert report["kv_layer_reuse"][0]["views"] == 2
    assert report["kv_cold"][0]["demanded"] == 13
    for key, value in (("calls", 1), ("views", 0), ("prefix", 1), ("mapped", 67108865)):
        bad = " ".join(f"{key}={value}" if x.startswith(key + "=") else x for x in reuse.split())
        with pytest.raises(ValueError, match="retained KV"):
            summarize([layers, bad, _SAMPLE])
    with pytest.raises(ValueError, match="preceding layer"):
        summarize([reuse, _SAMPLE])


def test_decode_hits_are_a_subset_of_real_host_reuse():
    layers = (
        "moe-turbo: kv_layers requested=3 issued=2 ready=2 joined=0 wasted=0 "
        "fallback=0 peak=67108864 reads=6 bytes=100663296 pipelined=3"
    )
    cache = (
        "moe-turbo: kv_decode_cache leases=1 peak=33554432 slots=4080 fence_us=54 "
        "probes=10 hits=4 stores=6 evictions=1 suppressed=2"
    )
    report = summarize([layers, _SAMPLE, cache])
    assert report["kv_cold"][0]["reused"] == 7
    assert report["kv_decode_cache"][0]["hits"] == 4
    for key, value in (
        ("peak", 67108865),
        ("slots", 4097),
        ("leases", 0),
        ("probes", 14),
        ("hits", 8),
        ("evictions", 7),
        ("stores", 7),
    ):
        bad = " ".join(f"{key}={value}" if x.startswith(key + "=") else x for x in cache.split())
        with pytest.raises(ValueError, match="KV decode cache"):
            summarize([layers, _SAMPLE, bad])
    with pytest.raises(ValueError, match="requires layer"):
        summarize([_SAMPLE, cache])
