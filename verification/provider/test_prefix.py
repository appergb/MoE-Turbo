from pathlib import Path

import pytest

from verification.provider.prefix import _turn, measure


def test_streamed_followups_count_only_real_usage(service):
    engine, local, urls, key, _ = service
    engine.outputs = ["7106", "7107", "7108"] * 3
    engine.compute_reuse = True
    rows = []
    measure(urls, key, local.id, rows.append, Path(__file__).resolve().parents[2], 2)
    assert len(rows) == 12
    assert all(row["passed"] for row in rows)
    for start in (0, 4, 8):
        opening, first, last, total = rows[start : start + 4]
        assert opening["opening"] and opening["input_tokens"] >= 16384
        assert total["input_tokens"] == first["input_tokens"] + last["input_tokens"]
        assert total["cached"] == first["cached"] + last["cached"]
        assert 0.99 < total["hit_rate"] < 1.0


@pytest.mark.parametrize("events", [["x"], ["x", (100, None)], ["x", (100, 101)], [(5, 0)]])
def test_zero_or_missing_response_is_never_a_cache_hit(events):
    with pytest.raises(ValueError):
        _turn(iter(events), 0)
