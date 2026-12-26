import pytest

from .returns import summarize

CPU = (
    "moe-turbo: bell_cpu rows=2 calls=2 routes=15 groups=9 weight_bytes=72000 "
    "prep_ns=5000 gate_ns=12000 down_ns=13000"
)
GPU = (
    "moe-turbo: bell_return rows=2 calls=2 bytes=32768 wait_ns=12000 merge_ns=4000 longest_ns=10000"
)


def test_profile_keeps_cpu_and_gpu_intervals_separate():
    totals = summarize(["irrelevant prompt", CPU, GPU])
    assert totals["diagnostic_only"] and totals["cpu_gpu_overlap"]
    assert totals["gpu_wait_fraction"] == 0.75
    assert totals["cpu_routes_per_group"] == 15 / 9
    assert sum(totals["cpu_stage_ms"].values()) == pytest.approx(0.03)
    assert "irrelevant" not in str(totals)


@pytest.mark.parametrize(
    "lines",
    [
        [],
        [CPU],
        [CPU, GPU, GPU],
        [CPU, GPU.replace("calls=2", "calls=1").replace("bytes=32768", "bytes=16384")],
        [CPU.replace("rows=2", "rows=3"), GPU],
        [CPU, GPU + " calls=2"],
        [CPU, GPU + " arbitrary=3"],
        [CPU, GPU.replace("bytes=32768", "bytes=32769")],
        [CPU, GPU.replace("12000", "-1")],
        [CPU.replace("groups=9", "groups=16"), GPU],
        [CPU.replace("rows=2", "rows=0"), GPU],
        [CPU, "moe-turbo: bell_return counters unavailable"],
    ],
)
def test_incomplete_or_malformed_profiles_are_not_presented(lines):
    with pytest.raises(ValueError):
        summarize(lines)
