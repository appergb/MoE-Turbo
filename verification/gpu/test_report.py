import pytest

from .report import aggregate


def test_prefill_and_decode_can_be_measured_in_one_process_without_adding_counts():
    lines = [
        "MTPP\tprefill\t1\t1024\t20000\t9000\t1\t0\t0\t0",
        "MTPP\tkernel\t1\t1\t9000\t9000\t0\tread",
        "MTGPU\tdecode\t1\t3\t16000\t7000\t1\t0\t0\t0",
        "MTGPU\tkernel\t1\t1\t7000\t7000\t1\tverify",
    ]
    pp = aggregate(lines, phase="prefill", skip=0)
    decode = aggregate(lines, skip=0)
    assert pp["new_input_tokens"] == 1024 and "committed_tokens" not in pp
    assert pp["kernels"][0]["us_per_read_token"] == 9 / 1024
    assert decode["committed_tokens"] == 3 and "new_input_tokens" not in decode
    assert decode["kernels"][0]["name"] == "verify"
    with pytest.raises(ValueError, match="Truncated"):
        aggregate(lines[:1] + lines[2:], skip=0, phase="prefill")
    with pytest.raises(ValueError, match="Unknown"):
        aggregate(lines, skip=0, phase="all")


def test_warmup_is_excluded_and_concurrent_kernels_are_counted_once():
    data = aggregate(
        [
            "engine log",
            "MTGPU\tdecode\t1\t2\t20000\t9000\t1\t0\t0\t0",
            "MTGPU\tkernel\t1\t1\t9000\t9000\t1\tcold",
            "MTGPU\tdecode\t2\t10\t10000\t8500\t3\t0\t0\t0",
            "MTGPU\tkernel\t2\t1\t3000\t3000\t1\ta",
            "MTGPU\tkernel\t2\t2\t8000\t4000\t1\tb",
        ],
        skip=1,
    )
    assert data["committed_tokens"] == 10
    assert data["no_kernel_ms"] == 0.0015
    assert [item["name"] for item in data["kernels"]] == ["b", "a"]
    assert data["kernels"][0]["us_per_output_token"] == 0.8


@pytest.mark.parametrize(
    "line",
    [
        "MTGPU\tdecode\t1\t2\t20000\t9000\t1\t0\t0\t0",
        "MTGPU\tdecode\t1\t2\t20000\t9000\t1\t4\t0\t1",
        "MTGPU\tkernel\t1\t1\t9000\t9000\t1\tcold",
        "MTGPU\tdecode\t2\t2\t20000\t9000\t1\t0\t0\t0",
    ],
)
def test_missing_dropped_and_orphaned_timings_fail(line):
    with pytest.raises(ValueError):
        aggregate([line], skip=0)
