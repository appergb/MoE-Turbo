import pytest

from inference.placement.plan import Machine
from windows.machine import measure
from windows.machine.power import CONTINUOUS, SYSTEM_REQUIRED, measurement


@pytest.mark.parametrize(
    ("reported", "expected"),
    [("126.50", 126.5), ("[N/A]", None), ("0", None), ("75\n115", None), (None, None)],
)
def test_preload_ceiling_does_not_substitute_default_or_max(monkeypatch, tmp_path, reported, expected):
    def query(program, *args):
        if program == "nvidia-smi":
            if "enforced.power.limit" in args[0]:
                if reported is None:
                    raise OSError("Driver does not support this field")
                return reported
            return "140, 115, 45, 1, 4, 8, 8, 400"
        raise OSError("No OS tools in fixture")

    monkeypatch.setattr(measure, "_query", query)
    host = Machine("Windows", "Laptop", 8192, 7800, 32768, 25000, 24, 32, "test", "8.9", "test")
    info = measure.environment(host, tmp_path)
    assert info["gpu_default_power_limit_w"] == 115
    assert info["gpu_max_power_limit_w"] == 140
    assert info.get("gpu_tgp_w") == expected
    assert ("gpu_tgp_source" in info) == (expected is not None)


def test_benchmark_sleep_request_is_scoped_even_after_cancellation():
    states = []

    def record(flags):
        states.append(flags)
        return CONTINUOUS | 2

    with pytest.raises(KeyboardInterrupt), measurement(record):
        assert states == [CONTINUOUS | SYSTEM_REQUIRED]
        raise KeyboardInterrupt
    assert states == [CONTINUOUS | SYSTEM_REQUIRED, CONTINUOUS | 2]


def test_rejected_request_never_clears_an_unrelated_state():
    flags = []
    with pytest.warns(RuntimeWarning, match="declined"), measurement(lambda x: flags.append(x) or 0):
        pass
    assert flags == [CONTINUOUS | SYSTEM_REQUIRED]
    with measurement(None):
        pass
