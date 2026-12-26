import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan


def test_parallel_ple_readers_are_explicit_and_direct_only():
    key = "MOE_TURBO_PLE_READERS"
    assert key not in environment(Plan(ple_direct=True), {key: "4"})
    for lanes in (2, 4, 8):
        modes = [f"ple-readers-{lanes}"]
        plan = Plan(ple_direct=True, experiments=modes)
        assert environment(plan, {})[key] == str(lanes)
        with pytest.raises(ValueError, match="direct"):
            Plan(ple_direct=False, experiments=modes)
    with pytest.raises(ValueError):
        Plan(ple_direct=True, experiments=["ple-readers-2", "ple-readers-8"])
