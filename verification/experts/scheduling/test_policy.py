import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan


def test_hybrid_tail_and_busy_wait_require_explicit_configuration():
    inherited = {"MOE_TURBO_WORKER_TAIL": "14", "STRATA_POLY_CPU_SPIN_US": "20000"}
    assert not environment(Plan(), inherited).keys() & inherited.keys()
    env = environment(Plan(worker_tail=8, worker_spin_us=0), inherited)
    assert env["MOE_TURBO_WORKER_TAIL"] == "8"
    assert env["STRATA_POLY_CPU_SPIN_US"] == "0"


@pytest.mark.parametrize(
    "changes",
    [
        {"worker_tail": -1},
        {"worker_tail": 65},
        {"worker_tail": True},
        {"worker_spin_us": 20001},
        {"worker_spin_us": 1.5},
        {"worker_tail": 8, "backend": "llama-cpu"},
    ],
)
def test_scheduling_bounds(changes):
    with pytest.raises(ValueError):
        Plan(**changes)
