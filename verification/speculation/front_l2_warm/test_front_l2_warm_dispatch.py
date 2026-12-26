"""Warm only read-only weights, with one owner of the CPU return path."""

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan


@pytest.mark.parametrize(
    "mode", ["sector32", "sector32_qkv", "bind128", "bind256", "full16", "prefetch"]
)
def test_warming_options_are_local_to_one_experiment(mode):
    option = "front-" + mode.replace("_", "-")
    plan = Plan(experiments=[option, "front-grid-12", "front-budget-24", "front-trace"])
    prefix = "MOE_TURBO_FRONT_L2_"
    env = environment(plan, {prefix + "GRID": "999", prefix + "WO": "1"})
    assert {key[len(prefix) :]: v for key, v in env.items() if key.startswith(prefix)} == {
        "WARM": mode,
        "GRID": "12",
        "BUDGET_MIB": "24",
        "TRACE": "1",
    }
    assert not any(k.startswith(prefix) for k in environment(Plan(), env))
    assert diagnostic_experiment([option]) == option


@pytest.mark.parametrize(
    "options",
    [
        ["front-grid-8"],
        ["front-budget-24"],
        ["front-trace"],
        ["front-sector32", "front-prefetch"],
        ["front-sector32", "front-grid-8", "front-grid-24"],
        ["front-sector32", "verify-q8"],
        ["front-sector32", "early-return"],
        ["front-sector32", "bell-staged"],
        ["front-sector32", "bell-profile"],
        ["front-sector32", "bell-fan"],
    ],
)
def test_ambiguous_return_paths_are_rejected(options):
    with pytest.raises(ValueError, match="front"):
        Plan(experiments=options)


def test_warming_does_not_enable_a_different_arithmetic_kernel():
    plan = Plan(experiments=["front-sector32", "early-bell"])
    assert "MOE_TURBO_Q8_PROJECTION" not in environment(plan, {})
    selected = Plan(experiments=[*plan.experiments, "q8-projection"])
    assert environment(selected, {})["MOE_TURBO_Q8_PROJECTION"] == "1"
