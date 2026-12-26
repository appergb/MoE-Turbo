"""The fused projection has to be measured independently of earlier ring policies."""

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan

KEY = "MOE_TURBO_GR_BELL_BRIDGE"
TRACE = KEY + "_TRACE"


@pytest.mark.parametrize(
    "mode,value",
    [
        ("bridge-short", "short"),
        ("bridge-wide", "fused"),
        ("bridge-side", "fused_async"),
    ],
)
def test_choose_bridge_only_for_this_process(mode, value):
    plan = Plan(experiments=[mode])
    env = environment(plan, {KEY: "old", TRACE: "1"})
    assert env[KEY] == value and TRACE not in env
    assert diagnostic_experiment(plan.experiments) == mode
    traced = Plan(experiments=[mode, "bridge-trace"])
    active = environment(traced, env)
    assert active[TRACE] == "1" and active[KEY] == value
    assert {KEY, TRACE}.isdisjoint(environment(Plan(), active))


@pytest.mark.parametrize(
    "modes",
    [
        ["bridge-trace"],
        ["bridge-side", "bridge-short"],
        ["bridge-short", "early-bell"],
        ["early-all", "bridge-wide"],
        ["bridge-side", "fused-bell"],
    ],
)
def test_ambiguous_ring_ownership_is_rejected(modes):
    with pytest.raises(ValueError, match="bridge"):
        Plan(experiments=modes)
