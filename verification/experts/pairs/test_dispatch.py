"""Check which two-row options reach the native engine."""

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan


@pytest.mark.parametrize(
    "mode,value",
    [
        ("pairs-observe", "observe"),
        ("cold-pairs", "1"),
        ("pairs-gu", "1,down=0"),
        ("pairs-down", "1,gu=0"),
    ],
)
def test_pair_dispatch_is_local_to_one_plan(mode, value):
    key = "MOE_TURBO_COLD_PAIRS"
    trace = key + "_TRACE"
    base = ["cold-q6"]
    plan = Plan(cold_kernel="all", experiments=[*base, mode])
    env = environment(plan, {trace: "1"})
    assert env[key] == value and trace not in env
    assert bool(diagnostic_experiment(plan.experiments)) == (mode == "pairs-observe")
    traced = Plan(cold_kernel="all", experiments=[*base, mode, "pairs-trace"])
    env = environment(traced, {})
    assert env[key] == value and env[trace] == "1"
    assert diagnostic_experiment(traced.experiments)
    assert {key, trace}.isdisjoint(environment(Plan(), env))


@pytest.mark.parametrize(
    "modes",
    [("pairs-observe", "cold-pairs"), ("pairs-gu", "pairs-down"), ("pairs-trace",)],
)
def test_conflicting_or_missing_pair_mode_is_rejected(modes):
    with pytest.raises(ValueError, match="pair"):
        Plan(cold_kernel="all", experiments=["cold-q6", *modes])


@pytest.mark.parametrize("mode", ["pairs-observe", "cold-pairs", "pairs-gu", "pairs-down"])
def test_two_rows_require_a_multitoken_kernel_and_matching_format(mode):
    for kernel in ("upstream", "single"):
        with pytest.raises(ValueError, match="multi"):
            Plan(cold_kernel=kernel, experiments=[mode, "cold-q6"])
    if mode != "pairs-gu":
        with pytest.raises(ValueError, match="cold-q6"):
            Plan(cold_kernel="all", experiments=[mode])
    else:
        assert Plan(cold_kernel="multi", experiments=[mode]).experiments == (mode,)
