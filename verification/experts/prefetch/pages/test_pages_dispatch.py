"""Exercise independent controls for the CPU page-entry prefetch experiment."""

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan


@pytest.mark.parametrize(
    "mode,setting",
    [
        ("pages-observe", "observe"),
        ("cold-pages", "1"),
        ("pages-gate", "1,down=0,wait=0"),
        ("pages-down", "1,gu=0"),
        ("pages-no-wait", "1,wait=0"),
        ("pages-two", "1,window=2"),
    ],
)
def test_page_hints_stay_with_the_selected_plan(mode, setting):
    key = "MOE_TURBO_COLD_PAGES"
    trace = key + "_TRACE"
    plan = Plan(experiments=["cold-wave", mode])
    env = environment(plan, {key: "unknown", trace: "1"})
    assert env[key] == setting and trace not in env
    assert bool(diagnostic_experiment(plan.experiments)) == (mode == "pages-observe")
    audit = Plan(experiments=[*plan.experiments, "pages-trace"])
    audit_env = environment(audit, env)
    assert audit_env[trace] == "1" and diagnostic_experiment(audit.experiments)
    assert {key, trace}.isdisjoint(environment(Plan(), audit_env))


@pytest.mark.parametrize(
    "conflict",
    [
        ("pages-trace",),
        ("cold-pages", "pages-two"),
        ("cold-pages", "cold-same"),
        ("cold-pages", "cold-runahead"),
        ("pages-gate", "stripe-prefetch"),
    ],
)
def test_exclusive_page_prefetch_ownership(conflict):
    with pytest.raises(ValueError, match="page"):
        Plan(experiments=["cold-wave", *conflict])


def test_next_layer_hints_may_overlap_confirmed_same_layer_pages():
    env = environment(Plan(experiments=["cold-next", "cold-pages"]), {})
    assert env["MOE_TURBO_COLD_RUNAHEAD"].startswith("next,")
    assert env["MOE_TURBO_COLD_PAGES"] == "1"
