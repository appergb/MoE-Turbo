from dataclasses import replace

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan


def test_kernel_policy_is_explicit_and_inherited_overrides_are_ignored():
    plan = Plan(
        cold_kernel="single", cold_vnni=False, cold_gate_rows=8, cold_down_rows=16, cold_prefetch=4
    )
    env = environment(plan, {"MOE_TURBO_Q4K_COMPUTE": "0", "MOE_TURBO_Q4K_PER": "16"})
    assert env["MOE_TURBO_Q4K_COMPUTE"] == "2"
    assert env["MOE_TURBO_Q4K_VNNI"] == "0"
    assert env["MOE_TURBO_Q4K_PER"] == "8"
    assert env["MOE_TURBO_Q4K_DPER"] == "16"
    assert env["MOE_TURBO_Q4K_PREFETCH"] == "4"
    assert environment(replace(plan, cold_kernel="upstream"), env)["MOE_TURBO_Q4K_COMPUTE"] == "0"


def test_cross_row_prefetch_is_confined_to_the_q4k_family():
    plan = Plan(cold_kernel="all", cold_prefetch=5, experiments=["cold-q6"])
    options = environment(plan, {})
    assert options["MOE_TURBO_Q4K_PREFETCH"] == "5"
    assert options["MOE_TURBO_Q6K_PREFETCH"] == "2"


@pytest.mark.parametrize(
    "overrides",
    [
        {"cold_kernel": "invalid"},
        {"cold_prefetch": 6},
        {"cold_prefetch": True},
        {"cold_prefetch": 2.5},
        {"cold_gate_rows": 64},
        {"cold_down_rows": 3},
        {"cold_down_rows": 72},
    ],
)
def test_invalid_expert_policy_fails_early(overrides):
    with pytest.raises(ValueError):
        Plan(**overrides)


def test_stripe_prefetch_requires_explicit_selection():
    key = "MOE_TURBO_STRIPE_PREFETCH"
    assert key not in environment(Plan(), {key: "1"})
    assert environment(Plan(experiments=["stripe-prefetch"]), {})[key] == "1"


def test_only_named_kernel_experiments_can_be_activated():
    from inference.placement.features import (
        DRAIN,
        EXPERIMENTS,
        FRONT_CONTROLS,
        KV_ANTICIPATION,
        PAIRS,
        PLE_READERS,
        PROJECTION_GRIDS,
        PROJECTION_SPACING,
    )

    archive = {
        "context": 65536,
        "kv_blocks": 4096,
        "chunked_kv": True,
        "kv_warm_mib": 384,
        "kv_stage_above": 0,
    }
    prerequisites = {
        **dict.fromkeys(DRAIN, ("cold-wave",)),
        **dict.fromkeys(FRONT_CONTROLS, ("front-sector32",)),
        **dict.fromkeys(PROJECTION_GRIDS, ("verify-q8",)),
        **dict.fromkeys(PROJECTION_SPACING, ("verify-q8",)),
        "reclaim-trace": ("reclaim-audit",),
        "drain-trace": ("cold-wave", "cold-drain"),
        "pairs-trace": ("cold-pairs", "cold-q6"),
        "pages-trace": ("cold-pages",),
        "q5k-trace": ("cold-q5k-opt",),
        "bridge-trace": ("bridge-short",),
        **{mode: ("cold-q6",) for mode in PAIRS if mode != "pairs-gu"},
    }
    for feature in EXPERIMENTS:
        settings = archive if feature in KV_ANTICIPATION else {}
        if feature in PLE_READERS:
            settings = {"ple_direct": True}
        if feature in ("kv-retain-layer", "kv-decode-cache"):
            settings = {**archive, "kv_prefill_mib": 192}
        if feature in PAIRS or feature == "pairs-trace":
            settings = {"cold_kernel": "all"}
        if feature in prerequisites:
            with pytest.raises(ValueError):
                Plan(experiments=[feature], **settings)
        experiments = [*prerequisites.get(feature, ()), feature]
        assert environment(Plan(experiments=experiments, **settings), {})
    plan = Plan(experiments=["sync-return", "sync-rank"], aggregate_tokens=4096)
    options = environment(plan, {"STRATA_POLY_LM_HEAD_SM120": "1"})
    assert options["STRATA_POLY_CUDA_AGG_ASYNC_RETURN"] == "0"
    assert options["STRATA_POLY_ASYNC_SWAP"] == "0"
    assert "STRATA_POLY_LM_HEAD_SM120" not in options
    for knobs in (
        {"experiments": ["sync-rank", "sync-rank"]},
        {"experiments": ["bad"]},
        {"experiments": ["cold-same", "cold-runahead"]},
        {"draft_screen": True, "experiments": ["draft-head-q4"]},
        {"draft_quant": "bf16"},
        {"ple_cache_rows": -1},
    ):
        with pytest.raises(ValueError):
            Plan(**knobs)
