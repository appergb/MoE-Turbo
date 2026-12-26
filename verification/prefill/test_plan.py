import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from inference.placement.settings import configure
from windows.launch.composition import Application


def test_priming_only_selects_mapped_ple_and_does_not_enable_a_user_cache():
    plan = configure(Plan(ple_direct=True), {"ple_warm_mib": 11264})
    assert not plan.ple_direct and not plan.prefix_mib
    assert environment(plan, {})["MOE_TURBO_PLE_WARM_MIB"] == "11264"
    direct = configure(plan, {"ple_direct": True})
    assert not direct.ple_warm_mib
    assert "MOE_TURBO_PLE_WARM_MIB" not in environment(direct, {"MOE_TURBO_PLE_WARM_MIB": "1"})
    for bad in (True, -1, "1", 3.5, 16385):
        with pytest.raises(ValueError):
            Plan(ple_warm_mib=bad)
    with pytest.raises(ValueError, match="mapped"):
        Plan(ple_direct=True, ple_warm_mib=512)


def test_large_aggregation_requires_native_ring_staging(tmp_path):
    for size in (16385, 22528, 32768):
        with pytest.raises(ValueError):
            Plan(aggregate_tokens=size)
        plan = Plan(aggregate_tokens=size, aggregate_stages=3)
        opts = environment(plan, {})
        assert opts["STRATA_POLY_CUDA_AGG_WIN_OUTER"] == str(size)
        assert opts["STRATA_POLY_CUDA_AGG_RING_STAGE"] == "3"
        if size > 20480:
            with pytest.raises(ValueError, match="native"):
                Application(tmp_path).native_files(plan, "stock")
    for size in (True, 16384.5, 32769):
        with pytest.raises(ValueError):
            Plan(aggregate_tokens=size, aggregate_stages=3)
