from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip

ROOT = Path(__file__).resolve().parents[4]


def test_epoch_changes_are_reversible_on_top_of_the_ordered_production_sources():
    check_roundtrip(
        ROOT / "upstream/patches/residency-epoch.patch",
        ("engine/src/poly/engine.cpp", "engine/src/poly/engine.hpp"),
    )


@pytest.mark.parametrize(
    ("name", "setting"),
    [
        ("residency-epoch", "1"),
        ("residency-two-batches", "1,loan_batches=2"),
        ("residency-trace", "1,digest=2"),
        ("residency-observe", "observe,digest=2"),
    ],
)
def test_epoch_configuration_is_explicit_and_cannot_leak_from_parent(name, setting):
    flag = "MOE_TURBO_RESIDENCY_EPOCH"
    inherited = {flag: "1,pool_mib=256"}
    assert flag not in environment(Plan(), inherited)
    params = environment(Plan(experiments=[name], aggregate_tokens=16384), inherited)
    assert params[flag] == setting
    assert params["STRATA_POLY_CUDA_AGG_ASYNC_RETURN"] == "1"
    assert not params.get("STRATA_POLY_CACHE_BIAS")
    alternative = "residency-epoch" if name != "residency-epoch" else "residency-trace"
    with pytest.raises(ValueError, match="one expert residency schedule"):
        Plan(experiments=[name, alternative])
