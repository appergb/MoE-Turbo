from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import LENS_MODES
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip

ROOT = Path(__file__).resolve().parents[3]


def test_router_lookahead_round_trip_on_ordered_sources():
    check_roundtrip(
        ROOT / "upstream/patches/router-lens.patch",
        (
            "engine/src/poly/cpu_iq_avx2_8row.cpp",
            "engine/src/poly/cpu_iq_avxvnni_8row.cpp",
            "engine/src/poly/engine.cpp",
            "engine/src/poly/engine.hpp",
            "engine/src/poly/main.cpp",
        ),
    )


def test_router_lookahead_never_inherits_experiments_or_changes_fallback_routing():
    key = "MOE_TURBO_ROUTER_LENS"
    inherited = {key: "cpu,k=8"}
    control = environment(Plan(), inherited)
    assert key not in control
    modes = set()
    for mode in LENS_MODES:
        active = environment(Plan(experiments=[mode]), inherited)
        modes.add(active.pop(key))
        assert active == control
        assert active["STRATA_ROUTE_TAIL_SKIP"] == "0"
    assert len(modes) == len(LENS_MODES)
    with pytest.raises(ValueError, match="one router prediction mode"):
        Plan(experiments=["lens-measure", "lens-prefetch"])
