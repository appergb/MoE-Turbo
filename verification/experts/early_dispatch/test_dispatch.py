from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.features import EARLY_DISPATCH
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip


def test_hooks_apply_to_ordered_sources():
    patch = Path(__file__).resolve().parents[3] / "upstream/patches/early-dispatch.patch"
    check_roundtrip(
        patch,
        tuple(
            "engine/src/poly/" + name
            for name in ("engine.hpp", "engine.cpp", "qwen4.cpp", "kernels.cu")
        ),
    )


def test_dispatch_and_trace_are_independently_gated():
    mode = "MOE_TURBO_EARLY_DISPATCH"
    diag = mode + "_TRACE"
    defaults = environment(Plan(), {mode: "all", diag: "1"})
    assert mode not in defaults and diag not in defaults
    for flag, value in EARLY_DISPATCH.items():
        plain = environment(Plan(experiments=[flag]), {})
        assert plain[mode] == value and diag not in plain
        traced = environment(Plan(experiments=[flag, "early-trace"]), {})
        assert traced[mode] == value and traced[diag] == "1"
    with pytest.raises(ValueError, match="early dispatch"):
        Plan(experiments=["early-return", "early-bell"])
    for mode in ("bell-fan", "bell-staged", "verify-q8", "bell-profile"):
        with pytest.raises(ValueError, match="GPU return"):
            Plan(experiments=["early-all", mode])
        Plan(experiments=["early-bell", mode])
