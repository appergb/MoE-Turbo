from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip
from windows.launch.composition import Application

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["fan", "staged", "profile"])
def test_exactly_one_bell_return_implementation_is_selected(mode):
    name = "MOE_TURBO_BELL_RETURN"
    assert name not in environment(Plan(), {name: "profile"})
    plan = Plan(experiments=["parallel-bell", "bell-" + mode])
    assert environment(plan, {})[name] == mode
    with pytest.raises(ValueError, match="one CPU expert return"):
        Plan(experiments=["bell-fan", "bell-staged"])


def test_return_patch_round_trip():
    check_roundtrip(
        ROOT / "upstream/patches/bell-return.patch",
        ("engine/src/poly/engine.cpp", "engine/src/poly/kernels.cu"),
    )


def test_shutdown_returns_the_loan_without_restarting_workers():
    check_roundtrip(
        ROOT / "upstream/patches/shutdown-join.patch",
        ("engine/src/poly/engine.cpp", "engine/src/poly/engine.hpp"),
    )


def test_worker_handoff_counts_completed_dispatches_in_the_locked_engine():
    check_roundtrip(
        ROOT / "upstream/patches/wave-observation.patch",
        ("engine/src/poly/engine.cpp",),
    )


def test_probes_are_not_eligible_for_throughput_gate(tmp_path):
    app = Application(tmp_path)
    assert app.instrumentation(Plan(trace_steps=True)) == "step-trace"
    for mode in (
        "bell-profile",
        "branch-probe",
        "lens-measure",
        "lens-scalar",
        "branch-verify",
        "branch-tuned",
        "branch-stress",
        "align-trace",
        "align-width",
        "balance-trace",
        "balance-probe",
        "early-trace",
        "stream-trace",
        "loan-observe",
        "loan-recent",
        "loan-recent-16",
        "loan-recent-64",
        "residency-observe",
        "residency-trace",
    ):
        assert app.instrumentation(Plan(experiments=[mode])) == mode
    assert app.instrumentation(Plan(experiments=["bell-staged"])) is None
    profiled = Application(tmp_path, tmp_path / "build/profile/strata-poly.exe")
    assert profiled.instrumentation(Plan()) == "profile"


def test_short_rows_does_not_collide_with_the_previous_tile_experiment():
    name = "MOE_TURBO_SHORT_ROWS"
    assert name not in environment(Plan(), {name: "1"})
    assert environment(Plan(experiments=["short-rows"]), {})[name] == "1"
    with pytest.raises(ValueError, match="one GPU expert kernel"):
        Plan(experiments=["short-rows", "q4-tiles"])
    check_roundtrip(
        ROOT / "upstream/patches/short-rows.patch",
        ("engine/src/poly/engine.cpp", "engine/src/poly/moe_grouped.cu"),
    )
