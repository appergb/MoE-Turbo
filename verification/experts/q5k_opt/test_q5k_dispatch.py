import pytest

from inference.execute.polystrata import environment
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan


def test_q5k_candidate_stays_opt_in_and_separate_from_other_reductions():
    mode = "MOE_TURBO_COLD_Q5K_OPT"
    trace = mode + "_TRACE"
    assert not {mode, trace} & environment(Plan(), {mode: "on", trace: "1"}).keys()
    trial = Plan(experiments=("cold-q5k-opt", "align-matrices", "q5k-trace"))
    settings = environment(trial, {})
    assert settings[mode] == "on" and settings[trace] == "1"
    assert "cpu_q5k" not in settings["MOE_TURBO_BRANCH_ALIGN"]
    assert diagnostic_experiment(trial.experiments)
    assert environment(Plan(experiments=["q5k-observe"]), {})[mode] == "observe"
    for duplicate in ("align-scalar", "align-uniform", "align-rowdot", "q5k-observe"):
        with pytest.raises(ValueError, match="Q5_K"):
            Plan(experiments=("cold-q5k-opt", duplicate))
