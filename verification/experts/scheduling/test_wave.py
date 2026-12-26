from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip


def test_wave_only_activates_with_separate_expert_tasks():
    name = "MOE_TURBO_COLD_WAVE"
    assert name not in environment(Plan(), {name: "1"})
    for conflict in ("cold-team", "bell-profile"):
        with pytest.raises(ValueError, match="independent CPU stages"):
            Plan(experiments=["cold-wave", conflict])
    compatible = Plan(experiments=["cold-q6", "cold-wave", "cold-runahead", "parallel-bell"])
    assert environment(compatible, {})[name] == "1"


def test_predecessor_and_publication_hooks():
    path = Path(__file__).resolve().parents[3] / "upstream/patches/cold-wave.patch"
    check_roundtrip(path, ("engine/src/poly/cpu_experts.cpp",))
