import shutil
import subprocess
from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip
from windows.launch.composition import Application


def test_cuda_fragments_have_independent_preprocessor_guards():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("A host preprocessor is required")
    base = Path(__file__).resolve().parents[3] / "inference/experts/compute/active_rows/cuda"
    fragments = sorted(base.glob("*.inc"))
    assert fragments
    for target in ("750", "890"):
        result = subprocess.run(
            [compiler, "-E", "-x", "c++", f"-D__CUDA_ARCH__={target}", "-"],
            input="".join(f'#include "{p.name}"\n' for p in fragments),
            cwd=base,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_hot_expert_dispatch_patch_reverses_on_pinned_predecessors():
    check_roundtrip(
        Path(__file__).resolve().parents[3] / "upstream/patches/active-rows.patch",
        ("engine/src/poly/moe_grouped.cu", "engine/src/poly/engine.cpp"),
    )


@pytest.mark.parametrize(
    ("option", "key"),
    [
        ("active-rows", "compact"),
        ("active-rows-wide", "compact_wide"),
        ("active-rows-static", "static"),
    ],
)
def test_only_one_hot_kernel_and_explicit_profiling(tmp_path, option, key):
    flag = "MOE_TURBO_ACTIVE_ROWS"
    inherited = {flag: "compact", flag + "_TRACE": "1"}
    assert flag not in environment(Plan(), inherited)
    plan = Plan(experiments=[option])
    assert Application(tmp_path).instrumentation(plan) == option
    assert environment(plan, inherited)[flag] == key
    assert flag + "_TRACE" not in environment(plan, inherited)
    diagnostic = Plan(experiments=[option, "active-rows-trace"])
    assert environment(diagnostic, {})[flag + "_TRACE"] == "1"
    assert Application(tmp_path).instrumentation(diagnostic) == "active-rows-trace"
    for other in ("q4-tiles", "short-rows"):
        with pytest.raises(ValueError, match="GPU expert kernel"):
            Plan(experiments=[option, other])
