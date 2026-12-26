from pathlib import Path

import pytest

from inference.execute.polystrata import environment
from inference.placement.plan import Plan
from verification.setup.pinned_sources import check_roundtrip

ROOT = Path(__file__).resolve().parents[3]


def test_cold_anticipation_builds_on_top_of_the_locked_engine():
    check_roundtrip(
        ROOT / "upstream/patches/kv-body-prefetch.patch", ("engine/src/poly/qwen4.cpp",)
    )
    check_roundtrip(
        ROOT / "upstream/patches/kv-claim.patch",
        (
            "engine/src/poly/qwen4.hpp",
            "engine/src/poly/qwen4.cpp",
            "engine/src/poly/qwen4_hostkv.cu",
        ),
    )
    check_roundtrip(
        ROOT / "upstream/patches/kv-anticipation.patch",
        (
            "engine/src/poly/qwen4.cpp",
            "engine/src/poly/qwen4.hpp",
            "engine/src/poly/qwen4_hostkv.cu",
        ),
    )


def _cold(mode: str) -> Plan:
    return Plan(
        context=65536,
        kv="fp16",
        kv_blocks=4096,
        kv_stage_above=0,
        chunked_kv=True,
        kv_warm_mib=384,
        kv_io_span=8,
        experiments=[mode],
    )


@pytest.mark.parametrize(
    ("mode", "qkv", "temporal", "gap"),
    [
        ("kv-exact", 0, 0, 0),
        ("kv-overlap", 1, 0, 0),
        ("kv-overlap-recycle", 1, 0, 0),
        ("kv-overlap-56", 1, 0, 0),
        ("kv-overlap-60", 1, 0, 0),
        ("kv-anticipate", 1, 1, 0),
        ("kv-gaps", 1, 1, 2),
        ("kv-claim", 1, 0, 0),
        ("kv-claim-gaps", 1, 0, 2),
    ],
)
def test_opt_in_is_independent_of_model_precision_and_routing(mode, qkv, temporal, gap):
    key = "MOE_TURBO_KV_ANTICIPATE"
    inherited = {key: "1", f"{key}_EXACT": "1024", f"{key}_SLOTS": "8192"}
    inherited[f"{key}_RECYCLE"] = "1"
    assert key not in environment(Plan(), inherited)
    assert f"{key}_RECYCLE" not in environment(Plan(), inherited)
    plan = _cold(mode)
    env = environment(plan, inherited)
    assert env[key] == "1" and env[f"{key}_EXACT"] == "256"
    assert env[f"{key}_SLOTS"] == "4096" and env[f"{key}_SPAN"] == "8"
    assert env[f"{key}_QKV"] == str(qkv)
    assert env.get(f"{key}_RECYCLE") == ("1" if mode == "kv-overlap-recycle" else None)
    assert env[f"{key}_CLAIM"] == str(int(mode.startswith("kv-claim")))
    assert env[f"{key}_GAP"] == str(gap)
    assert env[f"{key}_TEMPORAL"] == str(temporal)
    assert env[f"{key}_SPEC"] == str(64 if temporal else 0)
    assert env["STRATA_ROUTE_TAIL_SKIP"] == "0"
    assert env["STRATA_POLY_CUDA_GDN_STATE_BF16"] == "0"
    assert plan.kv == "fp16"
    assert env[f"{key}_RESERVE_IO"] == {"kv-overlap-56": "8", "kv-overlap-60": "4"}.get(mode, "16")
    with pytest.raises(ValueError, match="active cold archive"):
        Plan(experiments=[mode])


def test_exclusive_kv_schedules_are_rejected():
    with pytest.raises(ValueError, match="one cold KV anticipation mode"):
        Plan(experiments=["kv-exact", "kv-overlap"])
    with pytest.raises(ValueError, match="one cold KV anticipation mode"):
        Plan(experiments=["kv-overlap", "kv-overlap-60"])
