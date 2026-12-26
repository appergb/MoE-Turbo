from dataclasses import replace

import pytest

from inference.execute.tuning import scheduling_environment
from inference.placement.plan import Machine, Plan, recommend
from inference.placement.settings import configure


def tiered() -> Plan:
    return Plan(
        kv_blocks=2048,
        kv_stage_above=0,
        chunked_kv=True,
        kv_warm_mib=85,
        kv_io_hints=32,
        kv_io_span=16,
        kv_reuse_mib=24,
    )


def test_quantized_kv_requires_explicit_selection():
    host = Machine(
        "Windows", "RTX 4070 Laptop", 8188, 7350, 32496, 25410, 24, 32, "621.47", "8.9", "i9"
    )
    assert Plan().kv == "fp16"
    for context in (32768, 1048576):
        base = recommend(host, context)
        assert base.context == context and base.kv == "fp16"
        assert configure(base, {"kv": "q8_0"}).kv == "q8_0"


def test_archive_and_reuse_budgets_are_independent():
    options = scheduling_environment(tiered())
    assert options["MOE_TURBO_KV_REUSE_MIB"] == "24"
    assert options["MOE_TURBO_KV_WARM_MIB"] == "85"
    for overrides in ({"kv_warm_mib": 0}, {"kv_whole": True}):
        basic = configure(tiered(), overrides)
        assert basic.kv_io_span == 1 and not (basic.kv_io_hints or basic.kv_reuse_mib)
        assert "MOE_TURBO_KV_REUSE_MIB" not in scheduling_environment(basic)


@pytest.mark.parametrize("budget", [-1, 1025, True, 1.5, "128"])
def test_invalid_reuse_rejected(budget):
    with pytest.raises(ValueError, match="KV read reuse"):
        replace(tiered(), kv_reuse_mib=budget)


def test_reuse_cannot_enable_archiving_implicitly():
    with pytest.raises(ValueError, match="KV read reuse"):
        Plan(kv_reuse_mib=8)


def test_layer_read_budget_is_bounded_and_only_applies_to_archived_kv():
    plan = replace(tiered(), kv_prefill_mib=1024)
    assert scheduling_environment(plan)["MOE_TURBO_KV_PREFILL_MIB"] == "1024"
    assert not configure(plan, {"kv_whole": True}).kv_prefill_mib
    for invalid in (1.0, -1, True, "1", 4097):
        with pytest.raises(ValueError, match="Layer prefetch"):
            replace(plan, kv_prefill_mib=invalid)
    with pytest.raises(ValueError, match="Layer prefetch"):
        Plan(kv_prefill_mib=32)


def test_verified_layer_reuse_is_explicit_and_preserves_the_per_step_plan():
    from inference.execute.polystrata import environment

    plan = replace(tiered(), kv_prefill_mib=192)
    key = "MOE_TURBO_KV_RETAIN_LAYER"
    assert key not in environment(plan, {key: "1"})
    named = replace(plan, experiments=["kv-retain-layer"])
    assert environment(named, {})[key] == "1"
    assert named.read_window == plan.read_window
    with pytest.raises(ValueError, match="layer staging"):
        replace(named, kv_prefill_mib=0)
    with pytest.raises(ValueError, match="without anticipation"):
        replace(named, experiments=["kv-retain-layer", "kv-overlap"])


def test_spill_is_available_at_both_preserved_representations():
    for precision in ("q8_0", "fp16"):
        validate = replace(tiered(), kv=precision)
        assert validate.kv == precision
    with pytest.raises(ValueError, match="Cold KV"):
        replace(tiered(), kv="k8v4")


def test_whole_request_is_not_preallocated_in_the_spill_path():
    for precision, group in [("q8_0", 94), ("fp16", 176)]:
        small = replace(tiered(), context=1048576, kv=precision, kv_warm_mib=group)
        assert small.read_window == 8192
        assert small.context == 1048576
        assert replace(small, kv_warm_mib=5 * group).read_window == 16384
        roomy = replace(small, kv_warm_mib=8192)
        assert roomy.read_window == 32768
        assert replace(roomy, context=262144).read_window == 65536
        assert replace(roomy, kv_read_rows=65536).read_window == 65536
        odd = replace(small, prompt_batch=1536)
        assert odd.read_window == 7680
        assert replace(small, prompt_batch=16384).read_window == 16384
        assert scheduling_environment(small)["MOE_TURBO_KV_READ_ROWS"] == "8192"
    assert "MOE_TURBO_KV_READ_ROWS" not in scheduling_environment(Plan())


def test_memory_and_disk_replays_can_force_identical_read_boundaries():
    plan = replace(tiered(), kv_read_rows=12288)
    for mode in (plan, configure(plan, {"kv_warm_mib": 0})):
        assert scheduling_environment(mode)["MOE_TURBO_KV_READ_ROWS"] == "12288"


@pytest.mark.parametrize("budget", [-1, 1, 1536, 1049600, True, 8192.0, "8192"])
def test_read_window_rejects_invalid_bounds_and_partial_batches(budget):
    with pytest.raises(ValueError, match="KV read window"):
        replace(tiered(), kv_read_rows=budget)


def test_decode_cache_requires_dedicated_idle_layer_pages():
    from inference.execute.polystrata import environment

    plan = replace(tiered(), kv_prefill_mib=192)
    key = "MOE_TURBO_KV_DECODE_CACHE"
    assert key not in environment(plan, {key: "1"})
    named = replace(plan, experiments=["kv-decode-cache"])
    before, after = environment(plan, {}), environment(named, {})
    assert before.pop("MOE_TURBO_KV_SESSION") != after.pop("MOE_TURBO_KV_SESSION")
    assert after == {**before, key: "1"}
    assert named.read_window == plan.read_window
    with pytest.raises(ValueError, match="layer staging"):
        replace(named, kv_prefill_mib=0)
    with pytest.raises(ValueError, match="without anticipation"):
        replace(named, experiments=["kv-decode-cache", "kv-overlap"])
    with pytest.raises(ValueError, match="only one"):
        replace(named, experiments=["kv-decode-cache", "kv-retain-layer"])
