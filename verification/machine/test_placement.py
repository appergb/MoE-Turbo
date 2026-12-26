"""Pure policy checks. Hardware evidence is collected separately on each actual laptop."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from inference.execute.polystrata import EngineFiles, arguments
from inference.placement.plan import Machine, Plan, recommend
from inference.placement.settings import configure
from windows.launch.composition import Application
from windows.setup.selection import choose_backend

_LAPTOP = Machine(
    "Windows 11",
    "RTX 4070 Laptop",
    8188,
    7400,
    32496,
    28150,
    24,
    32,
    "621.47",
    "8.9",
    "i9",
    core_classes=((0, 16), (1, 8)),
)


def test_roomy_ada_uses_the_measured_profile_but_preserves_the_service_prefix_budget():
    evidence = Path(__file__).parents[1] / "evidence/rtx4070-laptop/natural11-pin.jsonl.gz"
    with gzip.open(evidence, "rt", encoding="utf-8") as handle:
        config = json.loads(handle.readline())
    host = Machine(**config["hardware"])
    plan = recommend(host, 32768, native_storage=True)
    assert plan.prefix_mib > 0
    assert replace(plan, prefix_mib=0) == Plan(**config["plan"])
    assert not recommend(host, 32768).aggregate_tokens
    assert not recommend(host, 32768, concurrency=2, native_storage=True).aggregate_tokens
    assert not recommend(host, 131072, native_storage=True).ple_warm_mib
    manual = configure(plan, {"aggregate_tokens": 0, "ple_direct": True, "pin_mib": 512})
    assert manual.aggregate_stages == manual.ple_warm_mib == manual.bulk_pin_mib == 0


@pytest.mark.parametrize(
    "pressure",
    [
        {"free_mib": 6700},
        {"available_mib": 21000},
        {"ram_mib": 16384, "available_mib": 14000},
        {"isa": ()},
        {"architecture": "7.5"},
        {"bandwidth_gbs": 30},
        {"memory_modules": 1},
    ],
)
def test_large_weight_warmup_and_pinned_mirror_back_off_together(pressure):
    host = replace(_LAPTOP, free_mib=7860, isa=("avx2",), memory_modules=2, memory_mt_s=5600)
    assert recommend(host, 32768, native_storage=True).bulk_pin_mib == 4096
    plan = recommend(replace(host, **pressure), 32768, native_storage=True)
    assert plan.bulk_pin_mib == plan.ple_warm_mib == 0


@pytest.mark.parametrize(
    ("architecture", "capacity"),
    [
        ("7.5", 6144),
        ("8.6", 8192),
        ("8.9", 12288),
        ("8.9", 16384),
        ("12.0", 24576),
        ("12.0", 32768),
    ],
)
def test_setup_and_source_loader_agree_on_nvidia_tiers(architecture, capacity):
    host = replace(_LAPTOP, total_mib=capacity, architecture=architecture)
    plan = recommend(host, 32768, native_storage=True)
    assert plan.backend == choose_backend(host, vulkan_available=False) == "poly"
    assert plan.threads == 16
    assert (plan.draft == "off") == (capacity < 7000)
    assert plan.kv == "fp16" and not plan.kv_warm_mib
    assert 384 <= plan.reserve_mib <= 1536


def test_automatic_archive_uses_only_the_native_single_request_path(tmp_path):
    stock = Application(tmp_path)
    assert not stock.native_storage
    assert not recommend(_LAPTOP, 1048576).kv_warm_mib
    large = replace(_LAPTOP, ram_mib=65536, available_mib=59000)
    assert not recommend(large, 1048576, native_storage=True).kv_warm_mib
    assert not recommend(_LAPTOP, 1048576, 2, native_storage=True).kv_warm_mib
    path = tmp_path / "build/native/strata-poly.exe"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"native")
    native = Application(tmp_path)
    assert native.native_storage
    plan = recommend(_LAPTOP, 1048576, native_storage=native.native_storage)
    assert plan.context == 1048576 and plan.kv == "fp16"
    assert plan.chunked_kv and plan.kv_blocks == 2048 and plan.kv_stage_above == 0
    assert 480 <= plan.kv_warm_mib < _LAPTOP.ram_mib // 4
    assert plan.kv_ahead and plan.kv_io_hints and not plan.prefix_mib
    assert plan.read_window < plan.context
    with pytest.raises(ValueError, match="native build"):
        stock.native_files(plan, "stock")
    for overrides in ({"kv_blocks": 0}, {"kv_whole": True}, {"kv_warm_mib": 0}):
        manual = configure(plan, overrides)
        assert not manual.kv_warm_mib and not manual.kv_io_hints and not manual.kv_reuse_mib
        assert manual.read_window == 0 and manual.context == plan.context


def test_machine_with_fewer_free_pages_keeps_all_positions():
    normal = recommend(_LAPTOP, 1048576, native_storage=True)
    under_pressure = recommend(replace(_LAPTOP, available_mib=2048), 1048576, native_storage=True)
    assert 0 < under_pressure.kv_warm_mib < normal.kv_warm_mib
    assert under_pressure.context == normal.context == 1048576
    assert under_pressure.kv == normal.kv == "fp16"


def test_full_fp16_window_accounts_for_the_current_chunk_io_and_prefetch_together():
    host = replace(_LAPTOP, available_mib=27753)
    plan = recommend(host, 1048576, native_storage=True)
    # 11 slots of 16 MiB. Keep one open group, two disk read buffers and the
    # packing workspace in addition to the resident chunks and reuse cache.
    peak = plan.kv_warm_mib + 176 + plan.kv_prefill_mib + plan.kv_reuse_mib + 48
    assert peak <= host.available_mib - 20480
    cold_layer = (128 - plan.kv_warm_mib // 176) * 16
    assert plan.kv_prefill_mib >= 2 * cold_layer
    assert plan.read_window == 32768
    assert plan.context == 1048576 and plan.kv == "fp16"


@pytest.mark.parametrize("available", [0, 2048, 20480, 22400, 24576, 27753, 32496])
def test_archive_backs_off_from_two_buffers_to_one_then_demand_only(available):
    plan = recommend(replace(_LAPTOP, available_mib=available), 1048576, native_storage=True)
    cold = (128 - plan.kv_warm_mib // 176) * 16
    expected = 2 if available >= 27753 else int(available >= 24576)
    assert plan.kv_prefill_mib == cold * expected
    if available <= 20480:
        assert plan.kv_warm_mib == 3 * 176 and not plan.kv_reuse_mib
    else:
        assert plan.kv_warm_mib + 224 + plan.kv_prefill_mib + plan.kv_reuse_mib <= min(
            _LAPTOP.ram_mib // 4, available - 20480
        )
    assert plan.kv == "fp16" and plan.context == 1048576
    manual = configure(plan, {"kv_prefill_mib": 0})
    assert manual.kv_warm_mib == plan.kv_warm_mib and not manual.kv_prefill_mib
    assert not configure(plan, {"kv_whole": True}).kv_prefill_mib


def test_long_windows_reserve_space_for_expert_staging(tmp_path):
    plan = recommend(_LAPTOP, 1048576, native_storage=True)
    assert plan.reserve_mib >= 1024 and plan.host_floor_mib == 5416
    files = EngineFiles(
        tmp_path / "poly", tmp_path / "model", tmp_path / "draft", tmp_path, tmp_path / "log"
    )
    argv = arguments(plan, files)
    assert argv[argv.index("--conversation-cache-min-free-mib") + 1] == "5416"
    assert "--conversation-cache-min-free-mib" not in arguments(recommend(_LAPTOP, 32768), files)
    for bad in (True, -1, 131073, "12"):
        with pytest.raises(ValueError, match="host memory floor"):
            replace(plan, host_floor_mib=bad)


def test_integrated_graphics_and_cpu_require_no_cuda_assumptions():
    host = replace(_LAPTOP, total_mib=0, gpu="Intel Arc", architecture="")
    assert (
        recommend(host, 32768).backend
        == choose_backend(host, vulkan_available=True)
        == "llama-vulkan"
    )
    assert choose_backend(host, vulkan_available=False) == "llama-cpu"
    assert recommend(replace(host, gpu=""), 32768).backend == "llama-cpu"


def test_heretic_fp16_archive_budgets_include_the_optional_mirror_slot():
    from inference.placement.kv_budget import archive_read_rows, mirror_group_bytes, warm_budget

    assert mirror_group_bytes("fp16") == 184549376
    assert mirror_group_bytes("q8_0") == 98041856
    # 16 groups for 128K plus a spare. Test both sides of the RAM-only cutoff.
    full = 17 * 176
    assert warm_budget(131072, 32496, 20480 + full) == 0
    assert warm_budget(131072, 32496, 20480 + full - 1) == 15 * 176
    assert archive_read_rows(1048576, 1024, "q8_0", 467) == 8192
    assert archive_read_rows(1048576, 1024, "q8_0", 468) == 16384
    assert archive_read_rows(1048576, 1024, "fp16", 879) == 8192
    assert archive_read_rows(1048576, 1024, "fp16", 880) == 16384
    plan = recommend(_LAPTOP, 1048576, native_storage=True)
    assert plan.reserve_mib >= 1280
    assert plan.read_window == 32768
    assert plan.kv_warm_mib % 176 == 0


def test_call_overrides_clear_only_incompatible_installed_controls():
    installed = {
        "threads": 10,
        "kv": "q8_0",
        "draft": "dflash2",
        "draft_screen": True,
        "draft_vocabulary": "dynamic",
        "draft_quant": "q4_0",
        "window": 8,
        "kv_forecast": True,
        "kv_ahead": 64,
        "kv_io_hints": 8,
        "kv_warm_mib": 512,
        "pin_mib": 128,
        "resident": 256,
    }
    base = recommend(_LAPTOP, 1048576, native_storage=True)
    saved = configure(base, installed)
    overrides = {"draft": "off", "kv_whole": True, "expert_swaps": 8, "bulk_pin_mib": 512}
    active = configure(base, installed, overrides)
    assert active.threads == 10 and active.kv == "q8_0"
    assert active.draft == "off" and active.window == 1 and not active.draft_screen
    assert active.draft_vocabulary == "full" and active.draft_quant == "auto"
    assert active.kv_whole and not active.kv_blocks and not active.chunked_kv
    assert not active.kv_ahead and not active.kv_forecast
    assert not active.kv_warm_mib and not active.kv_io_hints
    assert active.resident is None and active.expert_swaps == 8
    assert not active.pin_mib and active.bulk_pin_mib == 512
    assert configure(base, installed) == saved
    assert set(overrides) == {"draft", "kv_whole", "expert_swaps", "bulk_pin_mib"}


def test_call_overrides_keep_compatible_controls_and_reject_same_layer_conflicts():
    base = recommend(_LAPTOP, 1048576, native_storage=True)
    installed = {"draft_vocabulary": "dynamic", "kv_forecast": True, "kv_io_hints": 4}
    active = configure(base, installed, {"draft_screen": False, "kv_ahead": 0})
    assert active.draft_vocabulary == "full" and not active.kv_forecast
    assert active.kv_warm_mib == base.kv_warm_mib and active.kv_io_hints == 4
    assert configure(base, {"kv_whole": True}, {"kv_blocks": base.kv_blocks}) == base
    with pytest.raises(ValueError, match="Preallocated KV"):
        configure(base, installed, {"kv_whole": True, "kv_blocks": 2048})
    with pytest.raises(ValueError, match="Proposal filtering"):
        configure(base, installed, {"draft": "off", "draft_vocabulary": "dynamic"})


def test_overriding_concurrency_disables_single_slot_archive_before_validation():
    base = recommend(_LAPTOP, 1048576, concurrency=2, native_storage=True)
    installed = {"concurrency": 1, "kv_warm_mib": 1024, "kv_io_span": 8, "kv_prefill_mib": 128}
    active = configure(base, installed, {"concurrency": 2})
    assert active == base
    with pytest.raises(ValueError, match="Cold KV"):
        configure(base, {}, {"concurrency": 2, "kv_warm_mib": 1024})


@pytest.mark.parametrize(
    "overrides",
    [{"resident": 128}, {"expert_swaps": 0}, {"concurrency": 2}, {"context": 1048576}],
)
def test_layout_changes_only_disable_inherited_hot_expert_controls(overrides):
    saved = {
        "backend": "poly",
        "expert_half_life": 64,
        "expert_swaps": 64,
        "trades_per_round": 8,
        "duplicate_discount": 20,
        "trace_experts": True,
        "threads": 7,
    }
    base = recommend(
        _LAPTOP,
        overrides.get("context", 32768),
        overrides.get("concurrency", 1),
        native_storage=True,
    )
    active = configure(base, saved, overrides)
    assert active.threads == 7
    assert active.expert_half_life is None and active.trades_per_round is None
    assert active.duplicate_discount == 0 and not active.trace_experts
    if "resident" in overrides:
        assert active.resident == 128 and not active.expert_swaps
    with pytest.raises(ValueError, match="Hot expert"):
        configure(base, saved, {**overrides, "expert_half_life": 64})
    with pytest.raises(ValueError, match="Hot expert"):
        configure(base, {**overrides, "expert_half_life": 64}, {})


def test_context_change_rechecks_the_final_layout_without_dropping_compatible_settings():
    medium = recommend(_LAPTOP, 131072, native_storage=True)
    assert medium.chunked_kv and not medium.kv_warm_mib
    saved = {"context": 1048576, "kv_io_hints": 5, "kv_prefill_mib": 128, "kv_forecast": True}
    assert configure(medium, saved, {"context": 131072}) == medium
    long = recommend(_LAPTOP, 1048576, native_storage=True)
    assert configure(long, saved).kv_prefill_mib == 128
    whole = {"context": 32768, "kv_whole": True, "expert_half_life": 64}
    active = configure(long, whole, {"context": 1048576})
    assert active.kv_whole and not active.chunked_kv and active.expert_half_life == 64
    shared = recommend(_LAPTOP, 32768, concurrency=2, native_storage=True)
    blocks = {"context": 1048576, "concurrency": 2, "kv_blocks": 2048, "kv_ahead": 16}
    assert configure(shared, blocks, {"context": 32768}).kv_ahead == 16
