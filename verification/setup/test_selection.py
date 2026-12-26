"""Backend, plan.json and asset-group selection tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.placement.plan import Machine
from windows.setup import selection


def make_host(**overrides) -> Machine:
    values = {
        "name": "Windows 11",
        "gpu": "NVIDIA GeForce RTX 4070 Laptop GPU",
        "total_mib": 8188,
        "free_mib": 7000,
        "ram_mib": 32768,
        "available_mib": 20000,
        "physical_cores": 8,
        "logical_cores": 16,
        "driver": "580.88",
        "architecture": "8.9",
        "cpu": "Intel Core i7",
    }
    values.update(overrides)
    return Machine(**values)


def test_cuda_host_selects_poly_and_speculative_assets(tmp_path: Path) -> None:
    chosen = selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert chosen.backend == "poly"
    assert not chosen.explicit_backend
    assert chosen.draft == "dflash2"
    assert chosen.weights_group == "weights"
    assert chosen.asset_groups == ("encoder", "weights", "vision", "draft")


def test_limited_cuda_host_skips_draft_asset(tmp_path: Path) -> None:
    host = make_host(total_mib=6500, ram_mib=16384, free_mib=5000, available_mib=8000)
    chosen = selection.plan_selection(tmp_path, host, vulkan_available=False)
    assert chosen.backend == "poly"
    assert chosen.draft == "off"
    assert chosen.asset_groups == ("encoder", "weights", "vision")


def test_non_nvidia_uses_locked_llama_vulkan_or_cpu(tmp_path: Path) -> None:
    host = make_host(
        gpu="AMD Radeon RX 7800 XT", total_mib=16384, architecture="", driver=""
    )
    vulkan = selection.plan_selection(tmp_path, host, vulkan_available=True)
    assert vulkan.backend == "llama-vulkan"
    assert vulkan.draft == "off"
    assert vulkan.asset_groups == ("encoder", "weights", "vision")
    cpu = selection.plan_selection(tmp_path, host, vulkan_available=False)
    assert cpu.backend == "llama-cpu"
    assert cpu.draft == "off"
    assert "Vulkan" in cpu.note
    plain = make_host(gpu="Microsoft Basic Display Adapter", total_mib=0, architecture="")
    automatic = selection.plan_selection(tmp_path, plain, vulkan_available=True)
    assert automatic.backend == "llama-cpu"


def test_existing_plan_without_backend_keeps_runtime_default(tmp_path: Path) -> None:
    plan = tmp_path / ".runtime" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{}", encoding="utf-8")
    host = make_host(gpu="AMD Radeon RX 7800 XT", total_mib=16384, architecture="", driver="")
    chosen = selection.plan_selection(tmp_path, host, vulkan_available=False)
    assert chosen.backend == "llama-vulkan"
    assert chosen.recommended_backend == "llama-vulkan"
    assert not chosen.explicit_backend
    assert "llama-cpu" in chosen.note


def test_plan_overrides_backend_draft_drafter_and_quantization(tmp_path: Path) -> None:
    plan = tmp_path / ".runtime" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(
        json.dumps({"backend": "llama-cpu", "draft": "off"}),
        encoding="utf-8",
    )
    chosen = selection.plan_selection(tmp_path, make_host(), vulkan_available=True)
    assert chosen.backend == "llama-cpu"
    assert chosen.explicit_backend
    assert chosen.asset_groups == ("encoder", "weights", "vision")

    plan.write_text(json.dumps({"drafter": "dblaze"}), encoding="utf-8")
    chosen = selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert chosen.draft == "dflash2"
    assert chosen.drafter == "dblaze"
    assert chosen.asset_groups == ("encoder", "weights", "vision", "dblaze")

    plan.write_text(json.dumps({"quantization": "q4-k-pure"}), encoding="utf-8")
    chosen = selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert chosen.weights_group == "calibration"
    assert chosen.asset_groups == ("encoder", "calibration", "vision", "draft")

    plan.write_text(json.dumps({"draft": "off"}), encoding="utf-8")
    chosen = selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert chosen.asset_groups == ("encoder", "weights", "vision")


def test_invalid_plan_values_raise_actionable_errors(tmp_path: Path) -> None:
    plan = tmp_path / ".runtime" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{not json", encoding="utf-8")
    with pytest.raises(selection.SetupError, match="plan.json"):
        selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    plan.write_text(json.dumps({"backend": "nope"}), encoding="utf-8")
    with pytest.raises(selection.SetupError, match="backend"):
        selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    plan.write_text(json.dumps({"backend": "llama-cpu", "draft": "mtp"}), encoding="utf-8")
    with pytest.raises(selection.SetupError, match="不支持投机草稿"):
        selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    plan.write_text(json.dumps({"backend": "llama-cpu", "draft": "off"}))
    ok = selection.plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert ok.backend == "llama-cpu"


def test_write_default_plan_never_overwrites_user_file(tmp_path: Path) -> None:
    assert selection.write_default_plan(tmp_path, "llama-cpu")
    plan = tmp_path / ".runtime" / "plan.json"
    assert json.loads(plan.read_text(encoding="utf-8")) == {"backend": "llama-cpu"}
    original = '{\n  "backend": "poly", "context": 65536\n}\n'
    plan.write_text(original, encoding="utf-8")
    assert not selection.write_default_plan(tmp_path, "llama-cpu")
    assert plan.read_text(encoding="utf-8") == original


def test_choose_backend_and_driver_helpers() -> None:
    assert selection.choose_backend(make_host(), vulkan_available=False) == "poly"
    assert selection.driver_major("580.88") == 580
    assert selection.driver_major("") is None
    assert selection.vulkan_loader_available(windows=False) is False
