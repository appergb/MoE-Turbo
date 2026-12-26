"""Doctor rendering/checks and MoE-Turbo.cmd static checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from windows.setup import doctor, environment
from windows.setup.engines import EngineInfo
from windows.setup.selection import Selection


def test_render_report_marks_counts_and_hints(tmp_path: Path) -> None:
    checks = [
        doctor.Check("系统平台", "ok", "Windows 11"),
        doctor.Check("uv", "fail", "未找到 uv", "安装 uv 或放到 .work\\tools\\uv.exe"),
        doctor.Check("路径空格", "warn", "路径包含空格", "移动到 D:\\MoE-Turbo"),
    ]
    text = doctor.render_report(checks, tmp_path)
    assert "MoE-Turbo 环境检查" in text
    assert "[通过] 系统平台：Windows 11" in text
    assert "[失败] uv：未找到 uv" in text
    assert "处理：安装 uv" in text
    assert "[提醒] 路径空格" in text
    assert "发现 1 个需要处理的问题（1 条提醒）" in text
    assert str(tmp_path) in text


def test_doctor_uv_check_gives_actionable_hint(tmp_path: Path) -> None:
    check = doctor._uv_check(tmp_path, {"PATH": ""})
    assert check.status == "fail"
    assert "uv.exe" in check.hint and ".work" in check.hint


def test_doctor_assets_check_states(tmp_path: Path) -> None:
    selection = Selection(
        backend="llama-cpu",
        explicit_backend=False,
        recommended_backend="llama-cpu",
        plan_exists=False,
        plan={},
        draft="off",
        drafter="draft",
        quantization="ud-q4-k-xl",
        weights_group="weights",
        asset_groups=("encoder", "weights", "vision"),
    )
    original = doctor.asset_report
    try:
        doctor.asset_report = lambda root, groups: [
            SimpleNamespace(state="missing", path=tmp_path / "missing.gguf")
        ]
        check = doctor._assets_check(tmp_path, selection)
        assert check.status == "fail" and "--reuse" in check.hint
        doctor.asset_report = lambda root, groups: [
            SimpleNamespace(state="corrupt", path=tmp_path / "bad.gguf")
        ]
        check = doctor._assets_check(tmp_path, selection)
        assert check.status == "fail" and "不会" in check.hint
        doctor.asset_report = lambda root, groups: [
            SimpleNamespace(state="unverified", path=tmp_path / "ok.gguf")
        ]
        check = doctor._assets_check(tmp_path, selection)
        assert check.status == "warn" and "不会重复下载" in check.hint
        doctor.asset_report = lambda root, groups: [
            SimpleNamespace(state="valid-cached", path=tmp_path / "ok.gguf")
        ]
        check = doctor._assets_check(tmp_path, selection)
        assert check.status == "ok" and "已校验" in check.detail
    finally:
        doctor.asset_report = original


def test_doctor_stock_engine_checks_cuda_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection = Selection(
        backend="poly",
        explicit_backend=False,
        recommended_backend="poly",
        plan_exists=False,
        plan={},
        draft="dflash2",
        drafter="draft",
        quantization="ud-q4-k-xl",
        weights_group="weights",
        asset_groups=("encoder", "weights", "vision", "draft"),
    )
    stock = tmp_path / "build" / "upstream"
    stock.mkdir(parents=True)
    exe = stock / "strata-poly.exe"
    exe.write_bytes(b"poly")
    monkeypatch.setattr(
        doctor,
        "inspect_engine",
        lambda root, backend: EngineInfo("poly", "stock", stock, exe, True),
    )
    monkeypatch.setattr(doctor, "poly_cuda_lock", lambda root: {"cuda_packages": ["pkg"]})
    monkeypatch.setattr(doctor, "cuda_runtime_dlls", lambda root, env: {})
    engine_check, cuda_check = doctor._engine_check(tmp_path, {}, selection)
    assert engine_check.status == "ok" and "stock" in engine_check.detail
    assert cuda_check is not None and cuda_check.status == "fail"
    assert ".work\\cuda" in cuda_check.hint

    fake_dll = tmp_path / ".work" / "cuda" / "nvidia" / "cu13" / "bin" / "x86_64" / "x.dll"
    monkeypatch.setattr(
        doctor,
        "cuda_runtime_dlls",
        lambda root, env: {
            "cublas64_13.dll": fake_dll,
            "cudart64_13.dll": fake_dll.with_name("y.dll"),
        },
    )
    _, cuda_check = doctor._engine_check(tmp_path, {}, selection)
    assert cuda_check is not None and cuda_check.status == "ok"


def test_collect_checks_returns_diagnostics_without_crashing(tmp_path: Path) -> None:
    def broken_probe():
        raise environment.SetupError("探测不可用")

    checks = doctor.collect_checks(tmp_path, env={"PATH": ""}, probe=broken_probe)
    labels = {check.label for check in checks}
    assert {"系统平台", "根目录", "uv", "Python 环境", "Python 依赖", "上游源码", "硬件", "服务状态"} <= labels
    uv_check = next(check for check in checks if check.label == "uv")
    assert uv_check.status == "fail" and "uv.exe" in uv_check.hint
    hardware = next(check for check in checks if check.label == "硬件")
    assert hardware.status == "fail" and "探测不可用" in hardware.detail
    text = doctor.render_report(checks, tmp_path)
    assert "MoE-Turbo 环境检查" in text


def test_moe_turbo_cmd_is_utf8_crlf_and_references_required_concepts() -> None:
    root = environment.repository_root()
    path = root / "MoE-Turbo.cmd"
    raw = path.read_bytes()
    assert raw.startswith(b"@echo off\r\n")
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.count(b"\r\n") > 40
    without_crlf = raw.replace(b"\r\n", b"")
    assert b"\n" not in without_crlf
    text = raw.decode("utf-8")
    for needle in (
        "chcp 65001",
        "bootstrap.ps1",
        "-Tool git",
        "-Tool uv",
        'cd /d "%~dp0"',
        ".work\\tmp",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "HF_HOME",
        "CUDA_CACHE_PATH",
        ".work\\tools\\uv.exe",
        "venv --python 3.12",
        ".venv\\Scripts\\python.exe",
        "-m windows.setup",
        "setup",
        "doctor",
        "start",
        "stop",
        "status",
        "bench",
        "help",
        "pause",
    ):
        assert needle in text, needle


def test_setup_doc_mentions_commands_and_safety_rules() -> None:
    doc = (environment.repository_root() / "docs" / "SETUP.md").read_text(encoding="utf-8")
    for needle in (
        "MoE-Turbo.cmd setup",
        "MoE-Turbo.cmd doctor",
        "MoE-Turbo.cmd bench",
        "uv sync --frozen",
        "upstream\\polystrata.toml",
        "upstream\\llama.toml",
        "models.qwen4_35b_a3b.assets",
        "--reuse",
        "--download",
        "不覆盖",
        "管理员",
    ):
        assert needle in doc, needle
