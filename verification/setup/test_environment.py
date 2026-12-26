"""Environment isolation, drive checks and Python/uv bootstrap tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from windows.setup import environment


def test_localized_environment_keeps_caches_and_temp_in_root(tmp_path: Path) -> None:
    base = {
        "Path": r"C:\Windows\System32",
        "TMP": r"C:\Temp",
        "TEMP": r"C:\Temp",
        "PYTHONPATH": r"C:\other",
        "PYTHONHOME": r"C:\python",
        "HF_HOME": r"C:\Users\me\.cache\huggingface",
    }
    env = environment.localized_environment(tmp_path, base, windows=True, pathsep=";")
    assert env["TMP"] == str(tmp_path / ".work" / "tmp")
    assert env["TEMP"] == str(tmp_path / ".work" / "tmp")
    assert env["UV_CACHE_DIR"] == str(tmp_path / ".work" / "cache" / "uv")
    assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".work" / "python")
    assert env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    assert env["HF_HOME"] == str(tmp_path / ".work" / "cache" / "huggingface")
    assert env["PIP_CACHE_DIR"] == str(tmp_path / ".work" / "cache" / "pip")
    assert env["TIKTOKEN_CACHE_DIR"] == str(tmp_path / ".work" / "cache" / "tiktoken")
    assert env["CUDA_CACHE_PATH"] == str(tmp_path / ".work" / "cache" / "cuda")
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert "Path" not in env
    entries = env["PATH"].split(";")
    assert entries[0] == str(tmp_path / ".venv" / "Scripts")
    assert r"C:\Windows\System32" in entries


def test_runtime_dirs_prepend_supplied_cpp_sdk_and_cuda_wheels(tmp_path: Path) -> None:
    cuda = tmp_path / ".work" / "cuda" / "nvidia" / "cu13" / "bin" / "x86_64"
    cuda.mkdir(parents=True)
    (cuda / "cublas64_13.dll").write_bytes(b"dll")
    nvcc = tmp_path / "cuda-toolkit" / "bin" / "nvcc.exe"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_bytes(b"nvcc")
    env = {"PATH": "", "MOE_NVCC": str(nvcc), "ProgramFiles": r"C:\Program Files"}
    result = environment.localized_environment(tmp_path, env, windows=True, pathsep=";")
    entries = result["PATH"].split(";")
    assert str(cuda) in entries
    assert str(nvcc.parent) in entries


def test_windows_drive_checks() -> None:
    assert environment.windows_drive(r"D:\MoE-Turbo") == "D:"
    assert environment.windows_drive("E:/somewhere") == "E:"
    environment.require_local_volume(r"D:\MoE-Turbo")
    environment.require_local_volume(r"C:\MoE-Turbo")
    with pytest.raises(environment.SetupError, match="本机绝对路径"):
        environment.require_local_volume("relative/dir")
    with pytest.raises(environment.SetupError, match="本机绝对路径"):
        environment.require_local_volume(r"\\server\share\MoE-Turbo")


def test_require_windows_x64() -> None:
    environment.require_windows_x64(os_name="nt", bits=64)
    with pytest.raises(environment.SetupError):
        environment.require_windows_x64(os_name="posix", bits=64)
    with pytest.raises(environment.SetupError):
        environment.require_windows_x64(os_name="nt", bits=32)


def test_uv_lookup_prefers_local_tools_then_path(tmp_path: Path) -> None:
    assert environment.uv_executable(tmp_path, {"PATH": ""}, windows=False) is None
    local = tmp_path / ".work" / "tools" / "uv.exe"
    local.parent.mkdir(parents=True)
    local.write_text("fake")
    assert environment.uv_executable(tmp_path, {"PATH": ""}, windows=True) == local
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    path_uv = bin_dir / ("uv.exe" if os.name == "nt" else "uv")
    path_uv.write_text("#!/bin/sh\n")
    path_uv.chmod(0o755)
    found = environment.uv_executable(tmp_path / "other", {"PATH": str(bin_dir)}, windows=False)
    assert found == path_uv


def test_parse_and_probe_python() -> None:
    assert environment.parse_python_probe("not json") is None
    info = environment.parse_python_probe(
        '{"major":3,"minor":12,"micro":1,"bits":64,"executable":"python.exe"}'
    )
    assert info is not None and info.version == "3.12.1" and info.compatible
    assert not environment.PythonInfo(3, 10, 0, 64, "x").compatible
    assert not environment.PythonInfo(3, 12, 0, 32, "x").compatible
    probed = environment.probe_python(sys.executable)
    assert probed is not None and probed.compatible and probed.bits == 64


def test_ensure_venv_reuses_existing_compatible_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = environment.venv_python(tmp_path, windows=False)
    python.parent.mkdir(parents=True)
    python.write_text("placeholder")
    monkeypatch.setattr(
        environment,
        "probe_python",
        lambda executable, env=None, windows=None: environment.PythonInfo(
            3, 12, 1, 64, str(executable)
        ),
    )
    logs: list[str] = []
    result = environment.ensure_venv(
        tmp_path, os.environ, log=logs.append, windows=False
    )
    assert result == python
    assert any("复用已有独立环境" in line for line in logs)


def test_ensure_venv_rejects_incompatible_or_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = environment.venv_python(tmp_path, windows=False)
    python.parent.mkdir(parents=True)
    python.write_text("placeholder")
    monkeypatch.setattr(
        environment,
        "probe_python",
        lambda *args, **kwargs: environment.PythonInfo(3, 10, 0, 64, str(python)),
    )
    with pytest.raises(environment.SetupError, match="3.11"):
        environment.ensure_venv(tmp_path, os.environ, log=lambda *_: None, windows=False)
    other = tmp_path / "other"
    (other / ".venv").mkdir(parents=True)
    with pytest.raises(environment.SetupError, match="不完整"):
        environment.ensure_venv(other, {"PATH": ""}, log=lambda *_: None, windows=False)


def test_ensure_venv_creates_with_uv_and_reports_missing_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(environment.SetupError, match="uv"):
        environment.ensure_venv(
            tmp_path, {"PATH": ""}, log=lambda *_: None, windows=False
        )
    uv = tmp_path / ".work" / "tools" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("fake")
    calls: list[tuple[list[str], Path, dict]] = []

    def runner(cmd, *, cwd, env):
        calls.append((cmd, cwd, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        environment,
        "probe_python",
        lambda executable, env=None, windows=None: environment.PythonInfo(
            3, 12, 2, 64, str(executable)
        ),
    )
    logs: list[str] = []
    python = environment.ensure_venv(
        tmp_path, {"PATH": ""}, log=logs.append, windows=False, runner=runner
    )
    assert python == environment.venv_python(tmp_path, windows=False)
    assert calls[0][0] == [str(uv), "venv", "--python", "3.12", str(tmp_path / ".venv")]
    assert calls[0][1] == tmp_path
    assert any("已创建独立环境" in line for line in logs)


def test_sync_venv_uses_frozen_lock_and_falls_back_when_offline(tmp_path: Path) -> None:
    python = environment.venv_python(tmp_path, windows=False)
    logs: list[str] = []
    assert not environment.sync_venv(
        tmp_path,
        python,
        {"PATH": ""},
        log=logs.append,
        windows=False,
        imports_ok=lambda: (True, []),
    )
    with pytest.raises(environment.SetupError, match="缺少 Python 依赖"):
        environment.sync_venv(
            tmp_path,
            python,
            {"PATH": ""},
            log=lambda *_: None,
            windows=False,
            imports_ok=lambda: (False, ["uvicorn"]),
        )
    uv = tmp_path / ".work" / "tools" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("fake")
    calls: list[list[str]] = []

    def runner(cmd, *, cwd, env):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    assert environment.sync_venv(
        tmp_path,
        python,
        {"PATH": ""},
        log=logs.append,
        windows=False,
        runner=runner,
        imports_ok=lambda: (False, []),
    )
    assert calls[0] == [str(uv), "sync", "--frozen", "--python", str(python)]

    def failing(cmd, *, cwd, env):
        return SimpleNamespace(returncode=1)

    assert not environment.sync_venv(
        tmp_path,
        python,
        {"PATH": ""},
        log=logs.append,
        windows=False,
        runner=failing,
        imports_ok=lambda: (True, []),
    )
    with pytest.raises(environment.SetupError, match="uv sync --frozen 失败"):
        environment.sync_venv(
            tmp_path,
            python,
            {"PATH": ""},
            log=lambda *_: None,
            windows=False,
            runner=failing,
            imports_ok=lambda: (False, ["uvicorn"]),
        )
