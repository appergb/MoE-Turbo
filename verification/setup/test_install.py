"""Setup orchestration, source staging and engine selection tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.placement.plan import Machine
from windows.setup import install
from windows.setup.engines import EngineInfo, NativeBuildFailed, NativeBuildUnavailable
from windows.setup.selection import Selection, plan_selection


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


def make_selection(backend: str) -> Selection:
    return Selection(
        backend=backend,
        explicit_backend=False,
        recommended_backend=backend,
        plan_exists=False,
        plan={},
        draft="dflash2" if backend == "poly" else "off",
        drafter="draft",
        quantization="ud-q4-k-xl",
        weights_group="weights",
        asset_groups=("encoder", "weights", "vision"),
    )


def test_ensure_source_tree_reuses_existing_without_runner(tmp_path: Path) -> None:
    server = tmp_path / ".work" / "upstream" / "polystrata" / "terminal" / "serve"
    server.mkdir(parents=True)
    (server / "server.py").write_text("# pinned source")
    logs: list[str] = []

    def runner(*args, **kwargs):
        raise AssertionError("runner must not run for an existing source tree")

    result = install.ensure_source_tree(
        tmp_path, Path("python"), {"PATH": ""}, log=logs.append, runner=runner
    )
    assert result == tmp_path / ".work" / "upstream" / "polystrata"
    assert any("复用已有上游源码" in line for line in logs)


def test_ensure_source_tree_requires_git_and_runs_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(install, "find_git", lambda root, env: None)
    with pytest.raises(install.SetupError, match="git"):
        install.ensure_source_tree(
            tmp_path,
            Path("python"),
            {"PATH": ""},
            log=lambda *_: None,
            runner=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no runner")),
        )

    monkeypatch.setattr(install, "find_git", lambda root, env: Path("/fake/git"))
    calls: list[tuple[list[str], Path]] = []

    def runner(cmd, *, cwd, env):
        calls.append((list(cmd), cwd))
        server = tmp_path / ".work" / "upstream" / "polystrata" / "terminal" / "serve"
        server.mkdir(parents=True, exist_ok=True)
        (server / "server.py").write_text("# patched source")
        return SimpleNamespace(returncode=0)

    result = install.ensure_source_tree(
        tmp_path, Path("python"), {"PATH": ""}, log=lambda *_: None, runner=runner
    )
    assert result == tmp_path / ".work" / "upstream" / "polystrata"
    assert calls == [([str(Path("python")), str(tmp_path / "upstream" / "prepare.py")], tmp_path)]


def test_ensure_source_tree_failure_cleans_own_partial_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(install, "find_git", lambda root, env: Path("/fake/git"))

    def runner(cmd, *, cwd, env):
        partial = tmp_path / ".work" / "upstream" / "polystrata"
        partial.mkdir(parents=True, exist_ok=True)
        (partial / "partial.txt").write_text("x")
        return SimpleNamespace(returncode=1)

    with pytest.raises(install.SetupError, match="准备上游源码失败"):
        install.ensure_source_tree(
            tmp_path, Path("python"), {"PATH": ""}, log=lambda *_: None, runner=runner
        )
    assert not (tmp_path / ".work" / "upstream" / "polystrata").exists()


def test_install_engine_reuses_native_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = tmp_path / "build" / "native"
    native.mkdir(parents=True)
    (native / "strata-poly.exe").write_bytes(b"poly")
    (native / "strata-vision.exe").write_bytes(b"vision")
    monkeypatch.setattr(
        install,
        "build_native_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must reuse")),
    )
    monkeypatch.setattr(
        install,
        "ensure_stock_poly",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must reuse")),
    )
    logs: list[str] = []
    info = install.install_engine(
        tmp_path,
        make_selection("poly"),
        python=Path("python"),
        env={},
        log=logs.append,
    )
    assert info.kind == "native" and info.ready
    assert any("复用已有本地构建引擎" in line for line in logs)


def test_install_engine_falls_back_to_stock_when_toolchain_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args, **kwargs):
        raise NativeBuildUnavailable("缺少 MSVC + CUDA")

    def stock(root, *, env, python, log, runner=None):
        folder = root / "build" / "upstream"
        folder.mkdir(parents=True)
        (folder / "strata-poly.exe").write_bytes(b"poly")
        (folder / "strata-vision.exe").write_bytes(b"vision")
        return folder

    monkeypatch.setattr(install, "build_native_engine", unavailable)
    monkeypatch.setattr(install, "ensure_stock_poly", stock)
    logs: list[str] = []
    info = install.install_engine(
        tmp_path,
        make_selection("poly"),
        python=Path("python"),
        env={},
        log=logs.append,
    )
    assert info.kind == "stock" and info.ready
    assert any("回退到锁文件锁定的 stock CUDA 引擎" in line for line in logs)


def test_install_engine_force_stock_skips_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        install,
        "build_native_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("--stock skips build")),
    )

    def stock(root, *, env, python, log, runner=None):
        calls.append("stock")
        folder = root / "build" / "upstream"
        folder.mkdir(parents=True)
        (folder / "strata-poly.exe").write_bytes(b"poly")
        (folder / "strata-vision.exe").write_bytes(b"vision")
        return folder

    monkeypatch.setattr(install, "ensure_stock_poly", stock)
    info = install.install_engine(
        tmp_path,
        make_selection("poly"),
        python=Path("python"),
        env={},
        force_stock=True,
        log=lambda *_: None,
    )
    assert info.kind == "stock"
    assert calls == ["stock"]


def test_install_engine_cleans_fresh_partial_build_before_stock_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def partial_build(root, env, *, log=print):
        native = root / "build" / "native"
        native.mkdir(parents=True)
        (native / "strata-poly.exe").write_bytes(b"partial")
        raise NativeBuildFailed("vision build failed")

    def stock(root, *, env, python, log, runner=None):
        folder = root / "build" / "upstream"
        folder.mkdir(parents=True)
        (folder / "strata-poly.exe").write_bytes(b"poly")
        (folder / "strata-vision.exe").write_bytes(b"vision")
        return folder

    monkeypatch.setattr(install, "build_native_engine", partial_build)
    monkeypatch.setattr(install, "ensure_stock_poly", stock)
    logs: list[str] = []
    info = install.install_engine(
        tmp_path,
        make_selection("poly"),
        python=Path("python"),
        env={},
        log=logs.append,
    )
    assert info.kind == "stock" and info.ready
    assert not (tmp_path / "build" / "native").exists()
    assert any("清理" in line for line in logs)


def test_install_engine_incomplete_native_does_not_fall_back_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = tmp_path / "build" / "native"
    native.mkdir(parents=True)
    (native / "strata-poly.exe").write_bytes(b"poly")
    monkeypatch.setattr(
        install,
        "build_native_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(NativeBuildUnavailable("no compiler")),
    )
    monkeypatch.setattr(
        install,
        "ensure_stock_poly",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("stock would be shadowed")),
    )
    with pytest.raises(install.SetupError, match="不完整"):
        install.install_engine(
            tmp_path,
            make_selection("poly"),
            python=Path("python"),
            env={},
            log=lambda *_: None,
        )


def test_install_engine_llama_uses_locked_backend_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def llama(root, backend, *, env=None, log=print):
        called.append(backend)
        folder = root / "build" / ("llama" if backend == "llama-cuda" else backend)
        folder.mkdir(parents=True)
        (folder / "llama.dll").write_bytes(b"dll")
        (folder / "ggml.dll").write_bytes(b"ggml")
        (folder / "ggml-base.dll").write_bytes(b"base")
        (folder / "ggml-vulkan.dll").write_bytes(b"vulkan")
        return folder

    monkeypatch.setattr(install, "ensure_llama_engine", llama)
    logs: list[str] = []
    info = install.install_engine(
        tmp_path,
        make_selection("llama-vulkan"),
        python=Path("python"),
        env={},
        log=logs.append,
    )
    assert called == ["llama-vulkan"]
    assert info.kind == "llama" and info.ready
    assert info.folder == tmp_path / "build" / "llama-vulkan"


def test_run_setup_orchestrates_steps_and_never_overwrites_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    selection = make_selection("poly")
    selection = Selection(
        **{
            **selection.__dict__,
            "draft": "dflash2",
            "asset_groups": ("encoder", "weights", "vision", "draft"),
        }
    )
    monkeypatch.setattr(install, "require_windows_x64", lambda: None)
    monkeypatch.setattr(install, "require_local_volume", lambda path: None)
    monkeypatch.setattr(install, "prepare_work_dirs", lambda root: calls.append("dirs"))
    monkeypatch.setattr(install, "apply_environment", lambda root: calls.append("env"))

    def ensure_venv(root, env, log):
        calls.append("venv")
        return tmp_path / ".venv" / "Scripts" / "python.exe"

    def sync_venv(root, python, env, log):
        calls.append("sync")
        return True

    monkeypatch.setattr(install, "ensure_venv", ensure_venv)
    monkeypatch.setattr(install, "sync_venv", sync_venv)
    monkeypatch.setattr(install, "probe_host", lambda: make_host())
    monkeypatch.setattr(install, "plan_selection", lambda root, host, **kwargs: selection)
    monkeypatch.setattr(install, "missing_asset_bytes", lambda root, groups: 0)

    def source(root, python, env, log):
        calls.append("source")
        return tmp_path / ".work" / "upstream" / "polystrata"

    def engine(root, chosen, **kwargs):
        calls.append(("engine", chosen.backend, kwargs.get("force_stock")))
        return EngineInfo(
            "poly", "native", tmp_path / "build" / "native", tmp_path / "x.exe", True
        )

    def assets(root, groups, **kwargs):
        calls.append(("assets", tuple(groups), kwargs.get("download"), kwargs.get("reuse")))

    monkeypatch.setattr(install, "ensure_source_tree", source)
    monkeypatch.setattr(install, "install_engine", engine)
    monkeypatch.setattr(install, "ensure_assets", assets)
    monkeypatch.setattr(install, "select_reader", lambda *args: None)

    def vision(root, env, *, source, download, log):
        calls.append(("vision", source, download))
        return tmp_path / "vision.exe"

    monkeypatch.setattr(install, "ensure_cpu_vision", vision)
    logs: list[str] = []
    code = install.run_setup(
        tmp_path,
        install.SetupOptions(reuse=("D:\\models",), download=False, stock=True),
        log=logs.append,
    )
    assert code == 0
    assert calls[:4] == ["dirs", "env", "venv", "sync"]
    assert ("engine", "poly", True) in calls
    assert ("vision", tmp_path / ".work/upstream/polystrata", False) in calls
    assert ("assets", ("encoder", "weights", "vision", "draft"), False, ("D:\\models",)) in calls
    plan = tmp_path / ".runtime" / "plan.json"
    assert json.loads(plan.read_text(encoding="utf-8")) == {"backend": "poly"}
    assert any("安装完成" in line for line in logs)

    plan.write_text('{"backend": "poly", "context": 65536}\n', encoding="utf-8")
    calls.clear()
    monkeypatch.setattr(install, "select_reader", lambda *args: tmp_path / "native.exe")
    code = install.run_setup(tmp_path, install.SetupOptions(), log=lambda *_: None)
    assert code == 0
    assert not any(isinstance(item, tuple) and item[0] == "vision" for item in calls)
    assert plan.read_text(encoding="utf-8") == '{"backend": "poly", "context": 65536}\n'


def test_install_engine_with_real_plan_selection(tmp_path: Path) -> None:
    chosen = plan_selection(tmp_path, make_host(), vulkan_available=False)
    assert chosen.backend == "poly"
