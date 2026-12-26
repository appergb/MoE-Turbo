"""Native setup must never publish a failed generation of the installed programs."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from inference.placement.plan import Machine
from windows.setup import engines, install, selection

HOST = Machine("Windows", "RTX Laptop", 8192, 7800, 32768, 28000, 24, 32, "621.47", "8.9", "i9")
FILES = (
    "strata-poly.exe",
    "strata-vision.exe",
    "profiles/qwen4exp-40x256.prof",
    "poly_logits_dump.exe",
)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_failed_build_never_removes_a_later_installation(tmp_path, monkeypatch):
    native = tmp_path / "build/native"
    stock = tmp_path / "build/upstream"
    for name in FILES[:2]:
        put(stock / name, b"stock")
    selected = selection.plan_selection(tmp_path, HOST, build_native=True)

    @contextmanager
    def publish_after_unlock(root):
        try:
            yield
        finally:
            for name in (*FILES, "independent.txt"):
                put(native / name, b"second installer")

    def failed_build(*args, **kwargs):
        put(native / "strata-poly.exe", b"partial")
        put(native / "user-notes.txt", b"keep")
        raise engines.NativeBuildFailed("partial")

    monkeypatch.setattr(install, "_native_lock", publish_after_unlock)
    monkeypatch.setattr(install, "build_native_engine", failed_build)
    monkeypatch.setattr(install, "ensure_stock_poly", lambda *a, **kw: stock)
    install.install_engine(tmp_path, selected, python=Path("python"), env={})
    assert (native / "user-notes.txt").read_bytes() == b"keep"
    for name in (*FILES, "independent.txt"):
        assert (native / name).read_bytes() == b"second installer"


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("failure", ["link", "interrupt", "unexpected", "empty"])
def test_failed_setup_restores_programs_and_retries(tmp_path: Path, monkeypatch, cached, failure):
    root = tmp_path
    native = root / "build/native"
    stock = root / "build/upstream"
    selection_plan = selection.plan_selection(root, HOST, vulkan_available=False)
    for name in FILES[:2]:
        put(stock / name, b"stock")
    if cached:
        put(native / "CMakeCache.txt", b"existing")
        for name in FILES[1:]:
            put(native / name, b"prior")
    attempts = []

    def build(root, env, **kwargs):
        attempts.append("build")
        for name in FILES:
            put(native / name, b"new")
        if len(attempts) == 1:
            if failure == "link":
                raise engines.NativeBuildFailed("link failed")
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "unexpected":
                raise OSError("interrupted")
            put(native / "strata-poly.exe", b"")
        return native

    monkeypatch.setattr(install, "build_native_engine", build)
    monkeypatch.setattr(install, "ensure_stock_poly", lambda *a, **kw: stock)

    def run():
        return install.install_engine(
            root, selection_plan, python=Path("python"), env={}, log=lambda *_: None
        )

    if failure in ("interrupt", "unexpected"):
        with pytest.raises(KeyboardInterrupt if failure == "interrupt" else OSError):
            run()
    else:
        assert run().kind == "stock"
    assert not (native / "strata-poly.exe").exists()
    assert not engines.native_ready(root)
    assert engines.inspect_engine(root, "poly").kind == "stock"
    assert all((stock / n).read_bytes() == b"stock" for n in FILES[:2])
    if cached:
        assert (native / "CMakeCache.txt").read_bytes() == b"existing"
        assert all((native / n).read_bytes() == b"prior" for n in FILES[1:])
    else:
        assert not any((native / n).exists() for n in FILES)
    assert run().kind == "native"
    assert attempts == ["build", "build"]
    assert all((native / n).read_bytes() == b"new" for n in FILES)
    assert not list((root / ".work/tmp").glob("before-rebuild-*"))


@pytest.mark.parametrize("empty", FILES[:2])
def test_empty_native_binary_is_not_ready(tmp_path, empty):
    for name in FILES[:2]:
        put(tmp_path / "build/native" / name, b"" if name == empty else b"other")
    assert not engines.native_ready(tmp_path)
    assert not engines.inspect_engine(tmp_path, "poly").ready


def test_setup_stages_locked_source_only_for_real_compilation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from upstream import prepare

    root = tmp_path
    source = root / ".work/upstream/polystrata"
    native = root / "build/native"
    stock = root / "build/upstream"
    for name in FILES[:2]:
        put(stock / name, b"stock")
    header = source / "engine/src/poly/feature.hpp"
    put(header, b"stale")
    calls = []

    @contextmanager
    def lock(root):
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("leave")

    def stage(tree):
        assert tree == source and calls[-1] == "enter"
        calls.append("overlay")
        header.write_bytes(b"fresh")

    class Compile:
        stdout = ()

        def __init__(self, *args, **kwargs):
            assert header.read_bytes() == b"fresh"
            calls.append("compile")
            for name in FILES:
                put(native / name, b"program")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(install, "_native_lock", lock, raising=False)
    monkeypatch.setattr(prepare, "overlay", stage)
    monkeypatch.setattr(install, "ensure_stock_poly", lambda *a, **kw: stock)
    monkeypatch.setattr(engines.subprocess, "Popen", Compile)
    monkeypatch.setattr(
        engines, "toolchain_state", lambda *a: SimpleNamespace(ready=False, problems=("missing",))
    )
    chosen = selection.plan_selection(root, HOST, vulkan_available=False)

    def run(force_stock=False):
        return install.install_engine(
            root,
            chosen,
            python=Path("python"),
            env={},
            force_stock=force_stock,
            log=lambda *a: None,
        )

    assert run(force_stock=True).kind == "stock"
    assert calls == ["enter", "leave"]
    assert run().kind == "stock"
    assert "overlay" not in calls and "compile" not in calls
    calls.clear()
    monkeypatch.setattr(
        engines,
        "toolchain_state",
        lambda *a: engines.Toolchain(None, None, None, None, None, True, ()),
    )
    assert run().kind == "native"
    assert calls == ["enter", "overlay", "compile", "leave"]
    assert run().kind == "native"
    assert calls == ["enter", "overlay", "compile", "leave", "enter", "leave"]
