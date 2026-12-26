"""Simulate local tools only. No real compiler, CUDA adapter, or service is required."""

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from verification.machine.test_memory_cache import HOST, RECORD
from verification.machine.transfer.test_transfer import synthetic_report_dict
from windows.launch.composition import Application
from windows.machine import measure, transfer
from windows.maintenance import operator
from windows.setup import engines, environment, install

CPU = "machine_bandwidth"
GPU = "machine_transfer"


def program(root, target, content=b"valid"):
    exe = root / "build/contracts" / f"{target}.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(content)
    return exe


@pytest.fixture
def app(tmp_path, monkeypatch):
    root = tmp_path / "local setup"
    result = Application(root)
    monkeypatch.setattr(result, "machine", lambda: HOST)

    @contextmanager
    def lock(path):
        assert path == root
        assert (path / ".runtime").is_dir()
        yield

    monkeypatch.setattr(operator, "service_lock", lock)
    monkeypatch.setattr(
        measure,
        "_query",
        lambda *args: json.dumps(
            {
                "avx2": 1,
                "vnni": 1,
                "avx512": 0,
                "avx512" + "vnni": 0,
                "read_gb_s": RECORD["read_gb_s"],
            }
        ),
    )

    def simulate_gpu(self, args, **kwargs):
        assert args[1:3] == ["--device", "0"]
        return transfer.CommandResult(0, json.dumps(synthetic_report_dict(synthetic=False)), "")

    monkeypatch.setattr(transfer.SubprocessRunner, "run", simulate_gpu)
    return result


def fake_build(app, monkeypatch, *, cuda=True, failed=False, omit=None):
    commands = []
    root = app.root
    nvcc = root / "CUDA/bin/nvcc.exe" if cuda else None
    tools = engines.Toolchain(
        root / "setup_x64.bat", None, nvcc, root / "cmake.exe", root / "ninja.exe", True, ()
    )
    monkeypatch.setattr(engines, "toolchain_state", lambda *args, **kwargs: tools)

    def capture(cmd, *, cwd, env, timeout):
        script = Path(cmd[-1])
        body = script.read_text("utf-8")
        assert cwd == root and env["TMP"] == str(root / ".work/tmp")
        assert script.is_relative_to(root / ".work/tmp")
        assert "setup_x64.bat" in body and "BUILD_TESTING=OFF" in body
        assert "build/native" not in body and "build/contracts" not in body
        assert 0 < timeout <= 600
        commands.append(body)
        for target in (CPU, GPU):
            if target in body and target != omit:
                (script.parent / (target + ".exe")).write_bytes(b"new")
        return (1, "", "simulated failure") if failed else (0, "", "")

    monkeypatch.setattr(environment, "capture", capture)
    return commands


@pytest.mark.parametrize("missing", [(CPU, GPU), (CPU,), (GPU,), ()])
def test_manual_calibrate_builds_only_missing_targets_and_preserves_user_build(
    app, monkeypatch, missing
):
    for target in (CPU, GPU):
        program(app.root, target, b"" if target in missing else b"user")
    build = app.root / "build/contracts"
    (build / "CMakeCache.txt").write_bytes(b"private")
    commands = fake_build(app, monkeypatch)
    report = app.calibrate()
    assert report["threads"] == 16 and "transfer" in report
    assert len(commands) == int(bool(missing))
    for target in (CPU, GPU):
        assert (build / (target + ".exe")).read_bytes() == (
            b"new" if target in missing else b"user"
        )
        if missing:
            assert (target in commands[0]) == (target in missing)
    if missing:
        assert ("MOE_ENABLE_CUDA_TRANSFER=ON" in commands[0]) == (GPU in missing)
    assert (build / "CMakeCache.txt").read_bytes() == b"private"
    assert list((app.root / ".work/tmp").iterdir()) == []


def test_cpu_only_build_without_nvcc(app, monkeypatch):
    monkeypatch.setattr(app, "machine", lambda: replace(HOST, architecture="", gpu="", total_mib=0))
    commands = fake_build(app, monkeypatch, cuda=False)
    assert app.calibrate()["threads"] == 16
    assert CPU in commands[0] and GPU not in commands[0]
    assert "MOE_ENABLE_CUDA_TRANSFER=OFF" in commands[0]


@pytest.mark.parametrize("fail", [True, False])
def test_failed_or_incomplete_build_never_publishes_partial_tools(app, monkeypatch, fail):
    fake_build(app, monkeypatch, failed=fail, omit=None if fail else GPU)
    with pytest.raises(RuntimeError):
        app.calibrate()
    assert not list((app.root / "build/contracts").glob("*.exe"))
    assert not list((app.root / ".work/tmp").iterdir())
    assert not list((app.root / ".runtime").glob("*calibration.json"))


def test_cache_hit_requires_no_program_no_compiler_and_no_new_samples(app, monkeypatch):
    for target in (CPU, GPU):
        program(app.root, target)
    app.calibrate()
    for exe in (app.root / "build/contracts").glob("*.exe"):
        exe.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("should not measure or compile")

    monkeypatch.setattr(engines, "toolchain_state", unexpected)
    monkeypatch.setattr(measure, "_query", unexpected)
    monkeypatch.setattr(transfer.SubprocessRunner, "run", unexpected)
    app.calibrate_if_needed(HOST)


@pytest.mark.parametrize("cached", [GPU, CPU])
def test_auto_calibration_supplies_only_the_missing_half(app, monkeypatch, cached):
    for target in (CPU, GPU):
        program(app.root, target)
    app.calibrate()
    ram = app.root / ".runtime/calibration.json"
    gpu = transfer.default_cache_path(app.root)
    (ram if cached == GPU else gpu).unlink()
    (app.root / "build/contracts" / (cached + ".exe")).unlink()
    monkeypatch.setattr(
        engines,
        "toolchain_state",
        lambda *args, **kwargs: pytest.fail("rebuilding a valid cached helper"),
    )
    app.calibrate_if_needed(HOST)
    assert measure.cached_bandwidth(app.root, HOST) is not None
    assert transfer.load_cached_calibration(gpu, HOST) is not None


def test_busy_provider_declines_explicit_calibration_and_auto_step_skips(app, monkeypatch):
    @contextmanager
    def busy(root):
        raise RuntimeError("occupied")
        yield

    monkeypatch.setattr(operator, "service_lock", busy)
    monkeypatch.setattr(app, "machine", lambda: pytest.fail("probed while serving"))
    with pytest.raises(RuntimeError, match="occupied"):
        app.calibrate()
    log = []
    app.calibrate_if_needed(log=log.append)
    assert any("occupied" in text for text in log)


def test_invalid_gpu_rejects_transient_ram_report_and_preserves_user_files(app, monkeypatch):
    for target in (CPU, GPU):
        program(app.root, target)
    app.calibrate()
    directory = app.root / ".runtime"
    plan = directory / "plan.json"
    plan.write_bytes(b'{"threads":7,"context":65536}')
    old = {p: p.read_bytes() for p in directory.glob("*.json")}
    monkeypatch.setattr(
        app, "machine", lambda: replace(HOST, cpu="different CPU", architecture="8.6")
    )
    with pytest.raises(RuntimeError, match="adapter"):
        app.calibrate()
    assert {p: p.read_bytes() for p in directory.glob("*.json")} == old


@pytest.mark.parametrize(
    ("kind", "stock", "count"),
    [("native", False, 1), ("native", True, 0), ("stock", False, 0), ("llama", False, 0)],
)
def test_setup_only_after_successful_native_install(app, monkeypatch, kind, stock, count):
    from verification.setup.test_install import make_selection

    root = app.root
    if kind == "native":
        native = root / "build/native"
        native.mkdir(parents=True)
        for name in ("strata-poly.exe", "strata-vision.exe"):
            (native / name).write_bytes(b"valid")
    selection = make_selection("poly" if kind != "llama" else "llama-cpu")
    for name in (
        "require_windows_x64",
        "require_local_volume",
        "apply_environment",
        "sync_venv",
        "print_summary",
    ):
        monkeypatch.setattr(install, name, lambda *a, **k: None)
    monkeypatch.setattr(install, "probe_host", lambda: HOST)
    monkeypatch.setattr(install, "plan_selection", lambda *a, **k: selection)
    monkeypatch.setattr(install, "missing_asset_bytes", lambda *a: 0)
    monkeypatch.setattr(install, "ensure_venv", lambda *a, **kw: root / "python.exe")
    monkeypatch.setattr(install, "ensure_source_tree", lambda *a, **kw: root / "source")
    monkeypatch.setattr(
        install,
        "install_engine",
        lambda *a, **kw: engines.EngineInfo(selection.backend, kind, root, app.exe, True),
    )
    monkeypatch.setattr(install, "select_reader", lambda *a: root / "reader.exe")
    events = []
    monkeypatch.setattr(install, "ensure_assets", lambda *a, **k: events.append("assets"))

    def auto(self, host, **kwargs):
        assert self.root == root and host is HOST
        events.append("calibrate")

    monkeypatch.setattr(Application, "calibrate_if_needed", auto)
    assert install.run_setup(root, install.SetupOptions(stock=stock), log=lambda *a: None) == 0
    assert events == ["assets"] + ["calibrate"] * count


def test_successful_rebuild_can_calibrate_without_nested_service_lock(app, monkeypatch):
    from windows.setup import rebuild

    events = []

    @contextmanager
    def lock(root):
        assert not events or events[-1] == "unlock"
        events.append("locked")
        try:
            yield
        finally:
            events.append("unlock")

    monkeypatch.setattr(operator, "service_lock", lock)
    monkeypatch.setattr(rebuild, "rebuild", lambda root, *a, **k: root / "build/native")
    commands = fake_build(app, monkeypatch)
    assert app.rebuild_native() == app.root / "build/native"
    assert events == ["locked", "unlock"] * 2 and len(commands) == 1


def test_auto_failure_does_not_hide_interrupt(app, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(measure, "_query", interrupted)
    program(app.root, CPU)
    program(app.root, GPU)
    with pytest.raises(KeyboardInterrupt):
        app.calibrate_if_needed(HOST)


def test_auto_build_failure_leaves_engine_and_plan_intact_and_can_retry(app, monkeypatch):
    folder = app.root / "build/native"
    folder.mkdir(parents=True)
    engine = folder / "strata-poly.exe"
    engine.write_bytes(b"new engine")
    plan = app.root / ".runtime/plan.json"
    plan.parent.mkdir()
    plan.write_bytes(b'{"threads":7}')
    fake_build(app, monkeypatch, failed=True)
    messages = []
    app.calibrate_if_needed(HOST, log=messages.append)
    assert any("simulated failure" in line for line in messages)
    assert not list(plan.parent.glob("*calibration.json"))
    fake_build(app, monkeypatch)
    app.calibrate_if_needed(HOST, log=messages.append)
    assert measure.cached_bandwidth(app.root, HOST) is not None
    assert plan.read_bytes() == b'{"threads":7}' and engine.read_bytes() == b"new engine"


def test_manual_cpu_result_is_kept_when_cuda_compiler_unavailable(app, monkeypatch):
    commands = fake_build(app, monkeypatch, cuda=False)
    result = app.calibrate()
    assert result["threads"] == 16 and "transfer_unavailable" in result
    assert CPU in commands[0] and GPU not in commands[0]
    assert not transfer.default_cache_path(app.root).exists()


def test_ordinary_probe_does_not_measure_or_build(app, monkeypatch):
    from windows.machine import probe

    monkeypatch.setattr(probe, "probe", lambda: HOST)
    monkeypatch.setattr(measure, "_query", lambda *a: pytest.fail("unexpected calibration"))
    monkeypatch.setattr(engines, "toolchain_state", lambda *a, **k: pytest.fail("unexpected build"))
    assert Application(app.root).machine() == HOST
    assert not (app.root / ".runtime").exists()
