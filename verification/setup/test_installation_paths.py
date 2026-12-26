"""Windows bootstrap boundary checks with real resolution, no engine execution or network."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.execute.polystrata import upstream
from inference.placement.plan import Machine, Plan, recommend
from models.qwen4_35b_a3b.assets import group_assets
from moe_turbo import load
from verification.setup.vision.test_cpu_vision import make_pe
from windows.launch import __main__ as launch
from windows.launch.composition import Application
from windows.maintenance import operator
from windows.setup import environment, install, selection, service
from windows.setup.vision.paths import cpu_vision_exe
from windows.setup.vision.selection import select_reader

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / ".work/upstream/polystrata"
if not (SOURCE / "terminal/serve/server.py").is_file():
    SOURCE = ROOT / ".work/polystrata"
HOST = Machine(
    "Windows",
    "RTX 4070 Laptop",
    8192,
    7800,
    32768,
    28000,
    24,
    32,
    "621.47",
    "8.9",
    "i9",
    bandwidth_gbs=48,
    isa=("avx2",),
)
CPU = replace(HOST, gpu="Intel Graphics", total_mib=0, free_mib=0, driver="", architecture="")


def put(file: Path, data: bytes = b"fixture"):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return file


def save(root, data):
    return put(root / ".runtime/plan.json", json.dumps(data).encode("utf-8-sig"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kw):
        raise AssertionError("no network or process execution in synthetic install checks")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / ".work/cache/tiktoken"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(selection, "vulkan_loader_available", lambda: False)
    monkeypatch.setattr(Application, "machine", lambda self: HOST)


def make_cpu(root, monkeypatch):
    env = {"PATH": str(root / "empty")}
    put(root / ".work/upstream/polystrata/terminal/serve/server.py")
    save(root, {"backend": "llama-cpu"})
    folder = root / "build/llama-cpu"
    for name in ("llama.dll", "ggml.dll", "ggml-base.dll"):
        put(folder / name)
    digest = hashlib.sha256(b"fixture").hexdigest()
    put(root / "upstream/llama.toml", f'dll_sha256 = "{digest}"\n'.encode())
    monkeypatch.setattr(service, "core_imports_ok", lambda *a, **kw: (True, []))
    monkeypatch.setattr(service, "probe_host", lambda: CPU)
    monkeypatch.setattr(service, "asset_report", lambda *a: [SimpleNamespace(state="valid-cached")])
    return env


def test_ready_requires_temporal_reader_before_double_click(tmp_path, monkeypatch):
    env = make_cpu(tmp_path, monkeypatch)
    assert select_reader(tmp_path, "llama-cpu", None) is None
    with pytest.raises(RuntimeError, match="视觉"):
        Application(tmp_path).vision(Plan(backend="llama-cpu", draft="off"))
    assert not service.quick_ready(tmp_path)
    with pytest.raises(environment.SetupError, match="视觉"):
        service.inspect_ready(tmp_path, host=CPU, env=env)
    put(cpu_vision_exe(tmp_path), make_pe())
    assert service.quick_ready(tmp_path)


def test_ready_requires_ggml_base_before_launch(tmp_path, monkeypatch):
    env = make_cpu(tmp_path, monkeypatch)
    put(cpu_vision_exe(tmp_path), make_pe())
    assert service.quick_ready(tmp_path)
    (tmp_path / "build/llama-cpu/ggml-base.dll").unlink()
    with pytest.raises(environment.SetupError, match="ggml-base"):
        service.inspect_ready(tmp_path, host=CPU, env=env)


@pytest.mark.parametrize(
    "bad",
    [
        {"context": True},
        {"context": "65536"},
        {"concurrency": 1.5},
        {"unknown_option": 42},
        {"backend": "llama-cpu", "kv": "k8v4"},
        {"threads": 513},
    ],
)
def test_setup_rejects_the_same_invalid_settings_as_runtime(tmp_path, bad):
    file = save(tmp_path, bad)
    original = file.read_bytes()
    with pytest.raises((ValueError, TypeError)):
        Application(tmp_path).installed_plan({})
    with pytest.raises(environment.SetupError, match="plan.json"):
        selection.plan_selection(tmp_path, HOST, vulkan_available=False)
    assert file.read_bytes() == original


def via_service(root, monkeypatch):
    commands = []

    def fake_spawn(argv, **kwargs):
        assert kwargs["cwd"] == root
        commands.append(argv)
        return SimpleNamespace(pid=1234)

    states = iter([{"phase": "stopped"}, {"phase": "ready", "pid": 1234}])
    monkeypatch.setattr(operator, "status", lambda root: next(states))
    monkeypatch.setattr(subprocess, "Popen", fake_spawn)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0, raising=False)
    assert operator.command(root, "start")["phase"] == "ready"
    plans = []
    monkeypatch.setattr(Application, "serve", lambda self, args, host, plan: plans.append(plan))
    monkeypatch.setattr(sys, "argv", ["windows.launch", *commands[0][4:]])
    with chdir(root):
        assert launch.main() == 0
    return plans[0]


def via_bench(root, monkeypatch, extra):
    argv = service.bench_argv(root, extra)
    plans = []

    def capture(app, options):
        plans.append(launch.select_plan(options, app.machine(), native_storage=app.native_storage))
        return 0

    monkeypatch.setattr(launch, "benchmark", capture)
    monkeypatch.setattr(sys, "argv", ["windows.launch", *argv[3:]])
    with chdir(root):
        assert launch.main() == 0
    return plans[0]


def test_cpu_fallback_used_by_setup_service_source_and_plain_bench(tmp_path, monkeypatch):
    choice = selection.plan_selection(tmp_path, CPU, vulkan_available=False)
    assert choice.backend == "llama-cpu"
    assert selection.write_default_plan(tmp_path, choice.backend)
    monkeypatch.setattr(Application, "machine", lambda self: CPU)
    selected = Application(tmp_path).installed_plan({})
    assert selected.backend == choice.backend
    assert via_service(tmp_path, monkeypatch) == selected
    override = put(tmp_path / "explicit.json", b'{"backend":"llama-vulkan"}')
    assert via_bench(tmp_path, monkeypatch, ["--plan", str(override)]).backend == "llama-vulkan"
    assert via_bench(tmp_path, monkeypatch, []).backend == choice.backend


@pytest.mark.parametrize("vram", [6144, 8192, 12288, 24576])
def test_hardware_choices_and_service_read_installation(tmp_path, monkeypatch, vram):
    host = replace(HOST, total_mib=vram, free_mib=vram - 392)
    monkeypatch.setattr(Application, "machine", lambda self: host)
    put(tmp_path / "build/native/strata-poly.exe")
    selected = selection.plan_selection(tmp_path, host, vulkan_available=False)
    assert selected.backend == "poly"
    expected = ("encoder", "weights", "vision") + (("draft",) if vram > 6144 else ())
    assert selected.asset_groups == expected
    assert [len(group_assets(g)) for g in expected] == [6, 2, 1] + ([2] if vram > 6144 else [])
    assert selection.write_default_plan(tmp_path, selected.backend)
    assert via_service(tmp_path, monkeypatch) == recommend(host, 32768, native_storage=True)
    file = save(tmp_path, {"backend": "poly", "context": 1048576, "threads": 6, "kv": "q8_0"})
    saved = file.read_bytes()
    app = Application(tmp_path)
    plan = app.installed_plan({})
    assert plan.context == 1048576 and plan.threads == 6 and plan.kv == "q8_0"
    assert via_service(tmp_path, monkeypatch) == plan
    assert file.read_bytes() == saved


class Worker:
    def __init__(self, exe, args, *, cwd, log, env, exact_top_k):
        self.env = env
        self.max_context = int(args[args.index("--max-context") + 1])
        self.batch = 1
        self.closed = 0
        self.info = {"grammar": 0}

    def generate(self, ids, limit, sampling, cancel, **kwargs):
        self.last = {
            "prompt_tokens": len(ids),
            "generated": len(self.tokens),
            "prompt_read": len(ids),
            "reused": 0,
            "prompt_ms": 2.0,
            "decode_ms": 1.0,
            "finish": "stop",
        }
        yield from self.tokens

    def close(self):
        self.closed += 1


@pytest.mark.parametrize("target", ["engine", "vision"])
def test_standalone_python_uses_installation_cuda_without_mutating_process(
    tmp_path, monkeypatch, target
):
    if (
        not (SOURCE / "terminal/serve/server.py").is_file()
        or not (ROOT / ".runtime/model/encoder/tiktoken.model").is_file()
    ):
        pytest.skip("The isolated reader test needs pinned PolyStrata and Qwen encoding assets")
    dll = tmp_path / ".work/cuda/nvidia/cu13/bin/x86_64"
    for name in ("cudart64_13.dll", "cublas64_13.dll"):
        put(dll / name)
    put(tmp_path / "build/upstream/strata-poly.exe")
    put(tmp_path / "build/upstream/strata-vision.exe", make_pe())
    shutil.copytree(ROOT / ".runtime/model/encoder", tmp_path / ".runtime/model/encoder")
    save(tmp_path, {"backend": "poly", "draft": "off", "threads": 6})
    source = upstream(SOURCE)

    class Vision:
        def __init__(self, config, env=None):
            self.env = env or {}
            self.closed = 0

        def close(self):
            self.closed += 1

    monkeypatch.setattr(source, "Vision", Vision)
    monkeypatch.setattr(source, "StrataEngine", Worker)
    verified = []
    monkeypatch.setattr(Application, "verify", lambda self, *groups: verified.extend(groups))
    before = dict(os.environ)
    service_env = environment.localized_environment(
        tmp_path, dict(os.environ), windows=True, pathsep=";"
    )
    assert str(dll) in service_env["PATH"].split(";")
    assert str(dll) not in before["PATH"]
    with load(root=tmp_path, source=SOURCE) as model:
        worker = model.runtime.executor.worker
        worker.tokens = model.runtime.codec.tokenize_segment("OK")
        assert model.generate("hello", effort="off").text == "OK"
        assert model.plan.threads == 6 and not model.plan.kv_warm_mib
        model.runtime.media._start()
        reader = model.runtime.media._reader
    assert os.environ == before
    assert worker.closed == reader.closed == 1
    assert verified == ["weights", "vision"]
    child_env = (worker if target == "engine" else reader).env
    assert str(dll) in child_env.get("PATH", ""), (target, "local CUDA directory missing")
    assert child_env.get("TMP") == str(tmp_path / ".work/tmp")


def test_offline_hardlink_reuse_does_not_require_second_copy_of_model(tmp_path, monkeypatch):
    from models.qwen4_35b_a3b.assets import Asset, prepare
    from windows.setup import assets

    root = tmp_path / "install"
    source = tmp_path / "source"
    payload = b"fake weight for same-volume hardlink" * 256
    original = put(source / "fixture.gguf", payload)
    digest = hashlib.sha256(payload).hexdigest()

    def fixture(group):
        return (Asset(group, "fixture", "test", original.name, len(payload), digest),)

    monkeypatch.setattr(assets, "group_assets", fixture)
    monkeypatch.setattr(install, "require_windows_x64", lambda: None)
    monkeypatch.setattr(install, "require_local_volume", lambda path: None)
    monkeypatch.setattr(install, "apply_environment", lambda root: {})
    monkeypatch.setattr(install, "ensure_venv", lambda *a, **kw: Path(sys.executable))
    monkeypatch.setattr(install, "sync_venv", lambda *a, **kw: True)
    monkeypatch.setattr(install, "probe_host", lambda: HOST)
    monkeypatch.setattr(install, "ensure_source_tree", lambda *a, **kw: root)
    engine = SimpleNamespace(kind="native", folder=root, exe=root / "fixture")
    monkeypatch.setattr(install, "install_engine", lambda *a, **kw: engine)
    monkeypatch.setattr(install, "select_reader", lambda *a, **kw: root / "fixture")
    monkeypatch.setattr(
        install.shutil, "disk_usage", lambda root: SimpleNamespace(free=4 * install.GIB + 1)
    )

    def reuse(root, groups, *, download, reuse, **kwargs):
        assert not download and list(reuse) == [str(source)]
        for group in groups:
            destination = prepare(
                root / ".runtime/model", fixture(group)[0], [source], download=False
            )
            assert destination.samefile(original)

    monkeypatch.setattr(install, "ensure_assets", reuse)
    result = install.run_setup(
        root, install.SetupOptions(reuse=(str(source),), download=False), log=lambda *a: None
    )
    assert result == 0
    assert original.read_bytes() == payload


def test_core_bootstrap_condition_can_recover_missing_upstream_tree():
    cmd = (environment.repository_root() / "MoE-Turbo.cmd").read_text("utf-8")
    early = next(line for line in cmd.splitlines() if line.startswith('if "%CMD%"=="" if exist'))
    assert "server.py" in early, "no-argument startup skips Git bootstrap before checking source"


def test_bench_preserves_explicit_plan_prefix_and_full_window_defaults(tmp_path):
    saved = save(tmp_path, {"backend": "poly", "context": 32768, "prefix_mib": 128})
    explicit = ["--plan=custom.json", "--prefix-mib", "32"]
    assert service.bench_argv(tmp_path, explicit)[6:] == explicit
    assert service.bench_argv(tmp_path, [], operation="fill")[6:] == []
    plain = service.bench_argv(tmp_path, [])[6:]
    assert plain[plain.index("--plan") + 1] == str(saved)
    assert plain[plain.index("--prefix-mib") + 1] == "0"
    replay = service.bench_argv(tmp_path, ["--replay"])[6:]
    assert "--prefix-mib" not in replay
    direct = service.bench_argv(tmp_path, ["--prefix-mib=96"])[6:]
    assert "--prefix-mib" not in direct and "--prefix-mib=96" in direct


def test_missing_weights_fail_offline_without_creating_model_or_service_state(tmp_path):
    with pytest.raises(FileNotFoundError, match="gguf"):
        load(root=tmp_path, plan=Plan())
    assert not (tmp_path / ".runtime/model").exists()
    assert not (tmp_path / ".runtime/accounts.json").exists()


def test_cpu_source_offline_chat_uses_installed_backend_and_vision(tmp_path, monkeypatch):
    from inference.execute.llama import runner
    from verification.loading.conftest import Scripted

    if (
        not (SOURCE / "terminal/serve/server.py").is_file()
        or not (ROOT / ".runtime/model/encoder/tiktoken.model").is_file()
    ):
        pytest.skip("CPU chat test needs pinned PolyStrata and Qwen encoding assets")
    make_cpu(tmp_path, monkeypatch)
    shutil.copytree(ROOT / ".runtime/model/encoder", tmp_path / ".runtime/model/encoder")
    reader = put(cpu_vision_exe(tmp_path), make_pe())
    monkeypatch.setattr(Application, "machine", lambda self: CPU)
    verified = []
    monkeypatch.setattr(Application, "verify", lambda self, *groups: verified.extend(groups))

    def scripted(directory, digest, weights, plan):
        assert directory == tmp_path / "build/llama-cpu" and plan.backend == "llama-cpu"
        assert weights == group_assets("weights")[0].path(tmp_path / ".runtime/model")
        return Scripted(plan.context)

    monkeypatch.setattr(runner, "Llama", scripted)
    with load(root=tmp_path, source=SOURCE) as model:
        engine = model.runtime.executor
        engine.codec = model.runtime.codec
        assert model.runtime.media._config["exe"] == str(reader)
        assert model.chat(effort="off").send("hello").text == "OK"
    assert verified == ["weights", "vision"]
    assert engine.closed == engine.completed == 1 and model.closed
    assert not (tmp_path / ".runtime/accounts.json").exists()
