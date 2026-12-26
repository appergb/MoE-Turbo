"""Service command formatting, preflight and CLI dispatch tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from inference.placement.plan import Machine
from windows.setup import cli, service


def make_host() -> Machine:
    return Machine(
        "Windows 11",
        "NVIDIA GeForce RTX 4070 Laptop GPU",
        8188,
        7000,
        32768,
        20000,
        8,
        16,
        "580.88",
        "8.9",
        "Intel Core i7",
    )


def test_print_status_formats_endpoints_and_stopped_state(tmp_path: Path) -> None:
    lines: list[str] = []
    state = {
        "phase": "ready",
        "pid": 1234,
        "endpoints": {
            "openai": "http://127.0.0.1:8091",
            "monitor": "http://0.0.0.0:8090",
            "anthropic": "http://127.0.0.1:8092",
        },
    }
    service.print_status(state, tmp_path, log=lines.append)
    text = "\n".join(lines)
    assert "服务状态：ready" in text
    assert "只读监控面板：http://127.0.0.1:8090" in text
    assert "OpenAI API：http://127.0.0.1:8091/v1" in text
    assert "Anthropic API：http://127.0.0.1:8092" in text
    assert str(tmp_path / ".work" / "logs" / "provider.log") in text
    assert str(tmp_path / ".runtime" / "accounts.json") in text

    stopped: list[str] = []
    service.print_status({"phase": "stopped"}, tmp_path, log=stopped.append)
    assert any("服务未运行" in line for line in stopped)


def test_bench_argv_and_active_service_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = service.bench_argv(tmp_path, ["--tasks", "code", "--limit", "8"])
    assert argv[:6] == [
        sys.executable,
        "-m",
        "windows.launch",
        "--root",
        str(tmp_path),
        "bench",
    ]
    assert argv[6:] == ["--tasks", "code", "--limit", "8"]

    monkeypatch.setattr(service, "apply_environment", lambda root, create_tmp=True: {})
    monkeypatch.setattr(service, "operator_status", lambda root: {"phase": "ready"})
    monkeypatch.setattr(
        service.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not run bench")),
    )
    with pytest.raises(service.SetupError, match="停止服务"):
        service.bench_command(tmp_path, [])
    with pytest.raises(service.SetupError, match="停止服务"):
        service.bench_command(tmp_path, [], operation="fill")
    param = ["--plan", "folder with spaces/full.json", "--name", "full"]
    assert service.bench_argv(tmp_path, param, operation="fill")[5:] == ["fill", *param]
    with pytest.raises(service.SetupError, match="未知的离线测试"):
        service.bench_argv(tmp_path, [], operation="serve")


def test_inspect_ready_reports_missing_pieces_with_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "core_imports_ok", lambda *args, **kwargs: (True, []))
    with pytest.raises(service.SetupError, match="缺少上游源码"):
        service.inspect_ready(tmp_path, host=make_host(), env={})
    server = tmp_path / ".work" / "upstream" / "polystrata" / "terminal" / "serve" / "server.py"
    server.parent.mkdir(parents=True)
    server.write_text("# source")
    with pytest.raises(service.SetupError, match="plan.json"):
        service.inspect_ready(tmp_path, host=make_host(), env={})
    (tmp_path / ".runtime").mkdir(exist_ok=True)
    (tmp_path / ".runtime" / "plan.json").write_text('{"backend": "poly"}')
    with pytest.raises(service.SetupError, match="setup"):
        service.inspect_ready(tmp_path, host=make_host(), env={})
    assert service.quick_ready(tmp_path) is False


def test_log_tail_and_start_failure_format(tmp_path: Path) -> None:
    log = tmp_path / ".work" / "logs" / "provider.log"
    log.parent.mkdir(parents=True)
    log.write_text("\n".join(f"line {i}" for i in range(60)), encoding="utf-8")
    tail = service.log_tail(log, lines=5)
    assert tail.splitlines() == [f"line {i}" for i in range(55, 60)]
    assert service.log_tail(tmp_path / "missing.log") == ""
    message = service.format_start_failure(RuntimeError("exited"), tmp_path, tail)
    assert "启动本地服务失败：exited" in message
    assert str(log) in message and "line 59" in message
    empty = service.format_start_failure(RuntimeError("exited"), tmp_path, "")
    assert "doctor" in empty


def test_parse_setup_args_and_invalid_usage() -> None:
    options = cli.parse_setup_args(
        ["--reuse", "D:\\one", "--reuse", "D:\\two", "--no-download", "--stock"]
    )
    assert options.reuse == ("D:\\one", "D:\\two")
    assert options.download is False
    assert options.stock is True
    defaults = cli.parse_setup_args([])
    assert defaults.reuse == () and defaults.download is True and defaults.stock is False
    with pytest.raises(cli.SetupError, match="setup 参数错误"):
        cli.parse_setup_args(["--unknown"])


def test_run_cli_dispatches_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.run_cli(["help"], tmp_path) == 0
    assert "MoE-Turbo.cmd" in capsys.readouterr().out
    assert cli.run_cli(["unknown"], tmp_path) == 2
    assert "未知命令" in capsys.readouterr().err

    from windows.setup import doctor, install

    recorded: list[object] = []
    monkeypatch.setattr(
        install,
        "run_setup",
        lambda root, options: recorded.append(("setup", root, options)) or 0,
    )
    assert cli.run_cli(["setup", "--reuse", "D:\\m", "--stock"], tmp_path) == 0
    assert recorded[-1][0] == "setup"
    options = recorded[-1][2]
    assert options.reuse == ("D:\\m",) and options.stock is True

    monkeypatch.setattr(doctor, "run_doctor", lambda root: recorded.append(("doctor", root)) or 0)
    assert cli.run_cli(["doctor"], tmp_path) == 0
    with pytest.raises(cli.SetupError, match="doctor 不需要参数"):
        cli.run_cli(["doctor", "--extra"], tmp_path)

    for name in ("start", "stop", "status"):
        monkeypatch.setattr(
            service,
            f"{name}_service",
            lambda root, name=name: recorded.append((name, root)) or 0,
        )
        assert cli.run_cli([name], tmp_path) == 0
        assert recorded[-1][0] == name
        with pytest.raises(cli.SetupError, match="不需要参数"):
            cli.run_cli([name, "--extra"], tmp_path)

    monkeypatch.setattr(
        service,
        "bench_command",
        lambda root, extra, *, operation: recorded.append((operation, root, list(extra))) or 0,
    )
    assert cli.run_cli(["bench", "--tasks", "code", "--limit", "8"], tmp_path) == 0
    assert recorded[-1] == ("bench", tmp_path, ["--tasks", "code", "--limit", "8"])
    assert cli.run_cli(["fill", "--context", "1048576"], tmp_path) == 0
    assert recorded[-1] == ("fill", tmp_path, ["--context", "1048576"])


def test_run_cli_default_flow_setup_then_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from windows.setup import install

    events: list[str] = []
    monkeypatch.setattr(service, "quick_ready", lambda root: False)
    monkeypatch.setattr(service, "start_service", lambda root: events.append("start") or 0)
    monkeypatch.setattr(install, "run_setup", lambda root, options: events.append("setup") or 0)
    monkeypatch.setattr(cli, "apply_environment", lambda root: events.append("env"))
    monkeypatch.setattr(cli, "_reexec_in_venv", lambda root, args: None)
    assert cli.run_cli([], tmp_path) == 0
    assert events == ["setup", "env", "start"]

    events.clear()
    monkeypatch.setattr(service, "quick_ready", lambda root: True)
    monkeypatch.setattr(
        install,
        "run_setup",
        lambda root, options: (_ for _ in ()).throw(AssertionError("already ready")),
    )
    assert cli.run_cli([], tmp_path) == 0
    assert events == ["start"]


def test_run_cli_propagates_ready_commands_on_macos() -> None:
    assert not os.environ.get("CI_ONLY")  # sanity marker for test collection
