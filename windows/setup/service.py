"""Service lifecycle helpers reusing the existing maintenance mailbox and launch CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .assets import asset_report
from .engines import EngineInfo, inspect_engine, llama_lock
from .environment import SetupError, apply_environment, core_imports_ok
from .selection import Selection, plan_selection, probe_host
from .vision.selection import select_reader

LLAMA_BACKENDS = ("llama-cpu", "llama-vulkan", "llama-cuda")
ENDPOINT_LABELS = (
    ("monitor", "只读监控面板"),
    ("openai", "OpenAI API"),
    ("anthropic", "Anthropic API"),
    ("gemini", "Gemini API"),
)


def operator_status(root: Path) -> dict:
    from windows.maintenance.operator import status

    return status(root)


def operator_command(root: Path, action: str) -> dict:
    from windows.maintenance.operator import command

    return command(root, action)


def _expected_cuda_dlls(root: Path) -> tuple[str, ...]:
    from .engines import poly_cuda_lock

    packages = [str(item) for item in (poly_cuda_lock(root).get("cuda_packages") or [])]
    if any("cu12" in package for package in packages):
        return ("cublas64_12.dll", "cudart64_12.dll")
    return ("cublas64_13.dll", "cudart64_13.dll")


def inspect_ready(
    root: Path, *, host=None, env: dict[str, str] | None = None
) -> tuple[Selection, EngineInfo]:
    env = dict(os.environ if env is None else env)
    ok, missing = core_imports_ok(sys.executable, env, cwd=root)
    if not ok:
        raise SetupError(
            f"Python 依赖不完整（缺少：{', '.join(missing)}）。请先运行 MoE-Turbo.cmd setup。"
        )
    source = root / ".work" / "upstream" / "polystrata" / "terminal" / "serve" / "server.py"
    if not source.is_file():
        raise SetupError(f"缺少上游源码：{source}。请先运行 MoE-Turbo.cmd setup 准备锁定源码。")
    if not (root / ".runtime" / "plan.json").is_file():
        raise SetupError("尚未初始化运行计划 .runtime\\plan.json。请先运行 MoE-Turbo.cmd setup。")
    host = probe_host() if host is None else host
    selection = plan_selection(root, host)
    engine = inspect_engine(root, selection.backend)
    if not engine.ready:
        raise SetupError(f"{engine.problem}。请先运行 MoE-Turbo.cmd setup。")
    if selection.backend == "poly" and engine.kind == "stock":
        from .environment import cuda_runtime_dlls

        found = cuda_runtime_dlls(root, env)
        missing_dlls = [name for name in _expected_cuda_dlls(root) if name not in found]
        if missing_dlls:
            raise SetupError(
                f"stock CUDA 引擎缺少 CUDA 运行库：{', '.join(missing_dlls)}。"
                "请重新运行 MoE-Turbo.cmd setup 安装锁定的 CUDA 包到 .work\\cuda。"
            )
    if selection.backend in LLAMA_BACKENDS:
        lock = llama_lock(root)
        import hashlib

        with (engine.folder / "llama.dll").open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != str(lock["dll_sha256"]).lower():
            raise SetupError(
                f"{engine.folder / 'llama.dll'} 与 upstream/llama.toml 的摘要不一致。"
                "请先运行 MoE-Turbo.cmd setup 重新校验或手动检查该目录。"
            )
    if select_reader(root, selection.backend, engine.exe) is None:
        raise SetupError("缺少支持图片和视频的视觉程序，请运行 MoE-Turbo.cmd setup。")
    report = asset_report(root, selection.asset_groups)
    missing_assets = [item for item in report if item.state in ("missing", "corrupt")]
    if missing_assets:
        names = ", ".join(str(item.path) for item in missing_assets[:4])
        if len(missing_assets) > 4:
            names += f" 等 {len(missing_assets)} 个文件"
        raise SetupError(
            f"模型资产不完整（{names}）。请运行 MoE-Turbo.cmd setup 下载或校验到 {root / '.runtime' / 'model'}。"
        )
    return selection, engine


def quick_ready(root: Path) -> bool:
    try:
        selection, _ = inspect_ready(root)
        report = asset_report(root, selection.asset_groups)
        return bool(report) and all(item.state == "valid-cached" for item in report)
    except Exception:  # noqa: BLE001 - quick check falls back to running setup
        return False


def print_status(state: dict, root: Path, *, log=print) -> None:
    phase = str(state.get("phase") or "stopped")
    if phase == "stopped":
        log("服务未运行。运行 MoE-Turbo.cmd start 启动。")
        return
    log(f"服务状态：{phase}")
    if state.get("pid"):
        log(f"  进程 PID：{state['pid']}")
    endpoints = state.get("endpoints") or {}
    if isinstance(endpoints, dict):
        seen = set()
        for key, label in ENDPOINT_LABELS:
            url = endpoints.get(key)
            if not url:
                continue
            seen.add(key)
            display = (
                str(url)
                .replace("://0.0.0.0:", "://127.0.0.1:")
                .replace("://[::]:", "://127.0.0.1:")
            )
            if key == "openai":
                display = display.rstrip("/") + "/v1"
            log(f"  {label}：{display}")
        for key, url in sorted(endpoints.items()):
            if key not in seen:
                log(f"  {key}：{url}")
    log(f"  日志：{root / '.work' / 'logs' / 'provider.log'}")
    log(f"  凭据：{root / '.runtime' / 'accounts.json'}（首次启动时自动生成，作为本地 API 密钥）")


def log_tail(path: Path, lines: int = 20) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            data = handle.read()
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])


def format_start_failure(exc: Exception, root: Path, tail: str) -> str:
    parts = [f"启动本地服务失败：{exc}", f"日志：{root / '.work' / 'logs' / 'provider.log'}"]
    if tail:
        parts.append("最近日志：\n" + tail)
    else:
        parts.append("日志为空或尚未生成；请运行 MoE-Turbo.cmd doctor 检查环境。")
    return "\n".join(parts)


def start_service(root: Path) -> int:
    apply_environment(root)
    require_ready(root)
    print("正在启动本地服务（首次加载模型可能需要 1–3 分钟，请稍候）...", flush=True)
    try:
        state = operator_command(root, "start")
    except (RuntimeError, TimeoutError, OSError) as exc:
        tail = log_tail(root / ".work" / "logs" / "provider.log")
        raise SetupError(format_start_failure(exc, root, tail)) from exc
    print("本地服务已就绪。", flush=True)
    print_status(state, root)
    return 0


def require_ready(root: Path) -> tuple[Selection, EngineInfo]:
    return inspect_ready(root)


def stop_service(root: Path) -> int:
    state = operator_status(root)
    if str(state.get("phase") or "stopped") == "stopped":
        print("服务未运行。")
        return 0
    print("正在停止本地服务...", flush=True)
    try:
        operator_command(root, "stop")
    except (RuntimeError, TimeoutError, OSError) as exc:
        tail = log_tail(root / ".work" / "logs" / "provider.log")
        log_path = root / ".work" / "logs" / "provider.log"
        raise SetupError(f"停止本地服务失败：{exc}\n日志：{log_path}\n{tail}") from exc
    print("服务已停止。")
    return 0


def status_service(root: Path) -> int:
    state = operator_status(root)
    print_status(state, root)
    return 0


def bench_argv(root: Path, extra: list[str], *, operation: str = "bench") -> list[str]:
    if operation not in ("bench", "fill"):
        raise SetupError("未知的离线测试")
    installed = root / ".runtime/plan.json"
    defaults = []
    if (
        operation == "bench"
        and installed.is_file()
        and not any(arg == "--plan" or arg.startswith("--plan=") for arg in extra)
    ):
        defaults = ["--plan", str(installed)]
        if "--replay" not in extra and not any(
            arg == "--prefix-mib" or arg.startswith("--prefix-mib=") for arg in extra
        ):
            defaults.extend(["--prefix-mib", "0"])
    return [sys.executable, "-m", "windows.launch", "--root", str(root), operation, *defaults, *extra]


def bench_command(root: Path, extra: list[str], *, operation: str = "bench") -> int:
    apply_environment(root)
    state = operator_status(root)
    phase = str(state.get("phase") or "stopped")
    if phase != "stopped":
        raise SetupError(
            f"服务当前状态为 {phase}，离线基准需要先停止服务：请先运行 MoE-Turbo.cmd stop。"
        )
    require_ready(root)
    print("正在运行离线基准（结果写入 reports\\<名称>.jsonl）...", flush=True)
    code = subprocess.run(
        bench_argv(root, extra, operation=operation), check=False, cwd=root, env=dict(os.environ)
    ).returncode
    if code != 0:
        print(f"[错误] 基准未通过或执行失败（退出码 {code}）。", file=sys.stderr, flush=True)
        return code if 1 <= code <= 255 else 1
    print("基准完成。")
    return 0
