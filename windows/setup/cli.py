"""Command-line dispatcher for MoE-Turbo.cmd."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .environment import (
    SetupError,
    apply_environment,
    repository_root,
    require_local_volume,
    require_windows_x64,
    venv_python,
)

HELP_COMMANDS = {"help", "--help", "-h", "/?", "-help"}

USAGE = """用法: MoE-Turbo.cmd [命令] [参数]

  （不带参数）    首次自动安装，之后启动本地服务
  setup           安装/校验依赖、上游源码、引擎和模型资产
                  可选: --reuse DIR（复用已有模型目录，可重复）
                        --no-download（资产缺失时不联网下载）
                        --stock（跳过本地编译，使用锁定 stock CUDA 引擎）
  doctor          检查环境并给出缺失项的处理建议
  rebuild         重新应用本地源码和补丁，增量编译 CUDA 引擎
  start           启动本地服务（后台运行）
  stop            停止本地服务
  status          查看服务状态和访问地址
  desktop         在 Windows 桌面创建启动/关闭服务快捷方式
  bench [参数]    运行离线基准，--acceptance 运行十轮单请求验收
  fill [参数]     在完整上下文执行冷前向并检查越界拒绝
  help            显示本帮助
"""


class _SetupParser(argparse.ArgumentParser):
    def error(self, message: str):  # type: ignore[override]
        raise SetupError(f"setup 参数错误：{message}。运行 MoE-Turbo.cmd help 查看用法。")


def parse_setup_args(rest: list[str]):
    from .install import SetupOptions

    parser = _SetupParser(
        prog="MoE-Turbo.cmd setup",
        description="准备独立 Python 环境、锁定上游源码、引擎和 Heretic-v3 模型资产。",
        add_help=True,
    )
    parser.add_argument(
        "--reuse",
        action="append",
        default=[],
        metavar="DIR",
        help="从已有模型目录复用资产（可重复；使用硬链接，需与 项目根目录同卷）",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="模型资产缺失时不从 Hugging Face 下载（只校验/复用本地文件）",
    )
    parser.add_argument(
        "--stock",
        action="store_true",
        help="跳过本地 MSVC+CUDA 编译，直接使用锁定的 stock CUDA 引擎",
    )
    namespace = parser.parse_args(rest)
    return SetupOptions(
        reuse=tuple(namespace.reuse),
        download=not namespace.no_download,
        stock=bool(namespace.stock),
    )


def _reexec_in_venv(root: Path, args: list[str]) -> int | None:
    if os.name != "nt" or os.environ.get("MOE_TURBO_IN_VENV") == "1":
        return None
    python = venv_python(root)
    if not python.is_file():
        return None
    try:
        current = Path(sys.executable).resolve()
        target = python.resolve()
    except OSError:
        return None
    if current == target:
        return None
    env = dict(os.environ)
    env["MOE_TURBO_IN_VENV"] = "1"
    command = [str(python), "-X", "utf8", "-m", "windows.setup", *args]
    return subprocess.run(command, check=False, cwd=root, env=env).returncode


def run_cli(args: list[str], root: Path) -> int:
    if not args:
        from .install import SetupOptions, run_setup
        from .service import quick_ready, start_service

        if quick_ready(root):
            print("检测到已完成的安装，直接启动本地服务。", flush=True)
            return start_service(root)
        print(
            "首次使用：开始一键安装（已存在的组件会自动跳过，不会重复下载）。",
            flush=True,
        )
        code = run_setup(root, SetupOptions())
        if code != 0:
            return code
        apply_environment(root)
        reexec = _reexec_in_venv(root, ["start"])
        if reexec is not None:
            return reexec
        return start_service(root)
    command = args[0].lower()
    rest = args[1:]
    if command in HELP_COMMANDS:
        print(USAGE, end="")
        return 0
    if command == "setup":
        options = parse_setup_args(rest)
        from .install import run_setup

        return run_setup(root, options)
    if command == "doctor":
        if rest:
            raise SetupError("doctor 不需要参数；运行 MoE-Turbo.cmd help 查看用法。")
        from .doctor import run_doctor

        return run_doctor(root)
    if command == "rebuild":
        if rest:
            raise SetupError("rebuild 不需要参数")
        from windows.launch.composition import Application

        destination = Application(root).rebuild_native()
        print(f"已更新本地推理程序，目录为 {destination}")
        return 0
    if command == "start":
        if rest:
            raise SetupError("start 不需要参数；运行 MoE-Turbo.cmd help 查看用法。")
        from .service import start_service

        return start_service(root)
    if command == "stop":
        if rest:
            raise SetupError("stop 不需要参数；运行 MoE-Turbo.cmd help 查看用法。")
        from .service import stop_service

        return stop_service(root)
    if command == "status":
        if rest:
            raise SetupError("status 不需要参数；运行 MoE-Turbo.cmd help 查看用法。")
        from .service import status_service

        return status_service(root)
    if command in ("desktop", "shortcuts"):
        if rest:
            raise SetupError("desktop 不需要参数；运行 MoE-Turbo.cmd help 查看用法。")
        from .desktop import create_desktop_shortcuts

        start, stop = create_desktop_shortcuts(root)
        print(f"已创建桌面快捷方式：{start.name}、{stop.name}")
        return 0
    if command in ("bench", "fill"):
        from .service import bench_command

        return bench_command(root, rest, operation=command)
    print(f"[错误] 未知命令：{args[0]}", file=sys.stderr)
    print(USAGE, end="", file=sys.stderr)
    return 2


def prepare_runtime(root: Path) -> None:
    require_windows_x64()
    require_local_volume(root)
    apply_environment(root)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0].lower() in HELP_COMMANDS:
        print(USAGE, end="", flush=True)
        return 0
    root = repository_root()
    try:
        prepare_runtime(root)
        reexec = _reexec_in_venv(root, args)
        if reexec is not None:
            return reexec
        return run_cli(args, root)
    except SetupError as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr, flush=True)
        return 130
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - keep diagnostics readable
        if os.environ.get("MOE_TURBO_DEBUG"):
            traceback.print_exc()
        print(
            f"[错误] 未预期错误：{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
