"""Detection and idempotent installation entry points for the CPU-only vision slice."""

from __future__ import annotations

import os
from pathlib import Path

from ..environment import SetupError
from . import toolchain as vision_toolchain
from .build import VisionBuildFailed, build_cpu_vision
from .models import VisionInfo
from .paths import cpu_vision_dir, cpu_vision_exe, cpu_vision_log
from .pe import verify_vision_exe
from .source import locate_source


def cpu_vision_ready(root: Path) -> bool:
    """True when the published CPU vision executable passes static checks."""
    return verify_vision_exe(cpu_vision_exe(root)).ok


def inspect_cpu_vision(
    root: Path,
    env: dict[str, str] | None = None,
    *,
    source: Path | None = None,
    windows: bool | None = None,
) -> VisionInfo:
    """Read-only detection: executable, source and toolchain state without building."""
    root = Path(root)
    env = dict(os.environ if env is None else env)
    windows = os.name == "nt" if windows is None else windows
    exe = cpu_vision_exe(root)
    source_info = locate_source(root, source)
    toolchain = vision_toolchain.find_toolchain(root, env, windows=windows)
    if exe.exists() or exe.is_symlink():
        report = verify_vision_exe(exe)
        if report.ok:
            return VisionInfo("ready", True, exe, "", report, source_info, toolchain)
        return VisionInfo(
            "invalid",
            False,
            exe,
            f"{exe} 未通过校验：{report.reason}（不会自动覆盖，请手动移走或改名后重试）",
            report,
            source_info,
            toolchain,
        )
    if not source_info.ready:
        return VisionInfo(
            "source-unavailable", False, exe, source_info.problem, None, source_info, toolchain
        )
    if toolchain.ready:
        return VisionInfo(
            "buildable",
            False,
            exe,
            "尚未构建；可运行 ensure_cpu_vision 构建纯 CPU 视觉阅读器。",
            None,
            source_info,
            toolchain,
        )
    if toolchain.can_install:
        version = vision_toolchain.PORTABLE_LOCK.get("version", "")
        return VisionInfo(
            "buildable",
            False,
            exe,
            f"尚未构建；未检测到 MSVC，可自动下载锁定的便携 llvm-mingw {version} 工具链构建。",
            None,
            source_info,
            toolchain,
        )
    return VisionInfo(
        "toolchain-unavailable",
        False,
        exe,
        "尚未构建，且缺少编译工具链：" + "、".join(toolchain.problems),
        None,
        source_info,
        toolchain,
    )


def ensure_cpu_vision(
    root: Path,
    env: dict[str, str] | None = None,
    log=print,
    *,
    source: Path | None = None,
    download: bool = True,
    allow_portable: bool = True,
    runner=None,
    windows: bool | None = None,
    opener=None,
) -> Path:
    """Ensure ``build/vision-cpu/bin/strata-vision.exe`` exists and return its path.

    Existing files are never overwritten: a valid executable is reused and an
    invalid one stops with an actionable message.  Builds happen in a private
    directory under ``.work/tmp`` and the validated result is published once.
    """
    root = Path(root)
    windows = os.name == "nt" if windows is None else windows
    if not windows:
        raise SetupError("纯 CPU 视觉阅读器的构建仅支持 Windows 10/11 x64。")
    env = dict(os.environ if env is None else env)
    exe = cpu_vision_exe(root)
    if exe.exists() or exe.is_symlink():
        report = verify_vision_exe(exe)
        if report.ok:
            log(f"复用已有 CPU 视觉阅读器：{exe}")
            return exe
        raise SetupError(
            f"已有文件 {exe} 未通过校验：{report.reason}。"
            "为保护已有文件不会覆盖，请手动移走或改名后重试。"
        )
    for folder in (cpu_vision_dir(root), cpu_vision_dir(root) / "bin"):
        if folder.exists() and not folder.is_dir():
            raise SetupError(f"{folder} 已存在但不是目录，未覆盖；请手动检查后重试。")
    source_info = locate_source(root, source)
    if not source_info.ready:
        raise SetupError(source_info.problem)
    toolchain = vision_toolchain.find_toolchain(
        root, env, windows=windows, allow_portable=allow_portable
    )
    if not toolchain.ready:
        if toolchain.kind == "msvc":
            raise SetupError(
                "已找到 MSVC 编译器，但构建工具不完整："
                + "、".join(toolchain.problems)
                + "。请先运行 setup 同步 .venv 开发依赖（含 cmake/ninja）后重试。"
            )
        if not toolchain.can_install:
            details = "、".join(toolchain.problems) or "未检测到 MSVC"
            if allow_portable:
                hint = (
                    "请提供 .work\\tools\\msvc\\setup_x64.bat 或安装 Visual Studio C++ 生成工具；"
                    "便携 llvm-mingw 自动下载需要先由 setup 同步 .venv 中的 cmake/ninja。"
                )
            else:
                hint = "已禁用便携工具链下载。"
            raise SetupError(f"无法构建纯 CPU 视觉阅读器：{details}。{hint}")
        log(
            f"未检测到可用 MSVC，正在准备锁定的便携工具链 llvm-mingw "
            f"{vision_toolchain.PORTABLE_LOCK.get('version', '')} ..."
        )
        vision_toolchain.ensure_portable_toolchain(
            root, env, log=log, download=download, opener=opener, windows=windows
        )
        toolchain = vision_toolchain.find_portable_toolchain(root, env, windows=windows)
        if not toolchain.ready:
            raise SetupError("便携工具链安装后仍不可用：" + "、".join(toolchain.problems))
    (root / ".work" / "tmp").mkdir(parents=True, exist_ok=True)
    (root / ".work" / "logs").mkdir(parents=True, exist_ok=True)
    log(
        "开始构建纯 CPU 视觉阅读器（无 CUDA、静态运行库、含 temporal-video 补丁；"
        f"工具链：{toolchain.kind}）..."
    )
    log(f"构建日志：{cpu_vision_log(root)}")
    try:
        destination = build_cpu_vision(
            root, source_info, toolchain, env, log=log, runner=runner, windows=windows
        )
    except VisionBuildFailed as exc:
        if toolchain.kind != "msvc" or not allow_portable:
            raise
        log(f"MSVC 构建失败：{exc}")
        log("改用便携工具链 llvm-mingw 重试 ...")
        try:
            vision_toolchain.ensure_portable_toolchain(
                root, env, log=log, download=download, opener=opener, windows=windows
            )
        except SetupError as portable_exc:
            raise SetupError(
                f"MSVC 构建失败，且便携工具链不可用。\nMSVC：{exc}\n便携工具链：{portable_exc}"
            ) from portable_exc
        portable = vision_toolchain.find_portable_toolchain(root, env, windows=windows)
        if not portable.ready:
            raise SetupError(
                f"MSVC 构建失败，且便携工具链不可用：{exc}；" + "、".join(portable.problems)
            ) from exc
        try:
            destination = build_cpu_vision(
                root, source_info, portable, env, log=log, runner=runner, windows=windows
            )
        except VisionBuildFailed as second_exc:
            raise SetupError(
                f"MSVC 与便携工具链构建均失败。\nMSVC：{exc}\n便携工具链：{second_exc}\n"
                f"构建日志：{cpu_vision_log(root)}"
            ) from second_exc
    log(f"纯 CPU 视觉阅读器已就绪：{destination}")
    return destination
