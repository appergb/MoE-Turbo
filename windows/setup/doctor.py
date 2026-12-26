"""Read-only environment diagnosis with actionable Chinese messages."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from .assets import asset_report
from .engines import (
    EngineInfo,
    inspect_engine,
    llama_lock,
    poly_cuda_lock,
    toolchain_state,
)
from .environment import (
    SetupError,
    capture,
    core_imports_ok,
    cuda_runtime_dlls,
    probe_python,
    uv_executable,
    venv_python,
    windows_drive,
)
from .selection import (
    MIN_CUDA_DRIVER,
    Selection,
    describe_host,
    driver_major,
    plan_selection,
    probe_host,
    vulkan_loader_available,
)
from .vision.selection import select_reader

GIB = 1024**3


@dataclass(frozen=True)
class Check:
    label: str
    status: str  # ok, warn, fail
    detail: str
    hint: str = ""


def render_report(checks: list[Check], root: Path) -> str:
    marks = {"ok": "[通过]", "warn": "[提醒]", "fail": "[失败]"}
    lines = ["MoE-Turbo 环境检查", "=" * 24]
    for check in checks:
        lines.append(f"{marks.get(check.status, '[信息]')} {check.label}：{check.detail}")
        if check.hint and check.status != "ok":
            lines.append(f"       处理：{check.hint}")
    failures = sum(1 for check in checks if check.status == "fail")
    warnings = sum(1 for check in checks if check.status == "warn")
    lines.append("")
    if failures:
        lines.append(f"发现 {failures} 个需要处理的问题（{warnings} 条提醒）。根目录：{root}")
    else:
        lines.append(f"检查通过（{warnings} 条提醒）。根目录：{root}")
    return "\n".join(lines)


def _platform_check() -> Check:
    if os.name != "nt":
        return Check(
            "系统平台",
            "fail",
            "当前不是 Windows",
            "请在 Windows 10/11 x64 上运行 MoE-Turbo.cmd。",
        )
    bits = struct.calcsize("P") * 8
    if bits != 64:
        return Check(
            "系统平台",
            "fail",
            f"当前是 {bits} 位 Windows",
            "请使用 64 位 Windows 10/11 与 x64 Python。",
        )
    detail = f"Windows {platform.release()}（{platform.version()}，x64）"
    return Check("系统平台", "ok", detail)


def _drive_check(root: Path) -> Check:
    drive = windows_drive(root)
    if len(drive) == 2 and drive[0].isalpha() and drive[1] == ":":
        return Check("根目录", "ok", f"{root}（{drive}）")
    return Check(
        "根目录",
        "fail",
        f"{root}（盘符：{drive or '未知'}）",
        "把整个项目放到本机目录（例如 D:\\MoE-Turbo）后重试；安装器只在脚本所在目录内读写。",
    )


def _space_check(root: Path) -> Check:
    try:
        free = shutil.disk_usage(root).free
    except OSError as exc:
        return Check("磁盘空间", "warn", f"无法读取可用空间：{exc}", "确认工作目录存在且可读。")
    detail = f"工作卷可用 {free / GIB:.1f} GB（模型与引擎建议预留 45 GB）"
    if free < 45 * GIB:
        return Check(
            "磁盘空间",
            "warn",
            detail,
            "如尚未安装模型，请清理工作卷空间；模型资产约 37 GB，引擎与缓存约 4 GB。",
        )
    return Check("磁盘空间", "ok", detail)


def _uv_check(root: Path, env: dict[str, str]) -> Check:
    uv = uv_executable(root, env)
    if uv is None:
        return Check(
            "uv",
            "fail",
            "未找到 uv",
            f"安装 uv 并加入 PATH，或把 uv.exe 放到 {root / '.work' / 'tools' / 'uv.exe'}；"
            "已有同步好的独立 .venv 可跳过创建。",
        )
    code, out, err = capture([str(uv), "--version"], env=env, timeout=15)
    if code != 0:
        detail = (err or out).strip().splitlines()[0] if (err or out).strip() else "无法运行"
        return Check(
            "uv",
            "fail",
            f"uv 无法运行（{uv}）：{detail}",
            f"重新安装 uv，或替换 {uv} 后重试。",
        )
    version = out.strip().splitlines()[0] if out.strip() else "uv"
    return Check("uv", "ok", f"{version}（{uv}）")


def _python_check(root: Path, env: dict[str, str]) -> Check:
    python = venv_python(root)
    if not python.is_file():
        return Check(
            "Python 环境",
            "fail",
            f"未找到独立 .venv（{python}）",
            "运行 MoE-Turbo.cmd setup 创建 Python 3.12 .venv 并执行 uv sync --frozen。",
        )
    info = probe_python(python, env)
    if info is None:
        return Check(
            "Python 环境",
            "fail",
            f".venv 中的 Python 无法运行：{python}",
            "手动改名或删除损坏的 .venv 后重新运行 setup（不会自动删除用户目录）。",
        )
    if not info.compatible:
        return Check(
            "Python 环境",
            "fail",
            f"Python {info.version}（{info.bits} 位）不兼容",
            "需要 64 位 Python 3.11–3.13（新建环境固定 3.12）；手动改名或删除 .venv 后重新 setup。",
        )
    return Check("Python 环境", "ok", f"Python {info.version} x64（{python}）")


def _deps_check(root: Path, env: dict[str, str], python_exists: bool, python: Path) -> Check:
    target = python if python_exists else Path(sys.executable)
    ok, missing = core_imports_ok(target, env, cwd=root)
    if ok:
        return Check("Python 依赖", "ok", "核心依赖已安装（与 uv.lock 同步）")
    return Check(
        "Python 依赖",
        "fail",
        f"缺少：{', '.join(missing)}",
        "运行 MoE-Turbo.cmd setup（或 uv sync --frozen）同步锁定依赖。",
    )


def _source_check(root: Path) -> Check:
    from .install import source_revision

    target = root / ".work" / "upstream" / "polystrata"
    server = target / "terminal" / "serve" / "server.py"
    if server.is_file():
        revision = source_revision(root, target)
        suffix = f"（提交 {revision}）" if revision else ""
        return Check("上游源码", "ok", f"{target}{suffix}")
    return Check(
        "上游源码",
        "fail",
        f"未准备：{target}",
        "运行 MoE-Turbo.cmd setup（需要 git）；已有源码目录会被直接复用，不覆盖修改。",
    )


def _cuda_runtime_check(root: Path, env: dict[str, str], engine: EngineInfo) -> Check | None:
    if engine.kind != "stock":
        return None
    try:
        packages = [str(item) for item in (poly_cuda_lock(root).get("cuda_packages") or [])]
    except SetupError as exc:
        return Check("CUDA 运行库", "fail", str(exc), "检查 upstream\\polystrata.toml 的 [windows_cuda] 锁定项。")
    expected = (
        ("cublas64_12.dll", "cudart64_12.dll")
        if any("cu12" in package for package in packages)
        else ("cublas64_13.dll", "cudart64_13.dll")
    )
    found = cuda_runtime_dlls(root, env)
    missing = [name for name in expected if name not in found]
    if missing:
        return Check(
            "CUDA 运行库",
            "fail",
            f"stock 引擎缺少 {', '.join(missing)}",
            "运行 MoE-Turbo.cmd setup 安装锁定的 CUDA 运行库到 .work\\cuda（不写入系统目录）。",
        )
    dirs = sorted({str(found[name].parent) for name in expected})
    return Check("CUDA 运行库", "ok", "；".join(dirs))


def _engine_check(
    root: Path, env: dict[str, str], selection: Selection
) -> tuple[Check, Check | None]:
    engine = inspect_engine(root, selection.backend)
    if not engine.ready:
        return (
            Check(
                "推理引擎",
                "fail",
                engine.problem,
                "运行 MoE-Turbo.cmd setup 准备引擎（poly 优先本地编译，缺少编译器时安装锁定 stock）。",
            ),
            None,
        )
    if selection.backend in ("llama-cpu", "llama-vulkan", "llama-cuda"):
        try:
            lock = llama_lock(root)
            with (engine.folder / "llama.dll").open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != str(lock["dll_sha256"]).lower():
                return (
                    Check(
                        "推理引擎",
                        "fail",
                        f"{engine.folder / 'llama.dll'} 与锁文件摘要不一致",
                        "手动检查该目录后重新运行 setup；setup 不会覆盖已有文件。",
                    ),
                    None,
                )
        except (OSError, SetupError) as exc:
            return Check("推理引擎", "fail", f"无法校验 llama 引擎：{exc}", "重新运行 setup。"), None
    path = engine.exe if engine.exe is not None else engine.folder
    check = Check("推理引擎", "ok", f"{engine.kind}：{path}")
    return check, _cuda_runtime_check(root, env, engine)


def _assets_check(root: Path, selection: Selection) -> Check:
    try:
        report = asset_report(root, selection.asset_groups)
    except SetupError as exc:
        return Check("模型资产", "fail", str(exc), "检查 models/qwen4_35b_a3b/manifest.json。")
    target = root / ".runtime" / "model"
    missing = [item for item in report if item.state == "missing"]
    corrupt = [item for item in report if item.state == "corrupt"]
    unverified = [item for item in report if item.state == "unverified"]
    groups = ", ".join(selection.asset_groups)
    if missing or corrupt:
        names = [str(item.path) for item in (corrupt + missing)[:3]]
        more = len(missing) + len(corrupt) - len(names)
        suffix = f" 等 {len(names) + more} 个文件" if more > 0 else ""
        return Check(
            "模型资产",
            "fail",
            f"{groups} 不完整（{', '.join(names)}{suffix}）",
            f"运行 MoE-Turbo.cmd setup 下载/校验到 {target}；已有资产可用 setup --reuse <目录>；"
            "被修改或损坏的文件不会被自动覆盖，请手动移走后重试。",
        )
    if unverified:
        return Check(
            "模型资产",
            "warn",
            f"{groups} 文件存在但尚未记录摘要校验（目标 {target}）",
            "运行 MoE-Turbo.cmd setup 校验一次并写入本地校验记录（不会重复下载）。",
        )
    return Check("模型资产", "ok", f"{groups} 已校验（目标 {target}）")


def _plan_check(
    root: Path, selection: Selection
) -> Check:
    state = "沿用已有 plan.json" if selection.plan_exists else "plan.json 尚未生成"
    status = "ok"
    hint = ""
    if selection.note:
        status = "warn"
        hint = selection.note
    elif not selection.plan_exists:
        status = "warn"
        hint = f"运行 MoE-Turbo.cmd setup 会写入 .runtime\\plan.json（backend={selection.backend}）。"
    return Check("运行计划", status, f"后端 {selection.backend}，{state}", hint)


def collect_checks(
    root: Path, *, env: dict[str, str] | None = None, probe=probe_host
) -> list[Check]:
    env = dict(os.environ if env is None else env)
    checks: list[Check] = []
    checks.append(_platform_check())
    checks.append(_drive_check(root))
    if " " in str(root):
        checks.append(
            Check(
                "路径空格",
                "warn",
                "项目路径包含空格",
                "视觉处理的临时目录不支持空格；建议把项目放在 D:\\MoE-Turbo。",
            )
        )
    else:
        checks.append(Check("路径空格", "ok", "路径不含空格"))
    checks.append(_space_check(root))
    checks.append(_uv_check(root, env))
    python_check = _python_check(root, env)
    checks.append(python_check)
    python = venv_python(root)
    checks.append(_deps_check(root, env, python.is_file(), python))
    checks.append(_source_check(root))
    host = None
    try:
        host = probe()
    except SetupError as exc:
        checks.append(
            Check(
                "硬件",
                "fail",
                str(exc),
                "确认 PowerShell 与 nvidia-smi 可用（NVIDIA 显卡需安装驱动）；其他环境按提示检查。",
            )
        )
    except Exception as exc:  # noqa: BLE001 - probe failures become diagnostics
        checks.append(Check("硬件", "fail", f"硬件探测失败：{exc}", "确认 PowerShell 与显卡驱动可用。"))
    if host is not None:
        checks.append(Check("硬件", "ok", describe_host(host)))
    selection: Selection | None = None
    if host is not None:
        try:
            selection = plan_selection(root, host)
        except SetupError as exc:
            checks.append(
                Check(
                    "运行计划",
                    "fail",
                    str(exc),
                    "修正 .runtime\\plan.json（不会覆盖用户修改）或移走该文件后重新运行 setup。",
                )
            )
        else:
            checks.append(_plan_check(root, selection))
            if selection.backend == "poly":
                major = driver_major(host.driver)
                if major is None:
                    checks.append(
                        Check(
                            "CUDA 驱动",
                            "warn",
                            "未读到 NVIDIA 驱动版本",
                            f"CUDA 13 引擎需要 NVIDIA 驱动 {MIN_CUDA_DRIVER}+；"
                            "请确认驱动已安装并可运行 nvidia-smi。",
                        )
                    )
                elif major < MIN_CUDA_DRIVER:
                    checks.append(
                        Check(
                            "CUDA 驱动",
                            "fail",
                            f"驱动 {host.driver} 低于 CUDA 13 所需的 {MIN_CUDA_DRIVER}",
                            "更新 NVIDIA 显卡驱动（https://www.nvidia.com/drivers）后重试。",
                        )
                    )
                else:
                    checks.append(
                        Check("CUDA 驱动", "ok", f"{host.driver}（满足 CUDA 13 要求）")
                    )
            elif selection.backend == "llama-vulkan":
                if vulkan_loader_available():
                    checks.append(Check("Vulkan", "ok", "已找到 vulkan-1.dll"))
                else:
                    checks.append(
                        Check(
                            "Vulkan",
                            "fail",
                            "未找到系统 Vulkan 运行库（vulkan-1.dll）",
                            "更新显卡驱动，或在 .runtime\\plan.json 中加入 \"backend\": \"llama-cpu\"。",
                        )
                    )
    tools = toolchain_state(root, env)
    if tools.ready:
        checks.append(Check("本地编译工具", "ok", f"MSVC + CUDA 可用（nvcc：{tools.nvcc}）"))
    else:
        checks.append(
            Check(
                "本地编译工具",
                "warn",
                "缺少：" + "、".join(tools.problems),
                "setup 会自动回退到锁定的 stock CUDA 引擎；本脚本不会自动安装或代为接受许可。"
                "如需本地构建，请自行安装 Visual Studio 2022 C++ 生成工具与 CUDA Toolkit，"
                "或提供 .work\\tools\\msvc\\setup_x64.bat。",
            )
        )
    if selection is not None:
        engine_check, cuda_check = _engine_check(root, env, selection)
        checks.append(engine_check)
        if cuda_check is not None:
            checks.append(cuda_check)
        engine = inspect_engine(root, selection.backend)
        reader = select_reader(root, selection.backend, engine.exe)
        if reader is not None:
            checks.append(Check("图片和视频", "ok", str(reader)))
        else:
            checks.append(
                Check(
                    "图片和视频",
                    "fail",
                    "找不到支持时序视频的 x64 视觉程序",
                    "运行 MoE-Turbo.cmd setup 或 python -m windows.setup.vision --build",
                )
            )
        checks.append(_assets_check(root, selection))
    try:
        from .service import operator_status

        state = operator_status(root)
        phase = str(state.get("phase") or "stopped")
        if phase == "stopped":
            checks.append(Check("服务状态", "ok", "未运行（可用 MoE-Turbo.cmd start 启动）"))
        else:
            endpoints = state.get("endpoints") or {}
            summary = "，".join(f"{key}={url}" for key, url in sorted(endpoints.items()))
            detail = f"{phase}" + (f"（{summary}）" if summary else "")
            checks.append(Check("服务状态", "ok", detail))
    except Exception as exc:  # noqa: BLE001 - status is diagnostic
        checks.append(Check("服务状态", "warn", f"无法读取：{exc}", "运行 MoE-Turbo.cmd status 查看。"))
    return checks


def run_doctor(root: Path) -> int:
    checks = collect_checks(root)
    print(render_report(checks, root), flush=True)
    return 1 if any(check.status == "fail" for check in checks) else 0
