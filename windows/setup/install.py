"""Setup orchestration: environment, pinned source, engine and Heretic-v3 assets."""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path

from .assets import ensure_assets, missing_asset_bytes
from .engines import (
    EngineInfo,
    NativeBuildFailed,
    NativeBuildUnavailable,
    build_native_engine,
    ensure_llama_engine,
    ensure_stock_poly,
    inspect_engine,
    native_ready,
)
from .environment import (
    SetupError,
    apply_environment,
    ensure_venv,
    find_git,
    invoke,
    prepare_work_dirs,
    require_local_volume,
    require_windows_x64,
    sync_venv,
)
from .rebuild import protect_native_outputs
from .selection import (
    MIN_CUDA_DRIVER,
    Selection,
    describe_host,
    driver_major,
    plan_selection,
    probe_host,
    write_default_plan,
)
from .vision.selection import select_reader
from .vision.state import ensure_cpu_vision

GIB = 1024**3


@dataclass(frozen=True)
class SetupOptions:
    reuse: tuple[str, ...] = ()
    download: bool = True
    stock: bool = False


def ensure_source_tree(
    root: Path,
    python: Path,
    env: dict[str, str],
    *,
    log=print,
    runner=None,
) -> Path:
    target = root / ".work" / "upstream" / "polystrata"
    server = target / "terminal" / "serve" / "server.py"
    if server.is_file():
        revision = source_revision(root, target)
        suffix = f"（提交 {revision}）" if revision else ""
        log(f"复用已有上游源码：{target}{suffix}")
        return target
    git = find_git(root, env)
    if git is None:
        raise SetupError(
            "未找到 git，无法获取锁定的上游源码。\n"
            "请安装 Git for Windows 并确保 git.exe 在 PATH 中，然后重新运行 MoE-Turbo.cmd setup；"
            "已有的 .work\\upstream\\polystrata 会直接复用。"
        )
    existed = target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    log("正在获取锁定上游源码（PolyStrata）并应用本项目补丁 ...")
    result = invoke(
        runner,
        [str(python), str(root / "upstream" / "prepare.py")],
        cwd=root,
        env=env,
    )
    if result.returncode != 0:
        if not existed:
            shutil.rmtree(target, ignore_errors=True)
        raise SetupError(
            f"准备上游源码失败（退出码 {result.returncode}）。"
            "请检查网络能否访问 GitHub、git 是否可用后重试；锁定版本见 upstream/polystrata.toml。"
        )
    if not server.is_file():
        raise SetupError(f"上游源码已获取，但未找到 {server}；请检查 upstream/prepare.py 的输出。")
    log(f"上游源码已就绪：{target}（{source_revision(root, target) or '已应用补丁'}）")
    return target


def source_revision(root: Path, target: Path) -> str | None:
    if not (target / ".git").exists():
        return None
    git = find_git(root, dict(os.environ))
    if git is None:
        return None
    try:
        result = subprocess.run(
            [str(git), "-C", str(target), "rev-parse", "--short", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _native_lock(root: Path):
    if os.name != "nt":
        return nullcontext()
    from windows.maintenance.operator import service_lock

    (root / ".runtime").mkdir(parents=True, exist_ok=True)
    return service_lock(root)


def install_engine(
    root: Path,
    selection: Selection,
    *,
    python: Path,
    env: dict[str, str],
    force_stock: bool = False,
    log=print,
    runner=None,
) -> EngineInfo:
    backend = selection.backend
    if backend == "poly":
        with _native_lock(root):
            return _install_poly(root, python, env, force_stock, log, runner)
    log(f"后端 {backend} 使用 upstream/llama.toml 中的锁定引擎。")
    ensure_llama_engine(root, backend, env=env, log=log)
    info = inspect_engine(root, backend)
    if not info.ready:
        raise SetupError(f"{backend} 引擎安装后仍不可用：{info.problem}")
    return info


def _install_poly(
    root: Path, python: Path, env: dict[str, str], force_stock: bool, log, runner
) -> EngineInfo:
    if native_ready(root):
        log(f"复用已有本地构建引擎：{root / 'build' / 'native' / 'strata-poly.exe'}")
        return inspect_engine(root, "poly")
    native_dir = root / "build" / "native"
    incomplete_native = (native_dir / "strata-poly.exe").is_file()
    if incomplete_native and force_stock:
        raise SetupError(
            "build\\native 内的 strata-poly.exe 或 strata-vision.exe 缺失或为空；"
            "运行时仍会优先使用本地构建，因此未切换到 stock 引擎。"
            "请手动检查或移除 build\\native 后重试。"
        )
    if force_stock:
        log("按 --stock 选项跳过本地编译，使用锁定的 stock CUDA 引擎。")
        ensure_stock_poly(root, env=env, python=python, log=log, runner=runner)
    else:
        native_existed = native_dir.exists()
        if incomplete_native:
            log("检测到不完整的 build\\native，尝试重新编译补齐 ...")
        try:
            with protect_native_outputs(root) as native:
                destination = build_native_engine(root, env, log=log)
                if destination != native or not native_ready(root):
                    raise NativeBuildFailed("本地构建没有生成完整的推理和视觉程序")
        except (NativeBuildUnavailable, NativeBuildFailed) as exc:
            if incomplete_native:
                raise SetupError(
                    f"本地构建无法补齐且 build\\native 不完整：{exc}\n"
                    "请手动检查或移除 build\\native 后重试。"
                ) from exc
            if not native_existed:
                # Only an empty directory created by this attempt can be removed.
                with suppress(OSError):
                    native_dir.rmdir()
                    log("已清理本次构建留下的空目录。")
            if (native_dir / "strata-poly.exe").is_file():
                raise SetupError(
                    f"本地构建失败并留下不完整的 build\\native：{exc}\n"
                    "请手动检查或移除 build\\native 后重试，或使用 setup --stock。"
                ) from exc
            log(f"本地编译未完成：{exc}")
            log("回退到锁文件锁定的 stock CUDA 引擎 ...")
            try:
                ensure_stock_poly(root, env=env, python=python, log=log, runner=runner)
            except SetupError as fallback_exc:
                raise SetupError(
                    "本地编译不可用，且锁定 stock CUDA 引擎安装失败。\n"
                    f"本地编译：{exc}\nstock 引擎：{fallback_exc}"
                ) from fallback_exc
    info = inspect_engine(root, "poly")
    if not info.ready:
        raise SetupError(f"poly 引擎安装后仍不可用：{info.problem}")
    return info


def print_summary(
    root: Path,
    selection: Selection,
    engine: EngineInfo,
    source_dir: Path,
    options: SetupOptions,
    *,
    log=print,
) -> None:
    engine_path = engine.exe if engine.exe is not None else engine.folder
    log("")
    log("安装完成：")
    log(f"  根目录：{root}")
    log(f"  后端：{selection.backend}")
    log(f"  引擎：{engine.kind} → {engine_path}")
    log(f"  上游源码：{source_dir}")
    log(f"  模型资产：{', '.join(selection.asset_groups)} → {root / '.runtime' / 'model'}")
    log(f"  运行计划：{root / '.runtime' / 'plan.json'}")
    if options.stock:
        log("  说明：本次按 --stock 选择锁定的 stock CUDA 引擎。")
    log("下一步：运行 MoE-Turbo.cmd start 启动服务（或再次双击 MoE-Turbo.cmd）。")


def run_setup(root: Path, options: SetupOptions | None = None, *, log=print) -> int:
    options = options or SetupOptions()
    require_windows_x64()
    require_local_volume(root)
    prepare_work_dirs(root)
    apply_environment(root)
    if " " in str(root):
        log("提示：项目路径包含空格，图片/视频视觉处理可能不可用；建议放在 D:\\MoE-Turbo。")
    log("MoE-Turbo 一键安装（所有临时文件、缓存、编译与数据均在脚本所在目录内，无需管理员权限）")
    log("[1/6] 准备独立 Python 3.12 环境与锁定依赖 ...")
    python = ensure_venv(root, dict(os.environ), log=log)
    sync_venv(root, python, dict(os.environ), log=log)
    apply_environment(root)
    log("[2/6] 探测硬件并确定运行后端 ...")
    host = probe_host()
    selection = plan_selection(root, host, build_native=not options.stock)
    log(f"硬件：{describe_host(host)}")
    log(f"后端：{selection.backend}")
    if selection.backend == "poly":
        major = driver_major(getattr(host, "driver", ""))
        if major is not None and major < MIN_CUDA_DRIVER:
            log(
                f"警告：NVIDIA 驱动 {host.driver} 低于 CUDA 13 所需的 {MIN_CUDA_DRIVER}；"
                "启动前请更新显卡驱动，否则 poly 引擎可能无法运行。"
            )
    if selection.note:
        log(f"提示：{selection.note}")
    plan_path = root / ".runtime" / "plan.json"
    if write_default_plan(root, selection.backend):
        log(f"已写入默认运行计划：{plan_path}（backend={selection.backend}）")
    else:
        log(f"复用已有运行计划（不覆盖用户修改）：{plan_path}")
    missing = missing_asset_bytes(root, selection.asset_groups)
    if missing:
        free = shutil.disk_usage(root).free
        # Offline reuse creates same-volume hard links and cannot fall back to a download.
        download_bytes = 0 if options.reuse and not options.download else missing
        needed = download_bytes + 4 * GIB
        if free < needed:
            raise SetupError(
                f"工作卷可用空间不足：剩余 {free / GIB:.1f} GB，"
                f"所选资产尚缺 {missing / GIB:.1f} GB，建议至少保留 {needed / GIB:.1f} GB。"
                "请清理空间后重新运行 setup。"
            )
    log("[3/6] 准备锁定的上游源码 ...")
    source_dir = ensure_source_tree(root, python, dict(os.environ), log=log)
    log("[4/6] 准备推理引擎 ...")
    engine = install_engine(
        root,
        selection,
        python=python,
        env=dict(os.environ),
        force_stock=options.stock,
        log=log,
    )
    if engine.kind == "stock":
        # A native build may have fallen back after initial plan selection.
        plan_selection(root, host, build_native=False)
    reader = select_reader(root, selection.backend, engine.exe)
    if reader is None:
        reader = ensure_cpu_vision(
            root, dict(os.environ), source=source_dir, download=options.download, log=log
        )
    log(f"图片和视频处理程序已就绪  {reader}")
    log("[5/6] 校验/获取本地 Heretic-v3 模型资产 ...")
    ensure_assets(
        root,
        selection.asset_groups,
        download=options.download,
        reuse=options.reuse,
        python=python,
        env=dict(os.environ),
        log=log,
    )
    if engine.kind == "native" and not options.stock and native_ready(root):
        from windows.launch.composition import Application

        Application(root).calibrate_if_needed(host, log=log)
    log("[6/6] 安装完成")
    print_summary(root, selection, engine, source_dir, options, log=log)
    return 0
