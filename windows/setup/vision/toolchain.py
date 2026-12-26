"""Compiler discovery: existing standalone MSVC first, then pinned portable llvm-mingw."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..engines import download_locked, extract_zip, sha256_file
from ..environment import SetupError, find_tool, find_vcvars, get_env, local_msvc_script
from .models import Toolchain
from .paths import portable_toolchain_dir

_LOCK_PATH = Path(__file__).with_name("toolchain.json")


def load_portable_lock() -> dict:
    try:
        data = json.loads(_LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError(f"无法读取便携工具链锁定文件 {_LOCK_PATH}：{exc}") from exc
    entry = data.get("llvm-mingw")
    required = ("version", "url", "sha256", "filename", "root")
    if not isinstance(entry, dict) or not all(entry.get(key) for key in required):
        raise SetupError(f"{_LOCK_PATH} 缺少 llvm-mingw 的 {'/'.join(required)} 锁定信息。")
    if len(str(entry["sha256"])) != 64:
        raise SetupError(f"{_LOCK_PATH} 的 llvm-mingw sha256 长度不正确。")
    return entry


PORTABLE_LOCK = load_portable_lock()
PORTABLE_BINARIES = (
    "x86_64-w64-mingw32-clang",
    "x86_64-w64-mingw32-clang++",
    "x86_64-w64-mingw32-windres",
)


def _suffix(windows: bool) -> str:
    return ".exe" if windows else ""


def portable_binary(toolchain_dir: Path, name: str, *, windows: bool = True) -> Path:
    return Path(toolchain_dir) / "bin" / (name + _suffix(windows))


def portable_toolchain_ready(root: Path, *, windows: bool = True) -> bool:
    folder = portable_toolchain_dir(root)
    if not folder.is_dir():
        return False
    return all(
        portable_binary(folder, name, windows=windows).is_file() for name in PORTABLE_BINARIES
    )


def _build_tools(
    root: Path, env: dict[str, str], windows: bool
) -> tuple[Path | None, Path | None, list[str], tuple[str, ...]]:
    cmake = find_tool(root, "cmake", env, windows=windows)
    ninja = find_tool(root, "ninja", env, windows=windows)
    missing_build: list[str] = []
    if cmake is None:
        missing_build.append("cmake")
    if ninja is None:
        missing_build.append("ninja")
    location = ".venv\\Scripts 或 PATH" if windows else ".venv/bin 或 PATH"
    problems = tuple(f"缺少 {item}（{location}）" for item in missing_build)
    return cmake, ninja, missing_build, problems


def find_portable_toolchain(
    root: Path,
    env: dict[str, str] | None = None,
    *,
    windows: bool | None = None,
) -> Toolchain:
    """Return the installed portable llvm-mingw toolchain, ignoring MSVC."""
    env = dict(os.environ if env is None else env)
    windows = os.name == "nt" if windows is None else windows
    cmake, ninja, _, build_problems = _build_tools(root, env, windows)
    if portable_toolchain_ready(root, windows=windows):
        folder = portable_toolchain_dir(root)
        return Toolchain(
            kind="llvm-mingw",
            ready=not build_problems,
            compiler=portable_binary(folder, "x86_64-w64-mingw32-clang++", windows=windows),
            cmake=cmake,
            ninja=ninja,
            toolchain_dir=folder,
            portable=True,
            problems=build_problems,
        )
    problems = list(build_problems)
    problems.append("未找到便携工具链 llvm-mingw（.work\\tools\\llvm-mingw\\bin）")
    return Toolchain(kind="", ready=False, cmake=cmake, ninja=ninja, problems=tuple(problems))


def find_toolchain(
    root: Path,
    env: dict[str, str] | None = None,
    *,
    windows: bool | None = None,
    allow_portable: bool = True,
) -> Toolchain:
    """Inspect available compilers without downloading anything."""
    env = dict(os.environ if env is None else env)
    windows = os.name == "nt" if windows is None else windows
    cmake, ninja, missing_build, build_problems = _build_tools(root, env, windows)

    local = local_msvc_script(root)
    vcvars = find_vcvars(root, env, windows=windows)
    cl_name = "cl.exe" if windows else "cl"
    path_value = get_env(env, "PATH")
    if path_value is None:
        cl_found = shutil.which(cl_name)
    elif path_value:
        cl_found = shutil.which(cl_name, path=path_value)
    else:
        cl_found = None
    if local is not None or vcvars is not None or cl_found is not None:
        compiler = local or vcvars or (Path(cl_found) if cl_found else None)
        return Toolchain(
            kind="msvc",
            ready=not build_problems,
            compiler=compiler,
            cmake=cmake,
            ninja=ninja,
            local_msvc=local,
            vcvars=vcvars,
            problems=build_problems,
        )

    if portable_toolchain_ready(root, windows=windows):
        return find_portable_toolchain(root, env, windows=windows)

    msvc_name = "cl.exe / vcvars64.bat / .work\\tools\\msvc\\setup_x64.bat"
    problems = list(build_problems)
    folder = portable_toolchain_dir(root)
    if folder.exists():
        problems.append(
            f"已有 {folder} 但缺少便携工具链可执行文件（bin\\x86_64-w64-mingw32-clang++.exe），未覆盖"
        )
        return Toolchain(
            kind="",
            ready=False,
            cmake=cmake,
            ninja=ninja,
            can_install=False,
            problems=tuple(problems),
        )
    if allow_portable and not missing_build:
        problems.append(
            f"未找到 MSVC C++ 编译器（{msvc_name}）；"
            f"可自动下载锁定的便携 llvm-mingw {PORTABLE_LOCK.get('version', '')}"
        )
        return Toolchain(
            kind="",
            ready=False,
            cmake=cmake,
            ninja=ninja,
            can_install=True,
            problems=tuple(problems),
        )
    problems.append(f"未找到 MSVC C++ 编译器（{msvc_name}）")
    if not allow_portable:
        problems.append("已禁用便携 llvm-mingw 工具链")
    elif missing_build:
        problems.append(
            f"便携 llvm-mingw 也需要 {'、'.join(missing_build)}（先运行 setup 同步 .venv 开发依赖）"
        )
    return Toolchain(
        kind="",
        ready=False,
        cmake=cmake,
        ninja=ninja,
        can_install=False,
        problems=tuple(problems),
    )


def ensure_portable_toolchain(
    root: Path,
    env: dict[str, str] | None = None,
    *,
    log=print,
    download: bool = True,
    opener=None,
    windows: bool = True,
) -> Path:
    """Reuse or install the pinned llvm-mingw toolchain inside ``.work/tools``."""
    root = Path(root)
    lock = PORTABLE_LOCK
    target = portable_toolchain_dir(root)
    if target.exists():
        if portable_toolchain_ready(root, windows=windows):
            log(f"复用已有便携编译工具链：{target}（llvm-mingw {lock.get('version', '')}）")
            return target
        expected = "bin\\x86_64-w64-mingw32-clang++.exe"
        raise SetupError(
            f"已有目录 {target} 但缺少便携工具链可执行文件（{expected}），未覆盖。"
            "请手动检查或移走后重试。"
        )
    if not download:
        expected = str(lock["sha256"]).lower()
        cached = root / ".work" / "cache" / "downloads" / f"{expected[:12]}-{lock['filename']}"
        if cached.is_file() and sha256_file(cached) == expected:
            log(f"复用已下载的 {lock['filename']}：{cached}")
            archive = cached
        else:
            raise SetupError(
                f"未找到独立 MSVC，且已禁止下载便携工具链（llvm-mingw {lock['version']}）。"
                "请提供 MSVC（.work\\tools\\msvc\\setup_x64.bat 或 vcvars64.bat），"
                "或允许下载锁定的 llvm-mingw。"
            )
    else:
        log(f"正在获取锁定的便携工具链 llvm-mingw {lock['version']}（{lock['url']}）...")
        archive = download_locked(
            root,
            str(lock["url"]),
            str(lock["sha256"]),
            filename=str(lock["filename"]),
            log=log,
            opener=opener,
        )
    expected_size = lock.get("size")
    if expected_size is not None and archive.stat().st_size != int(expected_size):
        raise SetupError(
            f"{archive.name} 大小不符：期望 {expected_size} 字节，实际 {archive.stat().st_size} 字节。"
        )
    temp = root / ".work" / "tmp" / f"vision-llvm-mingw-{os.getpid()}"
    shutil.rmtree(temp, ignore_errors=True)
    try:
        extract_zip(archive, temp)
        source_root = temp / str(lock["root"])
        if not source_root.is_dir():
            raise SetupError(f"便携工具链压缩包缺少目录 {lock['root']}，未安装。")
        missing = [
            name
            for name in PORTABLE_BINARIES
            if not portable_binary(source_root, name, windows=windows).is_file()
        ]
        if missing:
            raise SetupError("便携工具链压缩包缺少可执行文件：" + "、".join(missing) + "，未安装。")
        if target.exists():
            raise SetupError(f"{target} 已存在，未覆盖。")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source_root, target)
        metadata = {
            "version": lock["version"],
            "url": lock["url"],
            "sha256": lock["sha256"],
            "size": lock.get("size"),
            "source": "https://github.com/mstorsjo/llvm-mingw/releases",
        }
        try:
            (target / ".moe-turbo-toolchain.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    log(f"已安装便携编译工具链 llvm-mingw {lock['version']}：{target}")
    return target
