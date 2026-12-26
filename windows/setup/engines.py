"""Locked engine acquisition: local MSVC+CUDA build, stock CUDA release and llama.cpp archives."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from .environment import (
    SetupError,
    cuda_runtime_dlls,
    find_nvcc,
    find_tool,
    find_vcvars,
    get_env,
    invoke,
    local_msvc_script,
    uv_executable,
)

urlopen = urllib.request.urlopen
LLAMA_BACKENDS = ("llama-cpu", "llama-vulkan", "llama-cuda")


@dataclass(frozen=True)
class EngineInfo:
    backend: str
    kind: str
    folder: Path
    exe: Path | None
    ready: bool
    problem: str = ""


@dataclass(frozen=True)
class Toolchain:
    local_msvc: Path | None
    vcvars: Path | None
    nvcc: Path | None
    cmake: Path | None
    ninja: Path | None
    ready: bool
    problems: tuple[str, ...]


class NativeBuildUnavailable(SetupError):
    """MSVC + CUDA + cmake/ninja are not all available locally."""


class NativeBuildFailed(SetupError):
    """The local build command ran but failed or produced no binaries."""


def llama_folder(root: Path, backend: str) -> Path:
    name = "llama" if backend == "llama-cuda" else backend
    return root / "build" / name


def inspect_engine(root: Path, backend: str) -> EngineInfo:
    if backend == "poly":
        native = root / "build" / "native"
        native_exe = native / "strata-poly.exe"
        native_vision = native / "strata-vision.exe"
        if native_exe.is_file():
            if native_ready(root):
                return EngineInfo("poly", "native", native, native_exe, True)
            broken = native_vision if has_program(native_exe) else native_exe
            return EngineInfo(
                "poly", "native", native, native_exe, False, f"本地程序缺失或为空，{broken}"
            )
        stock = root / "build" / "upstream"
        stock_exe = stock / "strata-poly.exe"
        if stock_exe.is_file():
            stock_vision = stock / "strata-vision.exe"
            if has_program(stock_exe) and has_program(stock_vision):
                return EngineInfo("poly", "stock", stock, stock_exe, True)
            broken = stock_vision if has_program(stock_exe) else stock_exe
            return EngineInfo(
                "poly", "stock", stock, stock_exe, False, f"本地程序缺失或为空，{broken}"
            )
        return EngineInfo("poly", "missing", stock, None, False, "未找到 poly 引擎")
    if backend in LLAMA_BACKENDS:
        folder = llama_folder(root, backend)
        missing = _missing_llama_files(folder, backend)
        problem = f"{backend} 缺少 {', '.join(missing)}（{folder}）" if missing else ""
        return EngineInfo(backend, "llama", folder, None, not missing, problem)
    raise SetupError(f"未知后端：{backend}")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def poly_cuda_lock(root: Path) -> dict:
    path = root / "upstream" / "polystrata.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SetupError(f"无法读取上游锁文件 {path}：{exc}") from exc
    entry = data.get("windows_cuda")
    if not isinstance(entry, dict) or not entry.get("url") or not entry.get("sha256"):
        raise SetupError(f"{path} 缺少 [windows_cuda] 的 url/sha256 锁定信息。")
    return entry


def llama_lock(root: Path) -> dict:
    path = root / "upstream" / "llama.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SetupError(f"无法读取上游锁文件 {path}：{exc}") from exc
    if not data.get("dll_sha256"):
        raise SetupError(f"{path} 缺少 dll_sha256 锁定信息。")
    return data


def extract_zip(archive: Path, destination: Path) -> None:
    """Extract a zip after rejecting absolute paths and '..' traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = info.filename.replace("\\", "/")
            if not name or name.endswith("/"):
                continue
            if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
                raise SetupError(f"压缩包包含绝对路径，已拒绝解压：{info.filename}")
            parts = PurePosixPath(name).parts
            if any(part in ("..", "") for part in parts):
                raise SetupError(f"压缩包包含不安全路径，已拒绝解压：{info.filename}")
            target = (base.joinpath(*parts)).resolve()
            if not target.is_relative_to(base):
                raise SetupError(f"压缩包路径逃逸目标目录，已拒绝解压：{info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)


def download_locked(
    root: Path,
    url: str,
    sha256: str,
    *,
    filename: str | None = None,
    log=print,
    opener=None,
) -> Path:
    expected = sha256.lower()
    cache = root / ".work" / "cache" / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    name = filename or Path(urlparse(url).path).name or "download.bin"
    cached = cache / f"{expected[:12]}-{name}"
    if cached.is_file():
        if sha256_file(cached) == expected:
            log(f"复用已下载的 {name}：{cached}")
            return cached
        log(f"警告：缓存摘要不匹配，重新下载：{cached}")
        cached.unlink()
    part = cached.with_name(cached.name + ".part")
    part.unlink(missing_ok=True)
    log(f"正在下载 {name}（{url}）...")
    request = urllib.request.Request(url, headers={"User-Agent": "MoE-Turbo-setup"})
    open_url = opener or urlopen
    try:
        with open_url(request, timeout=60) as response, part.open("wb") as output:
            headers = getattr(response, "headers", None)
            length = None
            if headers is not None:
                value = headers.get("Content-Length")
                if value and str(value).isdigit():
                    length = int(value)
            written = 0
            mark = 5 * 1024 * 1024
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                written += len(chunk)
                if written >= mark:
                    if length:
                        log(
                            f"  {min(100, written * 100 // length)}%"
                            f"（{written / 1048576:.1f} / {length / 1048576:.1f} MiB）"
                        )
                    else:
                        log(f"  已下载 {written / 1048576:.1f} MiB")
                    while mark <= written:
                        mark += 5 * 1024 * 1024
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise SetupError(f"下载 {name} 失败：{exc}。请检查网络/代理后重试。") from exc
    log(f"校验 {name} 的 SHA-256 ...")
    actual = sha256_file(part)
    if actual != expected:
        part.unlink(missing_ok=True)
        raise SetupError(
            f"下载的 {name} 摘要不匹配：期望 {expected}，实际 {actual}。文件未启用，请检查网络/代理后重试。"
        )
    os.replace(part, cached)
    log(f"已下载并校验：{cached}")
    return cached


def _missing_llama_files(folder: Path, backend: str) -> list[str]:
    names = ["llama.dll", "ggml.dll", "ggml-base.dll"]
    if backend == "llama-vulkan":
        names.append("ggml-vulkan.dll")
    return [name for name in names if not (folder / name).is_file()]


def ensure_llama_engine(root: Path, backend: str, *, env=None, log=print) -> Path:
    lock = llama_lock(root)
    if backend not in LLAMA_BACKENDS:
        raise SetupError(f"不支持的 llama.cpp 后端：{backend}")
    entry = lock.get(backend)
    if not isinstance(entry, dict) or not entry.get("url") or not entry.get("sha256"):
        raise SetupError(f"upstream/llama.toml 缺少 [{backend}] 的锁定项。")
    folder = llama_folder(root, backend)
    if (folder / "llama.dll").is_file():
        if not _missing_llama_files(folder, backend) and (
            sha256_file(folder / "llama.dll") == str(lock["dll_sha256"]).lower()
        ):
            log(f"复用已安装的 {backend} 引擎：{folder}")
            return folder
        raise SetupError(
            f"{folder} 已有 llama 引擎但与锁文件不一致，未覆盖。"
            "请确认后手动移除该目录再重新运行 setup。"
        )
    if folder.exists() and any(folder.iterdir()):
        raise SetupError(f"{folder} 已存在其他文件，未覆盖。请手动检查后重试。")
    archive = download_locked(
        root,
        str(entry["url"]),
        str(entry["sha256"]),
        filename=Path(urlparse(str(entry["url"])).path).name,
        log=log,
    )
    if entry.get("size"):
        actual_size = archive.stat().st_size
        if actual_size != int(entry["size"]):
            raise SetupError(
                f"{archive.name} 大小不符：期望 {entry['size']} 字节，实际 {actual_size} 字节。"
            )
    temp = root / ".work" / "tmp" / f"llama-{backend}-{os.getpid()}"
    shutil.rmtree(temp, ignore_errors=True)
    try:
        extract_zip(archive, temp)
        dll = temp / "llama.dll"
        if not dll.is_file() or sha256_file(dll) != str(lock["dll_sha256"]).lower():
            raise SetupError("llama.dll 摘要与 upstream/llama.toml 不一致，未安装。")
        if missing := _missing_llama_files(temp, backend):
            raise SetupError(f"{backend} 压缩包缺少 {', '.join(missing)}，未安装。")
        if folder.exists():
            if any(folder.iterdir()):
                raise SetupError(f"{folder} 已存在其他文件，未覆盖。")
            folder.rmdir()
        folder.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp, folder)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    log(f"已安装 {backend} 引擎：{folder}")
    return folder


def ensure_cuda_runtime(
    root: Path,
    packages: list[str] | tuple[str, ...],
    *,
    env,
    python: Path,
    log=print,
    runner=None,
) -> None:
    packages = list(packages or [])
    if not packages:
        return
    if any("cu12" in package for package in packages):
        expected = ("cublas64_12.dll", "cudart64_12.dll")
    else:
        expected = ("cublas64_13.dll", "cudart64_13.dll")
    found = cuda_runtime_dlls(root, env)
    missing = [name for name in expected if name not in found]
    if not missing:
        dirs = sorted({str(found[name].parent) for name in expected})
        log(f"CUDA 运行库已就绪：{', '.join(dirs)}")
        return
    uv = uv_executable(root, env)
    if uv is None:
        raise SetupError(
            "未找到 uv，无法安装锁定的 NVIDIA CUDA 运行库。"
            f"请将 uv.exe 放到 {root / '.work' / 'tools' / 'uv.exe'} 后重新运行 setup。"
        )
    target = root / ".work" / "cuda"
    log("正在安装锁定的 NVIDIA CUDA 运行库到 .work\\cuda（不写入系统目录）...")
    result = invoke(
        runner,
        [
            str(uv),
            "pip",
            "install",
            "--python",
            str(python),
            "--target",
            str(target),
            "--no-deps",
            *packages,
        ],
        cwd=root,
        env=env,
    )
    if result.returncode != 0:
        raise SetupError(
            f"CUDA 运行库安装失败（uv pip install 退出码 {result.returncode}）。"
            "请检查网络/代理后重试；缓存位于 .work\\cache\\uv。"
        )
    found = cuda_runtime_dlls(root, env)
    missing = [name for name in expected if name not in found]
    if missing:
        raise SetupError(f"CUDA 运行库安装后仍缺少：{', '.join(missing)}。请检查 .work\\cuda 与网络。")
    log(f"已安装 NVIDIA CUDA 运行库：{target}")


def ensure_stock_poly(
    root: Path, *, env, python: Path, log=print, runner=None
) -> Path:
    entry = poly_cuda_lock(root)
    url = str(entry["url"])
    sha256 = str(entry["sha256"])
    folder = root / "build" / "upstream"
    poly_exe = folder / "strata-poly.exe"
    vision_exe = folder / "strata-vision.exe"
    profile = folder / "profiles" / "qwen4exp-40x256.prof"
    if poly_exe.is_file():
        if not vision_exe.is_file():
            raise SetupError(
                f"{folder} 已有 strata-poly.exe 但缺少 strata-vision.exe，未覆盖。"
                "请手动检查或移除该目录后重试。"
            )
        if not profile.is_file():
            source = root / ".work" / "upstream" / "polystrata" / "terminal" / "data" / "profiles"
            source_profile = source / "qwen4exp-40x256.prof"
            if source_profile.is_file():
                profile.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_profile, profile)
            else:
                log("警告：stock 引擎缺少 profiles\\qwen4exp-40x256.prof，启动时可能无法自动加载专家配置。")
        log(f"复用已安装的 stock CUDA 引擎：{poly_exe}")
    else:
        if folder.exists() and any(folder.iterdir()):
            raise SetupError(f"{folder} 已存在其他文件，未覆盖。请手动检查或移除该目录后重试。")
        archive = download_locked(
            root,
            url,
            sha256,
            filename=Path(urlparse(url).path).name or "strata-poly-windows-x64.zip",
            log=log,
        )
        temp = root / ".work" / "tmp" / f"strata-stock-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        try:
            extract_zip(archive, temp)
            for name in ("strata-poly.exe", "strata-vision.exe", "profiles/qwen4exp-40x256.prof"):
                if not (temp / name).is_file():
                    raise SetupError(f"stock 引擎压缩包缺少 {name}，未安装。")
            if folder.exists():
                if any(folder.iterdir()):
                    raise SetupError(f"{folder} 已存在其他文件，未覆盖。")
                folder.rmdir()
            folder.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp, folder)
        finally:
            shutil.rmtree(temp, ignore_errors=True)
        version = ""
        try:
            version = str(json.loads((folder / "BUILD.json").read_text(encoding="utf-8")).get("version") or "")
        except (OSError, ValueError):
            pass
        release = str(entry.get("release") or "stock")
        suffix = f" v{version}" if version else ""
        log(f"已安装锁定的 stock CUDA 引擎 {release}{suffix}：{folder}")
    ensure_cuda_runtime(
        root, entry.get("cuda_packages") or [], env=env, python=python, log=log, runner=runner
    )
    return folder


def toolchain_state(root: Path, env: dict[str, str], *, windows: bool | None = None, require_cuda: bool = True) -> Toolchain:
    windows = os.name == "nt" if windows is None else windows
    local = local_msvc_script(root)
    vcvars = find_vcvars(root, env, windows=windows)
    nvcc = find_nvcc(env, windows=windows)
    cmake = find_tool(root, "cmake", env, windows=windows)
    ninja = find_tool(root, "ninja", env, windows=windows)
    cl_name = "cl.exe" if windows else "cl"
    cl_found = shutil.which(cl_name, path=get_env(env, "PATH") or None) is not None
    problems: list[str] = []
    if local is None and vcvars is None and not cl_found:
        problems.append("MSVC C++ 编译器（vcvars64.bat / cl.exe）")
    if nvcc is None and require_cuda:
        problems.append("CUDA Toolkit（nvcc.exe）")
    if cmake is None or ninja is None:
        problems.append("cmake/ninja（.venv 开发依赖）")
    return Toolchain(
        local_msvc=local,
        vcvars=vcvars,
        nvcc=nvcc,
        cmake=cmake,
        ninja=ninja,
        ready=not problems,
        problems=tuple(problems),
    )


def has_program(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def native_ready(root: Path) -> bool:
    folder = root / "build" / "native"
    return has_program(folder / "strata-poly.exe") and has_program(folder / "strata-vision.exe")


def compiler_prelude(startup: Path | None, nvcc: Path | None) -> list[str]:
    lines = ["@echo off", "chcp 65001 >nul"]
    if startup is not None:
        lines.extend([f'call "{str(startup).replace("%","%%")}" >nul', "if errorlevel 1 exit /b 1"])
    if nvcc is not None:
        lines.append(f'set "PATH={str(nvcc.parent).replace("%","%%")};%PATH%"')
    return lines


def native_wrapper(
    root: Path, local_msvc: Path | None, vcvars: Path | None, nvcc: Path | None
) -> str:
    lines = compiler_prelude(None if local_msvc else vcvars, nvcc)
    lines.append(f'call "{root / "windows" / "launch" / "build.cmd"}"')
    lines.append("exit /b %ERRORLEVEL%")
    return "\r\n".join(lines) + "\r\n"


def build_native_engine(
    root: Path, env: dict[str, str], *, log=print, rebuild: bool = False
) -> Path:
    if not rebuild and native_ready(root):
        log(f"复用已有本地构建引擎：{root / 'build' / 'native' / 'strata-poly.exe'}")
        return root / "build" / "native"
    tools = toolchain_state(root, env)
    if not tools.ready:
        raise NativeBuildUnavailable(
            "未检测到完整的本地编译工具链，缺少：" + "、".join(tools.problems)
        )
    if not rebuild:
        # Explicit rebuilds already stage the overlay before calling this compiler.
        from upstream.prepare import overlay

        try:
            overlay(root / ".work/upstream/polystrata")
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            raise NativeBuildFailed(f"锁定源码或补丁校验失败，未开始编译。{exc}") from exc
    wrapper = root / ".work" / "tmp" / "build-native.cmd"
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(
        native_wrapper(root, tools.local_msvc, tools.vcvars, tools.nvcc), encoding="utf-8"
    )
    log_path = root / ".work" / "logs" / "setup-build.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"开始本地构建（MSVC + CUDA，首次可能需要 20–40 分钟）；日志：{log_path}")
    process = subprocess.Popen(
        [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(wrapper)],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    with process, log_path.open("w", encoding="utf-8") as handle:
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
        code = process.wait()
    if code != 0:
        raise NativeBuildFailed(f"本地构建失败（退出码 {code}）。构建日志：{log_path}")
    native = root / "build/native"
    required = ["strata-poly.exe", "strata-vision.exe", "profiles/qwen4exp-40x256.prof"]
    if env.get("MOE_LOGITS", "").upper() == "ON":
        required.append("poly_logits_dump.exe")
    for name in required:
        if not has_program(native / name):
            raise NativeBuildFailed(f"本地构建输出缺失或为空，{name}。请检查 {log_path}")
    log(f"本地构建完成：{root / 'build' / 'native' / 'strata-poly.exe'}")
    return root / "build" / "native"
