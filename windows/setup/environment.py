"""Root, Windows drive, isolated environment, Python environment and tool discovery helpers."""

from __future__ import annotations

import json
import ntpath
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


class SetupError(RuntimeError):
    """A user-facing setup failure with an actionable Chinese message."""


CORE_MODULES = (
    "uvicorn",
    "fastapi",
    "starlette",
    "jinja2",
    "jsonschema",
    "referencing",
    "tiktoken",
    "PIL",
    "httpx",
    "anthropic",
    "openai",
    "google.genai",
    "huggingface_hub",
    "av",
    "regex",
    "pydantic",
    "websockets",
)
SUPPORTED_MINORS = (11, 12, 13)
TARGET_PYTHON = "3.12"
CUDA_DLL_NAMES = (
    "cublas64_13.dll",
    "cudart64_13.dll",
    "cublas64_12.dll",
    "cudart64_12.dll",
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def require_windows_x64(*, os_name: str | None = None, bits: int | None = None) -> None:
    actual_os = os.name if os_name is None else os_name
    actual_bits = struct.calcsize("P") * 8 if bits is None else bits
    if actual_os != "nt" or actual_bits != 64:
        raise SetupError("MoE-Turbo 安装器仅支持 Windows 10/11 x64。")


def windows_drive(path: str | Path) -> str:
    drive, _ = ntpath.splitdrive(str(path))
    return drive.upper()


def require_local_volume(path: str | Path) -> None:
    drive = windows_drive(path)
    if not (
        len(drive) == 2
        and drive[0] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        and drive[1] == ":"
        and ntpath.isabs(str(path))
    ):
        raise SetupError(f"安装目录必须是本机绝对路径，当前为 {path}")


def get_env(env: dict[str, str], key: str) -> str | None:
    upper = key.upper()
    for name, value in env.items():
        if name.upper() == upper:
            return value
    return None


def set_env(env: dict[str, str], key: str, value: str) -> None:
    upper = key.upper()
    for name in [name for name in env if name.upper() == upper]:
        del env[name]
    env[key] = value


def remove_env(env: dict[str, str], key: str) -> None:
    upper = key.upper()
    for name in [name for name in env if name.upper() == upper]:
        del env[name]


def local_msvc_script(root: Path) -> Path | None:
    script = root / ".work" / "tools" / "msvc" / "setup_x64.bat"
    return script if script.is_file() else None


def find_git(root: Path, env: dict[str, str], *, windows: bool | None = None) -> Path | None:
    windows = os.name == "nt" if windows is None else windows
    name = "git.exe" if windows else "git"
    for candidate in (
        root / ".work" / "tools" / "git" / "cmd" / name,
        root / ".work" / "tools" / "git" / "bin" / name,
        root / ".work" / "tools" / "git" / name,
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which("git", path=get_env(env, "PATH"))
    if found:
        return Path(found)
    if windows:
        candidates = [Path(get_env(env, "ProgramFiles") or r"C:\Program Files") / "Git/cmd/git.exe"]
        local = get_env(env, "LOCALAPPDATA")
        if local:
            candidates.append(Path(local) / "Programs/Git/cmd/git.exe")
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return None


def find_nvcc(env: dict[str, str], *, windows: bool | None = None) -> Path | None:
    windows = os.name == "nt" if windows is None else windows
    name = "nvcc.exe" if windows else "nvcc"
    for key in ("MOE_NVCC", "STRATA_NVCC"):
        value = get_env(env, key)
        if value:
            candidate = Path(value)
            if candidate.is_dir():
                candidate = candidate / name
            if candidate.is_file():
                return candidate
    for key in ("CUDA_PATH", "CUDA_HOME"):
        value = get_env(env, key)
        if value:
            candidate = Path(value) / "bin" / name
            if candidate.is_file():
                return candidate
    found = shutil.which(name, path=get_env(env, "PATH"))
    if found:
        return Path(found)
    if windows:
        base = (
            Path(get_env(env, "ProgramFiles") or r"C:\Program Files")
            / "NVIDIA GPU Computing Toolkit/CUDA"
        )
        if base.is_dir():
            for version_dir in sorted(base.glob("v*"), reverse=True):
                candidate = version_dir / "bin" / name
                if candidate.is_file():
                    return candidate
    return None


def find_vcvars(root: Path, env: dict[str, str], *, windows: bool | None = None) -> Path | None:
    windows = os.name == "nt" if windows is None else windows
    if not windows:
        return None
    for key in ("MOE_VCVARS", "STRATA_VCVARS"):
        value = get_env(env, key)
        if value and Path(value).is_file():
            return Path(value)
    vswhere = (
        Path(get_env(env, "ProgramFiles(x86)") or r"C:\Program Files (x86)")
        / "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    if vswhere.is_file():
        try:
            result = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            for line in reversed(
                [line.strip() for line in result.stdout.splitlines() if line.strip()]
            ):
                candidate = Path(line) / "VC/Auxiliary/Build/vcvars64.bat"
                if candidate.is_file():
                    return candidate
        except (OSError, subprocess.SubprocessError):
            pass
    program_files = get_env(env, "ProgramFiles") or r"C:\Program Files"
    program_files_x86 = get_env(env, "ProgramFiles(x86)") or r"C:\Program Files (x86)"
    for base in (Path(program_files), Path(program_files_x86)):
        for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
            candidate = (
                base / f"Microsoft Visual Studio/2022/{edition}/VC/Auxiliary/Build/vcvars64.bat"
            )
            if candidate.is_file():
                return candidate
    return None


def find_tool(
    root: Path, name: str, env: dict[str, str], *, windows: bool | None = None
) -> Path | None:
    windows = os.name == "nt" if windows is None else windows
    exe = name + ".exe" if windows else name
    local = root / ".venv" / ("Scripts" if windows else "bin") / exe
    if local.is_file():
        return local
    found = shutil.which(name, path=get_env(env, "PATH"))
    return Path(found) if found else None


def cuda_runtime_dlls(
    root: Path, env: dict[str, str] | None = None, *, windows: bool | None = None
) -> dict[str, Path]:
    """Locate CUDA runtime/cuBLAS DLLs inside the project first, then a local toolkit."""
    windows = os.name == "nt" if windows is None else windows
    bases: list[Path] = [root / ".work" / "cuda"]
    site_nvidia = root / ".venv" / "Lib" / "site-packages" / "nvidia"
    bases.append(site_nvidia)
    lib_dir = root / ".venv" / "lib"
    if lib_dir.is_dir():
        bases.extend(sorted(lib_dir.glob("python*/site-packages/nvidia")))
    if env is not None:
        nvcc = find_nvcc(env, windows=windows)
        if nvcc is not None:
            bases.append(nvcc.parent)
    wanted = {name.lower(): name for name in CUDA_DLL_NAMES}
    found: dict[str, Path] = {}
    for base in bases:
        if not base.is_dir():
            continue
        for dll in base.rglob("*.dll"):
            canonical = wanted.get(dll.name.lower())
            if canonical and canonical not in found:
                found[canonical] = dll
    return found


def cuda_library_dirs(
    root: Path, env: dict[str, str], *, windows: bool | None = None
) -> list[Path]:
    dirs: list[Path] = []
    for dll in cuda_runtime_dlls(root, env, windows=windows).values():
        if dll.parent not in dirs:
            dirs.append(dll.parent)
    return dirs


def runtime_extra_dirs(
    root: Path, env: dict[str, str], *, windows: bool | None = None
) -> list[Path]:
    dirs: list[Path] = []
    git = find_git(root, env, windows=windows)
    if git is not None and git.parent not in dirs:
        dirs.append(git.parent)
    dirs.extend(cuda_library_dirs(root, env, windows=windows))
    nvcc = find_nvcc(env, windows=windows)
    if nvcc is not None and nvcc.parent not in dirs:
        dirs.append(nvcc.parent)
    return dirs


def localized_environment(
    root: Path,
    base: dict[str, str] | None = None,
    *,
    windows: bool | None = None,
    pathsep: str | None = None,
) -> dict[str, str]:
    """Return an environment whose temp, cache, download and runtime paths stay in root."""
    windows = os.name == "nt" if windows is None else windows
    sep = pathsep if pathsep is not None else (";" if windows else os.pathsep)
    env = dict(os.environ if base is None else base)
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP"):
        remove_env(env, key)
    set_env(env, "PYTHONUTF8", "1")
    set_env(env, "PYTHONIOENCODING", "utf-8")
    set_env(env, "PYTHONNOUSERSITE", "1")
    work = root / ".work"
    set_env(env, "TMP", str(work / "tmp"))
    set_env(env, "TEMP", str(work / "tmp"))
    set_env(env, "TMPDIR", str(work / "tmp"))
    set_env(env, "UV_CACHE_DIR", str(work / "cache" / "uv"))
    set_env(env, "UV_PYTHON_INSTALL_DIR", str(work / "python"))
    set_env(env, "UV_PROJECT_ENVIRONMENT", str(root / ".venv"))
    hub_home = work / "cache" / "huggingface"
    set_env(env, "HF_HOME", str(hub_home))
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        set_env(env, key, str(hub_home / "hub"))
    for key in ("HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE"):
        set_env(env, key, str(hub_home / "assets"))
    set_env(env, "HF_XET_CACHE", str(hub_home / "xet"))
    set_env(env, "PIP_CACHE_DIR", str(work / "cache" / "pip"))
    set_env(env, "TIKTOKEN_CACHE_DIR", str(work / "cache" / "tiktoken"))
    set_env(env, "CUDA_CACHE_PATH", str(work / "cache" / "cuda"))
    set_env(env, "XDG_CACHE_HOME", str(work / "cache" / "xdg"))
    set_env(env, "XDG_DATA_HOME", str(work / "data"))
    if get_env(env, "GIT_TERMINAL_PROMPT") is None:
        set_env(env, "GIT_TERMINAL_PROMPT", "0")
    prefix: list[str] = []
    scripts = root / ".venv" / ("Scripts" if windows else "bin")
    prefix.append(str(scripts))
    prefix.extend(str(path) for path in runtime_extra_dirs(root, env, windows=windows))
    old_path = get_env(env, "PATH")
    if old_path:
        prefix.append(old_path)
    set_env(env, "PATH", sep.join(prefix))
    return env


def apply_environment(root: Path, *, create_tmp: bool = True) -> dict[str, str]:
    if create_tmp:
        (root / ".work" / "tmp").mkdir(parents=True, exist_ok=True)
    fresh = localized_environment(root)
    os.environ.clear()
    os.environ.update(fresh)
    if create_tmp:
        tempfile.tempdir = fresh["TMPDIR"]
    return fresh


def prepare_work_dirs(root: Path) -> None:
    for path in (
        root / ".work",
        root / ".work" / "tmp",
        root / ".work" / "logs",
        root / ".work" / "cache",
        root / ".work" / "cache" / "uv",
        root / ".work" / "cache" / "downloads",
        root / ".work" / "python",
        root / ".runtime",
    ):
        path.mkdir(parents=True, exist_ok=True)


def invoke(runner, cmd: list[str], *, cwd: Path, env: dict[str, str]):
    if runner is None:
        return subprocess.run(cmd, check=False, cwd=cwd, env=env)
    return runner(cmd, cwd=cwd, env=env)


def capture(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 30,
) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            cmd,
            check=False,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def venv_python(root: Path, *, windows: bool | None = None) -> Path:
    windows = os.name == "nt" if windows is None else windows
    folder = "Scripts" if windows else "bin"
    return root / ".venv" / folder / ("python.exe" if windows else "python")


def uv_executable(
    root: Path, env: dict[str, str] | None = None, *, windows: bool | None = None
) -> Path | None:
    windows = os.name == "nt" if windows is None else windows
    name = "uv.exe" if windows else "uv"
    tools = root / ".work" / "tools"
    for local in (tools / name, tools / "uv" / name, tools / "uv" / "bin" / name):
        if local.is_file():
            return local
    search_path = get_env(env, "PATH") if env is not None else None
    found = shutil.which(name, path=search_path)
    return Path(found) if found else None


@dataclass(frozen=True)
class PythonInfo:
    major: int
    minor: int
    micro: int
    bits: int
    executable: str

    @property
    def version(self) -> str:
        return f"{self.major}.{self.minor}.{self.micro}"

    @property
    def compatible(self) -> bool:
        return self.bits == 64 and self.major == 3 and self.minor in SUPPORTED_MINORS


_PYTHON_PROBE = (
    "import json,struct,sys;"
    "print(json.dumps({'major':sys.version_info[0],'minor':sys.version_info[1],"
    "'micro':sys.version_info[2],'bits':struct.calcsize('P')*8,"
    "'executable':sys.executable}))"
)


def parse_python_probe(text: str) -> PythonInfo | None:
    try:
        data = json.loads(text)
        info = PythonInfo(
            int(data["major"]),
            int(data["minor"]),
            int(data["micro"]),
            int(data["bits"]),
            str(data["executable"]),
        )
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    return info


def probe_python(
    executable: str | Path,
    env: dict[str, str] | None = None,
    *,
    windows: bool | None = None,
) -> PythonInfo | None:
    code, out, _ = capture(
        [str(executable), "-c", _PYTHON_PROBE],
        env=env,
        timeout=20,
    )
    if code != 0:
        return None
    return parse_python_probe(out)


def _imports_script(names: tuple[str, ...]) -> str:
    return (
        "import importlib.util,json,sys;"
        f"names={list(names)!r};"
        "missing=[]\n"
        "for name in names:\n"
        "    try:\n"
        "        if importlib.util.find_spec(name) is None:\n"
        "            missing.append(name)\n"
        "    except (ImportError, ModuleNotFoundError, ValueError):\n"
        "        missing.append(name)\n"
        "print(json.dumps(missing))\n"
        "raise SystemExit(1 if missing else 0)\n"
    )


def core_imports_ok(
    python: str | Path, env: dict[str, str] | None = None, *, cwd: Path | None = None
) -> tuple[bool, list[str]]:
    code, out, _ = capture(
        [str(python), "-c", _imports_script(CORE_MODULES)],
        cwd=cwd,
        env=env,
        timeout=30,
    )
    try:
        missing = [str(item) for item in json.loads(out.strip() or "[]")]
    except (ValueError, TypeError, json.JSONDecodeError):
        missing = []
    if code != 0 and not missing:
        missing = ["<依赖检查失败>"]
    return code == 0, missing


def ensure_venv(
    root: Path,
    env: dict[str, str],
    *,
    log=print,
    windows: bool | None = None,
    runner=None,
) -> Path:
    windows = os.name == "nt" if windows is None else windows
    python = venv_python(root, windows=windows)
    venv_dir = root / ".venv"
    if python.is_file():
        info = probe_python(python, env, windows=windows)
        if info is None:
            raise SetupError(
                f"已有 .venv 无法运行：{python}。请手动改名或删除 .venv 后重试（不会自动覆盖）。"
            )
        if not info.compatible:
            raise SetupError(
                f"已有 .venv 使用 Python {info.version}（{info.bits} 位），"
                f"需要 64 位 Python 3.11–3.13（新建环境使用 {TARGET_PYTHON}）。"
                "请手动改名或删除 .venv 后重试（不会自动删除你的环境）。"
            )
        log(f"复用已有独立环境 .venv：Python {info.version}")
        return python
    if venv_dir.exists():
        raise SetupError(
            "已有 .venv 目录但不完整（缺少 python.exe）。"
            "请手动移除或改名该目录后重新运行 setup（不会自动删除用户目录）。"
        )
    uv = uv_executable(root, env, windows=windows)
    if uv is None:
        raise SetupError(
            "未找到 uv，无法创建独立 Python 3.12 环境。请任选其一后重试：\n"
            f"  1. 安装 uv 并确保 uv.exe 在 PATH 中；\n"
            f"  2. 把 uv.exe 放到 {root / '.work' / 'tools' / 'uv.exe'}；\n"
            "  3. 提供已同步依赖的独立 .venv（Python 3.12）。"
        )
    log("正在创建独立 Python 3.12 环境（uv venv --python 3.12 .venv）...")
    result = invoke(
        runner,
        [str(uv), "venv", "--python", TARGET_PYTHON, str(venv_dir)],
        cwd=root,
        env=env,
    )
    if result.returncode != 0:
        raise SetupError(
            "创建 .venv 失败。请检查网络是否可访问 Python 下载源；"
            f"uv 的 Python 与缓存只写入 {root / '.work'}。也可预先安装 Python 3.12 后重试。"
        )
    info = probe_python(python, env, windows=windows)
    if info is None or not info.compatible:
        raise SetupError("uv 已结束，但 .venv 中未找到可用的 64 位 Python 3.11–3.13。")
    log(f"已创建独立环境 .venv：Python {info.version}")
    return python


def sync_venv(
    root: Path,
    python: Path,
    env: dict[str, str],
    *,
    log=print,
    windows: bool | None = None,
    runner=None,
    imports_ok=None,
) -> bool:
    windows = os.name == "nt" if windows is None else windows
    check = imports_ok or (lambda: core_imports_ok(python, env, cwd=root))
    uv = uv_executable(root, env, windows=windows)
    if uv is None:
        ok, missing = check()
        if ok:
            log("未找到 uv；现有 .venv 依赖完整，跳过 uv sync --frozen。")
            return False
        raise SetupError(
            "未找到 uv，且现有 .venv 缺少 Python 依赖："
            f"{', '.join(missing)}。请将 uv.exe 放到 {root / '.work' / 'tools' / 'uv.exe'} "
            "（或安装 uv 到 PATH）后重新运行 setup。"
        )
    log("正在同步锁定依赖（uv sync --frozen）...")
    result = invoke(
        runner,
        [str(uv), "sync", "--frozen", "--python", str(python)],
        cwd=root,
        env=env,
    )
    if result.returncode != 0:
        ok, missing = check()
        if ok:
            log("警告：uv sync --frozen 未能完成，但现有 .venv 依赖完整，继续使用。")
            return False
        raise SetupError(
            "uv sync --frozen 失败。请检查网络/代理与 项目所在盘空间后重试；"
            f"缓存位于 {root / '.work' / 'cache' / 'uv'}。缺少依赖：{', '.join(missing)}"
        )
    log("Python 依赖同步完成。")
    return True
