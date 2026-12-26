"""Locked engine download, extraction, reuse and build-wrapper tests."""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from windows.setup import engines, environment


def make_zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def write_cache_zip(root: Path, name: str, data: bytes) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    cache = root / ".work" / "cache" / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{digest[:12]}-{name}"
    path.write_bytes(data)
    return path


def write_lock(root: Path, *, zip_data: bytes, dll_sha: str) -> None:
    digest = hashlib.sha256(zip_data).hexdigest()
    lock = root / "upstream"
    lock.mkdir(parents=True, exist_ok=True)
    (lock / "llama.toml").write_text(
        f'''release = "test"
revision = "abc"
dll_sha256 = "{dll_sha}"
license = "MIT"

[llama-cpu]
url = "https://example.invalid/llama-cpu.zip"
sha256 = "{digest}"
size = {len(zip_data)}

[llama-vulkan]
url = "https://example.invalid/llama-vulkan.zip"
sha256 = "{digest}"
size = {len(zip_data)}

[llama-cuda]
url = "https://example.invalid/llama-cuda.zip"
sha256 = "{digest}"
size = {len(zip_data)}
''',
        encoding="utf-8",
    )


class FakeResponse:
    def __init__(self, data: bytes, headers: dict[str, str] | None = None):
        self.data = data
        self.pos = 0
        self.headers = headers if headers is not None else {"Content-Length": str(len(data))}

    def read(self, size: int) -> bytes:
        chunk = self.data[self.pos : self.pos + size]
        self.pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_lock_loaders_parse_repository_files() -> None:
    root = environment.repository_root()
    poly = engines.poly_cuda_lock(root)
    assert poly["url"].startswith("https://")
    assert len(str(poly["sha256"])) == 64
    lock = engines.llama_lock(root)
    assert len(str(lock["dll_sha256"])) == 64
    for backend in engines.LLAMA_BACKENDS:
        assert lock[backend]["url"].startswith("https://")
        assert len(str(lock[backend]["sha256"])) == 64


def test_download_locked_uses_verified_cache_without_network(tmp_path: Path) -> None:
    data = b"locked-archive"
    digest = hashlib.sha256(data).hexdigest()
    cached = write_cache_zip(tmp_path, "pkg.zip", data)
    logs: list[str] = []

    def fail_open(*args, **kwargs):
        raise AssertionError("network should not be used when the cache is valid")

    found = engines.download_locked(
        tmp_path,
        "https://example.invalid/pkg.zip",
        digest,
        filename="pkg.zip",
        log=logs.append,
        opener=fail_open,
    )
    assert found == cached
    assert any("复用已下载" in line for line in logs)


def test_download_locked_downloads_verifies_and_rejects_mismatch(tmp_path: Path) -> None:
    data = b"new-archive-bytes"
    digest = hashlib.sha256(data).hexdigest()
    requests: list[object] = []

    def opener(request, timeout=60):
        requests.append(request)
        return FakeResponse(data)

    logs: list[str] = []
    found = engines.download_locked(
        tmp_path,
        "https://example.invalid/llama.zip",
        digest,
        filename="llama.zip",
        log=logs.append,
        opener=opener,
    )
    assert found.read_bytes() == data
    assert requests and requests[0].full_url == "https://example.invalid/llama.zip"
    assert any("SHA-256" in line for line in logs)

    wrong_root = tmp_path / "wrong"
    bad_digest = "0" * 64
    with pytest.raises(environment.SetupError, match="摘要不匹配"):
        engines.download_locked(
            wrong_root,
            "https://example.invalid/bad.zip",
            bad_digest,
            filename="bad.zip",
            log=lambda *_: None,
            opener=lambda request, timeout=60: FakeResponse(b"bad"),
        )
    cache = wrong_root / ".work" / "cache" / "downloads"
    assert not list(cache.glob("*")) if cache.exists() else True

    def offline(request, timeout=60):
        raise OSError("network down")

    with pytest.raises(environment.SetupError, match="下载"):
        engines.download_locked(
            tmp_path / "offline",
            "https://example.invalid/x.zip",
            digest,
            filename="x.zip",
            log=lambda *_: None,
            opener=offline,
        )


def test_extract_zip_rejects_traversal_and_extracts_nested(tmp_path: Path) -> None:
    good = tmp_path / "good.zip"
    good.write_bytes(make_zip_bytes({"a/b.txt": b"ok", "root.txt": b"root"}))
    target = tmp_path / "out"
    engines.extract_zip(good, target)
    assert (target / "a" / "b.txt").read_bytes() == b"ok"
    assert (target / "root.txt").read_bytes() == b"root"

    bad = tmp_path / "bad.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("../evil.txt", b"evil")
    bad.write_bytes(buffer.getvalue())
    with pytest.raises(environment.SetupError, match="拒绝解压"):
        engines.extract_zip(bad, tmp_path / "safe" / "inner")
    assert not (tmp_path / "safe" / "evil.txt").exists()


def test_llama_engine_install_reuse_and_backend_folder_mapping(tmp_path: Path) -> None:
    dll = b"llama-dll"
    dll_sha = hashlib.sha256(dll).hexdigest()
    zip_data = make_zip_bytes(
        {
            "llama.dll": dll,
            "ggml.dll": b"ggml",
            "ggml-base.dll": b"base",
            "ggml-vulkan.dll": b"vulkan",
        }
    )
    write_lock(tmp_path, zip_data=zip_data, dll_sha=dll_sha)
    write_cache_zip(tmp_path, "llama-cpu.zip", zip_data)
    logs: list[str] = []
    folder = engines.ensure_llama_engine(tmp_path, "llama-cpu", log=logs.append)
    assert folder == tmp_path / "build" / "llama-cpu"
    assert (folder / "llama.dll").read_bytes() == dll
    assert (folder / "ggml.dll").is_file()
    assert any("已安装 llama-cpu 引擎" in line for line in logs)

    (tmp_path / ".work" / "cache" / "downloads").joinpath(
        f"{hashlib.sha256(zip_data).hexdigest()[:12]}-llama-cpu.zip"
    ).unlink()
    again = engines.ensure_llama_engine(tmp_path, "llama-cpu", log=logs.append)
    assert again == folder
    assert any("复用已安装" in line for line in logs)

    (tmp_path / "build" / "llama-vulkan").mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(zip_data).hexdigest()
    (tmp_path / ".work" / "cache" / "downloads").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".work" / "cache" / "downloads" / f"{sha[:12]}-llama-cuda.zip").write_bytes(
        zip_data
    )
    cuda_folder = engines.ensure_llama_engine(tmp_path, "llama-cuda", log=logs.append)
    assert cuda_folder == tmp_path / "build" / "llama"


def test_llama_engine_never_overwrites_or_installs_bad_archive(tmp_path: Path) -> None:
    dll = b"llama-dll"
    dll_sha = hashlib.sha256(dll).hexdigest()
    zip_data = make_zip_bytes({"llama.dll": dll, "ggml.dll": b"ggml"})
    write_lock(tmp_path, zip_data=zip_data, dll_sha=dll_sha)
    existing = tmp_path / "build" / "llama-cpu"
    existing.mkdir(parents=True)
    (existing / "llama.dll").write_bytes(b"user-dll")
    (existing / "ggml.dll").write_bytes(b"ggml")
    with pytest.raises(environment.SetupError, match="未覆盖"):
        engines.ensure_llama_engine(tmp_path, "llama-cpu", log=lambda *_: None)
    assert (existing / "llama.dll").read_bytes() == b"user-dll"

    other = tmp_path / "other"
    other_dll = b"x"
    zip_missing = make_zip_bytes({"llama.dll": other_dll})
    lock = other / "upstream"
    lock.mkdir(parents=True)
    digest = hashlib.sha256(zip_missing).hexdigest()
    dll_digest = hashlib.sha256(other_dll).hexdigest()
    (lock / "llama.toml").write_text(
        f'''dll_sha256 = "{dll_digest}"
[llama-cpu]
url = "https://example.invalid/llama-cpu.zip"
sha256 = "{digest}"
''',
        encoding="utf-8",
    )
    write_cache_zip(other, "llama-cpu.zip", zip_missing)
    with pytest.raises(environment.SetupError, match="ggml.dll"):
        engines.ensure_llama_engine(other, "llama-cpu", log=lambda *_: None)
    assert not (other / "build" / "llama-cpu").exists()


def write_stock_lock(root: Path, zip_data: bytes, packages: list[str]) -> None:
    digest = hashlib.sha256(zip_data).hexdigest()
    upstream = root / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    (upstream / "polystrata.toml").write_text(
        f'''[windows_cuda]
release = "v0.2.20-poly.18"
revision = "abc"
url = "https://example.invalid/strata-poly.zip"
sha256 = "{digest}"
cuda_packages = {json.dumps(packages)}
''',
        encoding="utf-8",
    )


def test_stock_poly_install_reuse_and_no_overwrite(tmp_path: Path) -> None:
    zip_data = make_zip_bytes(
        {
            "strata-poly.exe": b"poly",
            "strata-vision.exe": b"vision",
            "profiles/qwen4exp-40x256.prof": b"prof",
            "BUILD.json": b'{"version": "0.1.66"}',
        }
    )
    write_stock_lock(tmp_path, zip_data, [])
    write_cache_zip(tmp_path, "strata-poly.zip", zip_data)
    logs: list[str] = []
    folder = engines.ensure_stock_poly(
        tmp_path, env={}, python=Path("python"), log=logs.append
    )
    assert folder == tmp_path / "build" / "upstream"
    assert (folder / "strata-poly.exe").read_bytes() == b"poly"
    assert (folder / "strata-vision.exe").read_bytes() == b"vision"
    assert (folder / "profiles" / "qwen4exp-40x256.prof").is_file()
    assert any("已安装锁定的 stock CUDA 引擎" in line for line in logs)

    for path in (tmp_path / ".work" / "cache" / "downloads").glob("*"):
        path.unlink()
    (folder / "BUILD.json").write_text('{"custom": true}', encoding="utf-8")
    again = engines.ensure_stock_poly(
        tmp_path, env={}, python=Path("python"), log=logs.append
    )
    assert again == folder
    assert (folder / "BUILD.json").read_text(encoding="utf-8") == '{"custom": true}'
    assert any("复用已安装的 stock CUDA 引擎" in line for line in logs)

    partial = tmp_path / "partial"
    write_stock_lock(partial, zip_data, [])
    (partial / "build" / "upstream").mkdir(parents=True)
    (partial / "build" / "upstream" / "strata-poly.exe").write_bytes(b"user")
    with pytest.raises(environment.SetupError, match="未覆盖"):
        engines.ensure_stock_poly(
            partial, env={}, python=Path("python"), log=lambda *_: None
        )
    assert (partial / "build" / "upstream" / "strata-poly.exe").read_bytes() == b"user"

    foreign = tmp_path / "foreign"
    write_stock_lock(foreign, zip_data, [])
    (foreign / "build" / "upstream").mkdir(parents=True)
    (foreign / "build" / "upstream" / "notes.txt").write_text("keep")
    with pytest.raises(environment.SetupError, match="未覆盖"):
        engines.ensure_stock_poly(
            foreign, env={}, python=Path("python"), log=lambda *_: None
        )


def test_cuda_runtime_skips_when_present_and_installs_with_uv(tmp_path: Path) -> None:
    logs: list[str] = []
    with pytest.raises(environment.SetupError, match="uv"):
        engines.ensure_cuda_runtime(
            tmp_path,
            ["nvidia-cublas==1", "nvidia-cuda-runtime==1"],
            env={"PATH": ""},
            python=Path("python"),
            log=lambda *_: None,
        )
    dll_dir = tmp_path / ".work" / "cuda" / "nvidia" / "cu13" / "bin" / "x86_64"
    dll_dir.mkdir(parents=True)
    (dll_dir / "cublas64_13.dll").write_bytes(b"cublas")
    (dll_dir / "cudart64_13.dll").write_bytes(b"cudart")
    logs.clear()
    engines.ensure_cuda_runtime(
        tmp_path,
        ["nvidia-cublas==1", "nvidia-cuda-runtime==1"],
        env={"PATH": ""},
        python=Path("python"),
        log=logs.append,
    )
    assert any("已就绪" in line for line in logs)

    empty = tmp_path / "install"
    uv = empty / ".work" / "tools" / ("uv.exe" if os.name == "nt" else "uv")
    uv.parent.mkdir(parents=True)
    uv.write_text("fake")
    calls: list[list[str]] = []

    def runner(cmd, *, cwd=None, env=None):
        calls.append(cmd)
        target = Path(cmd[cmd.index("--target") + 1])
        folder = target / "nvidia" / "cu13" / "bin" / "x86_64"
        folder.mkdir(parents=True)
        (folder / "cublas64_13.dll").write_bytes(b"a")
        (folder / "cudart64_13.dll").write_bytes(b"b")
        return SimpleNamespace(returncode=0)

    logs.clear()
    engines.ensure_cuda_runtime(
        empty,
        ["nvidia-cublas==1", "nvidia-cuda-runtime==1"],
        env={"PATH": ""},
        python=Path("python"),
        log=logs.append,
        runner=runner,
    )
    assert calls[0][:4] == [str(uv), "pip", "install", "--python"]
    assert "--target" in calls[0] and "--no-deps" in calls[0]
    assert str(empty / ".work" / "cuda") in calls[0]
    assert any("已安装 NVIDIA CUDA 运行库" in line for line in logs)


def test_native_wrapper_and_toolchain_detection(tmp_path: Path) -> None:
    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("rem")
    nvcc = tmp_path / "cuda" / "bin" / "nvcc.exe"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_bytes(b"nvcc")
    root = tmp_path / "repo"
    (root / ".work" / "tmp").mkdir(parents=True)
    script = engines.native_wrapper(root, None, vcvars, nvcc)
    assert "\r\n" in script
    assert f'call "{vcvars}" >nul' in script
    assert f'set "PATH={nvcc.parent};%PATH%"' in script
    assert str(root / "windows" / "launch" / "build.cmd") in script
    local = root / ".work" / "tools" / "msvc" / "setup_x64.bat"
    without_vcvars = engines.native_wrapper(root, local, vcvars, nvcc)
    assert f'call "{vcvars}"' not in without_vcvars

    env = {"MOE_VCVARS": str(vcvars), "MOE_NVCC": str(nvcc), "PATH": ""}
    scripts = root / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "cmake.exe").write_bytes(b"cmake")
    (scripts / "ninja.exe").write_bytes(b"ninja")
    state = engines.toolchain_state(root, env, windows=True)
    assert state.ready, state.problems
    assert state.vcvars == vcvars and state.nvcc == nvcc
    assert state.cmake == scripts / "cmake.exe"


def test_existing_native_engine_is_reused_without_compiling(tmp_path: Path) -> None:
    native = tmp_path / "build" / "native"
    native.mkdir(parents=True)
    (native / "strata-poly.exe").write_bytes(b"poly")
    (native / "strata-vision.exe").write_bytes(b"vision")
    assert engines.native_ready(tmp_path)
    logs: list[str] = []
    folder = engines.build_native_engine(tmp_path, env={"PATH": ""}, log=logs.append)
    assert folder == native
    assert any("复用已有本地构建引擎" in line for line in logs)


def test_missing_toolchain_is_reported(tmp_path: Path) -> None:
    with pytest.raises(engines.NativeBuildUnavailable) as error:
        engines.build_native_engine(tmp_path, env={"PATH": ""}, log=lambda *_: None)
    assert "MSVC" in str(error.value) or "nvcc" in str(error.value)
