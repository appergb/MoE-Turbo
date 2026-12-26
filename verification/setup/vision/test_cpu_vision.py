"""Tests for the isolated CPU-only vision setup slice (no Windows, no network)."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import re
import struct
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from windows.setup import environment
from windows.setup.vision import (
    PORTABLE_LOCK,
    Toolchain,
    build_jobs,
    cmake_arguments,
    cpu_vision_exe,
    ensure_cpu_vision,
    ensure_portable_toolchain,
    find_toolchain,
    inspect_cpu_vision,
    locate_source,
    mingw_build_commands,
    mingw_toolchain_file,
    msvc_build_script,
    portable_toolchain_dir,
    portable_toolchain_ready,
    verify_vision_exe,
)
from windows.setup.vision import source as vision_source
from windows.setup.vision import toolchain as vision_toolchain
from windows.setup.vision.selection import select_reader

# ---------------------------------------------------------------------------
# synthetic PE32+ images with an import table (and optional delay imports)
# ---------------------------------------------------------------------------


def make_pe(
    dlls: tuple[str, ...] = ("KERNEL32.dll",),
    *,
    delay_dlls: tuple[str, ...] = (),
    markers: tuple[bytes, ...] = (
        b"invalid Qwen video tubelet",
        b"inconsistent video patch geometry",
    ),
    machine: int = 0x8664,
    magic: int = 0x20B,
) -> bytes:
    pe32plus = magic == 0x20B
    opt_size = 240 if pe32plus else 224
    pe_off = 0x40
    raw_ptr = 0x400
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, pe_off)
    coff = bytearray(24)
    coff[0:4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", coff, 4, machine, 1, 0, 0, 0, opt_size, 0x22)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, magic)
    if pe32plus:
        struct.pack_into("<Q", opt, 24, 0x140000000)
        dirs_off = 112
        struct.pack_into("<I", opt, 108, 16)
    else:
        struct.pack_into("<I", opt, 28, 0x400000)
        dirs_off = 96
        struct.pack_into("<I", opt, 92, 16)

    names = bytearray()

    def add_name(name: str) -> int:
        pos = 0x200 + len(names)
        names.extend(name.encode("ascii") + b"\0")
        return 0x1000 + pos

    import_names = [add_name(name) for name in dlls]
    delay_names = [add_name(name) for name in delay_dlls]
    marker_blob = b"\0".join(markers) if markers else b""
    imp_size = 20 * (len(dlls) + 1) if dlls else 0
    delay_off = imp_size
    delay_size = 32 * (len(delay_dlls) + 1) if delay_dlls else 0
    total = 0x200 + len(names) + len(marker_blob)
    section = bytearray(total)
    section[0x200 : 0x200 + len(names)] = names
    section[0x200 + len(names) : 0x200 + len(names) + len(marker_blob)] = marker_blob
    for index, name_rva in enumerate(import_names):
        struct.pack_into("<IIIII", section, index * 20, 0, 0, 0, name_rva, 0)
    for index, name_rva in enumerate(delay_names):
        base = delay_off + index * 32
        struct.pack_into("<II", section, base, 1, name_rva)

    def set_dir(index: int, rva: int, size: int) -> None:
        struct.pack_into("<II", opt, dirs_off + index * 8, rva, size)

    if dlls:
        set_dir(1, 0x1000, imp_size)
    if delay_dlls:
        set_dir(13, 0x1000 + delay_off, delay_size)

    raw_size = ((len(section) + 0x1FF) // 0x200) * 0x200
    section_data = bytes(section) + b"\0" * (raw_size - len(section))
    section_header = bytearray(40)
    section_header[0:8] = b".text\0\0\0"
    struct.pack_into("<IIII", section_header, 8, len(section), 0x1000, raw_size, raw_ptr)
    struct.pack_into("<I", section_header, 36, 0x60000020)
    output = bytearray(raw_ptr)
    output[0:0x40] = dos
    output[pe_off : pe_off + 24] = coff
    output[pe_off + 24 : pe_off + 24 + opt_size] = opt
    section_table = pe_off + 24 + opt_size
    output[section_table : section_table + 40] = section_header
    output.extend(section_data)
    return bytes(output)


class FakeRun:
    def __init__(self, payload: bytes | None = None, *, codes: list[int] | None = None):
        self.payload = payload
        self.codes = list(codes or [])
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, command, *, cwd=None, env=None):
        self.calls.append(([str(part) for part in command], dict(env or {})))
        code = self.codes.pop(0) if self.codes else 0
        if code != 0:
            return SimpleNamespace(returncode=code, stdout="build output before failure\n")
        build_dir = None
        if command and str(command[-1]).endswith(".cmd"):
            wrapper = Path(command[-1]).read_text(encoding="utf-8")
            match = re.search(r'"-B" "([^"]+)"', wrapper)
            if match:
                build_dir = Path(match.group(1))
        else:
            for index, part in enumerate(command):
                if part == "-B" and index + 1 < len(command):
                    build_dir = Path(command[index + 1])
                    break
        if build_dir is not None and self.payload is not None:
            staged = build_dir / "bin" / "strata-vision.exe"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(self.payload)
        return SimpleNamespace(returncode=0, stdout="[1/16] ok\n[16/16] linked\n")


def write_source(
    root: Path, relative: str = ".work/upstream/polystrata", *, patched: bool = True
) -> Path:
    base = root / relative
    for rel in vision_source._REQUIRED_FILES:
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// stub\n", encoding="utf-8")
    if patched:
        for rel, marker in vision_source.patch_markers():
            path = base / rel
            path.write_text(path.read_text(encoding="utf-8") + f"\n// {marker}\n", encoding="utf-8")
    return base


def write_build_tools(root: Path, *, windows: bool = True) -> None:
    scripts = root / ".venv" / ("Scripts" if windows else "bin")
    scripts.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if windows else ""
    (scripts / f"cmake{suffix}").write_bytes(b"cmake")
    (scripts / f"ninja{suffix}").write_bytes(b"ninja")


def write_local_msvc(root: Path) -> Path:
    script = root / ".work" / "tools" / "msvc" / "setup_x64.bat"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("rem local msvc\n", encoding="utf-8")
    return script


def write_portable(root: Path, *, windows: bool = True) -> Path:
    folder = portable_toolchain_dir(root)
    suffix = ".exe" if windows else ""
    for name in vision_toolchain.PORTABLE_BINARIES:
        path = folder / "bin" / (name + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"toolchain")
    return folder


ENV = {"PATH": "", "COMSPEC": "cmd.exe"}


# ---------------------------------------------------------------------------
# PE inspection
# ---------------------------------------------------------------------------


def test_reader_respects_backend_and_requires_both_media_types(tmp_path: Path) -> None:
    engine = tmp_path / "build/native/strata-poly.exe"
    sibling = engine.with_name("strata-vision.exe")
    sibling.parent.mkdir(parents=True)
    sibling.write_bytes(make_pe(("cublas64_12.dll",)))
    assert select_reader(tmp_path, "poly", engine) == sibling
    assert select_reader(tmp_path, "llama-cpu", engine) is None
    cpu = cpu_vision_exe(tmp_path)
    cpu.parent.mkdir(parents=True)
    cpu.write_bytes(make_pe(("cudart64_12.dll",)))
    assert select_reader(tmp_path, "llama-vulkan", engine) is None
    cpu.write_bytes(make_pe())
    assert select_reader(tmp_path, "poly", engine) == sibling
    for backend in ("llama-cpu", "llama-cuda", "llama-vulkan"):
        assert select_reader(tmp_path, backend, engine) == cpu
    sibling.write_bytes(make_pe(("cublas64_13.dll",), markers=()))
    assert select_reader(tmp_path, "poly", engine) == cpu


def test_pe_accepts_cpu_build_with_temporal_markers(tmp_path: Path) -> None:
    exe = tmp_path / "strata-vision.exe"
    exe.write_bytes(
        make_pe(
            ("KERNEL32.dll", "api-ms-win-crt-stdio-l1-1-0.dll", "api-ms-win-crt-runtime-l1-1-0.dll")
        )
    )
    report = verify_vision_exe(exe)
    assert report.ok and report.pe_ok and report.temporal_video
    assert report.machine_name == "x86-64" and report.pe32plus
    assert report.forbidden_imports == ()
    assert report.imports == (
        "KERNEL32.dll",
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "api-ms-win-crt-runtime-l1-1-0.dll",
    )
    assert report.size == exe.stat().st_size
    assert report.sha256 == hashlib.sha256(exe.read_bytes()).hexdigest()


def test_pe_rejects_cuda_and_dynamic_runtime_imports(tmp_path: Path) -> None:
    cuda = tmp_path / "cuda.exe"
    cuda.write_bytes(make_pe(("KERNEL32.dll", "cublas64_13.dll", "cudart64_13.dll")))
    report = verify_vision_exe(cuda)
    assert not report.ok and report.pe_ok
    assert "cublas64_13.dll" in report.forbidden_imports
    assert "cudart64_13.dll" in report.forbidden_imports

    delayed = tmp_path / "delayed.exe"
    delayed.write_bytes(make_pe(("KERNEL32.dll",), delay_dlls=("cublas64_12.dll",)))
    assert "cublas64_12.dll" in verify_vision_exe(delayed).forbidden_imports

    dynamic_crt = tmp_path / "dynamic-crt.exe"
    dynamic_crt.write_bytes(make_pe(("KERNEL32.dll", "VCRUNTIME140.dll", "MSVCP140.dll")))
    crt_report = verify_vision_exe(dynamic_crt)
    assert not crt_report.ok
    assert set(crt_report.forbidden_imports) == {"VCRUNTIME140.dll", "MSVCP140.dll"}

    mingw_runtime = tmp_path / "mingw-runtime.exe"
    mingw_runtime.write_bytes(
        make_pe(("KERNEL32.dll", "libc++.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll"))
    )
    mingw_report = verify_vision_exe(mingw_runtime)
    assert not mingw_report.ok and len(mingw_report.forbidden_imports) == 3


def test_pe_rejects_wrong_architecture_and_missing_video_markers(tmp_path: Path) -> None:
    pe32 = tmp_path / "pe32.exe"
    pe32.write_bytes(make_pe(("KERNEL32.dll",), machine=0x14C, magic=0x10B))
    report = verify_vision_exe(pe32)
    assert not report.ok and not report.pe_ok and "PE32+" in report.reason

    arm = tmp_path / "arm.exe"
    arm.write_bytes(make_pe(("KERNEL32.dll",), machine=0xAA64))
    arm_report = verify_vision_exe(arm)
    assert not arm_report.ok and arm_report.machine_name == "arm64"

    still = tmp_path / "still.exe"
    still.write_bytes(make_pe(("KERNEL32.dll",), markers=()))
    still_report = verify_vision_exe(still)
    assert still_report.pe_ok and not still_report.ok and not still_report.temporal_video
    assert "temporal-video" in still_report.reason

    partial = tmp_path / "partial.exe"
    partial.write_bytes(make_pe(("KERNEL32.dll",), markers=(b"MOETUBE1",)))
    assert not verify_vision_exe(partial).ok

    single = tmp_path / "single-marker.exe"
    single.write_bytes(make_pe(("KERNEL32.dll",), markers=(b"inconsistent video patch geometry",)))
    assert verify_vision_exe(single).temporal_video and verify_vision_exe(single).ok

    not_pe = tmp_path / "not-pe.bin"
    not_pe.write_bytes(b"plain text")
    assert not verify_vision_exe(not_pe).ok
    assert not verify_vision_exe(tmp_path / "missing.exe").ok


# ---------------------------------------------------------------------------
# source and toolchain detection
# ---------------------------------------------------------------------------


def test_source_prefers_staged_upstream_then_workspace_and_checks_patch(tmp_path: Path) -> None:
    missing = locate_source(tmp_path)
    assert missing.state == "missing" and not missing.ready

    workspace = write_source(tmp_path, ".work/polystrata")
    info = locate_source(tmp_path)
    assert info.state == "ready" and info.ready and info.path == workspace
    assert info.temporal_video

    staged = write_source(tmp_path)
    info = locate_source(tmp_path)
    assert info.path == staged

    unpatched = tmp_path / "unpatched"
    write_source(tmp_path, str(unpatched.relative_to(tmp_path)), patched=False)
    unpatched_info = locate_source(tmp_path, source=unpatched)
    assert unpatched_info.state == "unpatched" and not unpatched_info.ready
    assert "temporal-video" in unpatched_info.problem
    assert unpatched_info.missing_markers

    explicit_missing = locate_source(tmp_path, source=tmp_path / "nope")
    assert explicit_missing.state == "missing"


def test_source_reports_incomplete_tree(tmp_path: Path) -> None:
    base = write_source(tmp_path)
    (base / "engine" / "third_party" / "stb" / "stb_image.h").unlink()
    info = locate_source(tmp_path)
    assert info.state == "incomplete" and not info.ready
    assert "stb_image.h" in info.problem


def test_toolchain_prefers_msvc_and_requires_cmake_ninja(tmp_path: Path) -> None:
    write_build_tools(tmp_path)
    no_compiler = find_toolchain(tmp_path, ENV, windows=True)
    assert not no_compiler.ready and no_compiler.can_install and no_compiler.kind == ""

    local = write_local_msvc(tmp_path)
    msvc = find_toolchain(tmp_path, ENV, windows=True)
    assert msvc.kind == "msvc" and msvc.ready and msvc.local_msvc == local
    assert msvc.cmake == tmp_path / ".venv" / "Scripts" / "cmake.exe"
    assert msvc.ninja == tmp_path / ".venv" / "Scripts" / "ninja.exe"

    write_portable(tmp_path)
    still_msvc = find_toolchain(tmp_path, ENV, windows=True)
    assert still_msvc.kind == "msvc"

    tool = tmp_path / ".venv" / "Scripts" / "cmake.exe"
    tool.unlink()
    missing = find_toolchain(tmp_path, ENV, windows=True)
    assert missing.kind == "msvc" and not missing.ready
    assert any("cmake" in problem for problem in missing.problems)

    fresh = tmp_path / "fresh"
    write_build_tools(fresh)
    vcvars = fresh / "vcvars64.bat"
    vcvars.write_text("rem vcvars\n", encoding="utf-8")
    via_vcvars = find_toolchain(fresh, {**ENV, "MOE_VCVARS": str(vcvars)}, windows=True)
    assert via_vcvars.kind == "msvc" and via_vcvars.ready and via_vcvars.vcvars == vcvars

    write_portable(fresh)
    (fresh / ".work" / "tools" / "msvc" / "setup_x64.bat").unlink(missing_ok=True)
    portable = find_toolchain(fresh, ENV, windows=True)
    assert portable.kind == "llvm-mingw" and portable.ready and portable.portable
    assert portable.toolchain_dir == portable_toolchain_dir(fresh)
    assert portable.compiler.name == "x86_64-w64-mingw32-clang++.exe"
    assert portable_toolchain_ready(fresh, windows=True)

    disabled = tmp_path / "disabled"
    write_build_tools(disabled)
    blocked = find_toolchain(disabled, ENV, windows=True, allow_portable=False)
    assert not blocked.ready and not blocked.can_install
    assert any("已禁用" in problem for problem in blocked.problems)


def test_portable_lock_is_fully_pinned() -> None:
    lock = PORTABLE_LOCK
    assert lock["version"].isdigit()
    assert lock["filename"] == f"llvm-mingw-{lock['version']}-ucrt-x86_64.zip"
    assert lock["url"] == (
        "https://github.com/mstorsjo/llvm-mingw/releases/download/"
        f"{lock['version']}/{lock['filename']}"
    )
    assert len(lock["sha256"]) == 64 and all(c in "0123456789abcdef" for c in lock["sha256"])
    assert int(lock["size"]) > 100_000_000


# ---------------------------------------------------------------------------
# build command construction
# ---------------------------------------------------------------------------


def test_cmake_arguments_and_msvc_wrapper(tmp_path: Path) -> None:
    source = tmp_path / "src"
    build_dir = tmp_path / "build"
    cmake = tmp_path / "cmake.exe"
    ninja = tmp_path / "ninja.exe"
    args = cmake_arguments(source, build_dir, ninja, msvc=True)
    assert "-G" in args and args[args.index("-G") + 1] == "Ninja"
    assert f"-DCMAKE_MAKE_PROGRAM={ninja}" in args
    assert "-DCMAKE_BUILD_TYPE=Release" in args
    assert "-DSTRATA_PORTABLE=ON" in args
    assert "-DSTRATA_VISION_CUDA=OFF" in args
    assert "-DSTRATA_VISION_HIP=OFF" in args
    assert "-DSTRATA_VISION_SYCL=OFF" in args
    assert "-DSTRATA_VISION_METAL=OFF" in args
    assert "-DSTRATA_VISION_ORACLES=OFF" in args
    assert "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded" in args
    assert "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded" not in cmake_arguments(
        source, build_dir, ninja, msvc=False
    )

    local = write_local_msvc(tmp_path)
    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("rem\n", encoding="utf-8")
    msvc = Toolchain(
        kind="msvc",
        ready=True,
        cmake=cmake,
        ninja=ninja,
        local_msvc=local,
        vcvars=vcvars,
    )
    script = msvc_build_script(tmp_path, source, build_dir, msvc, 6)
    assert "\r\n" in script
    assert f'call "{local}" >nul' in script
    assert f'call "{vcvars}"' not in script
    assert '"-DSTRATA_VISION_CUDA=OFF"' in script
    assert '"-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"' in script
    assert '"--target" "strata-vision"' in script
    assert '"--parallel" "6"' in script
    assert f'"-B" "{build_dir}"' in script
    assert f'"-S" "{source / "terminal" / "tools" / "vision"}"' in script
    assert "exit /b %ERRORLEVEL%" in script

    via_vcvars = replace(msvc, local_msvc=None)
    script2 = msvc_build_script(tmp_path, source, build_dir, via_vcvars, 4)
    assert f'call "{vcvars}" >nul' in script2
    assert 'call "' + str(local) + '"' not in script2

    assert build_jobs({"MOE_BUILD_JOBS": "7"}) == 7
    assert build_jobs({"MOE_BUILD_JOBS": "999"}) == 4
    assert build_jobs({"MOE_BUILD_JOBS": "abc"}) == 4
    assert build_jobs({}) == 4


def test_mingw_toolchain_file_and_commands(tmp_path: Path) -> None:
    toolchain_dir = write_portable(tmp_path)
    text = mingw_toolchain_file(toolchain_dir)
    assert "set(CMAKE_SYSTEM_NAME Windows)" in text
    assert "set(CMAKE_SYSTEM_PROCESSOR AMD64)" in text
    assert "x86_64-w64-mingw32-clang++.exe" in text
    assert "x86_64-w64-mingw32-windres.exe" in text
    assert 'set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")' in text
    assert "\\" not in text.split("set(CMAKE_CXX_COMPILER", 1)[1].split("\n", 1)[0]

    cmake = tmp_path / "cmake.exe"
    ninja = tmp_path / "ninja.exe"
    toolchain_file = tmp_path / "tc.cmake"
    commands = mingw_build_commands(
        cmake, ninja, tmp_path / "src", tmp_path / "build", toolchain_file, 5
    )
    assert len(commands) == 2
    assert commands[0][0] == str(cmake)
    assert f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}" in commands[0]
    assert "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded" not in commands[0]
    assert commands[1][:4] == [str(cmake), "--build", str(tmp_path / "build"), "--target"]
    assert commands[1][-2:] == ["--parallel", "5"]


# ---------------------------------------------------------------------------
# detect / ensure flow (fake runner, no network)
# ---------------------------------------------------------------------------


def test_ensure_reuses_valid_existing_and_never_overwrites_invalid(tmp_path: Path) -> None:
    exe = cpu_vision_exe(tmp_path)
    exe.parent.mkdir(parents=True)
    payload = make_pe(("KERNEL32.dll",))
    exe.write_bytes(payload)

    def no_runner(*args, **kwargs):
        raise AssertionError("existing valid executable must be reused")

    logs: list[str] = []
    assert ensure_cpu_vision(tmp_path, ENV, log=logs.append, runner=no_runner, windows=True) == exe
    assert any("复用已有 CPU 视觉阅读器" in line for line in logs)
    assert exe.read_bytes() == payload

    broken = tmp_path / "broken"
    bad_exe = cpu_vision_exe(broken)
    bad_exe.parent.mkdir(parents=True)
    bad_exe.write_bytes(b"user file")
    with pytest.raises(environment.SetupError, match="不会覆盖"):
        ensure_cpu_vision(broken, ENV, log=lambda *_: None, runner=no_runner, windows=True)
    assert bad_exe.read_bytes() == b"user file"

    non_windows = tmp_path / "mac"
    with pytest.raises(environment.SetupError, match="Windows"):
        ensure_cpu_vision(non_windows, ENV, log=lambda *_: None, windows=False)


def test_ensure_does_not_replace_non_directory_build_path(tmp_path: Path) -> None:
    write_source(tmp_path)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)
    conflict = tmp_path / "build" / "vision-cpu"
    conflict.parent.mkdir(parents=True)
    conflict.write_text("user file", encoding="utf-8")
    runner = FakeRun(make_pe(("KERNEL32.dll",)))
    with pytest.raises(environment.SetupError, match="不是目录"):
        ensure_cpu_vision(tmp_path, ENV, log=lambda *_: None, runner=runner, windows=True)
    assert conflict.read_text(encoding="utf-8") == "user file"
    assert runner.calls == []


def test_ensure_builds_with_msvc_wrapper_and_publishes_once(tmp_path: Path) -> None:
    write_source(tmp_path)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)
    native = tmp_path / "build" / "native" / "strata-vision.exe"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native-sentinel")
    keep = tmp_path / "build" / "vision-cpu" / "keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("keep", encoding="utf-8")

    payload = make_pe(("KERNEL32.dll", "api-ms-win-crt-stdio-l1-1-0.dll"))
    runner = FakeRun(payload)
    logs: list[str] = []
    result = ensure_cpu_vision(tmp_path, ENV, log=logs.append, runner=runner, windows=True)
    assert result == cpu_vision_exe(tmp_path)
    assert result.read_bytes() == payload
    assert verify_vision_exe(result).ok
    assert native.read_bytes() == b"native-sentinel"
    assert keep.read_text(encoding="utf-8") == "keep"
    assert len(runner.calls) == 1
    command, env = runner.calls[0]
    assert command[:3] == ["cmd.exe", "/d", "/c"]
    assert env["TMP"] == str(tmp_path / ".work" / "tmp")
    assert env["TEMP"] == str(tmp_path / ".work" / "tmp")
    assert not list((tmp_path / ".work" / "tmp").glob("vision-cpu-build-*"))
    log_path = tmp_path / ".work" / "logs" / "vision-cpu-build.log"
    assert "msvc build" in log_path.read_text(encoding="utf-8")
    assert "[16/16] linked" in log_path.read_text(encoding="utf-8")
    assert any("已安装纯 CPU 视觉阅读器" in line for line in logs)
    assert any("纯 CPU 视觉阅读器已就绪" in line for line in logs)

    # Second call reuses the published file without invoking the builder again.
    logs.clear()
    again = ensure_cpu_vision(tmp_path, ENV, log=logs.append, runner=FakeRun(None), windows=True)
    assert again == result
    assert any("复用已有 CPU 视觉阅读器" in line for line in logs)


def test_ensure_msvc_failure_falls_back_to_portable_llvm_mingw(tmp_path: Path) -> None:
    write_source(tmp_path)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)
    write_portable(tmp_path)
    payload = make_pe(("KERNEL32.dll",))
    runner = FakeRun(payload, codes=[3, 0, 0])
    logs: list[str] = []
    result = ensure_cpu_vision(tmp_path, ENV, log=logs.append, runner=runner, windows=True)
    assert result.read_bytes() == payload
    assert len(runner.calls) == 3
    assert runner.calls[0][0][-1].endswith(".cmd")
    configure, configure_env = runner.calls[1]
    assert configure[0].endswith("cmake.exe")
    assert any(arg.startswith("-DCMAKE_TOOLCHAIN_FILE=") for arg in configure)
    portable_bin = portable_toolchain_dir(tmp_path) / "bin"
    assert str(portable_bin) in configure_env["PATH"]
    build_command = runner.calls[2][0]
    assert "--target" in build_command and "strata-vision" in build_command
    assert any("MSVC 构建失败" in line for line in logs)
    assert any("llvm-mingw" in line for line in logs)
    log_text = (tmp_path / ".work" / "logs" / "vision-cpu-build.log").read_text(encoding="utf-8")
    assert "msvc build" in log_text and "llvm-mingw build" in log_text
    assert not list((tmp_path / ".work" / "tmp").glob("vision-cpu-build-*"))


def test_ensure_build_failure_leaves_no_destination_and_reports_log(tmp_path: Path) -> None:
    write_source(tmp_path)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)
    runner = FakeRun(None, codes=[2])
    logs: list[str] = []
    with pytest.raises(environment.SetupError, match="退出码 2"):
        ensure_cpu_vision(
            tmp_path, ENV, log=logs.append, runner=runner, windows=True, allow_portable=False
        )
    assert not cpu_vision_exe(tmp_path).exists()
    assert not (tmp_path / "build" / "vision-cpu").exists()
    assert not list((tmp_path / ".work" / "tmp").glob("vision-cpu-build-*"))
    log_text = (tmp_path / ".work" / "logs" / "vision-cpu-build.log").read_text(encoding="utf-8")
    assert "build output before failure" in log_text

    # With the portable path allowed but downloads disabled, the MSVC error is preserved.
    with pytest.raises(environment.SetupError, match="MSVC 构建失败，且便携工具链不可用") as error:
        ensure_cpu_vision(
            tmp_path,
            ENV,
            log=lambda *_: None,
            runner=FakeRun(None, codes=[5]),
            windows=True,
            download=False,
        )
    assert "退出码 5" in str(error.value)


def test_ensure_rejects_unpatched_source_before_building(tmp_path: Path) -> None:
    write_source(tmp_path, patched=False)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)

    def no_runner(*args, **kwargs):
        raise AssertionError("unpatched source must not be built")

    with pytest.raises(environment.SetupError, match="temporal-video"):
        ensure_cpu_vision(tmp_path, ENV, log=lambda *_: None, runner=no_runner, windows=True)


def _fake_portable_archive(version: str = "99999999") -> tuple[dict, bytes]:
    root = f"llvm-mingw-{version}-ucrt-x86_64"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in vision_toolchain.PORTABLE_BINARIES:
            bundle.writestr(f"{root}/bin/{name}.exe", b"portable-binary")
        bundle.writestr(f"{root}/LICENSE.TXT", b"license")
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    lock = {
        "version": version,
        "crt": "ucrt",
        "target": "x86_64",
        "filename": f"llvm-mingw-{version}-ucrt-x86_64.zip",
        "url": f"https://example.invalid/{root}.zip",
        "sha256": digest,
        "size": len(data),
        "root": root,
    }
    return lock, data


def test_portable_toolchain_installs_from_verified_cache_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock, data = _fake_portable_archive()
    monkeypatch.setattr(vision_toolchain, "PORTABLE_LOCK", lock)
    cache = tmp_path / ".work" / "cache" / "downloads"
    cache.mkdir(parents=True)
    (cache / f"{lock['sha256'][:12]}-{lock['filename']}").write_bytes(data)

    def no_network(*args, **kwargs):
        raise AssertionError("verified cache must be used without network")

    logs: list[str] = []
    installed = ensure_portable_toolchain(
        tmp_path, ENV, log=logs.append, download=True, opener=no_network, windows=True
    )
    assert installed == portable_toolchain_dir(tmp_path)
    assert portable_toolchain_ready(tmp_path, windows=True)
    metadata = json.loads((installed / ".moe-turbo-toolchain.json").read_text(encoding="utf-8"))
    assert metadata["sha256"] == lock["sha256"] and metadata["version"] == lock["version"]
    assert any("已安装便携编译工具链" in line for line in logs)
    assert not list((tmp_path / ".work" / "tmp").glob("vision-llvm-mingw-*"))

    # A second call reuses the installed toolchain.
    logs.clear()
    again = ensure_portable_toolchain(tmp_path, ENV, log=logs.append, download=False, windows=True)
    assert again == installed
    assert any("复用已有便携编译工具链" in line for line in logs)

    # Foreign files in an existing incomplete toolchain directory are never overwritten.
    other = tmp_path / "other"
    foreign = portable_toolchain_dir(other)
    foreign.mkdir(parents=True)
    (foreign / "notes.txt").write_text("user data", encoding="utf-8")
    with pytest.raises(environment.SetupError, match="未覆盖"):
        ensure_portable_toolchain(other, ENV, log=lambda *_: None, windows=True)
    assert (foreign / "notes.txt").read_text(encoding="utf-8") == "user data"

    offline = tmp_path / "offline"
    with pytest.raises(environment.SetupError, match="禁止下载"):
        ensure_portable_toolchain(offline, ENV, log=lambda *_: None, download=False, windows=True)

    # A previously verified archive in the cache may be reused with download=False.
    cached_root = tmp_path / "cached"
    cached_downloads = cached_root / ".work" / "cache" / "downloads"
    cached_downloads.mkdir(parents=True)
    (cached_downloads / f"{lock['sha256'][:12]}-{lock['filename']}").write_bytes(data)
    logs.clear()
    installed_offline = ensure_portable_toolchain(
        cached_root, ENV, log=logs.append, download=False, windows=True
    )
    assert installed_offline == portable_toolchain_dir(cached_root)
    assert any("复用已下载" in line for line in logs)


def test_ensure_downloads_portable_toolchain_when_no_msvc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock, data = _fake_portable_archive("88888888")
    monkeypatch.setattr(vision_toolchain, "PORTABLE_LOCK", lock)
    cache = tmp_path / ".work" / "cache" / "downloads"
    cache.mkdir(parents=True)
    (cache / f"{lock['sha256'][:12]}-{lock['filename']}").write_bytes(data)
    write_source(tmp_path)
    write_build_tools(tmp_path)
    payload = make_pe(("KERNEL32.dll",))
    runner = FakeRun(payload)
    logs: list[str] = []
    result = ensure_cpu_vision(
        tmp_path,
        ENV,
        log=logs.append,
        runner=runner,
        windows=True,
        opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache only")),
    )
    assert result.read_bytes() == payload
    assert portable_toolchain_ready(tmp_path, windows=True)
    assert len(runner.calls) == 2
    assert runner.calls[0][0][0].endswith("cmake.exe")
    assert any("便携工具链" in line for line in logs)
    assert "llvm-mingw build" in (tmp_path / ".work" / "logs" / "vision-cpu-build.log").read_text(
        encoding="utf-8"
    )


def test_inspect_cpu_vision_states(tmp_path: Path) -> None:
    write_source(tmp_path)
    write_build_tools(tmp_path)
    write_local_msvc(tmp_path)

    buildable = inspect_cpu_vision(tmp_path, ENV, windows=True)
    assert buildable.state == "buildable" and not buildable.ready
    assert buildable.source is not None and buildable.source.ready
    assert buildable.toolchain is not None and buildable.toolchain.kind == "msvc"

    no_source = tmp_path / "no-source"
    write_build_tools(no_source)
    missing = inspect_cpu_vision(no_source, ENV, windows=True)
    assert missing.state == "source-unavailable" and not missing.ready

    no_tool = tmp_path / "no-tool"
    write_source(no_tool)
    unavailable = inspect_cpu_vision(no_tool, ENV, windows=True)
    assert unavailable.state == "toolchain-unavailable"
    assert "cmake" in unavailable.problem and "MSVC" in unavailable.problem

    portable = tmp_path / "portable"
    write_source(portable)
    write_build_tools(portable)
    write_portable(portable)
    inspect_portable = inspect_cpu_vision(portable, ENV, windows=True)
    assert inspect_portable.state == "buildable"
    assert inspect_portable.toolchain is not None
    assert inspect_portable.toolchain.kind == "llvm-mingw"

    ready_root = tmp_path / "ready"
    exe = cpu_vision_exe(ready_root)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(make_pe(("KERNEL32.dll",)))
    ready = inspect_cpu_vision(ready_root, ENV, windows=True)
    assert ready.state == "ready" and ready.ready
    assert ready.exe_report is not None and ready.exe_report.ok

    exe.write_bytes(make_pe(("KERNEL32.dll", "cublas64_13.dll")))
    invalid = inspect_cpu_vision(ready_root, ENV, windows=True)
    assert invalid.state == "invalid" and not invalid.ready
    assert "cublas64_13.dll" in invalid.problem

    broken_portable = tmp_path / "broken-portable"
    write_source(broken_portable)
    write_build_tools(broken_portable)
    foreign = portable_toolchain_dir(broken_portable)
    foreign.mkdir(parents=True)
    (foreign / "notes.txt").write_text("keep", encoding="utf-8")
    broken = inspect_cpu_vision(broken_portable, ENV, windows=True)
    assert broken.state == "toolchain-unavailable"
    assert "未覆盖" in broken.problem
    with pytest.raises(environment.SetupError, match="无法构建"):
        ensure_cpu_vision(
            broken_portable, ENV, log=lambda *_: None, runner=FakeRun(None), windows=True
        )
    assert (foreign / "notes.txt").read_text(encoding="utf-8") == "keep"


def test_vision_cli_json_and_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = importlib.import_module("windows.setup.vision.__main__")
    code = cli.main(["--root", str(tmp_path), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is False
    assert payload["state"] == "source-unavailable"
    assert payload["exe"] == str(cpu_vision_exe(tmp_path))
    assert set(payload) >= {"state", "ready", "exe", "problem", "exe_report", "source", "toolchain"}

    code = cli.main(["--root", str(tmp_path), "--json", "--check"])
    assert code == 1

    exe = cpu_vision_exe(tmp_path)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(make_pe(("KERNEL32.dll",)))
    code = cli.main(["--root", str(tmp_path), "--check"])
    captured = capsys.readouterr()
    assert code == 0
    assert "可用" in captured.out
