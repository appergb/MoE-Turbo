"""Isolated pure-CPU vision reader setup for Windows 10/11 x64 without CUDA.

Public entry points:
    ensure_cpu_vision(root, env, log=print) -> Path
    inspect_cpu_vision(root, env=None) -> VisionInfo
    cpu_vision_exe(root) -> Path
    verify_vision_exe(path) -> ExeReport
"""

from .build import (
    VisionBuildFailed,
    build_cpu_vision,
    build_jobs,
    cmake_arguments,
    mingw_build_commands,
    mingw_toolchain_file,
    msvc_build_script,
)
from .models import ExeReport, SourceInfo, Toolchain, VisionInfo
from .paths import (
    SOURCE_CANDIDATES,
    VISION_FOLDER,
    cpu_vision_dir,
    cpu_vision_exe,
    cpu_vision_log,
    portable_toolchain_dir,
)
from .pe import TEMPORAL_MARKERS, is_forbidden_import, verify_vision_exe
from .source import locate_source
from .state import cpu_vision_ready, ensure_cpu_vision, inspect_cpu_vision
from .toolchain import (
    PORTABLE_LOCK,
    ensure_portable_toolchain,
    find_portable_toolchain,
    find_toolchain,
    portable_toolchain_ready,
)

__all__ = [
    "PORTABLE_LOCK",
    "SOURCE_CANDIDATES",
    "TEMPORAL_MARKERS",
    "VISION_FOLDER",
    "ExeReport",
    "SourceInfo",
    "Toolchain",
    "VisionBuildFailed",
    "VisionInfo",
    "build_cpu_vision",
    "build_jobs",
    "cmake_arguments",
    "cpu_vision_dir",
    "cpu_vision_exe",
    "cpu_vision_log",
    "cpu_vision_ready",
    "ensure_cpu_vision",
    "ensure_portable_toolchain",
    "find_portable_toolchain",
    "find_toolchain",
    "inspect_cpu_vision",
    "is_forbidden_import",
    "locate_source",
    "mingw_build_commands",
    "mingw_toolchain_file",
    "msvc_build_script",
    "portable_toolchain_dir",
    "portable_toolchain_ready",
    "verify_vision_exe",
]
