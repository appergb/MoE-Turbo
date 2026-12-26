"""Filesystem layout of the CPU-only vision slice; every path stays in the project root."""

from __future__ import annotations

from pathlib import Path

VISION_FOLDER = "vision-cpu"
SOURCE_CANDIDATES = (
    Path(".work") / "upstream" / "polystrata",
    Path(".work") / "polystrata",
)
PORTABLE_TOOLCHAIN_DIR = Path(".work") / "tools" / "llvm-mingw"


def cpu_vision_dir(root: Path) -> Path:
    return Path(root) / "build" / VISION_FOLDER


def cpu_vision_exe(root: Path) -> Path:
    return cpu_vision_dir(root) / "bin" / "strata-vision.exe"


def cpu_vision_log(root: Path) -> Path:
    return Path(root) / ".work" / "logs" / "vision-cpu-build.log"


def portable_toolchain_dir(root: Path) -> Path:
    return Path(root) / PORTABLE_TOOLCHAIN_DIR
