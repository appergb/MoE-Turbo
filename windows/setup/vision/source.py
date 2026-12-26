"""Locate the prepared upstream vision sources and verify the temporal-video patch."""

from __future__ import annotations

from pathlib import Path

from .models import SourceInfo
from .paths import SOURCE_CANDIDATES

_VISION = Path("terminal") / "tools" / "vision"
_REQUIRED_FILES = (
    _VISION / "CMakeLists.txt",
    _VISION / "strata_vision.cpp",
    _VISION / "strata-utf8.manifest",
    _VISION / "gpu_arch.h",
    _VISION / "own" / "CMakeLists.txt",
    _VISION / "own" / "own_reader.h",
    _VISION / "own" / "own_reader.cpp",
    _VISION / "own" / "image_prep.h",
    _VISION / "own" / "image_prep.cpp",
    _VISION / "own" / "vit_cpu.cpp",
    Path("engine") / "third_party" / "stb" / "stb_image.h",
    Path("engine") / "include" / "strata" / "core" / "vision_shm.hpp",
)
_PATCH_MARKERS = (
    (_VISION / "own" / "image_prep.cpp", "MOETUBE1"),
    (_VISION / "own" / "image_prep.cpp", "invalid Qwen video tubelet"),
    (_VISION / "own" / "vit_cpu.cpp", "missing temporal patch projection"),
    (_VISION / "own" / "own_reader.cpp", "inconsistent video patch geometry"),
)


def patch_markers() -> tuple[tuple[Path, str], ...]:
    """Return the source markers that prove temporal-video.patch was applied."""
    return _PATCH_MARKERS


def locate_source(root: Path, source: Path | None = None) -> SourceInfo:
    """Find the patched upstream source under the project root.

    ``.work/upstream/polystrata`` is the location staged by the existing setup;
    ``.work/polystrata`` is accepted as the local development workspace fallback.
    """
    root = Path(root)
    if source is not None:
        candidates = [Path(source)]
    else:
        candidates = [root / relative for relative in SOURCE_CANDIDATES]
    existing = [candidate for candidate in candidates if candidate.exists()]
    if not existing:
        listed = "、".join(str(candidate) for candidate in candidates)
        return SourceInfo(
            "missing",
            None,
            f"未找到上游视觉源码（需要包含 terminal\\tools\\vision）：{listed}。"
            "请先运行 MoE-Turbo.cmd setup 准备锁定上游源码。",
        )
    chosen = existing[0]
    if not chosen.is_dir():
        return SourceInfo("incomplete", chosen, f"上游源码路径不是目录：{chosen}")
    missing = [str(relative) for relative in _REQUIRED_FILES if not (chosen / relative).is_file()]
    if missing:
        suffix = f" 等 {len(missing)} 个文件" if len(missing) > 3 else ""
        return SourceInfo(
            "incomplete",
            chosen,
            f"上游视觉源码不完整（{chosen}），缺少：{', '.join(missing[:3])}{suffix}。"
            "请重新运行 setup 准备上游源码。",
        )
    missing_markers: list[str] = []
    for relative, marker in _PATCH_MARKERS:
        try:
            text = (chosen / relative).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if marker not in text:
            missing_markers.append(f"{relative.as_posix()}:{marker}")
    if missing_markers:
        return SourceInfo(
            "unpatched",
            chosen,
            f"上游源码 {chosen} 未包含 temporal-video 补丁（缺少 "
            f"{', '.join(missing_markers[:3])}）。请重新运行 setup（upstream\\prepare.py）应用补丁。",
            temporal_video=False,
            missing_markers=tuple(missing_markers),
        )
    return SourceInfo("ready", chosen, "", temporal_video=True)
