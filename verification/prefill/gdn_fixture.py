"""Stage one translation unit from a local copy of the pinned CUDA engine."""

from __future__ import annotations

from pathlib import Path
from shutil import which

from upstream.prepare import ROOT, git, patches

UNIT = "engine/src/poly/qwen4_gdn_prompt.cu"


def local_source() -> Path | None:
    for tree in ("upstream/polystrata", "polystrata"):
        path = ROOT / ".work" / tree / UNIT
        if path.is_file():
            return path
    return None


def stage_gdn(folder: Path, through: str) -> Path:
    """Normalize a clean or already patched unit in a scratch tree."""
    source = local_source()
    if source is None or not which("git"):
        raise FileNotFoundError("Pinned engine and Git required")
    layers = [patch for patch, inputs in patches() if UNIT in inputs]
    index = next(n for n, path in enumerate(layers) if path.stem == through)
    target = folder / UNIT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.read_text("utf-8"), "utf-8", newline="\n")
    for patch in reversed(layers):
        git(folder, "apply", "--reverse", "--include=" + UNIT, str(patch), check=False)
    for patch in layers[: index + 1]:
        git(folder, "apply", "--whitespace=error", "--include=" + UNIT, str(patch))
    return target
