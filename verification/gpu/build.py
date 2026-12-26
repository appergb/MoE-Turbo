"""Compile the separate CUPTI profiler and stage its local runtime."""

from __future__ import annotations

import shutil
from pathlib import Path

from upstream.prepare import ROOT
from verification.native_variant import build_variant


def build() -> None:
    kit = ROOT / ".work/tools/cupti"
    libraries = list((kit / "lib").glob("cupti64_*.dll"))
    if len(libraries) != 1 or not (kit / "lib/cupti.lib").is_file():
        raise FileNotFoundError("Install the matching CUPTI SDK under .work/tools/cupti")
    dest = build_variant(
        "profile",
        "gpu-timing.patch",
        {"MOE_CUPTI_HOME": str(kit), "MOE_TRACE_SRC": str(Path(__file__).parent.resolve())},
    )
    shutil.copy2(libraries[0], dest / libraries[0].name)


if __name__ == "__main__":
    build()
