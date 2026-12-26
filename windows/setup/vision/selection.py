"""Select the same temporal image and video reader in setup, doctor and serving."""

from pathlib import Path

from .paths import cpu_vision_exe
from .pe import verify_vision_exe


def select_reader(root: Path, backend: str, executable: Path | None) -> Path | None:
    if backend == "poly" and executable is not None:
        sibling = executable.with_name("strata-vision.exe")
        report = verify_vision_exe(sibling)
        if report.pe_ok and report.temporal_video:
            return sibling
    portable = cpu_vision_exe(root)
    return portable if verify_vision_exe(portable).ok else None
