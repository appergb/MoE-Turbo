"""Temporarily compile one instrumented variant and restore the deployed binaries."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from upstream.prepare import ROOT, git, overlay


def build_variant(label: str, patch_name: str, extra: dict[str, str] | None = None) -> Path:
    if os.name != "nt":
        raise RuntimeError("Use the Windows x64 CUDA build host")
    source = ROOT / ".work/upstream/polystrata"
    overlay(source)
    binaries = ROOT / "build/native"
    out = ROOT / "build" / label
    out.mkdir(exist_ok=True, parents=True)
    (ROOT / ".work/tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".work/tmp") as folder:
        backup = Path(folder)
        # Source syncs may replace the on-disk patch during a long NVCC build.
        # Apply and reverse the same private bytes.
        patch = backup / patch_name
        shutil.copyfile(ROOT / "upstream/patches" / patch_name, patch)
        args = ("--whitespace=error", str(patch))
        git(source, "apply", "--check", *args)
        names = ("strata-poly.exe", "poly_logits_dump.exe")
        for name in names:
            if (binaries / name).is_file():
                shutil.copy2(binaries / name, backup / name)
        git(source, "apply", *args)
        try:
            subprocess.run(
                ["cmd.exe", "/d", "/c", r"windows\launch\build.cmd"],
                cwd=ROOT,
                check=True,
                env={**os.environ, "MOE_LOGITS": "ON", **(extra or {})},
            )
            for name in names:
                if name == "poly_logits_dump.exe" and label != "probe":
                    continue
                shutil.copy2(binaries / name, out / name)
            shutil.copytree(binaries / "profiles", out / "profiles", dirs_exist_ok=True)
        finally:
            try:
                git(source, "apply", "--reverse", "--check", *args)
                git(source, "apply", "--reverse", *args)
            finally:
                for name in names:
                    if (backup / name).is_file():
                        shutil.copy2(backup / name, binaries / name)
                    else:
                        (binaries / name).unlink(missing_ok=True)
    return out
