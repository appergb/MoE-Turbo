"""Exercise one production patch on top of its exact locked predecessors."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import pytest

from upstream.prepare import ROOT, git, patches, stage_sources

LOCKED_ENGINE = ROOT / ".work/upstream/polystrata/engine"
if not LOCKED_ENGINE.is_dir():
    LOCKED_ENGINE = ROOT / ".work/polystrata/engine"


def check_roundtrip(target: Path, expected: tuple[str, ...]) -> None:
    if not LOCKED_ENGINE.is_dir() or not shutil.which("git"):
        pytest.skip("Pinned engine source and Git required")

    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        layers = patches()
        for rel in sorted({name for _, inputs in layers for name in inputs}):
            src = LOCKED_ENGINE.parent / rel
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))

        stage_sources(stage, layers)
        for patch, digests in reversed(layers):
            git(stage, "apply", "--reverse", "--whitespace=error", str(patch))
            if patch == target:
                break
        else:
            pytest.fail(f"Unregistered production patch: {target.name}")

        assert set(digests) == set(expected)
        git(stage, "apply", "--check", "--whitespace=error", str(target))
        git(stage, "apply", "--whitespace=error", str(target))
        git(stage, "apply", "--reverse", "--check", "--whitespace=error", str(target))
        git(stage, "apply", "--reverse", "--whitespace=error", str(target))
        for rel, want in digests.items():
            got = hashlib.sha256((stage / rel).read_bytes()).hexdigest()
            assert got == want, f"reverse apply diverged for {rel}"
