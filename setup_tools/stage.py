"""Stage the portable release beside the running service. Only explicitly activate a stopped install."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from qwen_local.lowbit_engine import production_files
from setup_tools.portable import DIST, NAME, files

LIVE = DIST / NAME
NEXT = DIST / (NAME + ".staging")
BACKUP = DIST / (NAME + ".previous")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage():
    old = json.loads((LIVE / "manifest.json").read_bytes())["files"]
    pinned = dict(production_files())
    with tempfile.TemporaryDirectory(dir=DIST) as directory:
        for name, src in files(Path(directory)):
            target = NEXT / name
            existing = LIVE / name
            sha = pinned.get(src) or digest(src)
            if target.exists() and (existing.exists() and target.samefile(existing)):
                if old.get(name, {}).get("sha256") == sha and src.stat().st_size == existing.stat().st_size:
                    continue
                target.unlink()
            if target.exists() and (target.stat().st_size == src.stat().st_size and digest(target) == sha):
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            if (
                existing.exists()
                and old.get(name, {}).get("sha256") == sha
                and src.stat().st_size == existing.stat().st_size
            ):
                if target.exists():
                    target.unlink()
                target.hardlink_to(existing)
            else:
                tmp = target.with_suffix(target.suffix + ".part")
                shutil.copy2(src, tmp)
                if digest(tmp) != sha:
                    raise ValueError(name)
                tmp.replace(target)
                if name.endswith((".exe", ".gguf")):
                    print("Staged", name, flush=True)


def activate():
    from local import get

    if get() is not None:
        raise RuntimeError("Stop the service before activation")
    if not (NEXT / "serve.py").exists():
        raise RuntimeError("Stage the release first")
    with tempfile.TemporaryDirectory(dir=DIST) as directory:
        for name, src in files(Path(directory)):
            target = LIVE / name
            staged = NEXT / name
            if not staged.is_file():
                raise ValueError(name)
            if staged.stat().st_size != src.stat().st_size or (
                src.stat().st_size < 64 << 20 and digest(staged) != digest(src)
            ):
                raise ValueError("Staging is out of date: " + name)
            if target.exists():
                if staged.samefile(target) or (
                    target.stat().st_size == staged.stat().st_size and digest(target) == digest(staged)
                ):
                    continue
                saved = BACKUP / name
                saved.parent.mkdir(exist_ok=True, parents=True)
                if not saved.exists():
                    shutil.copy2(target, saved)
            target.parent.mkdir(exist_ok=True, parents=True)
            tmp = target.with_suffix(target.suffix + ".new")
            shutil.copy2(staged, tmp)
            tmp.replace(target)
            if not name.startswith("python/"):
                print("Activated", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--activate", action="store_true")
    activate() if p.parse_args().activate else stage()
