"""Pinned, independently verifiable Qwen4 inputs. Loading never uses the network."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
MODEL_ID = MANIFEST["model"]
DEFAULT_ROOT = Path(".runtime/model")


@dataclass(frozen=True)
class Asset:
    group: str
    repo: str
    revision: str
    name: str
    size: int
    sha256: str

    def check(self, path: Path) -> None:
        if not path.is_file() or path.stat().st_size != self.size:
            raise ValueError(f"Missing or wrong size: {path} (expected {self.size} bytes)")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"SHA-256 mismatch: {path}")

    def path(self, root: Path) -> Path:
        return root / self.group / self.name


def group_assets(group: str) -> tuple[Asset, ...]:
    entry = MANIFEST["assets"][group]
    return tuple(
        Asset(group, entry["repo"], entry["revision"], f["rfilename"], f["size"], f["sha256"])
        for f in entry["files"]
    )


def verified(root: Path, group: str) -> tuple[Path, ...]:
    assets = group_assets(group)
    for asset in assets:
        asset.check(asset.path(root))
    return tuple(asset.path(root) for asset in assets)


def prepare(root: Path, asset: Asset, sources: list[Path], download: bool) -> Path:
    dest = asset.path(root)
    if dest.exists():
        asset.check(dest)
        return dest
    cross_volume = None
    for source in sources:
        for path in (asset.path(source), source / asset.name):
            if not path.is_file() or path.stat().st_size != asset.size:
                continue
            try:
                asset.check(path)
            except ValueError:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, dest)
            except OSError as exc:
                if exc.errno == errno.EXDEV or getattr(exc, "winerror", None) == 17:
                    cross_volume = exc
                    continue
                raise ValueError(f"Cannot link {path} to {dest}: {exc}") from exc
            return dest
    if cross_volume is not None:
        raise ValueError(f"Use a model directory on the same volume as {dest}") from cross_volume
    if asset.repo == "local":
        raise FileNotFoundError(f"{dest} is an optional local comparison. Supply --reuse DIR")
    if not download:
        raise FileNotFoundError(f"{dest} missing. Supply --reuse DIR or --download")

    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            repo_id=asset.repo,
            filename=asset.name,
            revision=asset.revision,
            local_dir=dest.parent,
            token=False,
        )
    )
    asset.check(path)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--reuse", type=Path, default=[], action="append")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("groups", nargs="+", choices=list(MANIFEST["assets"]))
    args = parser.parse_args()
    for group in args.groups:
        for asset in group_assets(group):
            path = prepare(args.root, asset, args.reuse, args.download)
            print(f"Verified {path} ({asset.size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
