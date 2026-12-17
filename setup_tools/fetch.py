"""Fetch the complete official checkpoint, resuming partial shards on Windows."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HF = "https://huggingface.co/Qwen/Qwen4-35B-A3B"
MS = "https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master"


def valid(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        if "lfs" in item:
            return hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs"]["sha256"]
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        digest.update(stream.read())
        return digest.hexdigest() == item["blobId"]


def fetch(item):
    name = item["rfilename"]
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target, item):
        print("verified", name, flush=True)
        return
    part = target.with_name(target.name + ".part")
    for attempt in range(10):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset < item["size"]:
                url = f"{HF}/resolve/{REV}/{name}"
                if "lfs" in item and attempt < 8:
                    url = f"{MS}/{name}"
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=50) as response:
                    if response.status == 206:
                        if not response.headers["Content-Range"].startswith(f"bytes {offset}-"):
                            raise ValueError("wrong range")
                    else:
                        offset = 0
                    with part.open("ab" if offset else "wb") as dest:
                        while block := response.read(2**21):
                            dest.write(block)
            if part.stat().st_size < item["size"]:
                continue
            if not valid(part, item):
                part.unlink()
                raise ValueError("hash mismatch")
            part.replace(target)
            print(time.strftime("%H:%M:%S"), "verified", name, flush=True)
            return
        except (OSError, ValueError) as exc:
            print(name, type(exc).__name__, str(exc)[:100], flush=True)
            time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"Download failed: {name}")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    manifest = ROOT.parent / "checkpoint.json"
    if not manifest.exists():
        api = f"https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/{REV}?blobs=true"
        with urllib.request.urlopen(api, timeout=30) as response:
            data = json.load(response)
        assert data["sha"] == REV
        manifest.write_text(json.dumps(data["siblings"], indent=2))
    files = json.loads(manifest.read_text())
    files.sort(
        key=lambda x: (
            x["size"] > 100_000_000,
            x["rfilename"][:11] not in ["model-00012", "model-00031", "model-00032", "model-00033"],
        )
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, files))
    print("Verified all", len(files), sum(item["size"] for item in files))
