"""Parallel, resumable range download with a pinned upstream SHA-256 check."""

import argparse
import concurrent.futures
import ctypes
import hashlib
import http.client
import os
import threading
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "lowbit"
UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"
HERETIC = "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
HERETIC_REVISION = "a31d2884817f3a887bf3df014d9ac4106a287b18"
HERETIC_DIR = "Heretic-v3-Q4_K_Pure"
AUX = "TRIPqing/Qwen4-8G-Turbo-Win64"
AUX_REVISION = "e04e0748498411781bb44f70b098824129bc0fbf"
TERNARY = "TernaryNet/T-Qwen4-35B-A3B-GGUF"
GSQ = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
FILES = {
    "heretic": (
        HERETIC,
        "Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf",
        "46fe29cf0d79d655fd98dd0d2ccf01628969543cc164243c61814fdd5cdb73b3",
    ),
    "heretic-ple": (
        HERETIC,
        "Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00002-of-00002.gguf",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    "iq4": (
        UNSLOTH,
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
    ),
    "vision": (
        UNSLOTH,
        "mmproj-BF16.gguf",
        "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
    ),
    "q4": (
        UNSLOTH,
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    ),
    "q4-ple": (
        UNSLOTH,
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    "q5": (
        UNSLOTH,
        "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
        "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d",
    ),
    "q6": (
        UNSLOTH,
        "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
        "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a",
    ),
    "iq2": (
        GSQ,
        "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    ),
    "df2": (
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "model.safetensors",
        "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    ),
    "df2-cfg": (
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "config.json",
        "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    ),
    "t3": (
        TERNARY,
        "T-Qwen4-35B-A3B-00001-of-00002.gguf",
        "14bb9f07d171db6ae2983e81f4b262194f87594a486b5092d62fbcb2ec6a60bc",
    ),
    "t3-ple": (
        TERNARY,
        "T-Qwen4-35B-A3B-00002-of-00002.gguf",
        "01c2943116acf0c179a65b781fd56832534a88a1e9333120d0d8e4fda12a3719",
    ),
    "iq3": (
        GSQ,
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
    ),
    "ple": (
        GSQ,
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    ),
    "ple-bf16": (
        GSQ,
        "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    ),
    "profile": (
        AUX,
        "lowbit/poly/profiles/heretic-v3-q4k-pure.prof",
        "48aa8687422ba778c7b3407e72c30686bd5b20208185b065bd64cb7dfaf132af",
    ),
    "draft-vocab": (
        AUX,
        "lowbit/poly/draft_vocab.bin",
        "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91",
    ),
}

# The complete official asset set for the current heretic-v3 reference integration.
DEFAULT_KEYS = (
    "heretic",
    "heretic-ple",
    "ple",
    "vision",
    "df2",
    "df2-cfg",
    "profile",
    "draft-vocab",
)


def destination(key):
    """Return the repository-local destination for a download key."""
    if key not in FILES:
        raise KeyError(key)
    _, name, _ = FILES[key]
    filename = Path(name).name
    if key in ("heretic", "heretic-ple"):
        return BASE / HERETIC_DIR / filename
    if key in ("q4", "q4-ple"):
        return BASE / "UD-Q4_K_M" / filename
    if key.startswith("df2"):
        return BASE / "df2" / filename
    if key == "profile":
        return BASE / "poly" / "profiles" / filename
    if key == "draft-vocab":
        return BASE / "poly" / filename
    return BASE / filename


def source_urls(key):
    repo, name, _ = FILES[key]
    if key in ("q4", "q4-ple", "vision"):
        return [
            f"https://modelscope.cn/models/{repo}/resolve/master/{name}",
            f"https://huggingface.co/{repo}/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/{name}",
        ]
    pinned = {HERETIC: HERETIC_REVISION, AUX: AUX_REVISION}
    if repo in pinned:
        return [f"https://huggingface.co/{repo}/resolve/{pinned[repo]}/{name}"]
    if repo.startswith("https:"):
        return [repo + name]
    urls = [f"https://huggingface.co/{repo}/resolve/main/{name}"]
    if repo != TERNARY:
        urls.insert(0, f"https://modelscope.cn/models/{repo}/resolve/master/{name}")
    return urls


def fetch(key, workers):
    _, _, digest = FILES[key]
    urls = source_urls(key)
    dest = destination(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    state = dest.with_suffix(dest.suffix + ".ranges")
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                print(key, "verified", flush=True)
                return
    for url in list(urls):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"Range": "bytes=0-1023"}), timeout=30
            ) as r:
                size = int(r.headers["Content-Range"].split("/")[-1])
            break
        except (OSError, AttributeError, ValueError) as exc:
            print(key, "metadata", str(exc)[:80], flush=True)
            urls.remove(url)
    else:
        raise RuntimeError(f"no range-capable source for {key}")
    block = 32 * 2**20
    n = (size + block - 1) // block
    if not part.exists() or part.stat().st_size != size:
        state.unlink(missing_ok=True)
        with part.open("wb") as f:
            f.truncate(size)
    done = set(map(int, state.read_text().split())) if state.exists() else set()
    lock = threading.Lock()
    start = time.perf_counter()
    initial = len(done)
    print(key, size, len(done), n, flush=True)

    def get(i):
        a, b = i * block, min(size, (i + 1) * block) - 1
        for retry in range(12):
            url = urls[min(len(urls) - 1, retry // 6)]
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            try:
                with urllib.request.urlopen(req, timeout=40) as r, part.open("r+b") as f:
                    if r.headers.get("Content-Range") != f"bytes {a}-{b}/{size}":
                        raise IOError("incorrect range")
                    f.seek(a)
                    while data := r.read(1024 * 1024):
                        f.write(data)
                    if f.tell() != b + 1:
                        raise IOError("short range")
                with lock:
                    done.add(i)
                    with state.open("a") as f:
                        f.write(f"{i}\n")
                    if len(done) % 10 == 0 or len(done) == n:
                        speed = (len(done) - initial) * block / (time.perf_counter() - start)
                        print(key, len(done), "/", n, round(speed / 1e6, 2), "MB/s", flush=True)
                return
            except (OSError, http.client.HTTPException) as exc:
                print(key, i, retry, str(exc)[:85], flush=True)
                time.sleep(min(retry + 1, 8))
        raise RuntimeError(f"unable to fetch range {i}")

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, [i for i in range(n) if i not in done]))
    with part.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest:
        state.unlink(missing_ok=True)
        raise ValueError(f"{key}: wrong hash {actual}")
    part.replace(dest)
    state.unlink(missing_ok=True)
    print(key, "verified", actual, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download pinned official weights and auxiliary assets.")
    ap.add_argument("keys", metavar="KEY", nargs="*", choices=list(FILES), help="keys to download (default: heretic-v3 set)")
    ap.add_argument("-j", "--jobs", type=int, default=8, help="parallel range workers (default: 8)")
    ap.add_argument("--list", action="store_true", help="list keys and destinations, then exit")
    args = ap.parse_args(argv)
    if args.list:
        for key in FILES:
            mark = "*" if key in DEFAULT_KEYS else " "
            print(f"{mark} {key:12} {destination(key).relative_to(BASE.parent)}")
        return 0
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    keys = args.keys or list(DEFAULT_KEYS)
    BASE.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except (AttributeError, OSError):
            pass
    for key in keys:
        fetch(key, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
