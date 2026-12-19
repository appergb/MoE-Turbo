"""Send image embeddings to the same Qwen4 worker as the text tokens."""

import atexit
import contextlib
import hashlib
import os
import queue
import struct
import subprocess
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from qwen_local.lowbit_engine import BASE, POLY, VISION_ENGINE, env

PAD = 248056
MAX_IMAGES = 16
MAX_ROWS = 8192
ROOT = BASE.parent

_CACHE_LOCK = threading.Lock()
_MEM_CACHE: "OrderedDict[str, Picture]" = OrderedDict()
_MEM_CACHE_MAX_ITEMS = 64
_MEM_CACHE_MAX_BYTES = 256 << 20
_MEM_CACHE_BYTES = 0

_DISK_CACHE_DIR = ROOT / "runtime" / "vision-cache"
_DISK_CACHE_MAX_FILES = 256
_DISK_CACHE_MAX_BYTES = 1024 << 20

_VISION_THREADS = str(max(8, min(16, (os.cpu_count() or 16) - 4)))
_VISION_TIMEOUT = 120.0
_CACHE_TAG = "v1-mt2048-mn16"


@dataclass(frozen=True, slots=True)
class Picture:
    record: bytes
    rows: int
    key: str
    source_png: bytes | None = None
    width: int = 0
    height: int = 0
    current_dims: tuple[int, int] = (0, 0)

    def with_source(
        self,
        source_png: bytes,
        width: int,
        height: int,
        current_dims: tuple[int, int] | None = None,
    ) -> "Picture":
        dims = current_dims or (width, height)
        if (
            self.source_png is not None
            and self.width == width
            and self.height == height
            and self.current_dims == dims
        ):
            return self
        return Picture(self.record, self.rows, self.key, source_png, width, height, dims)

    @classmethod
    def from_bytes(cls, raw: bytes):
        size = len(raw)
        if not 20 < size <= 20 + 2048 * 8192:
            raise ValueError("Invalid projection size")
        magic, rows, w, h, width = struct.unpack_from("<4s4I", raw)
        if magic != b"SVE1" or rows != w * h or width != 2048 or size != 20 + rows * 8192:
            raise ValueError("Unexpected vision tensor")
        return cls(raw, rows, hashlib.sha256(raw).hexdigest())

    @classmethod
    def read(cls, path):
        size = path.stat().st_size
        if not 20 < size <= 20 + 2048 * 8192:
            raise ValueError("Invalid projection size")
        return cls.from_bytes(path.read_bytes())


def _cache_key(png_bytes: bytes) -> str:
    h = hashlib.sha256(_CACHE_TAG.encode("ascii"))
    h.update(png_bytes)
    return h.hexdigest()


def _mem_get(key: str):
    with _CACHE_LOCK:
        pic = _MEM_CACHE.get(key)
        if pic is not None:
            _MEM_CACHE.move_to_end(key)
        return pic


def _mem_put(key: str, pic: Picture) -> None:
    global _MEM_CACHE_BYTES
    with _CACHE_LOCK:
        old = _MEM_CACHE.pop(key, None)
        if old is not None:
            _MEM_CACHE_BYTES -= len(old.record)
        _MEM_CACHE[key] = pic
        _MEM_CACHE_BYTES += len(pic.record)
        while len(_MEM_CACHE) > _MEM_CACHE_MAX_ITEMS or _MEM_CACHE_BYTES > _MEM_CACHE_MAX_BYTES:
            _, evicted = _MEM_CACHE.popitem(last=False)
            _MEM_CACHE_BYTES -= len(evicted.record)


def _disk_get(key: str):
    path = _DISK_CACHE_DIR / f"{key}.sve"
    if not path.is_file():
        return None
    try:
        pic = Picture.read(path)
        with contextlib.suppress(OSError):
            os.utime(path, None)
        return pic
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            path.unlink()
        return None


def _disk_put(key: str, pic: Picture) -> None:
    try:
        _DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        dest = _DISK_CACHE_DIR / f"{key}.sve"
        if not dest.is_file():
            fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".sve", dir=_DISK_CACHE_DIR)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(pic.record)
                Path(tmp).replace(dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        files = []
        total = 0
        for entry in _DISK_CACHE_DIR.iterdir():
            if entry.suffix != ".sve":
                continue
            try:
                st = entry.stat()
                files.append((st.st_mtime_ns, st.st_size, entry))
                total += st.st_size
            except OSError:
                pass
        if len(files) > _DISK_CACHE_MAX_FILES or total > _DISK_CACHE_MAX_BYTES:
            files.sort()
            for _, sz, entry in files:
                if len(files) <= _DISK_CACHE_MAX_FILES and total <= _DISK_CACHE_MAX_BYTES:
                    break
                with contextlib.suppress(OSError):
                    entry.unlink()
                    total -= sz
    except OSError:
        pass


class _VisionWorker:
    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._lines: "queue.Queue[bytes | None]" = queue.Queue()
        self._reader = None

    def _spawn_locked(self):
        self._close_locked()
        cmd = [
            str(VISION_ENGINE),
            "--mmproj",
            "lowbit/mmproj-BF16.gguf",
            "--threads",
            _VISION_THREADS,
            "--max-tokens",
            "2048",
            "--min-tokens",
            "16",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines: "queue.Queue[bytes | None]" = queue.Queue()

        def _pump():
            try:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    lines.put(raw.rstrip(b"\r\n"))
            finally:
                lines.put(None)

        reader = threading.Thread(target=_pump, name="vision-stdout", daemon=True)
        reader.start()
        try:
            ready = lines.get(timeout=60.0)
        except queue.Empty:
            proc.kill()
            raise RuntimeError("Vision worker failed to become ready") from None
        if not ready or not ready.startswith(b"READY 2048 "):
            proc.kill()
            raise RuntimeError("Vision worker rejected initialization")
        self._proc = proc
        self._lines = lines
        self._reader = reader

    def _close_locked(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                if proc.stdin:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(OSError):
                    proc.wait(timeout=2.0)
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()

    def close(self):
        with self._lock:
            self._close_locked()

    def encode_batch(self, pngs: list[bytes]) -> list[Picture]:
        with self._lock:
            for attempt in range(2):
                if self._proc is None or self._proc.poll() is not None:
                    self._spawn_locked()
                try:
                    with tempfile.TemporaryDirectory(prefix="vision-", dir=BASE) as tmp:
                        folder = Path(tmp).relative_to(ROOT)
                        results = []
                        assert self._proc is not None and self._proc.stdin is not None
                        for i, data in enumerate(pngs):
                            inp = folder / f"{i}.png"
                            out = folder / f"{i}.sve"
                            (ROOT / inp).write_bytes(data)
                            self._proc.stdin.write(f"ENC {inp.as_posix()} {out.as_posix()}\n".encode("ascii"))
                            self._proc.stdin.flush()
                            try:
                                reply = self._lines.get(timeout=_VISION_TIMEOUT)
                            except queue.Empty:
                                self._close_locked()
                                raise RuntimeError("Vision projection timed out") from None
                            if reply is None:
                                raise EOFError("Vision worker exited unexpectedly")
                            if not reply.startswith(b"OK "):
                                raise RuntimeError("Vision projection failed")
                            results.append(Picture.read(ROOT / out))
                        return results
                except (BrokenPipeError, EOFError, OSError):
                    self._close_locked()
                    if attempt == 1:
                        raise RuntimeError("Vision projection failed") from None
            raise RuntimeError("Vision projection failed")


_WORKER = _VisionWorker()
atexit.register(_WORKER.close)


def close_worker():
    _WORKER.close()


def project(images):
    if not images:
        return []
    if len(images) > MAX_IMAGES:
        raise ValueError("Too many pictures or pages")
    keys = [_cache_key(data) for data in images]
    out: list[Picture | None] = [None] * len(images)
    miss_indices: list[int] = []
    miss_unique_keys: list[str] = []
    miss_unique_data: list[bytes] = []
    miss_key_to_pos: dict[str, int] = {}

    for idx, (key, data) in enumerate(zip(keys, images)):
        pic = _mem_get(key)
        if pic is not None:
            out[idx] = pic
            continue
        pic = _disk_get(key)
        if pic is not None:
            _mem_put(key, pic)
            out[idx] = pic
            continue
        if key not in miss_key_to_pos:
            miss_key_to_pos[key] = len(miss_unique_data)
            miss_unique_keys.append(key)
            miss_unique_data.append(data)
        miss_indices.append(idx)

    if miss_unique_data:
        encoded = _WORKER.encode_batch(miss_unique_data)
        for key, pic in zip(miss_unique_keys, encoded):
            _mem_put(key, pic)
            _disk_put(key, pic)
        for idx in miss_indices:
            out[idx] = encoded[miss_key_to_pos[keys[idx]]]

    return out


def expand(ids, pictures):
    rows = [p.rows for p in pictures]
    if len(rows) > MAX_IMAGES or sum(rows) > MAX_ROWS:
        raise ValueError("Visual context exceeds 16 images or 8192 visual tokens")
    if ids.count(PAD) != len(rows):
        raise ValueError("Vision placeholder count differs from input")
    result = []
    it = iter(rows)
    for token in ids:
        if token == PAD:
            result.extend([PAD] * next(it))
        else:
            result.append(token)
    return result
