"""Content-addressed Qwen projection with bounded, request-owned embedding files."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from PIL import Image, UnidentifiedImageError

from serving.generation.ports import Projection
from serving.generation.turn import Cancelled


def inline_data(source: str) -> tuple[str, bytes]:
    if not isinstance(source, str) or not source.startswith("data:"):
        raise ValueError("Supply inline media or an uploaded file reference")
    header, sep, value = source.partition(",")
    mime, _, encoding = header[5:].partition(";")
    if not sep or encoding != "base64" or not mime.startswith(("image/", "video/")):
        raise ValueError("Expected base64 image or video data")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Malformed base64 media") from exc
    if not raw:
        raise ValueError("Empty media")
    return mime, raw


def _image(raw: bytes) -> None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > 67108864:
                raise ValueError("Image exceeds the per-frame pixel budget")
            im.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image data") from exc


class Reader:
    def __init__(self, wire, work: Path, config: dict, video=None, *, env=None):
        self._env = env
        self._config = config
        self._wire = wire
        self._video = video
        self._lock = Lock()
        self._reader = None
        self._work = work.resolve()

    def _start(self):
        if self._reader is not None and self._reader.alive():
            return
        if self._reader is not None:
            self._reader.close()
        if " " in str(self._work):
            raise ValueError("The native vision work directory must not contain spaces")
        self._work.mkdir(parents=True, exist_ok=True)
        root = self._work

        class LocalReader(self._wire.Vision):
            @staticmethod
            def work_dir():
                return Path(tempfile.mkdtemp(dir=root, prefix="qwen-vision-"))

        self._reader = LocalReader(
            {**self._config, "elastic": False, "max_tokens": 16384}, env=self._env
        )

    def _expand(self, messages, cancel):
        sources = []
        converted = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                converted.append(msg)
                continue
            parts = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in (
                    "image",
                    "video",
                    "image_url",
                    "video_url",
                ):
                    parts.append(part)
                    continue
                source = part.get("source") or part.get("image_url") or part.get("video_url")
                if isinstance(source, dict):
                    source = source.get("url")
                mime, raw = inline_data(source)
                if mime.startswith("video/"):
                    if not self._video:
                        raise ValueError("No video decoder is installed")
                    for seconds, frame in self._video(raw, cancel):
                        parts.extend(
                            [
                                {"type": "text", "text": f"<{seconds:.1f} seconds>"},
                                {"type": "video"},
                            ]
                        )
                        sources.append(frame)
                else:
                    _image(raw)
                    parts.append({"type": "image"})
                    sources.append(raw)
            converted.append({**msg, "content": parts})
        return converted, sources

    @contextmanager
    def project(self, messages, cancel):
        messages, sources = self._expand(messages, cancel)
        if not sources:
            yield Projection(messages)
            return
        if cancel.is_set():
            raise Cancelled()
        merged = None
        try:
            with self._lock:
                self._start()
                encoded = []
                for source in sources:
                    if cancel.is_set():
                        raise Cancelled()
                    keep = [p for p, _ in encoded]
                    if source.startswith(b"MOETUBE1"):
                        key = hashlib.sha256(source).hexdigest()[:32]
                        encoded.append(self._reader.encode_prepared(source, key, keep=keep))
                    else:
                        encoded.append(self._reader.encode(source, keep=keep))
                counts = tuple(n for _, n in encoded)
                keys = tuple(hashlib.sha256(raw).hexdigest()[:16] for raw in sources)
                entries = [p for p, _ in encoded]
                shared = self._wire.VisionShmEntry
                size = sum(
                    p.nbytes if isinstance(p, shared) else Path(p).stat().st_size for p in entries
                )
                merged = self._wire.combined_embeddings_path(self._work, size)
                if any(isinstance(p, shared) for p in entries):
                    self._wire.write_mixed_temporary(merged, entries)
                else:
                    self._wire.write_temporary(merged, entries)
            yield Projection(messages, counts, keys, str(merged))
        finally:
            if merged is not None:
                merged.unlink(missing_ok=True)

    def close(self):
        with self._lock:
            if self._reader is not None:
                self._reader.close()
                self._reader = None
