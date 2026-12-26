"""Build inline image content parts for the application's projection reader."""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\0", "image/tiff"),
    (b"MM\0*", "image/tiff"),
)


def _mime(raw: bytes) -> str:
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    for prefix, mime in _MAGIC:
        if raw.startswith(prefix):
            return mime
    raise ValueError("Unsupported image format; expected PNG, JPEG, GIF, WebP, BMP or TIFF")


def image(source: Any) -> dict:
    """Return an image content part from a path, bytes, data URL or part mapping."""
    if isinstance(source, Mapping):
        if source.get("type") not in ("image", "image_url"):
            raise ValueError("A media part must be an image or image_url part")
        return dict(source)
    if isinstance(source, str) and source.startswith("data:"):
        header, separator, _ = source.partition(",")
        mime, _, encoding = header[5:].partition(";")
        if not separator or encoding != "base64" or not mime.startswith("image/"):
            raise ValueError("Expected a base64 image data URL")
        return {"type": "image", "source": source}
    if isinstance(source, (str, os.PathLike)):
        raw = Path(source).expanduser().read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        raise TypeError("image() accepts a path, bytes, a data URL or an image part mapping")
    if not raw:
        raise ValueError("Empty image data")
    encoded = base64.b64encode(raw).decode("ascii")
    return {"type": "image", "source": f"data:{_mime(raw)};base64,{encoded}"}
