"""Decode untrusted inline video in memory into Qwen's paired temporal patches."""

from __future__ import annotations

import io
import math
import struct

import av
from PIL import Image

from serving.generation.turn import Cancelled


def _open(raw):
    return av.open(
        io.BytesIO(raw), mode="r", options={"protocol_whitelist": "pipe", "max_pixels": "67108864"}
    )


def samples(frames: int, fps: float) -> list[int]:
    if frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame count or rate")
    count = min(frames, max(4, min(int(frames * 2 / fps), 768)))
    return [round(i * (frames - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]


def geometry(w: int, h: int, frames: int, limits: dict):
    if w <= 0 or h <= 0 or w * h > 67108864 or max(w, h) > 200 * min(w, h):
        raise ValueError("Unsupported frame dimensions")
    factor = 32
    if min(w, h) < factor:
        scale = factor / min(w, h)
        w, h = int(w * scale), int(h * scale)
    t = 2 * ((frames + 1) // 2)
    width, height = round(w / factor) * factor, round(h / factor) * factor
    if t * width * height > limits["longest_edge"]:
        ratio = math.sqrt(t * w * h / limits["longest_edge"])
        width = max(1, math.floor(w / ratio / factor)) * factor
        height = max(1, math.floor(h / ratio / factor)) * factor
    elif t * width * height < limits["shortest_edge"]:
        ratio = math.sqrt(limits["shortest_edge"] / (t * w * h))
        width = math.ceil(w * ratio / factor) * factor
        height = math.ceil(h * ratio / factor) * factor
    return width, height


class Video:
    def __init__(self, config: dict):
        if (config["patch_size"], config["merge_size"], config["temporal_patch_size"]) != (
            16,
            2,
            2,
        ):
            raise ValueError("Unexpected Qwen patch geometry")
        self._limits = config["size"]

    def __call__(self, raw: bytes, cancel):
        try:
            yield from self._pairs(raw, cancel)
        except (av.error.FFmpegError, EOFError, OverflowError) as exc:
            raise ValueError("Invalid video") from exc

    def _pairs(self, raw, cancel):
        with _open(raw) as video:
            if not video.streams.video:
                raise ValueError("No video stream")
            stream = video.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 24)
            total = stream.frames
            if not total:
                for _ in video.decode(video=0):
                    total += 1
                    if cancel.is_set():
                        raise Cancelled()
            indices = samples(total, fps)
            w, h = geometry(stream.width, stream.height, len(indices), self._limits)
        header = struct.pack("<8sII", b"MOETUBE1", w, h)
        with _open(raw) as video:
            cursor = 0
            previous = None
            for index, frame in enumerate(video.decode(video=0)):
                if cancel.is_set():
                    raise Cancelled()
                if index != indices[cursor]:
                    continue
                pixels = frame.to_image()
                if pixels.size != (w, h):
                    pixels = pixels.resize((w, h), Image.Resampling.BICUBIC)
                rgb = pixels.convert("RGB").tobytes()
                cursor += 1
                if previous is None:
                    previous = rgb
                else:
                    stamp = (indices[cursor - 2] + index) / (2 * fps)
                    yield stamp, header + previous + rgb
                    previous = None
                if cursor == len(indices):
                    break
            if cursor != len(indices):
                raise ValueError("Video ended before the requested frame sequence")
            if previous is not None:
                yield indices[-1] / fps, header + previous + previous
