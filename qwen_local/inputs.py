"""Responses content sources, scoped short-lived uploads and bounded media conversion."""

import base64
import binascii
import hashlib
import http.client
import io
from collections import OrderedDict
import ipaddress
import json
import math
import re
import secrets
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from python_multipart.multipart import parse_options_header

from qwen_local.extract import BINARY, OFFICE, SPREADSHEETS, TEXT_LIMIT, VIDEO
from qwen_local.lowbit_engine import env
from qwen_local.vision import MAX_IMAGES, ROOT, project

MAX_FILE = 20 << 20
FILE_TTL = 1800
MAX_STORAGE = 96 << 20
MAX_PIXELS = 8_388_608
MAX_VISUAL_TOKENS = 8192
MIN_IMAGE_SIDE = 224
IMAGES = "png jpeg jpg webp gif bmp tif tiff".split()
CAPABILITIES = dict(
    input=["input_text", "input_image", "input_file", "input_video_reference"],
    video_read=["server", "client"],
    image=IMAGES,
    file=["UTF-8", "UTF-16 BOM", "pdf", "rtf", *OFFICE, *SPREADSHEETS, *BINARY],
    video=dict(formats=VIDEO, mode="timestamped sampled frames", max_frames=12, max_seconds=600, audio=False),
    sources=["base64", "data URL", "file_id", "public HTTPS on 443 without redirects"],
    output=["output_text", "function_call"],
    text_format=["text", "json_object", "json_schema"],
    stream=True,
    max_body_bytes=32 << 20,
    max_file_bytes=MAX_FILE,
    max_images=MAX_IMAGES,
    max_visual_tokens=8192,
    upload_ttl_seconds=FILE_TTL,
    overlapping_requests="fifo",
    reasoning_stream="response.reasoning_text.delta",
    tool_stream="response.function_call_arguments.delta",
)


def multipart(content_type, raw):
    kind, opts = parse_options_header(content_type)
    boundary = opts.get(b"boundary", b"")
    if kind != b"multipart/form-data" or not re.fullmatch(rb"[ -~]{1,70}", boundary):
        raise ValueError("Expected multipart/form-data with a boundary")
    marker = b"--" + boundary
    if not raw.startswith(marker + b"\r\n") or not raw.rstrip(b"\r\n").endswith(marker + b"--"):
        raise ValueError("Incomplete multipart upload")
    parts = raw[len(marker) + 2 :].split(b"\r\n" + marker, 5)
    if len(parts) > 4 or parts[-1].rstrip(b"\r\n") != b"--":
        raise ValueError("Expected file and purpose fields")
    fields = {}
    for part in parts[:-1]:
        header, sep, data = part.removeprefix(b"\r\n").partition(b"\r\n\r\n")
        if not sep or len(header) > 8192:
            raise ValueError("Invalid part headers")
        names = [
            v.partition(b":")[2].strip()
            for v in header.split(b"\r\n")
            if v.lower().startswith(b"content-disposition:")
        ]
        if len(names) != 1:
            raise ValueError("Expected one Content-Disposition per part")
        _, disposition = parse_options_header(names[0])
        name = disposition[b"name"]
        if name not in (b"file", b"purpose") or name in fields:
            raise ValueError("Use one file and one purpose")
        fields[name] = data
        if name == b"file":
            filename = disposition[b"filename"].decode("utf8").replace("\\", "/").split("/")[-1]
            if not filename.isprintable() or len(filename) > 255 or filename in (".", "..", ""):
                raise ValueError("Invalid filename")
    if fields.get(b"purpose") not in (b"user_data", b"vision", b"assistants") or not fields.get(b"file"):
        raise ValueError("Expected a file and purpose=user_data, vision or assistants")
    return filename, fields[b"purpose"].decode(), fields[b"file"]


class Uploads:
    """IDs have meaning only on this instance and within the originating client scope."""

    def __init__(self):
        self.lock = threading.RLock()
        self.items = {}

    def prune(self, *, lan=False):
        with self.lock:
            for key, (scope, metadata, _) in list(self.items.items()):
                if metadata["expires_at"] <= time.time() or (lan and scope[0] == "lan"):
                    del self.items[key]

    def add(self, scope, filename, purpose, data):
        if not 0 < len(data) <= MAX_FILE:
            raise ValueError("Files must be nonempty and at most 20 MiB")
        with self.lock:
            self.prune()
            if (
                len(self.items) >= 64
                or sum(len(it[2]) for it in self.items.values()) + len(data) > MAX_STORAGE
            ):
                raise ValueError("Upload capacity reached. Delete unused files.")
            key = "file-" + secrets.token_hex(16)
            created = int(time.time())
            info = dict(
                id=key,
                object="file",
                bytes=len(data),
                created_at=created,
                expires_at=created + FILE_TTL,
                filename=filename,
                purpose=purpose,
                status="processed",
            )
            self.items[key] = (scope, info, data)
            return info

    def get(self, scope, key, *, delete=False):
        with self.lock:
            self.prune()
            if key not in self.items or self.items[key][0] != scope:
                raise LookupError("Unknown or expired local file_id")
            _, info, data = self.items[key]
            if delete:
                del self.items[key]
            return info, data


def fetch(url):
    """Resolve once, pin the destination, verify the original TLS name, never forward headers."""
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or not u.hostname
        or u.username is not None
        or u.password is not None
        or u.port not in (None, 443)
        or len(url) > 4096
        or "\\" in url
        or "%" in u.hostname
        or any(ord(c) <= 32 for c in url)
    ):
        raise ValueError("Use a public HTTPS URL on port 443")
    try:
        addr = socket.getaddrinfo(u.hostname, 443, type=socket.SOCK_STREAM)

        def public(ip):
            a = ipaddress.ip_address(ip)
            if a.version == 6 and a.ipv4_mapped:
                a = a.ipv4_mapped
            if a.is_global and not a.is_multicast and not a.is_reserved:
                return True
            # The workstation's DNS adapter synthesizes benchmarking addresses.
            # Only these specific public static sites can use that route.
            return a in ipaddress.ip_network("198.18.0.0/15") and u.hostname in {
                "upload.wikimedia.org",
                "www.w3.org",
                "raw.githubusercontent.com",
                "cdn.openai.com",
                "developers.openai.com",
                "www.berkshirehathaway.com",
                "api.nga.gov",
            }

        if not addr or not all(public(x[4][0]) for x in addr):
            raise ValueError("Non-public DNS result. Upload the file or use a data URL.")
        conn = http.client.HTTPSConnection(u.hostname, 443, timeout=12, context=ssl.create_default_context())
        conn._create_connection = lambda *a, **k: socket.create_connection((addr[0][4][0], 443), timeout=12)
        try:
            conn.request(
                "GET",
                (u.path or "/") + ("?" + u.query if u.query else ""),
                headers={"Accept-Encoding": "identity"},
            )
            res = conn.getresponse()
            if res.status != 200 or res.getheader("Content-Encoding", "identity") != "identity":
                raise ValueError("HTTPS source must return 200 directly, without compression")
            if int(res.getheader("Content-Length", "0")) > MAX_FILE:
                raise ValueError("Remote file too large")
            buf = bytearray()
            deadline = time.monotonic() + 35
            while len(buf) <= MAX_FILE:
                if time.monotonic() > deadline:
                    raise ValueError("Download timed out")
                block = res.read1(65536)
                if not block:
                    break
                buf.extend(block)
            if len(buf) > MAX_FILE or (res.length is not None and res.length != 0):
                raise ValueError("Invalid remote file length")
            return unquote(PurePosixPath(u.path).name), bytes(buf)
        finally:
            conn.close()
    except (OSError, http.client.HTTPException, UnicodeError):
        raise ValueError("Could not retrieve HTTPS input. Upload or inline the media instead.") from None


def inline(value):
    mime = ""
    if value.startswith("data:"):
        header, sep, value = value.partition(",")
        if not sep or not header.endswith(";base64"):
            raise ValueError("Expected base64 data URL")
        mime = header[5:].partition(";")[0].lower()
    try:
        return mime, base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Invalid base64 data") from None


_RESIZE_LOCK = threading.Lock()
_RESIZE_CACHE: "OrderedDict[tuple, tuple[int, bytes]]" = OrderedDict()
_RESIZE_CACHE_MAX_ITEMS = 64
_RESIZE_CACHE_MAX_BYTES = 32 << 20
_RESIZE_CACHE_BYTES = 0


def _visual_tokens(w: int, h: int) -> int:
    """Conservative Qwen4 ViT 32x32 merged-patch token count."""
    return ((w + 31) // 32) * ((h + 31) // 32)


def _scaled_dims(w: int, h: int, scale: float, min_side: int = MIN_IMAGE_SIDE) -> tuple[int, int]:
    """Compute aspect-preserving downsampled (nw, nh) with min_side floor and 32px patch alignment."""
    if scale >= 1.0:
        return w, h
    floor_side = min(min_side, min(w, h))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    if min(nw, nh) < floor_side:
        floor_scale = floor_side / max(1, min(w, h))
        nw = max(1, int(round(w * floor_scale)))
        nh = max(1, int(round(h * floor_scale)))
    # Snap down to multiples of 32 (without going below floor_side) so ViT wastes zero partial patches
    # and slightly varying historical budgets quantize to identical SHA-256 cache keys.
    if nw >= 32:
        nw = max(floor_side, (nw // 32) * 32)
    if nh >= 32:
        nh = max(floor_side, (nh // 32) * 32)
    nw = min(w, max(1, nw))
    nh = min(h, max(1, nh))
    return nw, nh


def _downsample_png(pic: bytes, target_w: int, target_h: int) -> bytes:
    """Deterministically resize an RGB PNG via Pillow LANCZOS with bounded SHA-256 LRU memoization."""
    global _RESIZE_CACHE_BYTES
    key = (hashlib.sha256(pic).digest(), target_w, target_h)
    with _RESIZE_LOCK:
        hit = _RESIZE_CACHE.get(key)
        if hit is not None:
            _RESIZE_CACHE.move_to_end(key)
            return hit[1]
    from PIL import Image

    with Image.open(io.BytesIO(pic)) as im:
        resized = im.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        resized.save(out, "PNG", compress_level=1)
        data = out.getvalue()
    sz = len(data)
    if sz <= 8 << 20:
        with _RESIZE_LOCK:
            old = _RESIZE_CACHE.pop(key, None)
            if old is not None:
                _RESIZE_CACHE_BYTES -= old[0]
            _RESIZE_CACHE[key] = (sz, data)
            _RESIZE_CACHE_BYTES += sz
            while len(_RESIZE_CACHE) > _RESIZE_CACHE_MAX_ITEMS or _RESIZE_CACHE_BYTES > _RESIZE_CACHE_MAX_BYTES:
                _, (ev_sz, _) = _RESIZE_CACHE.popitem(last=False)
                _RESIZE_CACHE_BYTES -= ev_sz
    return data


def _fit_visual_budget(
    frames: list[tuple[bytes, int, int]],
    *,
    max_pixels: int = MAX_PIXELS,
    max_tokens: int = MAX_VISUAL_TOKENS,
    prior_frames: int = 0,
    prior_tokens: int = 0,
    min_side: int = MIN_IMAGE_SIDE,
) -> tuple[list[bytes], int]:
    """Plan B: preserve newest frames at full resolution; proportionally downsample older historical frames.

    Returns (final_png_list, total_pixels). Raises ValueError only when total frame count exceeds
    MAX_IMAGES or even scaling every frame down to min_side cannot fit the budget.
    """
    n = len(frames)
    if prior_frames + n > MAX_IMAGES:
        raise ValueError("Too many visual pixels or frames")
    if n == 0:
        return [], 0

    avail_tokens = max_tokens - prior_tokens
    avail_pixels = min(max_pixels, avail_tokens * 1024) if prior_tokens > 0 else max_pixels
    if avail_tokens <= 0 or avail_pixels <= 0:
        raise ValueError("Too many visual pixels or frames")

    px = [w * h for _, w, h in frames]
    tok = [_visual_tokens(w, h) for _, w, h in frames]
    total_px = sum(px)
    total_tok = sum(tok)
    if total_px <= avail_pixels and total_tok <= avail_tokens:
        return [pic for pic, _, _ in frames], total_px

    min_dims = [_scaled_dims(w, h, 0.0, min_side) for _, w, h in frames]
    min_px = [mw * mh for mw, mh in min_dims]
    min_tok = [_visual_tokens(mw, mh) for mw, mh in min_dims]

    # Pick the smallest prefix frames[:k] to downsample so the maximum number of newest frames
    # frames[k:] stay at 100% original resolution (crisp clarity + existing SHA-256 cache hits).
    chosen_k = None
    for k in range(1, n + 1):
        kept_px = sum(px[k:])
        kept_tok = sum(tok[k:])
        rem_px = avail_pixels - kept_px
        rem_tok = avail_tokens - kept_tok
        if rem_px >= sum(min_px[:k]) and rem_tok >= sum(min_tok[:k]):
            chosen_k = k
            break
    if chosen_k is None:
        raise ValueError("Too many visual pixels or frames")

    rem_px = avail_pixels - sum(px[chosen_k:])
    rem_tok = avail_tokens - sum(tok[chosen_k:])

    # Water-filling proportional scale on frames[:chosen_k]: scale = sqrt(budget / total_old_pixels)
    dims = [(frames[i][1], frames[i][2]) for i in range(chosen_k)]
    for _ in range(10):
        cur_px = sum(w * h for w, h in dims)
        cur_tok = sum(_visual_tokens(w, h) for w, h in dims)
        if cur_px <= rem_px and cur_tok <= rem_tok:
            break
        locked_px = 0
        locked_tok = 0
        flex_idx = []
        for i, (cw, ch) in enumerate(dims):
            mw, mh = min_dims[i]
            if cw <= mw and ch <= mh:
                locked_px += cw * ch
                locked_tok += _visual_tokens(cw, ch)
            else:
                flex_idx.append(i)
        if not flex_idx:
            break
        flex_rem_px = max(1, rem_px - locked_px)
        flex_rem_tok = max(1, rem_tok - locked_tok)
        flex_cur_px = sum(dims[i][0] * dims[i][1] for i in flex_idx)
        flex_cur_tok = sum(_visual_tokens(dims[i][0], dims[i][1]) for i in flex_idx)
        ratio = min(flex_rem_px / max(1, flex_cur_px), flex_rem_tok / max(1, flex_cur_tok))
        # Slightly nudge below 1.0 when stuck on rounding boundary
        scale = math.sqrt(min(ratio, 0.995))
        changed = False
        for i in flex_idx:
            cw, ch = dims[i]
            nw, nh = _scaled_dims(cw, ch, scale, min_side)
            if (nw, nh) == (cw, ch):
                mw, mh = min_dims[i]
                # Step down by one 32px patch grid step toward floor if still over budget
                if cw > mw:
                    nw = max(mw, ((cw - 1) // 32) * 32)
                    nh = max(mh, min(ch, (int(round(ch * (nw / cw))) // 32) * 32))
                elif ch > mh:
                    nh = max(mh, ((ch - 1) // 32) * 32)
                    nw = max(mw, min(cw, (int(round(cw * (nh / ch))) // 32) * 32))
            if (nw, nh) != (cw, ch):
                dims[i] = (nw, nh)
                changed = True
        if not changed:
            break

    # Final hard guard
    final_old_px = sum(w * h for w, h in dims)
    final_old_tok = sum(_visual_tokens(w, h) for w, h in dims)
    if final_old_px > rem_px or final_old_tok > rem_tok:
        raise ValueError("Too many visual pixels or frames")

    result: list[bytes] = []
    final_total_px = 0
    for i, (pic, orig_w, orig_h) in enumerate(frames):
        if i < chosen_k:
            tw, th = dims[i]
            if (tw, th) != (orig_w, orig_h):
                pic = _downsample_png(pic, tw, th)
            final_total_px += tw * th
        else:
            final_total_px += orig_w * orig_h
        result.append(pic)
    return result, final_total_px


def _count_prior_pictures(messages) -> tuple[int, int]:
    """Count already-projected Picture frames and visual tokens in saved previous_response_id messages."""
    if not messages:
        return 0, 0
    from qwen_local.vision import Picture

    frames = 0
    tokens = 0
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Picture):
                    frames += 1
                    tokens += part.rows
    return frames, tokens


class Inputs:
    def __init__(self, uploads, scope, *, defer_projection: bool = False):
        self.uploads, self.scope = uploads, scope
        self.defer_projection = defer_projection
        self.used = self.count = self.pixels = self.text = 0
        self.videos = 0
        self.frame_count = 0
        self.started = time.monotonic()
        self._pending: list[tuple[list, int, bytes, int, int]] = []

    def parts(self, content):
        if not isinstance(content, list):
            if content is None or isinstance(content, str):
                return content
            raise ValueError("Expected text or content parts")
        from qwen_local.session import as_text

        normalized, local_frames = [], []
        for part in content:
            if isinstance(part, str) or (
                isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
            ):
                normalized.append(as_text([part]))
                continue
            if not isinstance(part, dict):
                raise ValueError("Invalid content part")
            kind = part.get("type")
            if kind in ("input_audio", "audio", "audio_url"):
                raise ValueError("Qwen4-35B-A3B has no audio encoder. Send a transcript as input_text.")
            if kind == "input_video_reference" and part.get("execution") == "client":
                raise ValueError(
                    "Client video_id requires decoded frames. Upload the video with execution=server."
                )
            if kind == "input_video_reference" and (
                part.get("execution") != "server" or not part.get("file_id")
            ):
                raise ValueError("Expected server execution with a video file_id")
            if kind in ("input_image", "image_url"):
                mode, field = "image", "image_url"
            elif kind in ("video_url", "input_video", "input_video_reference"):
                mode, field = "video", "video_url"
            elif kind in ("input_file", "file"):
                mode, field = "file", "file_url"
                if kind == "file":
                    part = part["file"]
            else:
                raise ValueError("Unsupported content part")
            detail = part.get("detail", "auto")
            url = part.get(field)
            if isinstance(url, dict):
                detail = url.get("detail", detail)
                url = url["url"]
            if detail not in ("low", "auto", "high", "original"):
                raise ValueError("Unknown detail")
            name = part.get("filename") or ""
            fid, data = part.get("file_id"), part.get("file_data")
            if sum(x is not None for x in (fid, data, url)) != 1:
                raise ValueError("Provide exactly one source for each input")
            self.count += 1
            if self.count > 16 or time.monotonic() - self.started > 120:
                raise ValueError("Media request exceeds 16 sources or processing budget")
            mime = ""
            if fid is not None:
                metadata, blob = self.uploads.get(self.scope, fid)
                name = metadata["filename"]
            elif url is not None and not url.startswith("data:"):
                remote, blob = fetch(url)
                name = name or remote
            else:
                mime, blob = inline(data if data is not None else url)
            self.used += len(blob)
            if not 0 < len(blob) <= MAX_FILE or self.used > 32 << 20:
                raise ValueError("Media limit is 20 MiB per file and 32 MiB total")
            ext = PurePosixPath(name).suffix[1:].lower()
            if not re.fullmatch("[a-z0-9_]{0,20}", ext):
                ext = ""
            if mode == "file" and (mime.startswith("image/") or ext in IMAGES):
                mode = "image"
            if mode == "file" and (mime.startswith("video/") or ext in VIDEO):
                mode = "video"
            if mode == "video":
                self.videos += 1
            if mode == "file":
                normalized.append("\n[File " + PurePosixPath(name).name[:200] + "]\n")
            for item in parse(mode, ext, detail, blob):
                if isinstance(item, str):
                    self.text += len(item.encode())
                    if self.text > TEXT_LIMIT:
                        raise ValueError("Extracted text exceeds 6 MiB")
                    normalized.append(item)
                else:
                    pic = base64.b64decode(item["png"], validate=True)
                    w, h = struct.unpack_from(">II", pic, 16)
                    self.frame_count += 1
                    if self.frame_count > MAX_IMAGES:
                        raise ValueError("Too many visual pixels or frames")
                    slot_idx = len(normalized)
                    normalized.append(None)
                    if self.defer_projection:
                        self._pending.append((normalized, slot_idx, pic, w, h))
                    else:
                        local_frames.append((slot_idx, pic, w, h))
            if mode == "file":
                normalized.append("\n[End of file]\n")
        if self.defer_projection:
            return normalized if any(p is None for p in normalized) else "".join(normalized)
        if not local_frames:
            return "".join(normalized)
        fitted, fitted_px = _fit_visual_budget([(pic, w, h) for _, pic, w, h in local_frames])
        self.pixels += fitted_px
        if self.pixels > MAX_PIXELS:
            raise ValueError("Too many visual pixels or frames")
        projections = project(fitted)
        for (slot_idx, _, _, _), projected in zip(local_frames, projections):
            normalized[slot_idx] = projected
        return normalized

    def resolve(self, *, prior_messages=None):
        """Apply Plan B across all collected frames in chronological order and project them in one batch."""
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        prior_frames, prior_tokens = _count_prior_pictures(prior_messages)
        fitted, total_px = _fit_visual_budget(
            [(pic, w, h) for _, _, pic, w, h in pending],
            prior_frames=prior_frames,
            prior_tokens=prior_tokens,
        )
        self.pixels = total_px
        projections = project(fitted)
        for (target_list, slot_idx, _, _, _), projected in zip(pending, projections):
            target_list[slot_idx] = projected


_PARSE_LOCK = threading.Lock()
_PARSE_CACHE: "OrderedDict[tuple, tuple[int, list]]" = OrderedDict()
_PARSE_CACHE_MAX_ITEMS = 64
_PARSE_CACHE_MAX_BYTES = 64 << 20
_PARSE_CACHE_BYTES = 0


def parse(mode, ext, detail, blob):
    global _PARSE_CACHE_BYTES
    key = (mode, ext, detail, len(blob), hashlib.sha256(blob).digest())
    with _PARSE_LOCK:
        hit = _PARSE_CACHE.get(key)
        if hit is not None:
            _PARSE_CACHE.move_to_end(key)
            return hit[1]
    try:
        run = subprocess.run(
            [sys.executable, "-B", "-E", "-s", "-X", "utf8", "-m", "qwen_local.extract", mode, ext, detail],
            cwd=ROOT,
            env=env(),
            input=blob,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("Exceeded 30s media decode budget") from None
    if run.returncode:
        if run.returncode == 2:
            raise ValueError("Invalid, encrypted, oversized or unsupported media. Check /v1/capabilities.")
        raise RuntimeError("Media decoder unavailable")
    parsed = json.loads(run.stdout)
    size = len(run.stdout)
    if size <= 16 << 20:
        with _PARSE_LOCK:
            old = _PARSE_CACHE.pop(key, None)
            if old is not None:
                _PARSE_CACHE_BYTES -= old[0]
            _PARSE_CACHE[key] = (size, parsed)
            _PARSE_CACHE_BYTES += size
            while len(_PARSE_CACHE) > _PARSE_CACHE_MAX_ITEMS or _PARSE_CACHE_BYTES > _PARSE_CACHE_MAX_BYTES:
                _, (ev_sz, _) = _PARSE_CACHE.popitem(last=False)
                _PARSE_CACHE_BYTES -= ev_sz
    return parsed
