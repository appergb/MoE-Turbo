"""Responses content sources, scoped short-lived uploads and unlimited-screenshot visual window."""

import base64
import binascii
import hashlib
import http.client
import io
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
from collections import OrderedDict
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from python_multipart.multipart import parse_options_header

from qwen_local.compat import ENDPOINTS, ENDPOINT_TYPES
from qwen_local.config import load_config
from qwen_local.extract import BINARY, OFFICE, SPREADSHEETS, TEXT_LIMIT, VIDEO
from qwen_local.lowbit_engine import env
from qwen_local.vision import MAX_IMAGES, ROOT, Picture, project

RUNTIME_CONFIG = load_config()
MAX_BODY_BYTES = RUNTIME_CONFIG["server"]["max_body_mib"] << 20

MAX_FILE = 20 << 20
MAX_REQUEST_MEDIA_BYTES = 256 << 20
FILE_TTL = 1800
MAX_UPLOAD_ITEMS = 128
MAX_STORAGE = 96 << 20
MAX_PIXELS = 8_388_608
MAX_VISUAL_TOKENS = 8192
MIN_IMAGE_SIDE = 224
OMITTED_IMAGE_PLACEHOLDER = "\n[Earlier image omitted from active visual window]\n"
IMAGES = "png jpeg jpg webp gif bmp tif tiff".split()
CAPABILITIES = dict(
    protocol="openai_responses_v1",
    authentication="bearer_api_key",
    protocols=ENDPOINT_TYPES,
    endpoints=[
        *ENDPOINTS,
        "/v1/responses/compact",
        "/v1/responses/input_tokens",
        "/v1/conversations",
        "/v1/files",
        "/v1/models",
        "/v1/capabilities",
        "/v1/metrics",
        RUNTIME_CONFIG["monitoring"]["dashboard_path"],
        "/v1/ready",
        "/health",
    ],
    gateway_prefixes=["/v1", "/openai/v1", "/anthropic/v1", "/v1beta"],
    input=["input_text", "input_image", "input_file", "input_video_reference", "item_reference"],
    image_detail=["auto", "low", "high", "original"],
    video_read=["server", "client"],
    image=IMAGES,
    file=["UTF-8", "UTF-16 BOM", "pdf", "rtf", *OFFICE, *SPREADSHEETS, *BINARY],
    video=dict(formats=VIDEO, mode="timestamped sampled frames", max_frames=12, max_seconds=600, audio=False),
    sources=["base64", "data URL", "file_id", "public HTTPS on 443 without redirects"],
    output=["reasoning", "message", "output_text", "function_call"],
    include=[],
    reasoning_efforts=["none", "minimal", "low", "medium", "high", "xhigh"],
    reasoning_summaries=["auto", "concise", "detailed"],
    tool_choice=["none", "auto", "required", "function", "allowed_tools"],
    truncation=["disabled", "auto"],
    stateful_modes=["previous_response_id", "conversation"],
    text_format=["text", "json_object", "json_schema"],
    text_verbosity=["low", "medium", "high"],
    stream=True,
    background=True,
    max_body_bytes=MAX_BODY_BYTES,
    max_file_bytes=MAX_FILE,
    max_images=MAX_IMAGES,
    active_visual_window_images=MAX_IMAGES,
    unlimited_session_images=True,
    historical_image_policy="preserve_newest_downsample_older_evict_beyond_16",
    max_visual_tokens=MAX_VISUAL_TOKENS,
    upload_ttl_seconds=FILE_TTL,
    overlapping_requests="fifo",
    reasoning_stream="response.reasoning_text.delta",
    reasoning_summary_stream="response.reasoning_summary_text.delta",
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
    """IDs are strictly isolated per authenticated tenant scope with automatic LRU eviction."""

    def __init__(self):
        self.lock = threading.RLock()
        self.items: "OrderedDict[str, tuple]" = OrderedDict()

    def prune(self, *, lan=False):
        now = time.time()
        with self.lock:
            for key, (scope, metadata, _) in list(self.items.items()):
                if metadata["expires_at"] <= now or (lan and scope[0] == "lan"):
                    del self.items[key]

    def add(self, scope, filename, purpose, data):
        if not 0 < len(data) <= MAX_FILE:
            raise ValueError("Files must be nonempty and at most 20 MiB")
        with self.lock:
            self.prune()
            total = sum(len(it[2]) for it in self.items.values())
            while self.items and (len(self.items) >= MAX_UPLOAD_ITEMS or total + len(data) > MAX_STORAGE):
                _, (_, _, evicted) = self.items.popitem(last=False)
                total -= len(evicted)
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
                raise LookupError("Unknown or expired file_id")
            _, info, data = self.items[key]
            if delete:
                del self.items[key]
            else:
                self.items.move_to_end(key)
            return info, data


def fetch(url):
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
            return a.is_global and not a.is_multicast and not a.is_reserved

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
_RESIZE_CACHE_MAX_ITEMS = 96
_RESIZE_CACHE_MAX_BYTES = 48 << 20
_RESIZE_CACHE_BYTES = 0


def _visual_tokens(w: int, h: int) -> int:
    return ((w + 31) // 32) * ((h + 31) // 32)


def _scaled_dims(w: int, h: int, scale: float, min_side: int = MIN_IMAGE_SIDE) -> tuple[int, int]:
    if scale >= 1.0:
        return w, h
    floor_side = min(min_side, min(w, h))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    if min(nw, nh) < floor_side:
        floor_scale = floor_side / max(1, min(w, h))
        nw = max(1, int(round(w * floor_scale)))
        nh = max(1, int(round(h * floor_scale)))
    if nw >= 32:
        nw = max(floor_side, (nw // 32) * 32)
    if nh >= 32:
        nh = max(floor_side, (nh // 32) * 32)
    nw = min(w, max(1, nw))
    nh = min(h, max(1, nh))
    return nw, nh


def _downsample_png(pic: bytes, target_w: int, target_h: int) -> bytes:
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


def _compute_fitted_dims(
    sizes: list[tuple[int, int]],
    *,
    avail_pixels: int,
    avail_tokens: int,
    min_side: int = MIN_IMAGE_SIDE,
) -> list[tuple[int, int]] | None:
    n = len(sizes)
    if n == 0:
        return []
    if avail_tokens <= 0 or avail_pixels <= 0:
        return None
    px = [w * h for w, h in sizes]
    tok = [_visual_tokens(w, h) for w, h in sizes]
    if sum(px) <= avail_pixels and sum(tok) <= avail_tokens:
        return list(sizes)
    min_dims = [_scaled_dims(w, h, 0.0, min_side) for w, h in sizes]
    min_px = [mw * mh for mw, mh in min_dims]
    min_tok = [_visual_tokens(mw, mh) for mw, mh in min_dims]
    chosen_k = None
    for k in range(1, n + 1):
        rem_px = avail_pixels - sum(px[k:])
        rem_tok = avail_tokens - sum(tok[k:])
        if rem_px >= sum(min_px[:k]) and rem_tok >= sum(min_tok[:k]):
            chosen_k = k
            break
    if chosen_k is None:
        return None
    rem_px = avail_pixels - sum(px[chosen_k:])
    rem_tok = avail_tokens - sum(tok[chosen_k:])
    dims = list(sizes[:chosen_k])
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
        scale = math.sqrt(min(ratio, 0.995))
        changed = False
        for i in flex_idx:
            cw, ch = dims[i]
            nw, nh = _scaled_dims(cw, ch, scale, min_side)
            if (nw, nh) == (cw, ch):
                mw, mh = min_dims[i]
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
    if sum(w * h for w, h in dims) > rem_px or sum(_visual_tokens(w, h) for w, h in dims) > rem_tok:
        return None
    return dims + list(sizes[chosen_k:])


def _fit_visual_budget(
    frames: list[tuple[bytes, int, int]],
    *,
    max_pixels: int = MAX_PIXELS,
    max_tokens: int = MAX_VISUAL_TOKENS,
    prior_frames: int = 0,
    prior_tokens: int = 0,
    min_side: int = MIN_IMAGE_SIDE,
) -> tuple[list[bytes], int]:
    n = len(frames)
    if prior_frames + n > MAX_IMAGES:
        raise ValueError("Too many visual pixels or frames")
    if n == 0:
        return [], 0
    avail_tokens = max_tokens - prior_tokens
    avail_pixels = min(max_pixels, avail_tokens * 1024) if prior_tokens > 0 else max_pixels
    target_dims = _compute_fitted_dims(
        [(w, h) for _, w, h in frames],
        avail_pixels=avail_pixels,
        avail_tokens=avail_tokens,
        min_side=min_side,
    )
    if target_dims is None:
        raise ValueError("Too many visual pixels or frames")
    result: list[bytes] = []
    final_total_px = 0
    for (pic, orig_w, orig_h), (tw, th) in zip(frames, target_dims):
        if (tw, th) != (orig_w, orig_h):
            pic = _downsample_png(pic, tw, th)
        final_total_px += tw * th
        result.append(pic)
    return result, final_total_px


def _resolve_visual_timeline(
    timeline: list[tuple[list, int, str, object]],
    *,
    max_images: int = MAX_IMAGES,
    max_pixels: int = MAX_PIXELS,
    max_tokens: int = MAX_VISUAL_TOKENS,
    min_side: int = MIN_IMAGE_SIDE,
) -> int:
    if not timeline:
        return 0
    if len(timeline) > max_images:
        for target_list, slot_idx, _, _ in timeline[:-max_images]:
            target_list[slot_idx] = OMITTED_IMAGE_PLACEHOLDER
        active = list(timeline[-max_images:])
    else:
        active = list(timeline)

    materialized = []
    for target_list, slot_idx, kind, payload in active:
        if kind == "lazy_image":
            ext, detail, blob = payload
            items = parse("image", ext, detail, blob)
            if len(items) != 1 or not isinstance(items[0], dict) or "png" not in items[0]:
                raise ValueError("Unexpected decoded image payload")
            png = base64.b64decode(items[0]["png"], validate=True)
            w, h = struct.unpack_from(">II", png, 16)
            materialized.append((target_list, slot_idx, "resizable", (png, w, h, None)))
        elif kind == "ready_png":
            png, w, h = payload
            materialized.append((target_list, slot_idx, "resizable", (png, w, h, None)))
        elif kind == "prior_pic":
            pic: Picture = payload
            if pic.source_png is not None and pic.width > 0 and pic.height > 0:
                materialized.append(
                    (target_list, slot_idx, "resizable", (pic.source_png, pic.width, pic.height, pic))
                )
            else:
                materialized.append((target_list, slot_idx, "locked", pic))
        else:
            raise ValueError("Unknown timeline entry kind")

    while materialized:
        locked_tokens = sum(item[3].rows for item in materialized if item[2] == "locked")
        locked_pixels = locked_tokens * 1024
        resizable_indices = [i for i, item in enumerate(materialized) if item[2] == "resizable"]
        resizable_sizes = [(materialized[i][3][1], materialized[i][3][2]) for i in resizable_indices]
        if not resizable_indices:
            if locked_tokens <= max_tokens:
                return locked_pixels
            ev_list, ev_idx, _, _ = materialized.pop(0)
            ev_list[ev_idx] = OMITTED_IMAGE_PLACEHOLDER
            continue
        avail_tokens = max_tokens - locked_tokens
        avail_pixels = min(max_pixels - locked_pixels, avail_tokens * 1024) if locked_tokens > 0 else max_pixels
        target_dims = _compute_fitted_dims(
            resizable_sizes,
            avail_pixels=avail_pixels,
            avail_tokens=avail_tokens,
            min_side=min_side,
        )
        if target_dims is not None:
            break
        if len(materialized) == 1:
            raise ValueError("Too many visual pixels or frames")
        ev_list, ev_idx, _, _ = materialized.pop(0)
        ev_list[ev_idx] = OMITTED_IMAGE_PLACEHOLDER

    if not materialized:
        return 0

    to_project_pngs: list[bytes] = []
    to_project_meta: list[tuple[list, int, bytes, int, int, tuple[int, int]]] = []
    total_px = sum(item[3].rows * 1024 for item in materialized if item[2] == "locked")
    for res_pos, mat_idx in enumerate(resizable_indices):
        target_list, slot_idx, _, (orig_png, orig_w, orig_h, existing_pic) = materialized[mat_idx]
        tw, th = target_dims[res_pos]
        total_px += tw * th
        if existing_pic is not None and existing_pic.current_dims == (tw, th):
            target_list[slot_idx] = existing_pic
            continue
        png_for_vit = orig_png if (tw, th) == (orig_w, orig_h) else _downsample_png(orig_png, tw, th)
        to_project_pngs.append(png_for_vit)
        to_project_meta.append((target_list, slot_idx, orig_png, orig_w, orig_h, (tw, th)))

    if to_project_pngs:
        projected = project(to_project_pngs)
        for (target_list, slot_idx, orig_png, orig_w, orig_h, dims), pic in zip(to_project_meta, projected):
            target_list[slot_idx] = pic.with_source(orig_png, orig_w, orig_h, dims)
    return total_px


class Inputs:
    def __init__(self, uploads, scope, *, defer_projection: bool = False):
        self.uploads, self.scope = uploads, scope
        self.defer_projection = defer_projection
        self.used = self.count = self.pixels = self.text = 0
        self.videos = 0
        self.frame_count = 0
        self.started = time.monotonic()
        self._pending: list[tuple[list, int, str, object]] = []

    def parts(self, content):
        if not isinstance(content, list):
            if content is None or isinstance(content, str):
                return content
            raise ValueError("Expected text or content parts")
        from qwen_local.session import as_text

        normalized = []
        local_timeline: list[tuple[list, int, str, object]] = []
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
            if time.monotonic() - self.started > 120:
                raise ValueError("Media request exceeded processing time budget")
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
            if not 0 < len(blob) <= MAX_FILE or self.used > MAX_REQUEST_MEDIA_BYTES:
                raise ValueError("Media limit is 20 MiB per file and 256 MiB total per request")
            ext = PurePosixPath(name).suffix[1:].lower()
            if not re.fullmatch("[a-z0-9_]{0,20}", ext):
                ext = ""
            if mode == "file" and (mime.startswith("image/") or ext in IMAGES):
                mode = "image"
            if mode == "file" and (mime.startswith("video/") or ext in VIDEO):
                mode = "video"
            if mode == "image":
                self.frame_count += 1
                slot_idx = len(normalized)
                normalized.append(None)
                target = self._pending if self.defer_projection else local_timeline
                target.append((normalized, slot_idx, "lazy_image", (ext, detail, blob)))
                continue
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
                    slot_idx = len(normalized)
                    normalized.append(None)
                    target = self._pending if self.defer_projection else local_timeline
                    target.append((normalized, slot_idx, "ready_png", (pic, w, h)))
            if mode == "file":
                normalized.append("\n[End of file]\n")
        if self.defer_projection:
            return normalized if any(p is None for p in normalized) else "".join(normalized)
        if not local_timeline:
            return "".join(normalized)
        self.pixels += _resolve_visual_timeline(local_timeline)
        return normalized if any(isinstance(p, Picture) for p in normalized) else "".join(normalized)

    def resolve(self, *, prior_messages=None):
        timeline: list[tuple[list, int, str, object]] = []
        if prior_messages:
            for msg in prior_messages:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    for idx, part in enumerate(content):
                        if isinstance(part, Picture):
                            timeline.append((content, idx, "prior_pic", part))
        if self._pending:
            timeline.extend(self._pending)
            self._pending = []
        if not timeline:
            return
        self.pixels = _resolve_visual_timeline(timeline)


_PARSE_LOCK = threading.Lock()
_PARSE_CACHE: "OrderedDict[tuple, tuple[int, list]]" = OrderedDict()
_PARSE_CACHE_MAX_ITEMS = 96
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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
