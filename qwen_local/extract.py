"""Bounded, offline decoding in a disposable process. No file names supplied by clients are opened."""

import base64
import io
import json
import math
import re
import struct
import sys
from zipfile import ZipFile

TEXT_LIMIT = 6 << 20
IMAGE_TYPES = {"PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"}
SPREADSHEETS = "xls xla xlb xlc xlm xlt xlw".split()
OFFICE = "docx dotx docm xlsx xlsm xltx pptx ppsx potx pptm odt odp ods".split()
BINARY = "doc dot ppt pot ppa pps pwz wiz".split()
VIDEO = "mp4 mov m4v mkv webm avi mpg mpeg".split()


def bounded_text(value):
    if not value.strip() or len(value.encode()) > TEXT_LIMIT or "\0" in value:
        raise ValueError("Empty, binary or oversized document text")
    return value


def office(data, ext):
    from defusedxml import ElementTree as ET

    lines, size = [], 0

    def emit(line):
        nonlocal size
        size += len(line) + 1
        if size > TEXT_LIMIT:
            raise ValueError("Document too large")
        lines.append(line)

    with ZipFile(io.BytesIO(data)) as z:
        if len(z.filelist) > 2048 or sum(i.file_size for i in z.filelist) > 32 << 20:
            raise ValueError("Oversized Office archive")
        names = z.namelist()

        def root(name):
            return ET.fromstring(z.read(name), forbid_dtd=True)

        if ext in ("odt", "odp", "ods"):
            for el in root("content.xml").iter():
                if el.tag.rsplit("}", 1)[-1] in ("p", "h"):
                    emit("".join(el.itertext()))
        elif ext in ("xlsx", "xltx", "xlsm"):
            strings = (
                [
                    "".join(n.text or "" for n in x.iterfind(".//{*}t"))
                    for x in root("xl/sharedStrings.xml").iterfind("{*}si")
                ]
                if "xl/sharedStrings.xml" in names
                else []
            )
            sheets = sorted(
                (n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                key=lambda n: int(re.search(r"\d+", n)[0]),
            )
            for name in sheets:
                emit("[" + name + "]")
                for row in root(name).iterfind(".//{*}row"):
                    for cell in row.iterfind("{*}c"):
                        kind = cell.get("t")
                        val = cell.findtext("{*}v", "")
                        if kind == "s":
                            val = strings[int(val)]
                        if kind == "inlineStr":
                            val = "".join(n.text or "" for n in cell.iterfind(".//{*}t"))
                        if not val and cell.find("{*}f") is not None:
                            val = "=" + cell.findtext("{*}f", "")
                        emit(f"{cell.get('r', '')} {val}")
        else:
            parts = (
                sorted(
                    (n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                    key=lambda n: int(re.search(r"\d+", n)[0]),
                )
                if ext.startswith(("pp", "pot"))
                else ["word/document.xml"]
            )
            for name in parts:
                for p in root(name).iterfind(".//{*}p"):
                    emit("".join(n.text or "" for n in p.iterfind(".//{*}t")))
    return "\n".join(lines)


def legacy(data, ext):
    if ext in SPREADSHEETS:
        import xlrd

        book = xlrd.open_workbook(file_contents=data, on_demand=True)
        lines, length = [], 0
        for sheet in book.sheets():
            lines.append(sheet.name)
            for row in range(sheet.nrows):
                s = "\t".join(map(str, sheet.row_values(row)))
                length += len(s) + 1
                if length > TEXT_LIMIT:
                    raise ValueError("Workbook too large")
                lines.append(s)
        return "\n".join(lines)
    import olefile

    with olefile.OleFileIO(io.BytesIO(data)) as ole:
        if ext in ("doc", "dot"):
            doc = ole.openstream("WordDocument").read()
            flags = struct.unpack_from("<H", doc, 10)[0]
            if flags & 0x100:
                raise ValueError("Encrypted document")
            table = ole.openstream("1Table" if flags & 0x200 else "0Table").read()
            offset, size = struct.unpack_from("<II", doc, 418)
            clx = table[offset : offset + size]
            j = 0
            while clx[j] == 1:
                j += 3 + struct.unpack_from("<H", clx, j + 1)[0]
            if clx[j] != 2:
                raise ValueError("Unsupported Word format")
            n = (struct.unpack_from("<I", clx, j + 1)[0] - 4) // 12
            if not 0 < n <= 65536:
                raise ValueError("Invalid Word table")
            cp = struct.unpack_from(f"<{n + 1}I", clx, j + 5)
            if cp[-1] > TEXT_LIMIT or any(a > b for a, b in zip(cp, cp[1:])):
                raise ValueError("Invalid Word text size")
            text = []
            for i in range(n):
                raw = struct.unpack_from("<I", clx, j + 5 + 4 * (n + 1) + 8 * i + 2)[0]
                width = 1 if raw & 0x40000000 else 2
                start = (raw & 0x3FFFFFFF) // (2 if width == 1 else 1)
                text.append(
                    doc[start : start + width * (cp[i + 1] - cp[i])].decode(
                        "cp1252" if width == 1 else "utf-16le", errors="replace"
                    )
                )
            return "".join(text).replace("\r", "\n").replace("\x07", "\t")
        slides = ole.openstream("PowerPoint Document").read()

        def records(pos, end, depth=0):
            while pos + 8 <= end and depth < 32:
                version, kind, n = struct.unpack_from("<HHI", slides, pos)
                pos += 8
                if pos + n > end:
                    raise ValueError("Invalid presentation")
                if version & 15 == 15:
                    yield from records(pos, pos + n, depth + 1)
                elif kind in (4000, 4008):
                    yield slides[pos : pos + n].decode(
                        "utf-16le" if kind == 4000 else "cp1252", errors="replace"
                    )
                pos += n

        return "\n".join(records(0, len(slides)))


def picture(im, detail, *, video=False):
    from PIL import Image, ImageOps

    if im.width * im.height > 100_000_000 or max(im.size) > 32768 or max(im.size) > 100 * min(im.size):
        raise ValueError("Image dimensions exceed limit")
    im = ImageOps.exif_transpose(im)
    pixels = 224 * 1024 if video else {"low": 256, "auto": 768, "high": 1280, "original": 1920}[detail] * 1024
    ratio = min(1, math.sqrt(pixels / (im.width * im.height)))
    im.thumbnail((max(1, int(im.width * ratio)), max(1, int(im.height * ratio))), Image.Resampling.LANCZOS)
    if im.has_transparency_data:
        canvas = Image.new("RGB", im.size, "white")
        canvas.paste(im, mask=im.convert("RGBA").getchannel("A"))
        im = canvas
    out = io.BytesIO()
    im.convert("RGB").save(out, "PNG", compress_level=1)
    return {"png": base64.b64encode(out.getvalue()).decode()}


def pdf(data, detail):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(data) as doc:
        if not 1 <= len(doc) <= 16:
            raise ValueError("PDF must contain 1 to 16 pages")
        for i in range(len(doc)):
            page = doc[i]
            w, h = page.get_size()
            if not (1 <= min(w, h) <= max(w, h) <= 36000) or max(w, h) > 100 * min(w, h):
                raise ValueError("Invalid PDF page dimensions")
            tp = page.get_textpage()
            yield f"\n[Page {i + 1}]\n" + tp.get_text_bounded() + "\n"
            tp.close()
            scale = min(
                2.5,
                math.sqrt(
                    {"low": 240000, "auto": 480000, "high": 900000, "original": 900000}[detail] / (w * h)
                ),
            )
            bitmap = page.render(scale=scale)
            yield picture(bitmap.to_pil(), detail)
            bitmap.close()
            page.close()


def video_frames(data, detail):
    import av

    with av.open(io.BytesIO(data), mode="r", options={"protocol_whitelist": "pipe"}) as c:
        if not set(c.format.name.split(",")) & {"avi", "mov", "mp4", "matroska", "webm", "mpeg"}:
            raise ValueError("Unsupported video container")
        stream = c.streams.video[0]
        if stream.cctx.width * stream.cctx.height > 9_000_000:
            raise ValueError("Video exceeds 9 megapixels")
        stream.cctx.thread_count = 2
        duration = float(stream.duration * stream.time_base) if stream.duration else (c.duration or 0) / 1e6
        if not 0 < duration <= 600:
            raise ValueError("Video must have a known duration of at most 600 seconds")
        total = min(12, max(1, math.ceil(duration * 2)))
        count = 0
        for i in range(total):
            stamp = i * duration / total
            target = int(stamp / stream.time_base) + (stream.start_time or 0)
            c.seek(target, stream=stream, backward=True)
            frame = next((f for f in c.decode(stream) if f.pts is not None and f.pts >= target), None)
            if frame is None:
                continue
            if frame.width * frame.height > 9_000_000:
                raise ValueError("Video frame exceeds limit")
            ts = float((frame.pts - (stream.start_time or 0)) * stream.time_base)
            yield f"\n[Video frame at {ts:.3f}s, visual track only]\n"
            yield picture(frame.to_image(), detail, video=True)
            count += 1
        if count == 0:
            raise ValueError("No video frames")


def extract(kind, ext, detail, data):
    if kind == "image" or (kind == "file" and ext in "png jpg jpeg webp gif bmp tif tiff".split()):
        from PIL import Image

        with Image.open(io.BytesIO(data), formats=list(IMAGE_TYPES)) as im:
            if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) != 1:
                raise ValueError("Only single-frame images are supported")
            yield picture(im, detail)
    elif kind == "video" or ext in VIDEO:
        yield from video_frames(data, detail)
    elif ext == "pdf" or data.startswith(b"%PDF-"):
        yield from pdf(data, detail)
    elif ext in OFFICE:
        yield bounded_text(office(data, ext))
    elif ext == "rtf" or data.startswith(b"{\\rtf"):
        from striprtf.striprtf import rtf_to_text

        yield bounded_text(rtf_to_text(data.decode("latin1")))
    elif ext in BINARY + SPREADSHEETS:
        yield bounded_text(legacy(data, ext))
    else:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
        else:
            text = data.decode("utf-8-sig")
        if any(ord(ch) < 32 and ch not in "\r\n\t\f" for ch in text):
            raise ValueError("Unsupported binary data")
        yield bounded_text(text)


def limit_memory():
    if sys.platform != "win32":
        return
    import ctypes

    # JobObjectExtendedLimitInformation, 64-bit Windows. The parser has no children.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    info = ctypes.create_string_buffer(144)
    struct.pack_into("<I", info, 16, 0x100)
    struct.pack_into("<Q", info, 112, 1 << 30)
    if not (
        job
        and kernel.SetInformationJobObject(job, 9, info, 144)
        and kernel.AssignProcessToJobObject(job, ctypes.c_void_p(-1))
    ):
        raise RuntimeError("Cannot set parser memory budget")


if __name__ == "__main__":
    limit_memory()
    try:
        parts = list(extract(*sys.argv[1:], sys.stdin.buffer.read()))
        if sum(len(x.encode()) for x in parts if isinstance(x, str)) > TEXT_LIMIT:
            raise ValueError("Too much extracted text")
        sys.stdout.buffer.write(json.dumps(parts, ensure_ascii=False).encode())
    except Exception as exc:
        print(type(exc).__name__, file=sys.stderr)
        sys.exit(2)
