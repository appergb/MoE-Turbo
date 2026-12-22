"""Self-contained media fixtures for offline tests (no dependency on external evals package)."""

import io
from fractions import Fraction
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


def image_bytes(fmt: str) -> bytes:
    fmt = fmt.upper()
    if fmt == "PDF":
        return _pdf_bytes()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt == "TIF":
        fmt = "TIFF"
    im = Image.new("RGB", (32, 24), (40, 120, 200))
    out = io.BytesIO()
    im.save(out, format=fmt)
    return out.getvalue()


def _pdf_bytes() -> bytes:
    """A one-page PDF containing a single line of text (valid xref offsets)."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length 43 >>\nstream\nBT /F1 12 Tf 20 50 Td (CODE-1439) Tj ET\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def office_bytes(ext: str) -> bytes:
    ext = ext.lower()
    out = io.BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        if ext in ("odt", "odp", "ods"):
            z.writestr(
                "content.xml",
                '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
                'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
                "<office:body><office:text><text:p>CODE-1439</text:p></office:text></office:body>"
                "</office:document-content>",
            )
        elif ext in ("xlsx", "xltx", "xlsm"):
            z.writestr("xl/sharedStrings.xml", '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>CODE-1439</t></si></sst>')
            z.writestr(
                "xl/worksheets/sheet1.xml",
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row r="1"><c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>',
            )
        elif ext.startswith(("pp", "pot")):
            z.writestr(
                "ppt/slides/slide1.xml",
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp>'
                "<p:txBody><a:p><a:r><a:t>CODE-1439</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
            )
        else:
            z.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>CODE-1439</w:t></w:r></w:p></w:body></w:document>",
            )
    return out.getvalue()


def video_bytes() -> bytes:
    """A 2-second 2-fps MP4 (4 frames -> 4 frame markers + 4 image parts = 8 extracted parts)."""
    import av

    out = io.BytesIO()
    with av.open(out, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.cctx.width = 64
        stream.cctx.height = 64
        stream.cctx.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 2)
        for i in range(4):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), (i * 50 % 256, 100, 150)))
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out.getvalue()
