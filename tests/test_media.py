"""Regression tests without GPU allocation or network access."""

import io
import json
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from evals.production import image_bytes, office_bytes, video_bytes
from qwen_local.api_protocol import to_chat, video_request
from qwen_local.extract import extract
from qwen_local.inputs import Inputs, Uploads, fetch, multipart
from qwen_local.session import normalize_messages, response_validator
from qwen_local.vision import PAD, Picture, expand


class MediaTests(unittest.TestCase):
    def test_multipart(self):
        body = (
            b'--abcd\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nuser_data\r\n'
            b'--abcd\r\nContent-Disposition: form-data; name="file"; filename="id.txt"\r\n'
            b"Content-Type: text/plain\r\n\r\nhi\r\n--abcd--\r\n"
        )
        self.assertEqual(
            multipart("multipart/form-data; boundary=abcd", body), ("id.txt", "user_data", b"hi")
        )
        with self.assertRaises(ValueError):
            multipart("multipart/form-data; boundary=abcd", body[:-6])

    def test_scope_ttl_and_delete(self):
        store = Uploads()
        item = store.add(("lan", "a"), "id.txt", "user_data", b"abc")
        with self.assertRaises(LookupError):
            store.get(("lan", "b"), item["id"])
        with patch.object(time, "time", return_value=item["expires_at"]):
            with self.assertRaises(LookupError):
                store.get(("lan", "a"), item["id"])
        self.assertFalse(store.items)
        self.assertNotIn("lan-key", json.dumps(item))

    def test_public_sources_only(self):
        for url in (
            "https://127.0.0.1/",
            "http://example.org",
            "https://[::1]/",
            "file:///input",
            "https://10.0.0.1/a",
            "https://host:8080/path",
            "https://user@host/",
        ):
            with self.assertRaises(ValueError):
                fetch(url)

    def test_formats(self):
        for ext in ("png", "jpeg", "gif", "webp", "tiff", "bmp"):
            self.assertIn("png", list(extract("image", ext, "low", image_bytes(ext.upper())))[0])
        for ext in ("docx", "xlsx", "pptx", "odt"):
            self.assertIn("CODE-1439", "".join(extract("file", ext, "auto", office_bytes(ext))))
        for enc in ("utf-8-sig", "utf-16"):
            self.assertEqual(list(extract("file", "csv", "auto", "α,β".encode(enc))), ["α,β"])
        self.assertIn("png", list(extract("file", "pdf", "low", image_bytes("PDF")))[1])
        self.assertEqual(len(list(extract("video", "mp4", "auto", video_bytes()))), 8)

    def test_xml_is_data_only(self):
        s = io.BytesIO()
        with ZipFile(s, "w") as z:
            z.writestr("word/document.xml", '<!DOCTYPE a [<!ENTITY data "x">]><doc><p>&data;</p></doc>')
        with self.assertRaises(ValueError):
            list(extract("file", "docx", "auto", s.getvalue()))

    def test_invalid_parts(self):
        for part in [
            dict(type="input_image", file_id="a", image_url="https://example.org"),
            dict(type="input_audio", file_id="a"),
            dict(type="input_file", file_data="%%%"),
        ]:
            with self.assertRaises(ValueError):
                Inputs(Uploads(), 0).parts([part])

    def test_tool_images_and_expansion(self):
        pic = Picture(b"x", 3, "abc")
        req, _ = to_chat(
            dict(input=[dict(type="function_call_output", call_id="abc", output=[])]),
            None,
            lambda v: ["A", pic, "B"],
        )
        pictures = []
        msg = normalize_messages(req["messages"], pictures)[0]
        self.assertEqual(msg["tool_call_id"], "abc")
        self.assertEqual(pictures, [pic])
        self.assertEqual(expand([23, PAD, 4], pictures), [23, PAD, PAD, PAD, 4])
        with self.assertRaises(ValueError):
            expand([23, 4], pictures)

    def test_inline_schema(self):
        check = response_validator(dict(type="json_schema", schema={"type": "integer"}))
        self.assertTrue(check.is_valid(42))
        self.assertFalse(check.is_valid("wrong"))
        with self.assertRaises(ValueError):
            response_validator(dict(type="json_schema", schema={"$ref": "https://example.org"}))

    def test_client_video(self):
        tool = dict(type="video_read", execution="client")
        body = dict(
            tools=[tool],
            input=[
                dict(
                    role="user",
                    content=[dict(type="input_video_reference", execution="client", video_id="test")],
                )
            ],
        )
        meta = video_request(body, None)
        self.assertEqual(meta["type"], "video_metadata_call")
        item = dict(
            type="video_metadata_call_output",
            call_id=meta["call_id"],
            output=dict(width=30, height=30, duration_seconds=30, source_fps=10),
        )
        read = video_request(dict(tools=[tool], input=[item]), dict(video=meta))
        self.assertEqual(read["type"], "video_read_call")
        self.assertEqual(read["modalities"], ["frames"])
        self.assertEqual(read["frames"]["fps"], 0.4)
        with self.assertRaises(ValueError):
            video_request(dict(tools=[tool], input=[dict(item, call_id="wrong")]), dict(video=meta))


    def test_plan_b_multi_turn_downsamples_oldest_preserves_newest(self):
        import base64
        import struct
        from PIL import Image
        import qwen_local.inputs as qin

        def make_png(seed, w=1920, h=1080):
            im = Image.new("RGB", (w, h), ((seed * 37) % 256, (seed * 73) % 256, 128))
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            return buf.getvalue()

        # 6 x 1080p images with detail="original" (~1.96M px each -> ~11.8M px > 8_388_608)
        raw_urls = [
            "data:image/png;base64," + base64.b64encode(make_png(i)).decode("ascii")
            for i in range(6)
        ]
        captured = []

        def fake_project(imgs):
            captured.extend(imgs)
            return [Picture(b"p", qin._visual_tokens(*struct.unpack_from(">II", b, 16)), f"h{idx}") for idx, b in enumerate(imgs)]

        media = Inputs(Uploads(), ("local", ""), defer_projection=True)
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": f"turn {i}"}, {"type": "image_url", "image_url": {"url": u, "detail": "original"}}]}
            for i, u in enumerate(raw_urls)
        ]
        with patch.object(qin, "project", side_effect=fake_project):
            for m in msgs:
                m["content"] = media.parts(m["content"])
            media.resolve()

        self.assertEqual(len(captured), 6)
        dims = [struct.unpack_from(">II", b, 16) for b in captured]
        # Total pixels & visual tokens stay strictly within budget
        self.assertLessEqual(sum(w * h for w, h in dims), qin.MAX_PIXELS)
        self.assertLessEqual(sum(qin._visual_tokens(w, h) for w, h in dims), qin.MAX_VISUAL_TOKENS)
        # Newest 4 screenshots remain full original resolution (> 1800px wide)
        for w, h in dims[2:]:
            self.assertGreater(w, 1800)
            self.assertGreater(h, 1000)
        # Oldest 2 screenshots are proportionally downsampled with min side >= 224
        for w, h in dims[:2]:
            self.assertLess(w, 1800)
            self.assertGreaterEqual(min(w, h), qin.MIN_IMAGE_SIDE)
        # All message slots hold resolved Picture instances
        for m in msgs:
            self.assertIsInstance(m["content"][1], Picture)

    def test_plan_b_16_fullhd_and_extreme_limits(self):
        import struct
        from PIL import Image
        import qwen_local.inputs as qin

        im = Image.new("RGB", (1869, 1051), (10, 20, 30))
        buf = io.BytesIO()
        im.save(buf, "PNG", compress_level=1)
        big_png = buf.getvalue()

        # 16 x full-HD images must succeed without HTTP 400
        fitted, total_px = qin._fit_visual_budget([(big_png, 1869, 1051)] * 16)
        self.assertEqual(len(fitted), 16)
        self.assertLessEqual(total_px, qin.MAX_PIXELS)
        dims = [struct.unpack_from(">II", b, 16) for b in fitted]
        self.assertLessEqual(sum(qin._visual_tokens(w, h) for w, h in dims), qin.MAX_VISUAL_TOKENS)
        # Newest 3 remain completely untouched (identical bytes -> 100% SHA-256 cache hit)
        for b in fitted[-3:]:
            self.assertEqual(b, big_png)
        # 17 images (> MAX_IMAGES) must still fail cleanly
        with self.assertRaises(ValueError):
            qin._fit_visual_budget([(big_png, 1869, 1051)] * 17)
        # Extreme impossibility (almost no remaining token budget) must still fail cleanly
        with self.assertRaises(ValueError):
            qin._fit_visual_budget([(big_png, 1869, 1051)], prior_frames=4, prior_tokens=8160)
