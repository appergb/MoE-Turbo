"""Regression tests without GPU allocation or network access."""

import io
import json
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tests.media_fixtures import image_bytes, office_bytes, video_bytes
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
            dict(
                input=[
                    dict(type="function_call", call_id="abc", name="inspect", arguments="{}"),
                    dict(type="function_call_output", call_id="abc", output=[]),
                ]
            ),
            None,
            lambda v: ["A", pic, "B"],
        )
        pictures = []
        msg = normalize_messages(req["messages"], pictures)[1]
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

        raw_urls = [
            "data:image/png;base64," + base64.b64encode(make_png(i)).decode("ascii")
            for i in range(6)
        ]
        captured = []

        def fake_parse(mode, ext, detail, blob):
            return [{"png": base64.b64encode(blob).decode("ascii")}]

        def fake_project(imgs):
            captured.extend(imgs)
            return [
                Picture(b"p", qin._visual_tokens(*struct.unpack_from(">II", b, 16)), f"h{idx}")
                for idx, b in enumerate(imgs)
            ]

        media = Inputs(Uploads(), ("local", ""), defer_projection=True)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"turn {i}"},
                    {"type": "input_image", "image_url": u, "detail": "original"},
                ],
            }
            for i, u in enumerate(raw_urls)
        ]
        with patch.object(qin, "parse", side_effect=fake_parse), patch.object(qin, "project", side_effect=fake_project):
            for m in msgs:
                m["content"] = media.parts(m["content"])
            media.resolve()

        self.assertEqual(len(captured), 6)
        dims = [struct.unpack_from(">II", b, 16) for b in captured]
        self.assertLessEqual(sum(w * h for w, h in dims), qin.MAX_PIXELS)
        self.assertLessEqual(sum(qin._visual_tokens(w, h) for w, h in dims), qin.MAX_VISUAL_TOKENS)
        # 6x 1080p = 12.44M px > 8.39M px budget; keeping 4 newest leaves < 2*min_px,
        # so Plan B keeps the 3 newest full-res (6.22M px) and downsamples the 3 oldest cleanly.
        for w, h in dims[3:]:
            self.assertGreater(w, 1800)
            self.assertGreater(h, 1000)
        for w, h in dims[:3]:
            self.assertLess(w, 1800)
            self.assertGreaterEqual(min(w, h), qin.MIN_IMAGE_SIDE)
        for m in msgs:
            self.assertIsInstance(m["content"][1], Picture)

    def test_unlimited_screenshots_stateless_and_stateful_previous_response_id(self):
        import base64
        import struct
        from PIL import Image
        import qwen_local.inputs as qin

        def make_png(seed, w=1920, h=1080):
            im = Image.new("RGB", (w, h), ((seed * 41) % 256, (seed * 89) % 256, (seed * 13) % 256))
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            return buf.getvalue()

        def fake_parse(mode, ext, detail, blob):
            self.assertEqual(mode, "image")
            return [{"png": base64.b64encode(blob).decode("ascii")}]

        def fake_project(imgs):
            out = []
            for idx, b in enumerate(imgs):
                w, h = struct.unpack_from(">II", b, 16)
                out.append(Picture(b"p", qin._visual_tokens(w, h), f"k_{w}x{h}_{idx}"))
            return out

        raw_urls = [
            "data:image/png;base64," + base64.b64encode(make_png(i)).decode("ascii")
            for i in range(25)
        ]

        # 1) Stateless 25-screenshot replay (> 16 MAX_IMAGES): oldest 9 evicted, newest 16 active & budgeted
        media = Inputs(Uploads(), ("local", ""), defer_projection=True)
        items = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"shot {i}"},
                    {"type": "input_image", "image_url": u, "detail": "original"},
                ],
            }
            for i, u in enumerate(raw_urls)
        ]
        with patch.object(qin, "parse", side_effect=fake_parse), patch.object(qin, "project", side_effect=fake_project):
            req, visible = to_chat({"input": items}, None, media.parts)
            media.resolve()

        pictures = []
        norm = normalize_messages(req["messages"], pictures)
        self.assertEqual(len(pictures), qin.MAX_IMAGES)
        self.assertLessEqual(sum(p.rows for p in pictures), qin.MAX_VISUAL_TOKENS)
        for i in range(9):
            self.assertIsInstance(norm[i]["content"], str)
            self.assertIn("Earlier image omitted", norm[i]["content"])
        for p in pictures[-3:]:
            self.assertEqual(p.current_dims, (1920, 1080))

        # 2) Stateful 20-turn previous_response_id chain: never fails at turn 5 or turn 17+
        saved = None
        turn4_snapshot = None
        with patch.object(qin, "parse", side_effect=fake_parse), patch.object(qin, "project", side_effect=fake_project):
            for turn_idx in range(20):
                m_turn = Inputs(Uploads(), ("local", ""), defer_projection=True)
                body = {
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": f"live turn {turn_idx}"},
                                {"type": "input_image", "image_url": raw_urls[turn_idx], "detail": "original"},
                            ],
                        }
                    ],
                    **({"previous_response_id": f"resp_{turn_idx - 1}"} if saved else {}),
                }
                req_t, vis_t = to_chat(body, saved, m_turn.parts)
                prior_n = len(saved["messages"]) if saved else 0
                m_turn.resolve(prior_messages=vis_t[:prior_n] if prior_n else None)
                active_pics = []
                normalize_messages(req_t["messages"], active_pics)
                self.assertEqual(len(active_pics), min(turn_idx + 1, qin.MAX_IMAGES))
                self.assertLessEqual(sum(p.rows for p in active_pics), qin.MAX_VISUAL_TOKENS)
                self.assertEqual(active_pics[-1].current_dims, (1920, 1080))
                saved = {"id": f"resp_{turn_idx}", "messages": vis_t + [{"role": "assistant", "content": "ok"}]}
                if turn_idx == 3:
                    turn4_snapshot = list(saved["messages"][0]["content"])

        # Branch immutability: turn 4's stored Record was not mutated when turns 5..20 shrank/evicted turn 0
        self.assertIsInstance(turn4_snapshot[1], Picture)
        self.assertEqual(turn4_snapshot[1].current_dims, (1920, 1080))

    def test_uploads_lru_eviction_never_errors_on_continuous_screenshots(self):
        store = Uploads()
        ids = []
        for i in range(140):
            info = store.add(("local", ""), f"shot_{i}.png", "vision", b"x" * 1024)
            ids.append(info["id"])
        self.assertLessEqual(len(store.items), 128)
        with self.assertRaises(LookupError):
            store.get(("local", ""), ids[0])
        self.assertEqual(store.get(("local", ""), ids[-1])[0]["filename"], "shot_139.png")
