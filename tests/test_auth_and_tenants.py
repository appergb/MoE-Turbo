"""Production multi-tenant Bearer authentication, reverse-proxy, CORS, and queue backpressure tests."""

import base64
import io
import json
import struct
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from PIL import Image

import qwen_local.inputs as qin
import serve
from qwen_local.session import MODEL, normalize_messages
from qwen_local.vision import Picture


class ProductionFixture:
    idle = False
    proc = None
    last_used = 0
    slots = 1
    capacity = 1048576

    def status(self):
        return {"state": "ready", "loaded": True, "model": MODEL, "max_context": 1048576}

    def close(self):
        pass

    def chat(self, req, session, on_text, tick, *, on_validated=None):
        if not req.get("messages"):
            raise ValueError("no messages")
        if on_validated:
            on_validated()
        pics = []
        norm = normalize_messages(req["messages"], pics)
        last_text = norm[-1]["content"] if isinstance(norm[-1]["content"], str) else "multimodal"
        if last_text == "hold":
            time.sleep(0.25)
        omitted = sum(
            "Earlier image omitted" in (m.get("content") or "")
            for m in norm
            if isinstance(m.get("content"), str)
        )
        answer = f"msgs={len(norm)};pics={len(pics)};omitted={omitted};vtok={sum(p.rows for p in pics)}"
        if on_text:
            on_text(answer[:6])
            on_text(answer[6:])
        usage = dict(
            prompt_tokens=120,
            completion_tokens=12,
            total_tokens=132,
            prompt_tokens_details=dict(cached_tokens=96),
            completion_tokens_details=dict(reasoning_tokens=4),
        )
        stats = dict(
            prompt_tokens=120,
            prefix_reused=96,
            generated_tokens=12,
            effort="xhigh",
            decode_tps=160.0,
            total_seconds=0.05,
        )
        return dict(role="assistant", content=answer, reasoning_content="ok"), "stop", usage, stats


class TestProductionAPI(unittest.TestCase):
    KEY_A = "test-key-tenant-a"
    KEY_B = "test-key-tenant-b"

    @classmethod
    def setUpClass(cls):
        digests = serve.load_api_key_digests(keys_env=f"{cls.KEY_A},{cls.KEY_B}")
        cls.srv = serve.Service(
            "127.0.0.1",
            0,
            ProductionFixture(),
            api_key_digests=digests,
            max_queue=1,
            admin="local-admin-secret",
        )
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.srv.request_shutdown()
        cls.thread.join(timeout=5)
        cls.srv.server_close()

    def request(self, method: str, path: str, payload=None, *, key: str | None = None, headers: dict | None = None):
        hdrs = dict(headers or {})
        if key is not None:
            hdrs["Authorization"] = f"Bearer {key}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with self.opener.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers.items()), err.read().decode("utf-8")

    def test_requires_api_key_by_default(self):
        with self.assertRaises(ValueError):
            serve.Service("127.0.0.1", 0, ProductionFixture())

    def test_public_health_vs_authenticated_v1_endpoints(self):
        code, hdrs, body = self.request("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        self.assertIn("X-Request-Id", hdrs)

        code_r, _, body_r = self.request("GET", "/v1/ready")
        self.assertEqual(code_r, 200)
        self.assertTrue(json.loads(body_r)["ready"])

        # Missing or wrong Bearer key -> 401 authentication_error + WWW-Authenticate: Bearer
        for bad in (None, "wrong-key", self.KEY_A[:-1]):
            c, h, b = self.request("GET", "/v1/models", key=bad)
            self.assertEqual(c, 401)
            self.assertEqual(h.get("WWW-Authenticate"), "Bearer")
            err = json.loads(b)["error"]
            self.assertEqual(err["type"], "authentication_error")
            self.assertEqual(err["code"], "invalid_api_key")

        c_ok, h_ok, b_ok = self.request(
            "GET",
            "/v1/models",
            key=self.KEY_A,
            headers={"Host": "api.my-production-domain.com", "Origin": "https://app.example.com", "X-Request-Id": "req_custom_01"},
        )
        self.assertEqual(c_ok, 200)
        self.assertEqual(h_ok.get("X-Request-Id"), "req_custom_01")
        self.assertEqual(h_ok.get("Access-Control-Allow-Origin"), "*")
        m0 = json.loads(b_ok)["data"][0]
        self.assertEqual(m0["id"], MODEL)
        self.assertTrue({"/v1/responses", "/responses", "/v1/chat/completions", "/v1/messages"} <= set(m0["supported_endpoints"]))
        self.assertTrue({"responses", "openai-response", "chat-completions"} <= set(m0["supported_endpoint_types"]))

    def test_cors_preflight_and_chat_completions(self):
        c_opt, h_opt, _ = self.request("OPTIONS", "/v1/responses", headers={"Origin": "https://web.app"})
        self.assertEqual(c_opt, 204)
        self.assertIn("Authorization", h_opt.get("Access-Control-Allow-Headers", ""))

        c_chat, _, b_chat = self.request(
            "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, key=self.KEY_A
        )
        self.assertEqual(c_chat, 200)
        self.assertEqual(json.loads(b_chat)["object"], "chat.completion")
        for path, header, body in (
            ("/v1/messages", "X-Api-Key", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}),
            (f"/v1beta/models/{MODEL}:generateContent", "X-Goog-Api-Key", {"contents": [{"parts": [{"text": "hi"}]}]}),
        ):
            self.assertIn(header, h_opt["Access-Control-Allow-Headers"])
            self.assertEqual(self.request("POST", path, body)[0], 401)
            self.assertEqual(self.request("POST", path, body, headers={header: self.KEY_A})[0], 200)
            self.assertEqual(self.request("POST", path, body, key=self.KEY_A, headers={header: self.KEY_B})[0], 401)

        # Duplicate /v1 prefix from client Base URL auto-concatenation resolves cleanly
        c_dup, _, _ = self.request("POST", "/v1/v1/responses", {"input": "dup path ok"}, key=self.KEY_A)
        self.assertEqual(c_dup, 200)

        c_unk, _, b_unk = self.request("POST", "/v1/nonexistent", {"x": 1}, key=self.KEY_A)
        self.assertEqual(c_unk, 404)
        self.assertEqual(json.loads(b_unk)["error"]["type"], "not_found_error")

    def test_cryptographic_multi_tenant_isolation_behind_same_reverse_proxy(self):
        c1, _, b1 = self.request("POST", "/v1/responses", {"input": "tenant A secret"}, key=self.KEY_A)
        self.assertEqual(c1, 200)
        resp_a = json.loads(b1)["id"]

        # Tenant B cannot retrieve, continue, list input_items, or delete Tenant A's response_id
        self.assertEqual(self.request("GET", f"/v1/responses/{resp_a}", key=self.KEY_B)[0], 404)
        self.assertEqual(self.request("GET", f"/v1/responses/{resp_a}/input_items", key=self.KEY_B)[0], 404)
        self.assertEqual(self.request("DELETE", f"/v1/responses/{resp_a}", key=self.KEY_B)[0], 404)
        self.assertEqual(
            self.request(
                "POST", "/v1/responses", {"input": "hijack", "previous_response_id": resp_a}, key=self.KEY_B
            )[0],
            404,
        )
        # Tenant A CAN continue & retrieve its own response_id
        self.assertEqual(
            self.request(
                "POST", "/v1/responses", {"input": "next", "previous_response_id": resp_a}, key=self.KEY_A
            )[0],
            200,
        )

    def test_queue_backpressure_returns_429_rate_limit(self):
        # slots=1 + max_queue=1 => 2 concurrent requests admitted, 3rd simultaneous request gets 429 + Retry-After
        results = []
        barrier = threading.Barrier(3)

        def worker_call():
            barrier.wait()
            code, hdrs, body = self.request("POST", "/v1/responses", {"input": "hold"}, key=self.KEY_A)
            results.append((code, hdrs, body))

        threads = [threading.Thread(target=worker_call) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        codes = sorted(r[0] for r in results)
        self.assertEqual(codes, [200, 200, 429])
        r429 = next(r for r in results if r[0] == 429)
        self.assertEqual(r429[1].get("Retry-After"), "1")
        self.assertEqual(json.loads(r429[2])["error"]["type"], "rate_limit_error")
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and self.srv.dispatch.status()["in_use"]:
            time.sleep(0.01)
        self.assertEqual(self.srv.dispatch.status()["in_use"], 0)

    def test_unlimited_screenshots_over_live_http(self):
        def make_png(seed, w=1920, h=1080):
            im = Image.new("RGB", (w, h), ((seed * 41) % 256, (seed * 89) % 256, 128))
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            return buf.getvalue()

        def fake_parse(mode, ext, detail, blob):
            return [{"png": base64.b64encode(blob).decode("ascii")}]

        def fake_project(imgs):
            out = []
            for idx, b in enumerate(imgs):
                w, h = struct.unpack_from(">II", b, 16)
                out.append(Picture(b"p" * 32, qin._visual_tokens(w, h), f"k_{w}x{h}_{idx}"))
            return out

        urls = [
            "data:image/png;base64," + base64.b64encode(make_png(i)).decode("ascii")
            for i in range(22)
        ]

        with patch.object(qin, "parse", side_effect=fake_parse), patch.object(qin, "project", side_effect=fake_project):
            prev = None
            for i in range(20):
                payload = {
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": f"shot {i}"},
                                {"type": "input_image", "image_url": urls[i], "detail": "original"},
                            ],
                        }
                    ]
                }
                if prev:
                    payload["previous_response_id"] = prev
                code, _, body = self.request("POST", "/v1/responses", payload, key=self.KEY_A)
                self.assertEqual(code, 200, body)
                parsed = json.loads(body)
                prev = parsed["id"]
                txt = parsed["output"][-1]["content"][0]["text"]
                self.assertIn(f"pics={min(i + 1, 16)};omitted={max(0, i + 1 - 16)};", txt)
