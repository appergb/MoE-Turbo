"""Production-mode HTTP auth, host binding and CORS checks for the v1.1.1 service."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

import httpx2

from serve import Service, load_api_key_digests


class Fixture:
    idle = False
    proc = None
    last_used = 0

    def status(self):
        return {"state": "ready", "loaded": True}

    def close(self):
        pass

    def chat(self, req, session, on_text, tick, *, on_validated=None):
        if on_validated:
            on_validated()
        if on_text:
            on_text("OK")
        msg = {"role": "assistant", "content": "OK"}
        usage = {
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        stats = {
            "prompt_tokens": 4,
            "prefix_reused": 0,
            "generated_tokens": 1,
            "effort": "none",
            "default_reasoning_effort": "xhigh",
            "default_max_output_tokens": 131072,
            "decode_tps": 1.0,
            "total_seconds": 0.01,
        }
        return msg, "stop", usage, stats


class TestProductionService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        keys = Path(self.tmp.name) / "api_keys.txt"
        keys.write_text("# production keys\nsk-qwen4-test-key  # tenant=test\n", encoding="utf-8")
        digests = load_api_key_digests(keys_file=keys)
        self.service = Service(
            0,
            Fixture(),
            host="127.0.0.1",
            api_key_digests=digests,
            allowed_hosts=None,
            cors_origins="*",
            max_queue=8,
        )
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.service.server_port}"
        self.http = httpx2.Client(trust_env=False, timeout=4)
        self.auth = {"Authorization": "Bearer sk-qwen4-test-key"}

    def tearDown(self):
        self.http.close()
        self.service.request_shutdown()
        self.thread.join(timeout=5)
        self.service.server_close()
        self.tmp.cleanup()

    def test_public_probes_and_authenticated_routes(self):
        self.assertEqual(self.http.get(self.base + "/health").status_code, 200)
        self.assertEqual(self.http.get(self.base + "/v1/ready").status_code, 200)
        self.assertEqual(self.http.get(self.base + "/v1/models").status_code, 401)
        self.assertEqual(
            self.http.get(self.base + "/v1/models", headers={"Authorization": "Bearer wrong"}).status_code,
            401,
        )
        response = self.http.get(
            self.base + "/v1/models",
            headers={**self.auth, "Host": "192.168.31.146:8051", "Origin": "https://example.org"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "*")
        self.assertEqual(self.http.options(self.base + "/v1/responses").status_code, 204)

    def test_chat_route_works_with_bearer_key(self):
        response = self.http.post(
            self.base + "/v1/chat/completions",
            headers=self.auth,
            json={"model": "qwen4-local", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "OK")

    def test_production_mode_requires_keys_or_explicit_anonymous(self):
        with self.assertRaises(ValueError):
            Service(0, Fixture(), host="127.0.0.1")
        anonymous = Service(0, Fixture(), host="127.0.0.1", allow_anonymous=True, allowed_hosts=None)
        anonymous.server_close()

    def test_legacy_local_mode_still_rejects_cross_origin_and_host(self):
        legacy = Service(0, Fixture())
        legacy.key = None
        thread = threading.Thread(target=legacy.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{legacy.server_port}"
        try:
            self.assertEqual(self.http.get(base + "/health", headers={"Origin": "https://example.org"}).status_code, 403)
            self.assertEqual(self.http.get(base + "/health", headers={"Host": "example.org"}).status_code, 403)
        finally:
            legacy.request_shutdown()
            thread.join(timeout=5)
            legacy.server_close()


if __name__ == "__main__":
    unittest.main()
