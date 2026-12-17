"""Exercise the LAN listener over a temporary loopback address without exposing a test server."""

import ipaddress
import secrets
import threading
import unittest
from unittest.mock import patch

import httpx2

from qwen_local.lan import subnet
from serve import LanListener, Service
from tests.test_api import Fixture


class TestLAN(unittest.TestCase):
    def setUp(self):
        self.worker = Fixture()
        self.service = Service(0, self.worker, admin="fixture")
        self.service.key = None
        self.local = f"http://127.0.0.1:{self.service.server_port}"
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.http = httpx2.Client(trust_env=False, timeout=4)
        self.key = secrets.token_urlsafe(32)
        self.auth = {"Authorization": "Bearer " + self.key}
        self.listener(self.key)

    def listener(self, key):
        net = ipaddress.ip_network("127.0.0.0/8")
        with patch("serve.lan.subnet", return_value=net):
            lan = LanListener(self.service, "127.0.0.2", 8, key)
        self.service.lan = lan
        lan.thread.start()
        self.base = lan.url

    def tearDown(self):
        self.http.close()
        self.service.request_shutdown()
        self.thread.join(5)
        self.service.server_close()

    def test_key_host_and_management(self):
        self.assertEqual(self.http.get(self.base + "/models").status_code, 401)
        for token in ("Bearer wrong", "local", "Bearer fixture"):
            res = self.http.get(self.base + "/models", headers={"Authorization": token})
            self.assertEqual(res.status_code, 401)
        self.assertEqual(self.http.get(self.base + "/models", headers=self.auth).status_code, 200)
        for spoof in ({"Host": "localhost:8051"}, {"Origin": "https://example.org"}):
            res = self.http.get(self.base + "/models", headers={**self.auth, **spoof})
            self.assertEqual(res.status_code, 403)
        self.assertEqual(self.http.get(self.base + "/health", headers=self.auth).json(), {"state": "test"})
        for path in ("/shutdown", "/warm", "/lan/reload"):
            res = self.http.post(self.base[:-3] + path, headers={**self.auth, "X-Local-Admin": "fixture"})
            self.assertEqual(res.status_code, 403)
        local = self.http.get(self.local + "/health")
        self.assertEqual(local.json()["lan"]["url"], self.base)
        self.assertNotIn(self.key, local.text)
        self.assertFalse(self.service.lan.verify_request(None, ("192.168.31.1", 5000)))

    def test_shared_gate_and_chain_isolation(self):
        body = dict(input="hello", prompt_cache_key="a")
        resp = self.http.post(self.base + "/responses", json=body, headers=self.auth).json()
        follow = dict(body, previous_response_id=resp["id"])
        self.assertEqual(self.http.post(self.local + "/v1/responses", json=follow).status_code, 404)
        self.assertEqual(
            self.http.post(self.base + "/responses", headers=self.auth, json=follow).status_code, 200
        )
        local = self.http.post(self.local + "/v1/responses", json=body).json()
        bad = dict(body, previous_response_id=local["id"])
        self.assertEqual(
            self.http.post(self.base + "/responses", headers=self.auth, json=bad).status_code, 404
        )
        with self.service.gate:
            self.assertEqual(
                self.http.post(self.base + "/responses", headers=self.auth, json=body).status_code, 503
            )
        stream = self.http.post(
            self.base + "/responses", headers=self.auth, json=dict(input="hi", stream=True)
        )
        self.assertIn("response.completed", stream.text)

    def test_listener_stop_and_key_rotation(self):
        self.service.lan.close_listener()
        self.service.lan = None
        self.assertEqual(self.http.get(self.local + "/health").status_code, 200)
        self.listener(secrets.token_urlsafe(32))
        self.assertEqual(self.http.get(self.base + "/models", headers=self.auth).status_code, 401)
        self.assertEqual(
            self.http.get(
                self.base + "/models", headers={"Authorization": "Bearer " + self.service.lan.key}
            ).status_code,
            200,
        )

    def test_subnet(self):
        for ip, prefix in (
            ("0.0.0.0", 0),
            ("127.0.0.1", 8),
            ("198.18.0.1", 30),
            ("192.168.31.0", 24),
            ("192.168.31.1", 8),
            ("8.8.8.8", 24),
            ("::1", 32),
        ):
            with self.assertRaises(ValueError):
                subnet(ip, prefix)
        self.assertEqual(str(subnet("192.168.1.100", 24)), "192.168.1.0/24")
        with self.assertRaises(ValueError):
            LanListener(self.service, "192.168.1.100", 24, "")
