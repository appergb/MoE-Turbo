"""Unit tests for the read-only monitor dashboard, telemetry history, and threshold payloads."""

import json
import threading
import unittest
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

import serve
from qwen_local.dashboard import MonitorHistory, THRESHOLDS, build_dashboard_payload, dashboard_html


class TestMonitorHistory(unittest.TestCase):
    def test_monotonic_token_accounting_and_window_rollups(self):
        hist = MonitorHistory(maxlen=120)
        hw = {
            "cpu_percent": 32.0,
            "ram_percent": 68.5,
            "gpu": {
                "utilization_percent": 96.0,
                "memory_used_mib": 7726.0,
                "memory_total_mib": 8188.0,
                "temperature_c": 61.5,
            },
        }
        status0 = {"counters": {"generated_tokens": 100, "read_tokens": 500, "cached_tokens": 2000}}
        inf0 = {"in_use": 1, "active": [{"generated": 0, "prefilled": 2000, "prefill_reused": 2000, "accounted": False}]}
        p0 = hist.record(hardware=hw, status=status0, inference=inf0, now_epoch=1000.0, now_mono=10.0)
        self.assertEqual(p0["tok"], 0)
        self.assertEqual(p0["c_tok"], 600)
        self.assertEqual(p0["gpu"], 96.0)
        self.assertEqual(p0["vram"], 94.4)

        # In-flight prefill (300 newly computed) + 90 generated tokens in 1.0s
        inf1 = {
            "in_use": 1,
            "active": [{"generated": 90, "prefilled": 2300, "prefill_reused": 2000, "accounted": False}],
        }
        p1 = hist.record(hardware=hw, status=status0, inference=inf1, now_epoch=1001.0, now_mono=11.0)
        self.assertEqual(p1["gtok"], 90)
        self.assertEqual(p1["ptok"], 300)
        self.assertEqual(p1["tok"], 390)
        self.assertAlmostEqual(p1["tps"], 390.0, places=2)
        self.assertAlmostEqual(p1["dtps"], 90.0, places=2)
        self.assertEqual(p1["c_tok"], 990)

        # Request completes and hands off to counters (accounted=True while still in active list -> zero double-count!)
        status2 = {"counters": {"generated_tokens": 250, "read_tokens": 800, "cached_tokens": 4000}}
        inf2 = {
            "in_use": 1,
            "active": [{"generated": 150, "prefilled": 2300, "prefill_reused": 2000, "accounted": True}],
        }
        p2 = hist.record(hardware=hw, status=status2, inference=inf2, now_epoch=1002.0, now_mono=12.0)
        self.assertEqual(p2["gtok"], 60)
        self.assertEqual(p2["ptok"], 0)
        self.assertEqual(p2["tok"], 60)
        self.assertEqual(p2["c_tok"], 1050)

        pts, summary = hist.snapshot(uptime_seconds=60.0)
        self.assertEqual(len(pts), 3)
        self.assertEqual(summary["session_generated_tokens"], 250)
        self.assertEqual(summary["session_prefill_tokens"], 800)
        self.assertEqual(summary["session_total_tokens"], 1050)
        self.assertEqual(summary["session_cached_tokens"], 4000)
        w60 = summary["windows"]["60"]
        self.assertEqual(w60["tokens"], 450)
        self.assertEqual(w60["generated"], 150)
        self.assertEqual(w60["prefill"], 300)
        self.assertAlmostEqual(w60["actual_seconds"], 2.0, places=1)
        self.assertAlmostEqual(w60["avg_tps"], 225.0, places=1)
        self.assertAlmostEqual(w60["peak_tps"], 390.0, places=1)

    def test_idle_gaps_and_overlapping_slots(self):
        dispatch = serve.Dispatch(threading.Lock(), 2)
        hist = MonitorHistory()
        with patch("qwen_local.dispatch.time.monotonic") as clock:
            def sample(t, tokens):
                clock.return_value = t
                hist.record(hardware={}, status={"counters": {"generated_tokens": tokens}},
                            inference=dispatch.status(), now_mono=t, now_epoch=t)

            sample(0, 0)
            a, b = dispatch.reserve(), dispatch.reserve()
            sample(10, 0)  # reserved but not running
            clock.return_value = 11
            a.processing(True)
            clock.return_value = 12
            b.processing(True)
            sample(13, 200)
            a.processing(False)
            clock.return_value = 14
            dispatch.release(b)
            sample(20, 300)
            sample(50, 300)
        pts, summary = hist.snapshot(uptime_seconds=50)
        self.assertEqual(pts[-1]["tps"], 0)
        self.assertEqual(summary["session_avg_tps"], 100)
        for window in summary["windows"].values():
            self.assertEqual(window["actual_seconds"], 50)
            self.assertEqual(window["active_seconds"], 3)
            self.assertEqual(window["avg_tps"], 100)
            self.assertEqual(window["avg_decode_tps"], 100)
            self.assertEqual(window["peak_tps"], 100)

    def test_nvidia_smi_parser_handles_na_fields(self):
        sample_stdout = (
            "NVIDIA GeForce RTX 4070 Laptop GPU, 95, 42, 7726, 8188, 63.5, 82.4, [N/A], 2130, 8001, P0\n"
        )
        fake = SimpleNamespace(returncode=0, stdout=sample_stdout, stderr="")
        with patch("serve.subprocess.run", return_value=fake):
            gpu = serve.Service._query_nvidia_smi()
        self.assertIsNotNone(gpu)
        self.assertEqual(gpu["name"], "NVIDIA GeForce RTX 4070 Laptop GPU")
        self.assertEqual(gpu["utilization_percent"], 95.0)
        self.assertEqual(gpu["memory_percent"], 94.4)
        self.assertEqual(gpu["power_draw_w"], 82.4)
        self.assertIsNone(gpu["power_limit_w"])
        self.assertEqual(gpu["clock_graphics_mhz"], 2130.0)
        self.assertEqual(gpu["pstate"], "P0")


class TestDashboardUIAndEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_auth_and_tenants import ProductionFixture

        cls.srv = serve.Service(
            "127.0.0.1",
            0,
            ProductionFixture(),
            api_key_digests=serve.load_api_key_digests(keys_env="dash-test-key"),
            max_queue=4,
            admin="dash-admin",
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

    def test_html_contains_bilingual_stock_charts_and_thresholds(self):
        html = dashboard_html("/dashboard/data", 1000)
        self.assertIn("<title>Qwen4 monitor</title>", html)
        self.assertIn("cv_tps", html)
        self.assertIn("cv_util", html)
        self.assertIn("drawSegmentedThresholdLine", html)
        self.assertIn("Qwen4 / 推理监控", html)
        self.assertIn("实际总吞吐量走势", html)
        self.assertIn("GPU / CPU 占用率走势", html)
        self.assertIn("满载 / 告警", html)

    def test_dashboard_endpoints_expose_history_throughput_and_thresholds(self):
        with self.opener.open(self.base + "/dashboard", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            body = resp.read().decode("utf-8")
            self.assertIn("Qwen4 monitor", body)
            self.assertIn("Qwen4 / 推理监控", body)
        with self.opener.open(self.base + "/dashboard/data", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        for key in ("availability", "performance", "experts", "hardware", "runtime", "throughput", "thresholds"):
            self.assertIsInstance(data[key], dict)
        self.assertIsInstance(data["history"], list)
        self.assertGreaterEqual(len(data["history"]), 1)
        self.assertEqual(data["thresholds"]["gpu_util"]["crit"], THRESHOLDS["gpu_util"]["crit"])
        self.assertIn("60", data["throughput"]["windows"])
        self.assertIn("300", data["throughput"]["windows"])
        self.assertIn("900", data["throughput"]["windows"])


if __name__ == "__main__":
    unittest.main()
