"""Current runtime configuration must stay on the recorded best-performance baseline."""

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import compare_baseline
from qwen_local import lowbit_engine as engine
from qwen_local.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "benchmarks" / "performance_baseline.json"


class PerformanceBaselineInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    def test_runtime_config_matches_best_baseline_profile(self):
        cfg = load_config()
        expected = self.baseline["configuration"]
        self.assertIs(cfg["server"]["warm"], expected["server_warm"])
        self.assertEqual(cfg["server"]["parallel"], expected["server_parallel"])
        self.assertEqual(cfg["server"]["threads"], expected["server_threads"])
        self.assertEqual(cfg["native"]["snap_dtype"], expected["snap_dtype"])
        self.assertEqual(
            cfg["native"]["environment_defaults"]["STRATA_POLY_DF2_SCREEN_VOCAB"],
            expected["STRATA_POLY_DF2_SCREEN_VOCAB"],
        )
        info = json.loads((ROOT / "native" / "build-info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["installed_sha256"], self.baseline["engine_sha256"])

        fake_psutil = types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(total=32 * 1024**3, available=20 * 1024**3)
        )
        tmp = tempfile.mkdtemp()
        with (
            patch.object(engine, "second_shard", lambda model: None),
            patch.object(engine, "executable", lambda: Path("/bin/true")),
            patch.object(engine, "repo_path", lambda rel: Path(tmp) / rel),
            patch.object(engine, "IS_WINDOWS", True),
            patch.dict(os.environ, {}, clear=True),
            patch.dict("sys.modules", {"psutil": fake_psutil}),
        ):
            cmd = engine.poly_command("q4", "df2", 262144, 24, Path("/profiles/prod.prof"), False)
            env = engine.env(262144, 1)
        self.assertEqual(cmd[cmd.index("--snap-dtype") + 1], expected["snap_dtype"])
        self.assertEqual(env["STRATA_POLY_DF2_SCREEN_VOCAB"], expected["STRATA_POLY_DF2_SCREEN_VOCAB"])

    def test_gate_accepts_baseline_and_rejects_regression(self):
        spec = self.baseline["suites"]["agent_4way"]
        tps = [118.8, 144.1, 137.2, 133.5, 115.1, 117.6]
        outputs = [510, 442, 395, 1027, 355, 196]
        tasks = ["coding", "coding", "coding", "coding", "reasoning", "tool_call"]
        results = [
            {
                "task": task,
                "status": "completed",
                "error": None,
                "decode_tps": rate,
                "output_tokens": output,
                "elapsed_seconds": 10.0,
                "quality_checks": {"ok": True},
            }
            for task, rate, output in zip(tasks, tps, outputs)
        ]
        report = {
            "concurrency": 4,
            "results": results,
            "summary": {"wall_clock_seconds": sum(outputs) / spec["output_tokens_per_second"]},
        }
        passing = compare_baseline.evaluate(report, self.baseline, "agent_4way")
        self.assertTrue(passing["passed"], passing)
        regressed = json.loads(json.dumps(report))
        for result in regressed["results"]:
            result["decode_tps"] *= 0.90
        failing = compare_baseline.evaluate(regressed, self.baseline, "agent_4way")
        self.assertFalse(failing["passed"])
        self.assertIn("mean_decode_tps", {item["name"] for item in failing["checks"] if not item["ok"]})

    def test_gate_requires_1m_needle_recall(self):
        report = {
            "results": [
                {
                    "task": "long_context",
                    "target_tokens": 1048000,
                    "status": "completed",
                    "error": None,
                    "decode_tps": 70.0,
                    "quality_checks": {"needle_recalled": True},
                }
            ]
        }
        self.assertTrue(compare_baseline.evaluate(report, self.baseline, "capability_1m")["passed"])
        report["results"][0]["quality_checks"]["needle_recalled"] = False
        self.assertFalse(compare_baseline.evaluate(report, self.baseline, "capability_1m")["passed"])


if __name__ == "__main__":
    unittest.main()
