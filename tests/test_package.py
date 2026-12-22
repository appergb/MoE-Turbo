"""Ensure a stale or replaced package cannot pass verification by name alone."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_local import lowbit_engine as engine


class TestPackage(unittest.TestCase):
    def test_q4_never_uses_auxiliary_override(self):
        with patch.object(engine, "second_shard"):
            for ple in ("bf16", "q8"):
                with self.assertRaisesRegex(ValueError, "original second shard"):
                    engine.poly_command("q4", "df2", 32768, 7, "x", False, ple)
            for cap in (32768, 851968, 1048576):
                cmd = engine.poly_command("q4", "df2", cap, 8, "x", False)
                # Serving reads the same n-gram table at Q8_0 through one pinned file.
                self.assertEqual(cmd.count("--ple-gguf"), 1)
                self.assertEqual(cmd[cmd.index("--ple-gguf") + 1], str(engine.model_path("ple")))
                self.assertNotIn("--hc-fp8", cmd)
                self.assertNotIn("--vram-physical", cmd)
                if engine.uses_kv_block_cache(cap, 0):
                    self.assertIn("--kv-block-cache", cmd)
                    self.assertIn("--kv-block-stage-above", cmd)
                else:
                    self.assertNotIn("--kv-block-cache", cmd)
                self.assertNotIn("--ple-gguf", engine.poly_command("q4", "df2", cap, 8, "x", False, "iq4_nl"))
                self.assertIn("--ple-direct", cmd)
                self.assertNotIn("--skip-weight", cmd)
                self.assertNotIn("--cache-bias", cmd)
                self.assertNotIn("--route-top", cmd)
                self.assertEqual(cmd.count("--model"), 1)
                self.assertEqual(cmd[cmd.index("--model") + 1], str(engine.model_path("q4")))
                self.assertEqual(engine.model_path("q4").parent, engine.model_path("q4-ple").parent)
                expected_dir = engine.HERETIC_DIR if engine.COMMUNITY else "UD-Q4_K_M"
        self.assertEqual(engine.model_path("q4").parent.name, expected_dir)

    def test_identical_length_change_and_companion(self):
        files = {
            "q4": "q-00001-of-00002.gguf",
            "q4-ple": "q-00002-of-00002.gguf",
            "ple": "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "UD-Q4_K_M"
            root.mkdir()
            target = root / files["q4"]
            table = root / files["q4-ple"]
            target.write_bytes(b"frozen")
            table.write_bytes(b"aux")
            companion = engine.second_shard
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            with (
                patch.object(engine, "BASE", root),
                patch.object(engine, "model_path", side_effect=lambda key: root / files[key]),
                patch.object(
                    engine,
                    "production_files",
                    return_value=[(target, sha), (table, hashlib.sha256(b"aux").hexdigest())],
                ),
            ):
                engine.verify_package(full=True)
                second = companion(target)
                self.assertTrue(second.samefile(table))
                with patch.object(hashlib, "file_digest", side_effect=AssertionError("read twice")):
                    engine.verify_package()
                old = target.stat().st_mtime_ns
                target.write_bytes(b"broken")
                os.utime(target, ns=(old + 1000000000, old + 1000000000))
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    engine.verify_package()
                target.write_bytes(b"frozen")
                engine.verify_package()
                second.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "shard 2"):
                    engine.verify_package()
                second.write_bytes(b"unrelated")
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    engine.verify_package()
