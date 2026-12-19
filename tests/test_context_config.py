"""Unit tests for config/context.txt loading, parsing, and restart reload behavior."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_local import lowbit_engine as engine


class TestContextConfig(unittest.TestCase):
    def test_repo_default_config_file(self):
        self.assertTrue(engine.CONTEXT_CONFIG_FILE.is_file())
        self.assertEqual(engine.load_context_config(), 262144)
        value, source = engine.resolve_context()
        self.assertEqual(value, 262144)
        self.assertEqual(Path(source), engine.CONTEXT_CONFIG_FILE)

    def test_missing_and_empty_fallback_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "context.txt"
            self.assertEqual(engine.load_context_config(missing), engine.DEFAULT_CONTEXT)
            missing.write_text("# comment only\n   \n# another\n", encoding="utf-8")
            self.assertEqual(engine.load_context_config(missing), engine.DEFAULT_CONTEXT)

    def test_formats_bom_comments_and_reload(self):
        cases = [
            ("\ufeff# header\n131072  # 128K\n", 131072),
            ("262,144\n", 262144),
            ("524_288\n", 524288),
            ("64k\n", 65536),
            ("256K\n", 262144),
            ("1m\n", 1048576),
            ("0 # full 1M\n", 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "context.txt"
            for content, expected in cases:
                cfg.write_bytes(content.encode("utf-8"))
                self.assertEqual(engine.load_context_config(cfg), expected)
                val, src = engine.resolve_context(path=cfg)
                self.assertEqual(val, expected)
                self.assertEqual(src, str(cfg))

    def test_invalid_values_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "context.txt"
            for bad in ("4096\n", "2097152\n", "-1\n", "abc\n", "131072\n262144\n"):
                cfg.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    engine.load_context_config(cfg)

    def test_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "context.txt"
            with patch.dict(os.environ, {"QWEN_CONTEXT": "131072"}, clear=False):
                # Missing file falls back to QWEN_CONTEXT
                self.assertEqual(engine.resolve_context(path=cfg), (131072, "env"))
                # Present file overrides QWEN_CONTEXT
                cfg.write_text("524288\n", encoding="utf-8")
                self.assertEqual(engine.resolve_context(path=cfg), (524288, str(cfg)))
                # Explicit CLI flag overrides both
                self.assertEqual(engine.resolve_context(65536, path=cfg), (65536, "cli"))
                # Modifying the file takes effect immediately on next read (restart)
                cfg.write_text("1m\n", encoding="utf-8")
                self.assertEqual(engine.resolve_context(path=cfg), (1048576, str(cfg)))
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QWEN_CONTEXT", None)
                missing = Path(tmp) / "absent.txt"
                self.assertEqual(engine.resolve_context(path=missing), (engine.DEFAULT_CONTEXT, "default"))


if __name__ == "__main__":
    unittest.main()
