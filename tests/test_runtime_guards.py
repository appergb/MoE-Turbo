"""Tests for exact-prefix reasoning recovery, LoopGuard, and KV format configuration."""

import os
import sys
import types
import unittest
from unittest.mock import patch

from qwen_local import lowbit_engine as engine
from qwen_local.chat import TextTokenizer, chat_ids
from qwen_local.session import History, normalize_messages
from qwen_local.streaming import LoopGuard


class _FakeModel:
    def __init__(self, vocab):
        self.vocab = vocab

    def decode(self, ids):
        return "".join(self.vocab.get(i, "w ") for i in ids)


class _FakeTok:
    def __init__(self, vocab):
        self.model = _FakeModel(vocab)


class TestReasoningRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TextTokenizer()

    def test_recovers_stripped_reasoning_for_exact_prefix_hit(self):
        hist = History(self.tok)
        session = ("tenant-a", "sess-1")
        msgs = [dict(role="user", content="explain caching")]
        prompt = chat_ids(self.tok, msgs, "high", [])
        thought = "Let me carefully analyze prefix cache hits step by step."
        answer = "Prefix caching reuses KV and GDN state."
        full_ids = self.tok.encoder.render_tokens(
            msgs + [dict(role="assistant", reasoning_content=thought, content=answer)],
            tools=[],
            reasoning_effort="high",
        )
        gen = full_ids[len(prompt) : -2]
        t_ids = self.tok.tokenize_segment(thought)
        reply = dict(role="assistant", content=answer, reasoning_content=thought, _thinking_ids=t_ids)
        hist.remember(session, "high", [], msgs, reply, prompt, gen)

        stripped = normalize_messages(
            [
                msgs[0],
                dict(role="assistant", content=answer),
                dict(role="user", content="and eviction?"),
            ]
        )
        ids, turn_at = hist.prepare(session, "high", [], stripped)
        self.assertIsNotNone(turn_at)
        expected = chat_ids(
            self.tok,
            [msgs[0], dict(role="assistant", reasoning_content=thought, content=answer), stripped[2]],
            "high",
            [],
        )
        self.assertEqual(list(ids), expected)

        # Different tenant or edited assistant output MUST NOT recover
        self.assertIsNone(hist.prepare(("tenant-b", "sess-1"), "high", [], stripped)[1])
        edited = [msgs[0], dict(role="assistant", content="different"), stripped[2]]
        self.assertIsNone(hist.prepare(session, "high", [], edited)[1])

    def test_lru_byte_bound_and_clear(self):
        hist = History(self.tok, max_reasoning=2, max_reasoning_bytes=200)
        hist._put_reasoning(b"a", "x" * 90, None)
        hist._put_reasoning(b"b", "y" * 90, None)
        hist._put_reasoning(b"c", "z" * 90, None)
        self.assertEqual(list(hist.reasoning_cache.keys()), [b"b", b"c"])
        hist.clear()
        self.assertEqual(len(hist.reasoning_cache), 0)
        self.assertEqual(hist._reasoning_bytes, 0)


class TestLoopGuard(unittest.TestCase):
    def test_triggers_on_contiguous_short_cycle(self):
        g = LoopGuard()
        tok = _FakeTok({1: "again ", 2: "and ", 3: "over ", 4: "more "})
        hit = None
        for i in range(80):
            hit = g.feed([1, 2, 3, 4][i % 4], tok)
            if hit:
                break
        self.assertEqual(hit, "cycle_4x16")

    def test_triggers_on_extreme_unique_ratio(self):
        import random

        g = LoopGuard()
        tok = _FakeTok({i: f"tok{i} " for i in range(10)})
        rng = random.Random(42)
        seq = [rng.randrange(10) for _ in range(128)]
        hit = None
        for t in seq:
            hit = g.feed(t, tok)
            if hit:
                break
        self.assertEqual(hit, "unique_ratio<0.10")

    def test_triggers_on_contiguous_16_token_block_cycle(self):
        g = LoopGuard()
        tok = _FakeTok({i: f"word{i} " for i in range(40)})
        block = list(range(10, 26))
        hit = None
        for t in block * 4:
            hit = g.feed(t, tok)
            if hit:
                break
        self.assertEqual(hit, "cycle_16x4")

    def test_allows_normal_repetitive_code_patterns(self):
        g = LoopGuard()
        # Simulate realistic Python LRU cache methods reusing a 4-token motif non-contiguously
        motif = [10, 11, 12, 13]
        seq = []
        for idx in range(12):
            seq.extend(motif)
            seq.extend([100 + idx * 5 + j for j in range(5)])
        for t in seq:
            self.assertIsNone(g.feed(t))

    def test_exempts_json_table_and_tool_calls(self):
        g_json = LoopGuard(json_mode=True)
        for i in range(128):
            self.assertIsNone(g_json.feed(i % 3))

        g_tool = LoopGuard()
        for i in range(128):
            self.assertIsNone(g_tool.feed(i % 3, in_tool=True))

        g_table = LoopGuard()
        tok_tbl = _FakeTok({1: "| a ", 2: "| 1 ", 3: "|\n"})
        for i in range(128):
            self.assertIsNone(g_table.feed([1, 2, 3][i % 3], tok_tbl))


class TestKvFormatScaling(unittest.TestCase):
    def test_kv_format_env_override_scales_mirror_pin(self):
        fake_psutil = types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(total=32 * 1024**3, available=20 * 1024**3)
        )
        with patch.dict(sys.modules, {"psutil": fake_psutil}), patch.object(engine, "IS_WINDOWS", True):
            with patch.dict(os.environ, {"QWEN_KV_FORMAT": "q8_0"}, clear=True):
                pin_q8 = float(engine.env(1048576, 1)["STRATA_POLY_MIRROR_PIN_GIB"])
            with patch.dict(os.environ, {"QWEN_KV_FORMAT": "k8v4"}, clear=True):
                pin_k8v4 = float(engine.env(1048576, 1)["STRATA_POLY_MIRROR_PIN_GIB"])
            with patch.dict(os.environ, {"QWEN_KV_FORMAT": "nvfp4"}, clear=True):
                pin_nvfp4 = float(engine.env(1048576, 1)["STRATA_POLY_MIRROR_PIN_GIB"])
        self.assertLess(pin_q8, pin_k8v4)
        self.assertLess(pin_k8v4, pin_nvfp4)


if __name__ == "__main__":
    unittest.main()
