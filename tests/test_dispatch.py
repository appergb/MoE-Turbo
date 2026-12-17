"""Deterministic replay of interleaved PolyStrata frames. No model or network."""

import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from qwen_local.dispatch import Frame, NativeBatch, Turn


class BatchProtocol(unittest.TestCase):
    def setUp(self):
        self.pipe = io.BytesIO()
        with patch.object(threading.Thread, "start"):
            self.batch = NativeBatch(SimpleNamespace(stdin=self.pipe), 2)

    def admit(self, number):
        f = Frame(Turn(number=number, prompt=8), 20)
        self.batch._enter(f, "BGEN {slot}\n", b"", None)
        return f

    def receive(self, *lines):
        with self.batch.cv:
            for line in lines:
                self.batch._route(line.encode().split())

    def test_cancel_one_decode_while_reading_another_prompt(self):
        a = self.admit(1)
        self.receive("RESUME 0", "T 42", "DONE 1 8 23 0 length 0 0 0", "BADM 0 1")
        b = self.admit(2)
        self.receive("RESUME 4", "BT 0 123")
        self.batch._stop(a)
        self.assertEqual(self.pipe.getvalue(), b"BGEN 0\nBGEN 1\nBSTOP 0\n")
        self.receive("BT 0 144", "BDONE 0 3 cancel 30", "T 51", "DONE 1 8 12 0 length 0 0 4", "BADM 1 1")
        self.assertEqual([a.events.get_nowait() for _ in range(2)], [42, 123])
        self.assertEqual(a.events.get_nowait()["finish"], "cancel")
        self.receive("BT 1 248046", "BDONE 1 2 stop 13")
        self.assertEqual([b.events.get_nowait() for _ in range(2)], [51, 248046])
        self.assertEqual(b.events.get_nowait()["prefix_reused"], 4)
        self.assertFalse(self.batch.live)

    def test_cancel_prefill_and_late_stop(self):
        a = self.admit(1)
        self.batch._stop(a)
        self.assertEqual(self.pipe.getvalue(), b"BGEN 0\n")
        self.receive("RESUME 0")
        self.assertTrue(self.pipe.getvalue().endswith(b"STOP\nBSTOP 0\n"))
        self.receive("DONE 0 8 4 0 cancel 0 0 0", "BADM 0 0")
        b = self.admit(2)
        self.batch._stop(a)
        self.assertEqual(b.job.slot, 0)
        self.assertTrue(self.pipe.getvalue().endswith(b"BGEN 0\n"))

    def test_solo_gen_protocol(self):
        pipe = io.BytesIO()
        with patch.object(threading.Thread, "start"):
            solo = NativeBatch(SimpleNamespace(stdin=pipe), 1)
        self.assertTrue(solo.solo)
        f = Frame(Turn(number=1, prompt=8), 20, can_suspend=False)
        solo._enter(f, "GEN 20 bin=8\n", b"", None)
        self.assertEqual(pipe.getvalue(), b"GEN 20 bin=8\n")
        with solo.cv:
            for line in ("RESUME 6", "T 42", "T 248046", "DONE 2 8 12.5 14.0 stop 1 2 6 80 100"):
                solo._route(line.encode().split())
        self.assertEqual([f.events.get_nowait() for _ in range(2)], [42, 248046])
        done = f.events.get_nowait()
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["prefix_reused"], 6)
        self.assertEqual(done["draft_offered"], 2)
        self.assertEqual(done["draft_accepted"], 1)
        self.assertFalse(solo.live)
