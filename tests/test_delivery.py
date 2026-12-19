"""Regression tests for the deployed history path, recovery and launcher."""

import argparse
import array
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import local
def _fn_tool(name, doc, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": doc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in props.items()},
                "required": list(props),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    _fn_tool("inspect_ticket", "Get the requirements, list of files and current test contract."),
    _fn_tool("read_file", "Read one source file with its current integer revision.", path="string"),
    _fn_tool(
        "write_file",
        "Save complete plain Python, no markdown, using the revision returned by read_file.",
        path="string",
        revision="integer",
        source="string",
    ),
    _fn_tool("run_tests", "Execute the visible checks on both files."),
    _fn_tool("submit", "Verify the tested revision and close this ticket.", ticket="string"),
]
from qwen_local.chat import TextTokenizer, append_turn
from qwen_local.session import History, LocalSession, ModelOutputError


class TestDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TextTokenizer()

    def test_large_doc_binary_branch(self):
        history = History(self.tok)
        title = "abcΩ" * 30000
        user = {"role": "user", "content": title}
        reply = {"role": "assistant", "content": "ok"}
        again = {"role": "user", "content": "continue"}
        messages = [user, reply, again]
        ids = [123000, 1789, 241660, 42] * 202752
        generated = [248069, 327]
        history.remember("session", "high", [], [user], reply, ids, generated)
        result, pos = history.prepare("session", "high", [], messages)
        self.assertIsInstance(result, array.array)
        self.assertEqual(result.typecode, "i")
        self.assertEqual(pos, len(ids) + len(generated) + 2)
        self.assertEqual(list(result), append_turn(self.tok, ids, generated, [again], "high"))
        result[0] = 0
        self.assertEqual(history.prepare("session", "high", [], messages)[0][0], ids[0])
        changed = [dict(user, content=title[:-1] + "B"), reply, again]
        self.assertIsNone(history.prepare("session", "high", [], changed)[1])
        self.assertIsNone(history.prepare("other", "high", [], messages)[1])

    def configured(self):
        with patch("qwen_local.session.TextTokenizer", return_value=self.tok):
            engine = LocalSession()
        engine.capacity = 32768
        engine.batch = unittest.mock.Mock(fault=None)
        return engine

    def complete(self, outputs):
        def request(job, ids, args, listener, checkpoint, tick):
            seen.append((args.seed, args.max_new))
            for token in self.tok.tokenize_segment(outputs[len(seen) - 1], allow_special=True):
                listener.token(token)
            return {
                **listener.result(listener.times[0]),
                "finish": "stop",
                "prefix_reused": 0 if len(seen) == 1 else len(ids) - 1,
                "engine_prefill_ms": 150 if len(seen) == 1 else 5,
            }

        seen = []
        return seen, request

    def test_invalid_output_never_replays_or_unloads(self):
        worker = self.configured()
        seen, request = self.complete(["synthetic"])
        worker.batch.generate.side_effect = request
        with self.assertRaises(ModelOutputError):
            worker.chat(
                dict(messages=[dict(role="user", content="inspect")], tools=TOOLS, max_tokens=1000, seed=13),
                "mine",
            )
        self.assertEqual(seen, [(13, 1000)])
        self.assertEqual(worker.counters["failed"], 1)
        self.assertFalse(worker.history.turns)
        self.assertIsNotNone(worker.batch)

    def test_never_replay_a_visible_response_or_greedy_failure(self):
        bad = "synthetic</think>visible<tool_call>bad</tool_call>"
        for output, opts, attempts in [
            (bad, {}, 1),
            ("invalid", {"temperature": 0}, 1),
            ("invalid", {"max_tokens": 32}, 1),
            ("invalid", {}, 1),
        ]:
            seen, req = self.complete([output, output])
            worker = self.configured()
            contents = []
            with patch.object(worker.batch, "generate", side_effect=req):
                with self.assertRaises(ModelOutputError):
                    worker.chat(
                        dict(messages=[dict(role="user", content="test")], tools=TOOLS, **opts),
                        "s",
                        contents.append,
                    )
            self.assertEqual(len(seen), attempts)
            self.assertEqual("".join(contents), "visible" if output == bad else "")
            self.assertEqual(worker.counters["failed"], 1)
            self.assertFalse(worker.history.turns)

    def test_launcher_responses_continuation(self):
        args = argparse.Namespace(effort="high", max_new=None)
        events = [
            {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": "café"},
            {"type": "response.completed", "response": {"id": "resp_next"}},
        ]
        stream = io.BytesIO(
            b": processing\n\n" + b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        )
        stdout = io.StringIO()
        with (
            patch.object(local.HTTP, "open", return_value=stream) as call,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            prior = local.chat_turn(args, "again", "chat-id", "resp_previous")
        self.assertEqual(prior, "resp_next")
        self.assertEqual(stdout.getvalue().strip(), "café")
        sent = json.loads(call.call_args[0][0].data)
        self.assertEqual(sent["prompt_cache_key"], "chat-id")
        self.assertEqual(sent["previous_response_id"], "resp_previous")
        self.assertEqual(sent["reasoning"], {"effort": "high"})
        self.assertEqual(sent["input"], "again")
