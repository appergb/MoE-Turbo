"""Small regression checks for agent-facing tool state transitions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

from qwen_local.api_protocol import Responses, to_chat
from qwen_local.response_store import Record, ResponseStore
from qwen_local.streaming import ToolDeltas


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
}


class AgentStateRegressions(unittest.TestCase):
    def test_rejected_streamed_call_cannot_append_to_previous_call(self):
        channel = Responses(
            {"tools": [{"type": "function", "name": "lookup", "parameters": TOOL["function"]["parameters"]}], "max_tool_calls": 1},
            None,
        )
        parser = ToolDeltas([TOOL], channel)
        parser.feed("\n<function=lookup>\n<parameter=query>\nfirst\n</parameter>")
        accepted = list(channel.calls[0][1])

        parser.reset()
        parser.feed("\n<function=lookup>\n<parameter=query>\nsecond\n</parameter>")

        self.assertTrue(parser.disabled)
        self.assertEqual(len(channel.calls), 1)
        self.assertEqual(channel.calls[0][1], accepted)

    def test_tool_output_id_must_match_saved_function_call(self):
        saved = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_known"}],
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "has no matching function_call"):
            to_chat(
                {
                    "previous_response_id": "resp_saved",
                    "input": [
                        {"type": "function_call_output", "call_id": "call_unknown", "output": "x"}
                    ],
                },
                saved,
            )

    def test_completed_saved_function_call_cannot_be_consumed_again(self):
        saved = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_done"}],
                },
                {"role": "tool", "tool_call_id": "call_done", "content": "old result"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "has no matching function_call"):
            to_chat(
                {
                    "previous_response_id": "resp_saved",
                    "input": [
                        {"type": "function_call_output", "call_id": "call_done", "output": "again"}
                    ],
                },
                saved,
            )

    def test_completed_response_survives_store_reconstruction(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.json"
            job = SimpleNamespace(scope=("tenant", "persist"), cancelled=Event(), number=1)
            channel = SimpleNamespace(base={"id": "resp_persist", "status": "in_progress"})
            record = Record(job, channel, {"input": "hello", "background": True}, "session", "auto")
            store = ResponseStore(path)
            store.add(record)
            record.complete(
                {"id": "resp_persist", "status": "completed", "output": []},
                messages=[{"role": "user", "content": "hello"}],
            )

            restored = ResponseStore(path)
            loaded = restored.lookup("resp_persist", ("tenant", "persist"), "session")
            self.assertEqual(loaded.result["status"], "completed")
            self.assertEqual(loaded.messages[0]["content"], "hello")


if __name__ == "__main__":
    unittest.main()
