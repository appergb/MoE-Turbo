"""Offline protocol contract checks. The SDK and HTTP tests use a loopback fixture."""

import json
import threading
import time
import unittest
from unittest.mock import patch

import httpx2
from openai import BadRequestError, NotFoundError, OpenAI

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
from qwen_local.chat import TextTokenizer, append_turn, chat_ids
from qwen_local.session import (
    MODEL,
    BudgetError,
    History,
    LocalSession,
    ModelOutputError,
    TokenStream,
    normalize_messages,
    output_budget,
    parse_completion,
)
from serve import Service


class Fixture:
    idle = False
    proc = None
    last_used = 0

    def status(self):
        return {"state": "test"}

    def close(self):
        pass

    def chat(self, req, session, on_text, tick, *, on_validated=None):
        if not req.get("messages"):
            raise ValueError("no messages")
        if on_validated:
            on_validated()
        if req["messages"][-1]["content"] == "invalid output":
            raise ModelOutputError("private model data")
        usage = dict(
            prompt_tokens=200,
            completion_tokens=21,
            total_tokens=221,
            prompt_tokens_details=dict(cached_tokens=198),
            completion_tokens_details=dict(reasoning_tokens=10),
        )
        if req["messages"][-1]["content"] == "tool":
            calls = [
                dict(
                    id="call_A1",
                    type="function",
                    function=dict(name="read_file", arguments='{"path":"stock.py"}'),
                )
            ]
            msg = dict(role="assistant", content=None, tool_calls=calls)
            reason = "tool_calls"
        else:
            content = "café 🧪 résumé"
            if on_text:
                on_text(content[:2])
                if req["messages"][-1]["content"] == "slow":
                    time.sleep(0.2)
                on_text(content[2:])
            reason = "stop"
            msg = dict(role="assistant", content=content)
        return (
            msg,
            reason,
            usage,
            dict(
                prompt_tokens=200,
                prefix_reused=198,
                generated_tokens=21,
                effort="xhigh",
                default_reasoning_effort="xhigh",
                default_max_output_tokens=131072,
                decode_tps=None,
                total_seconds=0,
            ),
        )


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = Service(0, Fixture())
        cls.srv.key = None
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()
        cls.http = httpx2.Client(trust_env=False)
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1"
        cls.api = OpenAI(
            api_key="local",
            base_url=cls.url,
            http_client=cls.http,
            max_retries=0,
            _strict_response_validation=True,
        )
        cls.tok = TextTokenizer()

    @classmethod
    def tearDownClass(cls):
        cls.srv.request_shutdown()
        cls.thread.join(timeout=5)
        cls.srv.server_close()
        cls.api.close()

    def test_chat_completions_sdk_and_alias(self):
        self.assertEqual(self.api.models.list().data[0].id, MODEL)
        messages = [{"role": "user", "content": "hi"}]
        result = self.api.chat.completions.create(model=MODEL, messages=messages)
        self.assertEqual(result.choices[0].message.content, "café 🧪 résumé")
        stream = self.api.chat.completions.create(model=MODEL, messages=messages, stream=True)
        self.assertEqual("".join(c.choices[0].delta.content or "" for c in stream), "café 🧪 résumé")
        r = self.http.post(self.url[:-3] + "/chat/completions", json={"messages": messages})
        self.assertEqual(r.status_code, 200)

    def test_response(self):
        result = self.api.responses.create(model=MODEL, input="hello")
        self.assertEqual(result.output_text, "café 🧪 résumé")
        events = list(
            self.api.responses.create(model=MODEL, input="again", previous_response_id=result.id, stream=True)
        )
        self.assertEqual(events[0].type, "response.created")
        self.assertEqual(events[-1].type, "response.completed")
        self.assertEqual(events[-1].response.output_text, "café 🧪 résumé")
        self.assertEqual([e.sequence_number for e in events], list(range(len(events))))
        branch = self.api.responses.create(model=MODEL, input="branch", previous_response_id=result.id)
        self.assertEqual(branch.output_text, "café 🧪 résumé")
        with self.assertRaises(NotFoundError):
            self.api.responses.create(
                model=MODEL,
                input="oops",
                previous_response_id=result.id,
                extra_headers={"X-Session-ID": "foreign"},
            )
        hidden = self.api.responses.create(model=MODEL, input="private", store=False)
        with self.assertRaises(NotFoundError):
            self.api.responses.create(model=MODEL, input="oops", previous_response_id=hidden.id)

    def test_keepalive(self):
        with patch("serve.KEEPALIVE", 0.03):
            response = self.http.post(
                self.url + "/responses",
                json={"input": "slow", "stream": True},
            )
        self.assertIn(": processing\n\n", response.text)
        self.assertIn("event: response.completed\n", response.text)

    def test_fixed_capacity_and_no_reload(self):
        with patch("qwen_local.session.TextTokenizer", return_value=self.tok):
            worker = LocalSession()
        req = dict(messages=[dict(role="user", content="new request")])
        self.assertEqual(worker.slots, 1)
        self.assertEqual(worker.threads, 24)
        self.assertIsNone(worker.status()["effort"])
        self.assertIsNone(worker.status()["default_reasoning_effort"])
        self.assertEqual(worker.status()["ple"], "q8_0")
        prompt = worker.count_input(req)
        self.assertGreater(prompt, 0)
        req["max_tokens"] = worker.capacity - prompt

        class Admitted(Exception):
            pass

        def inspect(job, ids, args, *rest):
            self.assertEqual(len(ids), prompt)
            self.assertEqual(args.max_new, worker.capacity - prompt)
            raise Admitted

        from types import SimpleNamespace

        worker.batch = SimpleNamespace(fault=None, generate=inspect)
        with patch.object(worker, "warm", side_effect=AssertionError("reloaded")):
            with self.assertRaises(Admitted):
                worker.chat(req)
        self.assertEqual(worker.generation, 0)

    def test_output_budget(self):
        for limit, expected in [(None, 16384), (16, 16), (46792, 46792)]:
            self.assertEqual(output_budget(limit, 2360, 49152), expected)
        self.assertEqual(output_budget(None, 49151, 49152), 1)
        for limit in [True, "65536", -1, 0, 1.5]:
            with self.assertRaises(BudgetError) as err:
                output_budget(limit, 2360, 49152)
            self.assertEqual(err.exception.code, "invalid_output_limit")
        for size in [49152, 49153]:
            with self.assertRaises(BudgetError) as err:
                output_budget(10, size, 49152)
            self.assertEqual(err.exception.code, "context_length_exceeded")
        for limit in [46793, 65536, 131072]:
            with self.assertRaises(BudgetError) as err:
                output_budget(limit, 2360, 49152)
            self.assertEqual(err.exception.code, "context_length_exceeded")

    def test_independent_resources(self):
        a = self.api.responses.create(model=MODEL, input="A", prompt_cache_key="a")
        b = self.api.responses.create(model=MODEL, input="B", prompt_cache_key="b")
        self.assertEqual(self.api.responses.retrieve(a.id).output_text, a.output_text)
        self.assertEqual(self.api.responses.input_items.list(b.id).data[0].content[0].text, "B")
        self.api.responses.delete(a.id)
        with self.assertRaises(NotFoundError):
            self.api.responses.retrieve(a.id)
        self.assertEqual(
            self.api.responses.create(model=MODEL, input="more", previous_response_id=b.id).status,
            "completed",
        )

    def test_branch_history(self):
        hist, tok = History(self.tok), self.tok
        m = [dict(role="user", content="initial")]
        for i in range(5):
            prompt, pos = hist.prepare("mine", "high", [], m)
            self.assertEqual(pos is None, i == 0)
            reply = dict(role="assistant", content=str(i))
            raw = tok.tokenize_segment(f"synthetic {i}</think>{i}", allow_special=True)
            hist.remember("mine", "high", [], m, reply, prompt, raw)
            if i == 0:
                anchor = (prompt, raw)
            m = m + [reply, dict(role="user", content="next")]
        self.assertEqual(len(hist.turns), 5)
        branch = m[:2] + [dict(role="user", content="another")]
        ids, pos = hist.prepare("mine", "high", [], branch)
        self.assertEqual(list(ids), append_turn(tok, *anchor, branch[2:], "high"))
        self.assertEqual(pos, sum(map(len, anchor)) + 2)
        self.assertIsNone(hist.prepare("mine", "xhigh", [], branch)[1])
        mutated = m[:1] + [dict(role="assistant", content="edited")] + m[2:5]
        self.assertIsNone(hist.prepare("mine", "high", [], mutated)[1])
        self.assertIsNone(hist.prepare("", "high", [], branch)[1])

    def test_functions(self):
        sync = self.api.responses.create(model=MODEL, input="tool", tools=TOOLS)
        self.assertEqual(sync.output[0].type, "function_call")
        self.assertEqual(sync.output[0].name, "read_file")
        self.assertEqual(json.loads(sync.output[0].arguments), {"path": "stock.py"})
        events = list(self.api.responses.create(model=MODEL, input="tool", stream=True))
        self.assertEqual(events[-1].response.output[0].name, "read_file")
        r = self.api.responses.create(
            model=MODEL,
            input=[dict(type="function_call_output", call_id="call_A1", output="data")],
            previous_response_id=events[-1].response.id,
        )
        self.assertEqual(r.output_text, "café 🧪 résumé")

    def test_stream_rejected_before_start(self):
        res = self.http.post(self.url + "/responses", json={"stream": True, "input": []})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["error"]["message"], "no messages")
        self.assertEqual(self.http.post(self.url[:-3] + "/warm").status_code, 403)
        with self.srv.gate:
            for length in (1, 65535, 1048576, 1):
                busy = self.http.post(
                    self.url + "/responses", json={"stream": True, "x": "x" * length}
                )
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.headers["Retry-After"], "1")

    def test_errors(self):
        with self.assertRaises(BadRequestError):
            self.api.responses.create(model=MODEL, input=[])
        cors_res = self.http.get(self.url[:-3] + "/health", headers={"Origin": "https://example.org"})
        self.assertEqual(cors_res.status_code, 200)
        self.assertEqual(cors_res.headers.get("Access-Control-Allow-Origin"), "*")
        old_hosts = self.srv.allowed_hosts
        self.srv.allowed_hosts = {"127.0.0.1"}
        try:
            self.assertEqual(
                self.http.get(self.url[:-3] + "/health", headers={"Host": "example.org"}).status_code, 403
            )
        finally:
            self.srv.allowed_hosts = old_hosts
        self.assertEqual(self.http.post(self.url[:-3] + "/shutdown").status_code, 403)
        with self.srv.gate:
            self.assertEqual(self.http.post(self.url + "/responses", json={"x": "y"}).status_code, 503)

    def test_history(self):
        tok = self.tok
        m = [dict(role="user", content="read my file")]
        reply = dict(
            role="assistant",
            content=None,
            tool_calls=[
                dict(id="a", type="function", function=dict(name="read_file", arguments='{"path":"a.py"}'))
            ],
        )
        new = dict(role="tool", content="contents", tool_call_id="a")
        for effort in ("high", "xhigh", "off"):
            prompt = chat_ids(tok, m, effort, TOOLS)
            reasoning = "" if effort == "off" else "synthetic test"
            all_ids = tok.encoder.render_tokens(
                m + [dict(reply, reasoning_content=reasoning)], tools=TOOLS, reasoning_effort=effort
            )
            body = all_ids[len(prompt) : -2]
            _, calls = parse_completion(tok, effort, dict(ids=body, finish="stop"), TOOLS)
            self.assertEqual(calls[0]["function"]["name"], "read_file")
            hist = History(tok)
            hist.remember("same", effort, TOOLS, m, reply, prompt, body)
            full = normalize_messages(m + [reply, new])
            expanded, prefix = hist.prepare("same", effort, TOOLS, full)
            self.assertEqual(
                list(expanded),
                chat_ids(tok, m + [dict(reply, reasoning_content=reasoning), new], effort, TOOLS),
            )
            self.assertTrue(prefix)
            self.assertFalse(hist.prepare("other", effort, TOOLS, full)[1])
            self.assertFalse(hist.prepare("same", effort, [], full)[1])
            full[0]["content"] = "different"
            self.assertFalse(hist.prepare("same", effort, TOOLS, full)[1])

    def test_invalid_completion(self):
        resp = self.http.post(self.url + "/responses", json={"input": "invalid output"})
        self.assertEqual(resp.status_code, 502)
        self.assertNotIn("private", resp.text)
        tok = self.tok
        with self.assertRaises(ModelOutputError):
            parse_completion(tok, "high", dict(ids=tok.tokenize_segment("unfinished"), finish="stop"), TOOLS)
        ids = tok.tokenize_segment(
            "test</think><tool_call>\n<function=missing>\n</function>\n</tool_call>", allow_special=True
        )
        _, calls = parse_completion(tok, "high", dict(ids=ids, finish="stop"), TOOLS)
        self.assertEqual([c["function"]["name"] for c in calls], ["missing"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

    def test_string_tool_arguments_keep_original_values(self):
        tok = self.tok
        base = [dict(role="user", content="write")]
        prefix = chat_ids(tok, base, "high", TOOLS)
        for src in [" 1 ", '{ "foo" :   3 }', '"hi"', "12.00", "null", "print(42)\\n", "café\n"]:
            fn = dict(name="write_file", arguments={"path": "x.py", "source": src, "revision": 12})
            reply = dict(
                role="assistant",
                content=None,
                reasoning_content="test",
                tool_calls=[dict(id="synthetic", type="function", function=fn)],
            )
            ids = tok.encoder.render_tokens(base + [reply], tools=TOOLS, reasoning_effort="high")
            _, calls = parse_completion(tok, "high", dict(ids=ids[len(prefix) : -2], finish="stop"), TOOLS)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), fn["arguments"])

    def test_utf8(self):
        chunks = []
        out = TokenStream(self.tok, "high", chunks.append, None)
        for i in self.tok.tokenize_segment(
            "private test</think>café 🧪<tool_call>foo</tool_call>", allow_special=True
        ):
            out.token(i)
        self.assertEqual("".join(chunks), "café 🧪")


if __name__ == "__main__":
    unittest.main(verbosity=2)
