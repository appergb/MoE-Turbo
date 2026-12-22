"""Loopback contracts for native, compatible and failed streams."""

import json
import threading
import unittest

import httpx2

from qwen_local.session import MODEL, ModelOutputError, parse_completion
from qwen_local.chat import TextTokenizer
from serve import Service
from tests.test_api import Fixture, TOOLS


class Worker(Fixture):
    def chat(self, req, session, on_text, tick, *, on_validated=None):
        self.request = req
        last = req["messages"][-1]["content"]
        if last in ("late", "bad tools"):
            job = on_validated()
            if job.sink:
                job.sink.reasoning("working")
            if on_text:
                on_text("partial")
            raise ModelOutputError("sensitive")
        return super().chat(req, session, on_text, tick, on_validated=on_validated)

    def count_input(self, req, session):
        return 17


def events(r):
    return [json.loads(s[6:]) for s in r.text.splitlines() if s.startswith("data: ") and s != "data: [DONE]"]


class TestGateway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = Worker()
        cls.server = Service(0, cls.worker)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = httpx2.Client(base_url=f"http://127.0.0.1:{cls.server.server_port}", trust_env=False)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.server.request_shutdown()
        cls.thread.join(5)
        cls.server.server_close()

    def test_early_failure_is_http_error_even_for_sse(self):
        for body in [dict(input="invalid output"), dict(input="bad tools", tools=TOOLS)]:
            r = self.client.post("/v1/responses", json=dict(body, stream=True, store=False))
            self.assertEqual(r.status_code, 502)
            self.assertEqual(r.json()["error"]["code"], "invalid_model_output")
            self.assertNotIn("sensitive", r.text)

    def test_failure_after_data_has_one_terminal_error(self):
        r = self.client.post("/v1/responses", json=dict(input="late", stream=True, store=False))
        self.assertEqual(r.status_code, 200)
        stream = events(r)
        self.assertEqual([e["sequence_number"] for e in stream], list(range(len(stream))))
        self.assertEqual(stream[-1]["type"], "response.failed")
        self.assertNotIn("response.completed", r.text)
        self.assertNotIn("sensitive", r.text)
        for path in ["/v1/chat/completions", "/v1/messages"]:
            r = self.client.post(
                path, json=dict(messages=[dict(role="user", content="late")], stream=True, max_tokens=64)
            )
            self.assertIn("error", events(r)[-1])
            self.assertNotIn("[DONE]", r.text)
            self.assertNotIn("message_stop", r.text)

    def test_chat_tools_and_usage(self):
        body = dict(
            model="qwen-lo/" + MODEL,
            messages=[dict(role="user", content="tool")],
            tools=TOOLS,
            stream=True,
            stream_options={"include_usage": True},
        )
        r = self.client.post("/openai/v1/chat/completions", json=body)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        chunks = events(r)
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 221)
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
        calls = [c for e in chunks for choice in e["choices"] for c in choice["delta"].get("tool_calls", [])]
        self.assertEqual(json.loads("".join(c["function"]["arguments"] for c in calls)), {"path": "stock.py"})
        body["messages"].extend(
            [
                dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(
                            id=calls[0]["id"],
                            type="function",
                            function=dict(name="read_file", arguments="{}"),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id=calls[0]["id"], content="ok"),
            ]
        )
        r = self.client.post("/v1/chat/completions", json=dict(body, stream=False))
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "café 🧪 résumé")
        self.assertEqual(self.worker.request["messages"][-1]["tool_call_id"], calls[0]["id"])

    def test_anthropic_tool_turn(self):
        body = dict(
            model=MODEL,
            max_tokens=512,
            messages=[dict(role="user", content="tool")],
            tools=[dict(name="read_file", input_schema={"type": "object"})],
            tool_choice={"type": "any"},
        )
        r = self.client.post("/anthropic/v1/messages", json=dict(body, stream=True))
        self.assertEqual(r.status_code, 200)
        stream = events(r)
        self.assertEqual(
            [x["type"] for x in stream],
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
        )
        self.assertEqual(stream[-2]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(self.worker.request["tool_choice"], "required")
        msg = self.client.post("/v1/messages", json=body).json()
        self.assertEqual(msg["content"][0]["input"], {"path": "stock.py"})
        body["messages"].extend(
            [
                dict(role="assistant", content=msg["content"]),
                dict(
                    role="user",
                    content=[dict(type="tool_result", tool_use_id=msg["content"][0]["id"], content="ok")],
                ),
            ]
        )
        r = self.client.post("/v1/messages", json=body)
        self.assertEqual(r.json()["stop_reason"], "end_turn")
        self.assertEqual(self.worker.request["messages"][-1]["role"], "tool")
        self.assertEqual(
            self.client.post("/v1/messages/count_tokens", json=body).json(), {"input_tokens": 17}
        )

    def test_gemini_generate_and_stream(self):
        url = f"/v1beta/models/{MODEL}:"
        body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        r = self.client.post(url + "generateContent", json=body)
        self.assertEqual(r.json()["candidates"][0]["content"]["parts"][0]["text"], "café 🧪 résumé")
        r = self.client.post(url + "streamGenerateContent?alt=sse", json=body)
        self.assertEqual(events(r)[-1]["candidates"][0]["finishReason"], "STOP")

    def test_gemini_tool_replay_and_schema(self):
        url = f"/v1beta/models/{MODEL}:generateContent"
        body = dict(
            contents=[dict(role="user", parts=[{"text": "tool"}])],
            tools=[
                dict(
                    functionDeclarations=[
                        dict(
                            name="read_file",
                            parameters={"type": "OBJECT", "properties": {"path": {"type": "STRING"}}},
                        )
                    ]
                )
            ],
        )
        r = self.client.post(url, json=body)
        part = r.json()["candidates"][0]["content"]
        self.assertEqual(part["parts"][0]["functionCall"]["args"], {"path": "stock.py"})
        schema = self.worker.request["tools"][0]["parameters"]
        self.assertEqual(schema["properties"]["path"]["type"], "string")
        body["contents"].extend(
            [
                part,
                dict(
                    role="user",
                    parts=[dict(functionResponse=dict(name="read_file", response={"result": "ok"}))],
                ),
            ]
        )
        self.assertEqual(self.client.post(url, json=body).status_code, 200)
        self.assertEqual(self.worker.request["messages"][-1]["tool_call_id"], "call_A1")

    def test_explicit_stream_mode_and_completion(self):
        r = self.client.post(
            "/v1/responses",
            json=dict(input="late", stream=True, store=False),
            headers={"X-Qwen-Stream-Mode": "validated"},
        )
        self.assertEqual(r.status_code, 502)
        r = self.client.post(
            "/v1/responses",
            json=dict(input="bad tools", tools=TOOLS, stream=True, store=False),
            headers={"X-Qwen-Stream-Mode": "live"},
        )
        failure = events(r)[-1]["response"]["error"]
        self.assertEqual(failure["code"], "server_error")
        self.assertEqual(failure["detail_code"], "invalid_model_output")
        r = self.client.post("/v1/completions", json=dict(prompt="hi", stream=True))
        self.assertEqual("".join(e["choices"][0]["text"] for e in events(r)), "café 🧪 résumé")
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        for path in ["/v1/messages", "/v1/chat/completions"]:
            r = self.client.post(path, json=dict(messages=[], stream=True))
            self.assertEqual(r.status_code, 400)
            self.assertIn("error", r.json())

    def test_upstream_conversion_preserves_gateway_media(self):
        from qwen_local.compat import normalize
        image = dict(type="image_url", image_url=dict(url="https://example.org/image.jpg", detail="low"))
        body = dict(messages=[dict(role="user", content=[image])])
        result = normalize("chat", "/v1/chat/completions", body)
        self.assertEqual(result["input"][0]["content"], [image])
        document = dict(type="document", source=dict(type="url", url="https://example.org/paper.pdf"))
        result = normalize("anthropic", "/v1/messages", dict(messages=[dict(role="user", content=[document])]))
        self.assertEqual(result["input"][0]["content"][0]["file_url"], document["source"]["url"])

    def test_tool_markup_variants_preserve_types_and_fail_closed(self):
        tok = TextTokenizer()

        def parse(block):
            raw = dict(
                finish="stop",
                ids=tok.tokenize_segment(
                    "ok</think><tool_call>" + block + "</tool_call>", allow_special=True
                ),
            )
            return json.loads(parse_completion(tok, "high", raw, TOOLS)[1][0]["function"]["arguments"])

        for block in [
            "<function=read_file>\n<parameter=path>\n001\n</parameter>\n</function>",
            '{"name":"read_file","arguments":{"path":"001"}}',
        ]:
            self.assertEqual(parse(block), {"path": "001"})
        with self.assertRaises(ModelOutputError):
            parse("\n<function=read_file>\n<parameter=path>\nmissing close\n</function>\n")


class TestNativePath(unittest.TestCase):
    """Use the real encoder, decoder, validators, and HTTP server. Replace only the GPU batch."""

    @classmethod
    def setUpClass(cls):
        from unittest.mock import Mock
        from qwen_local.session import LocalSession

        cls.worker = LocalSession(context=8192)
        cls.worker.batch = Mock(fault=None)
        cls.worker.batch.status.return_value = {}
        cls.worker.batch.generate.side_effect = cls.generate
        cls.worker.state = "ready"
        cls.worker.proc = Mock()
        cls.worker.proc.poll.return_value = None
        cls.server = Service(0, cls.worker)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = httpx2.Client(base_url=f"http://127.0.0.1:{cls.server.server_port}", trust_env=False)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.server.request_shutdown()
        cls.thread.join(5)
        cls.server.server_close()

    @classmethod
    def generate(cls, job, ids, args, listener, checkpoint, tick):
        for token in cls.worker.tok.tokenize_segment(cls.generated, allow_special=True):
            listener.token(token)
        return dict(listener.result(listener.times[0]), finish=cls.finish, prefix_reused=0)

    def post(self, generated, *, finish="stop", **kwargs):
        type(self).generated, type(self).finish = generated, finish
        return self.client.post(
            "/v1/responses",
            json=dict(
                model="qwen-lo/" + MODEL,
                input="test",
                stream=True,
                store=False,
                max_output_tokens=1024,
                **kwargs,
            ),
        )

    def test_tool_validation_and_incomplete_turn(self):
        good = "plan</think><tool_call><function=read_file>\n<parameter=path>\n你好.py\n</parameter>\n</function></tool_call>"
        r = self.post(good, tools=TOOLS)
        self.assertEqual(r.status_code, 200, r.text)
        stream = events(r)
        self.assertEqual(stream[0]["type"], "response.created")
        self.assertEqual(stream[-1]["type"], "response.completed")
        call = stream[-1]["response"]["output"][-1]
        self.assertEqual(json.loads(call["arguments"]), {"path": "你好.py"})
        self.assertEqual(
            [e["delta"] for e in stream if e["type"] == "response.function_call_arguments.delta"],
            [call["arguments"]],
        )
        r = self.post(good[:-20], tools=TOOLS)
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["error"]["code"], "invalid_tool_call")
        self.assertNotIn("你好", r.text)
        r = self.post(good[:-20], tools=TOOLS, finish="length")
        self.assertEqual(events(r)[-1]["type"], "response.incomplete")
        self.assertNotIn("response.function_call_arguments", r.text)

    def test_upstream_recovery_formats_and_trailing_answer(self):
        for block in (
            '<function=read_file>{"path":"001"}</function>',
            '<function:read_file>\n<parameter=path>\n001\n</parameter>\n</function>',
            '<function=read_file>\n<parameter=path>\n001\n</parameter>',
            '<function=read_file><path>001</path></function>',
        ):
            with self.subTest(block=block):
                r = self.post("ok</think><tool_call>" + block + "</tool_call>\nDone", tools=TOOLS)
                self.assertEqual(r.status_code, 200, r.text)
                output = events(r)[-1]["response"]["output"]
                self.assertEqual(output[-2]["content"][0]["text"].strip(), "Done")
                self.assertEqual(json.loads(output[-1]["arguments"]), {"path": "001"})
        for block in ("<function=read_file>\n<parameter=path>\ncut short",
                      "<function=unregistered>\n</function>", "not a call"):
            r = self.post("ok</think><tool_call>" + block + "</tool_call>", tools=TOOLS)
            self.assertEqual(r.status_code, 502)
            self.assertEqual(r.headers["x-should-retry"], "false")
            self.assertNotIn("cut short", r.text)

    def test_unclosed_control_block_is_recovered_at_natural_stop(self):
        output = "plan</think><tool_call><function=read_file>\n<parameter=path>\n你好.py\n</parameter>\n</function>"
        r = self.post(output, tools=TOOLS)
        self.assertEqual(r.status_code, 200, r.text)
        call = [item for item in events(r)[-1]["response"]["output"] if item["type"] == "function_call"][0]
        self.assertEqual(json.loads(call["arguments"]), {"path": "你好.py"})
        # The same truncated block at max_output_tokens is still incomplete, never a call.
        r = self.post(output, tools=TOOLS, finish="length")
        self.assertEqual(events(r)[-1]["type"], "response.incomplete")

    def test_recovered_parallel_calls_in_one_control_block(self):
        block = (
            "<function=read_file>\n<parameter=path>\n001\n</parameter>\n</function>\n"
            "<function=inspect_ticket>\n</function>"
        )
        r = self.post("ok</think><tool_call>" + block + "</tool_call>", tools=TOOLS)
        self.assertEqual(r.status_code, 200, r.text)
        stream = events(r)
        self.assertEqual(stream[-1]["type"], "response.completed")
        calls = [item for item in stream[-1]["response"]["output"] if item["type"] == "function_call"]
        self.assertEqual([c["name"] for c in calls], ["read_file", "inspect_ticket"])
        self.assertEqual(json.loads(calls[0]["arguments"]), {"path": "001"})
        self.assertEqual(json.loads(calls[1]["arguments"]), {})

    def test_recovered_call_keeps_surrounding_commentary(self):
        for block in (
            "Checking first.\n<function=read_file>\n<parameter=path>\n001\n</parameter>\n</function>",
            "<function=read_file>\n<parameter=path>\n001\n</parameter>\n</function>\nDone checking.",
        ):
            with self.subTest(block=block):
                r = self.post("ok</think><tool_call>" + block + "</tool_call>", tools=TOOLS)
                self.assertEqual(r.status_code, 200, r.text)
                output = events(r)[-1]["response"]["output"]
                text = "".join(p["text"] for item in output if item["type"] == "message" for p in item["content"])
                self.assertIn("Checking" if block.startswith("Checking") else "Done checking.", text)
                self.assertNotIn("<tool_call>", text)
                call = [item for item in output if item["type"] == "function_call"][0]
                self.assertEqual(json.loads(call["arguments"]), {"path": "001"})

    def test_json_call_inside_control_block(self):
        r = self.post('ok</think><tool_call>{"name":"read_file","arguments":{"path":"001"}}</tool_call>', tools=TOOLS)
        self.assertEqual(r.status_code, 200, r.text)
        call = [item for item in events(r)[-1]["response"]["output"] if item["type"] == "function_call"][0]
        self.assertEqual(json.loads(call["arguments"]), {"path": "001"})

    def test_custom_tool_round_trip(self):
        tool = dict(type="custom", name="edit")
        r = self.post("</think><tool_call>\n<function=edit>\n<parameter=input>\n001\n</parameter>\n</function>\n</tool_call>",
                      tools=[tool], tool_choice=tool)
        self.assertEqual(r.status_code, 200, r.text)
        packets = events(r)
        call = packets[-1]["response"]["output"][-1]
        self.assertEqual(call["type"], "custom_tool_call")
        self.assertEqual(call["input"], "001")
        self.assertEqual([p["delta"] for p in packets if p["type"] == "response.custom_tool_call_input.delta"], ["001"])
        type(self).generated = "</think>Done"
        replay = [dict(role="user", content="test"), call,
                  dict(type="custom_tool_call_output", call_id=call["call_id"], output="ok")]
        result = self.client.post("/v1/responses", json=dict(input=replay, tools=[tool], store=False))
        self.assertEqual(result.json()["output"][-1]["content"][0]["text"], "Done")

    def test_chat_streams_text_before_tool_turn_ends(self):
        from unittest.mock import patch
        import serve

        sent_at = []
        original = serve.Handler.sse
        def note(handler, data, event=None):
            if data is not None:
                sent_at.append(handler.job.generated)
            return original(handler, data, event)

        answer = " ".join(f"line {i}" for i in range(40))
        type(self).generated = "</think>" + answer
        type(self).finish = "stop"
        body = dict(messages=[dict(role="user", content="test")], tools=TOOLS, stream=True)
        with patch.object(serve.Handler, "sse", note):
            r = self.client.post("/v1/chat/completions", json=body)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        self.assertLess(sent_at[0], sent_at[-1])
        self.assertEqual("".join(e["choices"][0]["delta"].get("content","") for e in events(r)),
                         answer)

    def test_structured_output_and_unclosed_reasoning(self):
        fmt = dict(format=dict(type="json_object"))
        r = self.post('plan</think>```json\n{"ok":true}\n```', text=fmt)
        self.assertEqual(events(r)[-1]["response"]["output"][-1]["content"][0]["text"], '{"ok":true}')
        for output, code in [
            ("plan</think>invalid", "invalid_json_output"),
            ("plan", "incomplete_reasoning"),
        ]:
            r = self.post(output, text=fmt)
            self.assertEqual(r.status_code, 502)
            self.assertEqual(r.json()["error"]["code"], code)
        self.assertFalse(self.server.dispatch.status()["in_use"])
