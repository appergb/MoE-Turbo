"""Full OpenAI Responses API (2025-2026) conformance & Qwen4 capability integration tests."""

import json
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

import serve
from qwen_local.lowbit_engine import sample_args
from qwen_local.session import MODEL, normalize_messages, sampling


def _tool_name(spec: dict) -> str:
    return (spec.get("function") or spec)["name"]


class FullCapabilityFixture:
    idle = False
    proc = None
    last_used = 0
    slots = 1
    capacity = 1048576

    def status(self):
        return {"state": "ready", "loaded": True, "model": MODEL, "max_context": 1048576}

    def close(self):
        pass

    def count_input(self, req, session=""):
        return sum(len(str(m.get("content") or "")) for m in req.get("messages", []))

    def chat(self, req, session, on_text, tick, *, on_validated=None):
        if not req.get("messages"):
            raise ValueError("no messages")
        opts = sampling(req)
        job = on_validated() if on_validated else None
        pics = []
        norm = normalize_messages(req["messages"], pics)
        last = norm[-1]
        text_in = last["content"] if isinstance(last["content"], str) else "mm"

        prior_thoughts = [m.get("reasoning_content") for m in norm if m.get("reasoning_content")]
        dev_notes = [m.get("content") for m in norm if m.get("role") in ("system", "developer")]
        tools = req.get("tools") or []
        max_tc = req.get("max_tool_calls")

        if text_in == "slow_background":
            if job and job.sink:
                job.sink.reasoning("bg step 1\n")
            time.sleep(0.05)
            if tick:
                tick()
            ans = "background_complete"
            if on_text:
                on_text(ans)
            reply = dict(
                role="assistant",
                content=ans,
                reasoning_content="bg step 1",
                _thinking_ids=[401, 402],
            )
            reason = "stop"
        elif text_in == "call_two_tools":
            calls = [
                dict(id="call_1", type="function", function=dict(name=_tool_name(tools[0]), arguments='{"x":1}')),
                dict(id="call_2", type="function", function=dict(name=_tool_name(tools[-1]), arguments='{"x":2}')),
            ]
            if max_tc is not None:
                calls = calls[:max_tc]
            reply = dict(
                role="assistant",
                content=None,
                reasoning_content="step1: inspect tools\nstep2: invoke functions",
                _thinking_ids=[101, 102, 103, 104],
                tool_calls=calls,
            )
            reason = "tool_calls"
        elif req.get("response_format", {}).get("type") == "json_schema":
            ans = json.dumps({"verdict": "pass", "prior_thoughts": len(prior_thoughts)})
            if on_text:
                on_text(ans)
            reply = dict(
                role="assistant",
                content=ans,
                reasoning_content="validating schema output",
                _thinking_ids=[201, 202],
            )
            reason = "stop"
        else:
            ans = (
                f"effort={req.get('reasoning_effort')};"
                f"pp={opts.get('penalty_present')};"
                f"tools={[_tool_name(t) for t in tools]};"
                f"choice={req.get('tool_choice')};"
                f"thoughts={prior_thoughts};"
                f"dev={dev_notes};"
                f"pics={len(pics)};"
                f"msgs={len(norm)}"
            )
            if job and job.sink:
                job.sink.reasoning("first thought line\n")
                job.sink.reasoning("final conclusion line")
            if on_text:
                on_text(ans[:10])
                on_text(ans[10:])
            reply = dict(
                role="assistant",
                content=ans,
                reasoning_content="first thought line\nfinal conclusion line",
                _thinking_ids=[301, 302, 303, 304, 305],
            )
            reason = "stop"

        usage = dict(
            prompt_tokens=150,
            completion_tokens=25,
            total_tokens=175,
            prompt_tokens_details=dict(cached_tokens=120),
            completion_tokens_details=dict(reasoning_tokens=9),
        )
        stats = dict(
            prompt_tokens=150,
            prefix_reused=120,
            generated_tokens=25,
            thinking_tokens=9,
            effort=req.get("reasoning_effort") or "xhigh",
            decode_tps=180.0,
            total_seconds=0.02,
        )
        return reply, reason, usage, stats


class TestResponsesFullSpec(unittest.TestCase):
    KEY = "sk-qwen4-spec-key-999999999999"
    KEY_OTHER = "sk-qwen4-other-key-888888888888"

    @classmethod
    def setUpClass(cls):
        digests = serve.load_api_key_digests(keys_env=f"{cls.KEY},{cls.KEY_OTHER}")
        cls.srv = serve.Service("127.0.0.1", 0, FullCapabilityFixture(), api_key_digests=digests)
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.srv.request_shutdown()
        cls.thread.join(timeout=5)
        cls.srv.server_close()

    def call(self, method: str, path: str, payload=None, *, key: str | None = None):
        hdrs = {}
        if key is not None:
            hdrs["Authorization"] = f"Bearer {key}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with self.opener.open(req, timeout=10) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def test_required_response_envelope_fields_verbosity_and_openai_prefix_alias(self):
        code, raw = self.call(
            "POST",
            "/openai/v1/responses",
            {
                "model": MODEL,
                "instructions": "Be precise.",
                "input": "hello",
                "presence_penalty": 0.4,
                "text": {"verbosity": "low"},
                "reasoning": {"effort": "high", "summary": "concise"},
                "service_tier": "auto",
                "metadata": {"env": "prod"},
            },
            key=self.KEY,
        )
        self.assertEqual(code, 200, raw)
        resp = json.loads(raw)
        for required_key in (
            "id",
            "object",
            "created_at",
            "completed_at",
            "status",
            "incomplete_details",
            "model",
            "previous_response_id",
            "instructions",
            "output",
            "error",
            "tools",
            "tool_choice",
            "truncation",
            "parallel_tool_calls",
            "text",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "top_logprobs",
            "temperature",
            "reasoning",
            "usage",
            "max_output_tokens",
            "max_tool_calls",
            "store",
            "background",
            "metadata",
        ):
            self.assertIn(required_key, resp, f"Missing required Response field: {required_key}")
        self.assertTrue(resp["id"].startswith("resp_"))
        self.assertEqual(resp["object"], "response")
        self.assertIsInstance(resp["completed_at"], int)
        self.assertEqual(resp["presence_penalty"], 0.4)
        self.assertEqual(resp["text"]["verbosity"], "low")
        self.assertEqual(resp["reasoning"], {"effort": "high", "summary": "concise"})
        rs_item = resp["output"][0]
        self.assertEqual(rs_item["type"], "reasoning")
        self.assertEqual(rs_item["summary"][0]["type"], "summary_text")
        msg_txt = resp["output"][1]["content"][0]["text"]
        self.assertIn("effort=high;pp=0.4;", msg_txt)
        self.assertIn("concise", msg_txt)

        native_pkt = sample_args(
            types.SimpleNamespace(effort="high", greedy=False, seed=42, sampling=sampling({"presence_penalty": 0.4}))
        )
        self.assertEqual(native_pkt["penalty_present"], 0.4)

    def test_streaming_sse_events_ladder_with_reasoning_summary_and_encrypted_content(self):
        code, sse = self.call(
            "POST",
            "/v1/responses",
            {
                "model": MODEL,
                "input": "stream check",
                "stream": True,
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "reasoning": {"effort": "xhigh", "summary": "auto"},
            },
            key=self.KEY,
        )
        self.assertEqual(code, 200, sse)
        events = []
        for block in sse.strip().split("\n\n"):
            lines = [ln for ln in block.splitlines() if ln.startswith("data: ")]
            if lines:
                events.append(json.loads(lines[0][6:]))
        event_types = [e["type"] for e in events]
        for expected_ev in (
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.done",
            "response.content_part.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_text.delta",
            "response.output_text.done",
            "response.output_item.done",
            "response.completed",
        ):
            self.assertIn(expected_ev, event_types, f"Missing SSE event {expected_ev}")
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))

        final_resp = events[-1]["response"]
        rs_out = final_resp["output"][0]
        self.assertNotIn("encrypted_content", rs_out)

        ok_code, ok_raw = self.call(
            "POST",
            "/v1/responses",
            {
                "input": [
                    {"type": "reasoning", "summary": [], "content": rs_out["content"]},
                    {"role": "assistant", "content": [{"type": "output_text", "text": "prev"}]},
                    {"role": "user", "content": "verify replay"},
                ],
                "store": False,
            },
            key=self.KEY,
        )
        self.assertEqual(ok_code, 200, ok_raw)
        txt = json.loads(ok_raw)["output"][-1]["content"][0]["text"]
        self.assertIn("first thought line", txt)

    def test_allowed_tools_flat_tool_choice_max_tool_calls_and_json_schema(self):
        tools = [
            {"type": "function", "name": "alpha", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}, "strict": True},
            {"type": "function", "name": "beta", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
            {"type": "function", "name": "gamma", "parameters": {"type": "object", "properties": {}}},
        ]
        c1, r1 = self.call(
            "POST",
            "/v1/responses",
            {
                "input": "check allowed",
                "tools": tools,
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "required",
                    "tools": [{"type": "function", "name": "alpha"}, {"type": "function", "name": "beta"}],
                },
            },
            key=self.KEY,
        )
        self.assertEqual(c1, 200, r1)
        out_txt = json.loads(r1)["output"][-1]["content"][0]["text"]
        self.assertIn("tools=['alpha', 'beta']", out_txt)
        self.assertIn("choice=required", out_txt)

        cf, rf = self.call(
            "POST",
            "/v1/responses",
            {
                "input": "check forced function",
                "tools": tools,
                "tool_choice": {"type": "function", "name": "beta"},
            },
            key=self.KEY,
        )
        self.assertEqual(cf, 200, rf)
        self.assertIn("tools=['beta']", json.loads(rf)["output"][-1]["content"][0]["text"])

        c2, r2 = self.call(
            "POST",
            "/v1/responses",
            {"input": "call_two_tools", "tools": tools, "max_tool_calls": 1},
            key=self.KEY,
        )
        self.assertEqual(c2, 200, r2)
        fn_items = [it for it in json.loads(r2)["output"] if it["type"] == "function_call"]
        self.assertEqual(len(fn_items), 1)

        c3, r3 = self.call(
            "POST",
            "/v1/responses",
            {
                "input": "json check",
                "text": {
                    "verbosity": "medium",
                    "format": {
                        "type": "json_schema",
                        "name": "audit_result",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"verdict": {"type": "string"}, "prior_thoughts": {"type": "integer"}},
                            "required": ["verdict", "prior_thoughts"],
                        },
                    },
                },
            },
            key=self.KEY,
        )
        self.assertEqual(c3, 200, r3)
        j3 = json.loads(r3)
        self.assertEqual(j3["text"]["format"]["name"], "audit_result")
        self.assertEqual(json.loads(j3["output"][-1]["content"][0]["text"])["verdict"], "pass")

    def test_conversations_crud_stateful_chaining_item_reference_and_compact(self):
        cc, rc = self.call(
            "POST",
            "/v1/conversations",
            {"metadata": {"project": "qwen4"}, "items": [{"role": "user", "content": "seed turn"}]},
            key=self.KEY,
        )
        self.assertEqual(cc, 200, rc)
        conv_id = json.loads(rc)["id"]
        self.assertTrue(conv_id.startswith("conv_"))

        cr1, rr1 = self.call(
            "POST",
            "/v1/responses",
            {"conversation": conv_id, "input": "second turn"},
            key=self.KEY,
        )
        self.assertEqual(cr1, 200, rr1)
        resp1 = json.loads(rr1)
        self.assertEqual(resp1["conversation"], {"id": conv_id})
        self.assertIn("msgs=2", resp1["output"][-1]["content"][0]["text"])

        ci, ri = self.call("GET", f"/v1/conversations/{conv_id}/items?order=asc", key=self.KEY)
        self.assertEqual(ci, 200, ri)
        items_list = json.loads(ri)["data"]
        self.assertGreaterEqual(len(items_list), 3)
        first_item_id = items_list[0]["id"]

        cref, rref = self.call(
            "POST",
            "/v1/responses",
            {"conversation": conv_id, "input": [{"type": "item_reference", "id": first_item_id}]},
            key=self.KEY,
        )
        self.assertEqual(cref, 200, rref)

        ccomp, rcomp = self.call(
            "POST",
            "/v1/responses/compact",
            {
                "input": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "old thought"}]},
                    {"role": "user", "content": "q1"},
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "latest thought"}]},
                    {"role": "user", "content": "q2"},
                ]
            },
            key=self.KEY,
        )
        self.assertEqual(ccomp, 200, rcomp)
        comp_out = json.loads(rcomp)["output"]
        reasoning_kept = [x for x in comp_out if x.get("type") == "reasoning"]
        self.assertEqual(len(reasoning_kept), 1)

        ctok, rtok = self.call("POST", "/v1/responses/input_tokens", {"input": "count me"}, key=self.KEY)
        self.assertEqual(ctok, 200, rtok)
        self.assertGreater(json.loads(rtok)["input_tokens"], 0)

        cdel, rdel = self.call("DELETE", f"/v1/conversations/{conv_id}", key=self.KEY)
        self.assertEqual(cdel, 200)
        self.assertTrue(json.loads(rdel)["deleted"])

    def test_background_streaming_resume_and_legacy_service_signature(self):
        cb, sseb = self.call(
            "POST",
            "/v1/responses",
            {"input": "slow_background", "background": True, "stream": True},
            key=self.KEY,
        )
        self.assertEqual(cb, 200, sseb)
        bg_events = [
            json.loads(ln[6:])
            for blk in sseb.strip().split("\n\n")
            for ln in blk.splitlines()
            if ln.startswith("data: ")
        ]
        self.assertEqual(bg_events[0]["type"], "response.queued")
        self.assertEqual(bg_events[-1]["type"], "response.completed")
        resp_id = bg_events[0]["response"]["id"]

        c_res, sse_res = self.call(
            "GET", f"/v1/responses/{resp_id}?stream=true&starting_after=0", key=self.KEY
        )
        self.assertEqual(c_res, 200, sse_res)
        resumed = [
            json.loads(ln[6:])
            for blk in sse_res.strip().split("\n\n")
            for ln in blk.splitlines()
            if ln.startswith("data: ")
        ]
        self.assertTrue(all(ev["sequence_number"] > 0 for ev in resumed))

        legacy_srv = serve.Service(0, FullCapabilityFixture())
        legacy_srv.server_close()


if __name__ == "__main__":
    unittest.main()
