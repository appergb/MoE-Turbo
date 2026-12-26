"""Comprehensive OpenAI SDK interoperability tests: Chat Completions, Responses, Conversations, WebSocket."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import time

import httpx
import openai
import pytest
from PIL import Image
from pydantic import BaseModel

SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["code", "count"],
    "additionalProperties": False,
}
CALL_LOOKUP = (
    "<tool_call>\n<function=lookup>\n<parameter=code>\n007\n</parameter>\n"
    "<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
)
CALL_FETCH = (
    "<tool_call>\n<function=fetch>\n<parameter=url>\nlocal://doc\n</parameter>\n"
    "</function>\n</tool_call>"
)
TOOL_LOOKUP = {
    "type": "function",
    "function": {"name": "lookup", "description": "Look up a code", "parameters": SCHEMA},
}
TOOL_FETCH = {
    "type": "function",
    "function": {
        "name": "fetch",
        "description": "Fetch a document",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
            "additionalProperties": False,
        },
    },
}
RESP_TOOL_LOOKUP = {
    "type": "function",
    "name": "lookup",
    "description": "Look up a code",
    "parameters": SCHEMA,
}
RESP_TOOL_FETCH = {
    "type": "function",
    "name": "fetch",
    "description": "Fetch a document",
    "parameters": {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
        "additionalProperties": False,
    },
}


class StructuredAnswer(BaseModel):
    code: str
    count: int


def make_client(url: str, key: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=url + "/v1", api_key=key, max_retries=0, timeout=10)


def tiny_png_data_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (220, 20, 40)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_chat_streaming_parse_reasoning_and_usage(service):
    engine, model, urls, key, _ = service
    with make_client(urls["openai"], key) as api:
        assert api.models.retrieve(model.id).id == model.id
        with pytest.raises(openai.NotFoundError):
            api.models.retrieve("missing-model")

        # Reasoning effort levels, reasoning tokens, cached tokens, and stream vs non-stream parity.
        engine.output = "step one think</think>final answer"
        engine.reuse = 7
        reply = api.chat.completions.create(
            model=model.id,
            messages=[
                {"role": "developer", "content": "Be exact."},
                {"role": "system", "content": "Follow rules."},
                {"role": "user", "content": "Solve"},
            ],
            reasoning_effort="minimal",
        )
        assert reply.choices[0].message.content == "final answer"
        assert reply.choices[0].message.refusal is None
        assert reply.usage.prompt_tokens_details.cached_tokens == 7
        assert reply.usage.completion_tokens_details.reasoning_tokens > 0
        # "minimal" maps to Qwen4 "low", NOT "off" (regression test for upstream effort_kwargs).
        decoded_prompt = model.codec.decode(engine.last.ids)
        assert "Reasoning effort is set to low." in decoded_prompt
        assert "Be exact.\n\nFollow rules." in decoded_prompt

        # Streaming with SDK .stream() helper and include_usage parity.
        with api.chat.completions.stream(
            model=model.id,
            messages=[{"role": "user", "content": "Solve"}],
            reasoning_effort="high",
            stream_options={"include_usage": True},
        ) as stream:
            final = stream.get_final_completion()
            assert final.choices[0].message.content == "final answer"
            assert final.usage.completion_tokens_details.reasoning_tokens > 0
            assert final.usage.prompt_tokens_details.cached_tokens == 7

        # Structured output via SDK .parse() with Pydantic model.
        engine.output = '{"code":"007","count":3}'
        parsed = api.chat.completions.parse(
            model=model.id,
            messages=[{"role": "user", "content": "Return JSON"}],
            reasoning_effort="none",
            response_format=StructuredAnswer,
        )
        assert parsed.choices[0].message.parsed == StructuredAnswer(code="007", count=3)

        # json_object format + max_completion_tokens explicit None falling back to max_tokens.
        engine.output = '{"ok": true}'
        obj = api.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "JSON"}],
            reasoning_effort="none",
            response_format={"type": "json_object"},
            max_tokens=32,
            extra_body={"max_completion_tokens": None},
        )
        assert json.loads(obj.choices[0].message.content) == {"ok": True}
        assert engine.last.limit == 32


def test_chat_multiturn_tools_parallel_order_and_prefix_reuse(service):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    with make_client(urls["openai"], key) as api:
        # Parallel calls + out-of-order tool results reordered to preserve Qwen4 positional match.
        engine.output = "plan</think>" + CALL_LOOKUP + CALL_FETCH
        first = api.chat.completions.create(
            model=model.id,
            messages=[
                {"role": "system", "content": "You have tools."},
                {"role": "user", "content": "Run both"},
            ],
            tools=[TOOL_LOOKUP, TOOL_FETCH],
        )
        assert first.choices[0].finish_reason == "tool_calls"
        calls = first.choices[0].message.tool_calls
        assert [c.function.name for c in calls] == ["lookup", "fetch"]
        assert json.loads(calls[0].function.arguments) == {"code": "007", "count": 2}
        first_ids = list(engine.last.ids)
        assert engine.last.prefix > 0

        # Turn 2: tools sent in reversed order + tool results sent in reversed order + reasoning preserved.
        engine.output = "done</think>combined result"
        assistant_msg = first.choices[0].message.model_dump(exclude_none=True)
        second = api.chat.completions.create(
            model=model.id,
            messages=[
                {"role": "system", "content": "You have tools."},
                {"role": "user", "content": "Run both"},
                assistant_msg,
                {"role": "tool", "tool_call_id": calls[1].id, "content": "DOC_CONTENT"},
                {"role": "tool", "tool_call_id": calls[0].id, "content": "CODE_CONTENT"},
            ],
            tools=[TOOL_FETCH, TOOL_LOOKUP],  # reversed order should stabilize for prefix reuse
        )
        assert second.choices[0].message.content == "combined result"
        second_ids = list(engine.last.ids)
        # System + tools + user turn prefix is bit-for-bit identical despite reversed tools list.
        assert second_ids[: engine.last.prefix] == first_ids[: engine.last.prefix]
        assert second.usage.prompt_tokens_details.cached_tokens >= engine.last.prefix
        # Tool results were reordered so lookup result precedes fetch result in rendered prompt.
        decoded = model.codec.decode(second_ids)
        assert decoded.index("CODE_CONTENT") < decoded.index("DOC_CONTENT")

        # allowed_tools tool_choice (OpenAI SDK 3.x) restricts callable subset.
        engine.output = CALL_LOOKUP
        restricted = api.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "Only lookup"}],
            tools=[TOOL_LOOKUP, TOOL_FETCH],
            tool_choice={
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                },
            },
            reasoning_effort="none",
        )
        assert restricted.choices[0].message.tool_calls[0].function.name == "lookup"

        # parallel_tool_calls=False rejects >1 tool calls with 502.
        engine.output = CALL_LOOKUP + CALL_FETCH
        with pytest.raises(openai.InternalServerError):
            api.chat.completions.create(
                model=model.id,
                messages=[{"role": "user", "content": "One only"}],
                tools=[TOOL_LOOKUP, TOOL_FETCH],
                parallel_tool_calls=False,
                reasoning_effort="none",
            )


def test_chat_media_errors_and_cancel(service):
    engine, model, urls, key, _ = service
    with make_client(urls["openai"], key) as api:
        # Image + video_url media parts reach projection.
        engine.output = "seen"
        reply = api.chat.completions.create(
            model=model.id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe"},
                        {"type": "image_url", "image_url": {"url": tiny_png_data_url()}},
                        {
                            "type": "video_url",
                            "video_url": {"url": "data:video/mp4;base64,AAAA"},
                        },
                    ],
                }
            ],
            reasoning_effort="none",
        )
        assert reply.choices[0].message.content == "seen"
        assert len(engine.last.image_keys) == 2

        # Unsupported params rejected explicitly with 400 (no silent ignore).
        for bad_kwargs in [
            {"logprobs": True},
            {"n": 2},
            {"modalities": ["text", "audio"]},
            {"web_search_options": {}},
            {"logit_bias": {"1": 1.0}},
        ]:
            with pytest.raises(openai.BadRequestError):
                api.chat.completions.create(
                    model=model.id,
                    messages=[{"role": "user", "content": "hi"}],
                    **bad_kwargs,
                )

        # Mid-stream failure: SDK raises APIError and server does NOT send [DONE].
        engine.output = "hello world token three four"
        engine.fail_after = 2
        with pytest.raises(openai.APIError):
            list(
                api.chat.completions.create(
                    model=model.id,
                    messages=[{"role": "user", "content": "fail mid"}],
                    reasoning_effort="none",
                    stream=True,
                )
            )
        # Raw wire check: error chunk present and no [DONE] sentinel after error.
        raw = httpx.post(
            urls["openai"] + "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model.id,
                "messages": [{"role": "user", "content": "fail mid"}],
                "reasoning_effort": "none",
                "stream": True,
            },
            trust_env=False,
        )
        assert raw.status_code == 200
        assert '"error"' in raw.text
        assert "[DONE]" not in raw.text
        engine.fail_after = None

        # Client closing stream early cancels engine promptly.
        engine.output = "word " * 400
        engine.delay = 0.02
        before_stopped = engine.stopped
        stream = api.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "slow"}],
            reasoning_effort="none",
            stream=True,
        )
        first_chunk = next(iter(stream))
        assert first_chunk.choices
        stream.close()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and engine.stopped == before_stopped:
            time.sleep(0.02)
        assert engine.stopped > before_stopped


def test_responses_stream_parse_encrypted_reasoning_and_prefix_reuse(service):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    with make_client(urls["openai"], key) as api:
        # input_tokens.count matches prompt tokens.
        counted = api.responses.input_tokens.count(
            model=model.id,
            instructions="Stay brief.",
            input="hello world",
            reasoning={"effort": "none"},
        )
        assert counted.object == "response.input_tokens"
        assert counted.input_tokens > 0

        # Stateless reasoning replay with include=["reasoning.encrypted_content"].
        engine.output = "deep thought</think>visible answer"
        first = api.responses.create(
            model=model.id,
            instructions="Stay brief.",
            input="Question 1",
            store=False,
            include=["reasoning.encrypted_content"],
            reasoning={"effort": "high"},
        )
        reasoning_items = [item for item in first.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1
        assert reasoning_items[0].encrypted_content
        assert reasoning_items[0].encrypted_content.startswith("strata.r1:")
        first_ids = list(engine.last.ids)

        # store=False must NOT be retrievable or continuable by ID.
        with pytest.raises(openai.NotFoundError):
            api.responses.retrieve(first.id)

        # Replay encrypted_content statelessly on Turn 2 -> exact prefix reuse!
        engine.output = "next thought</think>answer 2"
        second = api.responses.create(
            model=model.id,
            instructions="Stay brief.",
            input=[
                {"role": "user", "content": "Question 1"},
                {
                    "id": reasoning_items[0].id,
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": reasoning_items[0].encrypted_content,
                },
                {"role": "assistant", "content": "visible answer"},
                {"role": "user", "content": "Question 2"},
            ],
            store=False,
            reasoning={"effort": "high"},
        )
        assert second.output_text == "answer 2"
        assert engine.last.ids[: len(first_ids)] == first_ids
        assert second.usage.input_tokens_details.cached_tokens >= len(first_ids)
        assert "deep thought" in model.codec.decode(engine.last.ids)

        # SDK responses.parse() + responses.stream() with Pydantic text_format.
        engine.output = '{"code":"Z9","count":5}'
        parsed = api.responses.parse(
            model=model.id,
            input="structured",
            reasoning={"effort": "none"},
            text_format=StructuredAnswer,
        )
        assert parsed.output_parsed == StructuredAnswer(code="Z9", count=5)

        with api.responses.stream(
            model=model.id,
            input="structured stream",
            reasoning={"effort": "none"},
            text_format=StructuredAnswer,
        ) as stream:
            final = stream.get_final_response()
            assert final.output_parsed == StructuredAnswer(code="Z9", count=5)

        # Responses allowed_tools + tool order stabilization + mid-stream response.failed.
        engine.output = CALL_LOOKUP
        forced = api.responses.create(
            model=model.id,
            input="use lookup",
            tools=[RESP_TOOL_LOOKUP, RESP_TOOL_FETCH],
            tool_choice={
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "lookup"}],
            },
            reasoning={"effort": "none"},
        )
        assert forced.output[0].type == "function_call"
        assert forced.output[0].name == "lookup"

        # Mid-stream failure emits response.failed with valid monotonic sequence_number & error object.
        engine.output = "not json at all"
        events = list(
            api.responses.create(
                model=model.id,
                input="bad json",
                reasoning={"effort": "none"},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "ans",
                        "schema": SCHEMA,
                        "strict": True,
                    }
                },
                stream=True,
            )
        )
        assert events[-1].type == "response.failed"
        assert events[-1].response.status == "failed"
        assert events[-1].response.error is not None
        seqs = [e.sequence_number for e in events]
        assert seqs == list(range(len(seqs)))
        retrieved = api.responses.retrieve(events[-1].response.id)
        assert retrieved.status == "failed"
        assert retrieved.error is not None


def test_responses_background_stream_disconnect_and_websocket(service):
    engine, model, urls, key, _ = service
    with make_client(urls["openai"], key) as api:
        # background=True + stream=True: client disconnecting MUST NOT cancel the background job.
        engine.output = "alpha beta gamma delta epsilon"
        engine.delay = 0.03
        raw_stream = api.responses.create(
            model=model.id,
            input="bg stream",
            background=True,
            stream=True,
            reasoning={"effort": "none"},
        )
        first_event = next(iter(raw_stream))
        assert first_event.type == "response.created"
        rid = first_event.response.id
        raw_stream.close()  # disconnect client early!

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            cur = api.responses.retrieve(rid)
            if cur.status == "completed":
                break
            time.sleep(0.03)
        assert cur.status == "completed"
        assert cur.output_text == engine.output

        # Cancelling an already-completed response returns 409 ConflictError.
        with pytest.raises(openai.ConflictError):
            api.responses.cancel(rid)

        # Deleting an active background response before cancelling returns 409.
        engine.output = "long " * 300
        engine.delay = 0.02
        bg = api.responses.create(
            model=model.id,
            input="keep busy",
            background=True,
            reasoning={"effort": "none"},
        )
        with pytest.raises(openai.ConflictError):
            api.responses.delete(bg.id)
        assert api.responses.cancel(bg.id).status == "cancelled"
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and api.responses.retrieve(bg.id).status != "cancelled":
            time.sleep(0.02)
        api.responses.delete(bg.id)
        with pytest.raises(openai.NotFoundError):
            api.responses.retrieve(bg.id)

        # Official OpenAI SDK WebSocket mode: warmup, multi-turn chaining, store=False branching, cancel.
        engine.delay = 0
        with api.responses.connect() as conn:
            # 1) generate=False warmup
            conn.send(
                {
                    "type": "response.create",
                    "model": model.id,
                    "input": "Remember alpha=99",
                    "store": False,
                    "generate": False,
                    "reasoning": {"effort": "none"},
                }
            )
            warmup_events = []
            while True:
                ev = conn.recv()
                assert ev.type != "error", ev
                warmup_events.append(ev)
                if ev.type == "response.completed":
                    break
            warmup_id = warmup_events[-1].response.id
            assert warmup_events[-1].response.output == []

            # 2) Turn 1 chaining off warmup_id
            engine.output = "got 99"
            conn.send(
                {
                    "type": "response.create",
                    "model": model.id,
                    "previous_response_id": warmup_id,
                    "input": "Confirm",
                    "store": False,
                    "reasoning": {"effort": "none"},
                }
            )
            turn1_events = []
            while True:
                ev = conn.recv()
                assert ev.type != "error", ev
                turn1_events.append(ev)
                if ev.type == "response.completed":
                    break
            turn1_id = turn1_events[-1].response.id
            assert turn1_events[-1].response.output_text == "got 99"
            assert "alpha=99" in model.codec.decode(engine.last.ids)

            # 3) Branching directly from warmup_id (tests multi-entry WS history OrderedDict!)
            engine.output = "branched"
            conn.send(
                {
                    "type": "response.create",
                    "model": model.id,
                    "previous_response_id": warmup_id,
                    "input": "Branch question",
                    "store": False,
                    "reasoning": {"effort": "none"},
                }
            )
            branch_events = []
            while True:
                ev = conn.recv()
                assert ev.type != "error", ev
                branch_events.append(ev)
                if ev.type == "response.completed":
                    break
            assert branch_events[-1].response.output_text == "branched"
            decoded_branch = model.codec.decode(engine.last.ids)
            assert "alpha=99" in decoded_branch
            assert "got 99" not in decoded_branch
            assert turn1_id != branch_events[-1].response.id


def test_conversations_crud_and_pagination(service):
    _engine, _model, urls, key, second = service
    with make_client(urls["openai"], key) as api:
        conv = api.conversations.create(
            metadata={"env": "local"},
            items=[
                {"role": "user", "content": "item-1"},
                {"role": "user", "content": "item-2"},
            ],
        )
        assert conv.metadata == {"env": "local"}
        updated = api.conversations.update(conv.id, metadata={"env": "updated"})
        assert updated.metadata == {"env": "updated"}

        added = api.conversations.items.create(
            conv.id, items=[{"role": "user", "content": "item-3"}]
        )
        assert len(added.data) == 1
        item3_id = added.data[0].id
        fetched = api.conversations.items.retrieve(item3_id, conversation_id=conv.id)
        assert fetched.id == item3_id

        # Pagination asc with limit + after cursor.
        page1 = api.conversations.items.list(conv.id, order="asc", limit=2)
        assert len(page1.data) == 2 and page1.has_more is True
        page2 = api.conversations.items.list(
            conv.id, order="asc", limit=2, after=page1.last_id
        )
        assert len(page2.data) == 1 and page2.has_more is False
        assert page2.data[0].id == item3_id

        # Account isolation on conversation.
        with make_client(urls["openai"], second) as other, pytest.raises(openai.NotFoundError):
            other.conversations.retrieve(conv.id)

        api.conversations.items.delete(item3_id, conversation_id=conv.id)
        assert len(api.conversations.items.list(conv.id).data) == 2
        assert api.conversations.delete(conv.id).deleted


def test_openai_large_unicode_tool_chunks_preserve_thinking_and_ws_cancel(service):
    engine, model, urls, key, _ = service
    long_code = "007-中文🚀-\nline2-" + ("x" * 220)
    big_call = (
        f"<tool_call>\n<function=lookup>\n<parameter=code>\n{long_code}\n</parameter>\n"
        "<parameter=count>\n12\n</parameter>\n</function>\n</tool_call>"
    )
    with make_client(urls["openai"], key) as api:
        # 1) >200-char Unicode/newline/leading-zero arguments streamed across 128-char chunks in Chat + Responses.
        engine.output = big_call
        chat_chunks = list(
            api.chat.completions.create(
                model=model.id,
                messages=[{"role": "user", "content": "big args"}],
                tools=[TOOL_LOOKUP],
                reasoning_effort="none",
                stream=True,
            )
        )
        arg_parts = [
            tc.function.arguments
            for c in chat_chunks
            for tc in (c.choices[0].delta.tool_calls or [])
            if tc.function and tc.function.arguments
        ]
        assert len(arg_parts) >= 2
        assert json.loads("".join(arg_parts)) == {"code": long_code, "count": 12}

        resp_events = list(
            api.responses.create(
                model=model.id,
                input="big args",
                tools=[RESP_TOOL_LOOKUP],
                reasoning={"effort": "none"},
                stream=True,
            )
        )
        delta_parts = [
            e.delta for e in resp_events if e.type == "response.function_call_arguments.delta"
        ]
        assert len(delta_parts) >= 2
        assert json.loads("".join(delta_parts)) == {"code": long_code, "count": 12}

        # 2) Forced tool not produced -> 502 error boundary.
        engine.output = "I refuse to call a tool"
        with pytest.raises(openai.InternalServerError):
            api.chat.completions.create(
                model=model.id,
                messages=[{"role": "user", "content": "call it"}],
                tools=[TOOL_LOOKUP],
                tool_choice={"type": "function", "function": {"name": "lookup"}},
                reasoning_effort="none",
            )

        # 3) preserve_thinking=False strips older turn reasoning; True keeps it.
        engine.output = "ok"
        history_msgs = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "reasoning_content": "OLD_SECRET_THOUGHT", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        api.chat.completions.create(
            model=model.id,
            messages=history_msgs,
            extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
        )
        assert "OLD_SECRET_THOUGHT" in model.codec.decode(engine.last.ids)
        api.chat.completions.create(
            model=model.id,
            messages=history_msgs,
            extra_body={"chat_template_kwargs": {"preserve_thinking": False}},
        )
        assert "OLD_SECRET_THOUGHT" not in model.codec.decode(engine.last.ids)

        # 4) responses.stream() handles mid-stream response.failed cleanly without crashing SDK.
        engine.output = "not-json"
        with api.responses.stream(
            model=model.id,
            input="bad json stream",
            reasoning={"effort": "none"},
            text_format=StructuredAnswer,
        ) as rstream:
            seen = [e.type for e in rstream]
        assert "response.failed" in seen

        # 5) WebSocket malformed JSON recovery + active response.cancel.
        with api.responses.connect() as conn:
            conn.send_raw("not valid json {{{")
            err_ev = conn.recv()
            assert err_ev.type == "error"

            engine.output = "slow " * 300
            engine.delay = 0.02
            conn.send(
                {
                    "type": "response.create",
                    "model": model.id,
                    "input": "cancel over ws",
                    "store": False,
                    "reasoning": {"effort": "none"},
                }
            )
            ev0 = conn.recv()
            assert ev0.type == "response.created"
            conn.send_raw(json.dumps({"type": "response.cancel"}))
            terminal = None
            for _ in range(50):
                ev = conn.recv()
                if ev.type == "response.cancelled":
                    terminal = ev
                    break
            assert terminal is not None
            status = (
                terminal.response["status"]
                if isinstance(terminal.response, dict)
                else terminal.response.status
            )
            assert status == "cancelled"


def test_responses_background_stream_resume_tools_terminals_and_concurrency(service):
    engine, model, urls, key, second = service
    with make_client(urls["openai"], key) as api:
        # 1) Multi-hop disconnect + starting_after incremental resume on background stream=True.
        engine.output = "one two three four five six seven eight nine ten"
        engine.delay = 0.025
        initial_stream = api.responses.create(
            model=model.id,
            input="resume me",
            background=True,
            stream=True,
            reasoning={"effort": "none"},
        )
        hop1 = []
        for ev in initial_stream:
            hop1.append(ev)
            if ev.type == "response.output_text.delta":
                break
        initial_stream.close()
        rid = hop1[0].response.id
        assert hop1[0].type == "response.created"

        # Hop 2: resume from hop1's last sequence_number, read 2 events, disconnect again!
        hop2_stream = api.responses.retrieve(
            rid, stream=True, starting_after=hop1[-1].sequence_number
        )
        hop2 = []
        for ev in hop2_stream:
            hop2.append(ev)
            if len(hop2) == 2 or ev.type == "response.completed":
                break
        hop2_stream.close()

        # Hop 3: resume to completion!
        hop3 = list(
            api.responses.retrieve(rid, stream=True, starting_after=hop2[-1].sequence_number)
        )
        combined = hop1 + hop2 + hop3
        seqs = [e.sequence_number for e in combined]
        assert seqs == list(range(len(seqs)))
        assert combined[-1].type == "response.completed"
        reassembled = "".join(
            e.delta for e in combined if e.type == "response.output_text.delta"
        )
        assert reassembled == engine.output
        assert api.responses.retrieve(rid).output_text == engine.output

        # Post-terminal replay: full, partial, and at-end (empty clean stream).
        full_replay = list(api.responses.retrieve(rid, stream=True))
        assert [e.sequence_number for e in full_replay] == seqs
        assert full_replay[-1].type == "response.completed"
        end_replay = list(api.responses.retrieve(rid, stream=True, starting_after=seqs[-1]))
        assert end_replay == []

        # Invalid cursors & stream=False guard.
        with pytest.raises(openai.BadRequestError):
            api.responses.retrieve(rid, starting_after=0)
        with pytest.raises(openai.BadRequestError):
            api.responses.retrieve(rid, stream=True, starting_after=-1)
        with pytest.raises(openai.BadRequestError):
            api.responses.retrieve(rid, stream=True, starting_after=seqs[-1] + 5)

        # Auth & account isolation on GET stream.
        with make_client(urls["openai"], second) as other, pytest.raises(openai.NotFoundError):
            list(other.responses.retrieve(rid, stream=True))
        unauth = httpx.get(f"{urls['openai']}/v1/responses/{rid}?stream=true", trust_env=False)
        assert unauth.status_code == 401

        # Deletion removes both response and event stream (404 on subsequent GET stream).
        api.responses.delete(rid)
        with pytest.raises(openai.NotFoundError):
            list(api.responses.retrieve(rid, stream=True))

        # 2) Non-background & store=False hot paths do NOT retain resumable event streams.
        engine.delay = 0
        engine.output = "fast plain"
        plain = api.responses.create(
            model=model.id, input="plain", store=True, reasoning={"effort": "none"}
        )
        with pytest.raises(openai.BadRequestError):
            list(api.responses.retrieve(plain.id, stream=True))
        ephemeral = api.responses.create(
            model=model.id, input="no store", store=False, reasoning={"effort": "none"}
        )
        with pytest.raises(openai.NotFoundError):
            list(api.responses.retrieve(ephemeral.id, stream=True))

        # 3) background=True, stream=False -> GET ?stream=true + SDK responses.stream(response_id=...).
        engine.output = '{"code":"BG1","count":7}'
        engine.delay = 0.02
        bg_struct = api.responses.create(
            model=model.id,
            input="bg json",
            background=True,
            reasoning={"effort": "none"},
            text={
                "format": {
                    "type": "json_schema",
                    "name": "ans",
                    "schema": SCHEMA,
                    "strict": True,
                }
            },
        )
        with api.responses.stream(
            response_id=bg_struct.id, text_format=StructuredAnswer
        ) as resumed_struct:
            final_struct = resumed_struct.get_final_response()
            assert final_struct.output_parsed == StructuredAnswer(code="BG1", count=7)

        # 4) Tools in background stream: disconnect mid-chunked-arguments -> resume -> continue turn!
        long_code = "007-中文🚀-" + ("a" * 200)
        engine.output = (
            f"<tool_call>\n<function=lookup>\n<parameter=code>\n{long_code}\n</parameter>\n"
            "<parameter=count>\n4\n</parameter>\n</function>\n</tool_call>"
        )
        engine.delay = 0.015
        tool_stream = api.responses.create(
            model=model.id,
            input="call tool in bg",
            tools=[RESP_TOOL_LOOKUP],
            background=True,
            stream=True,
            reasoning={"effort": "none"},
        )
        part1 = []
        for ev in tool_stream:
            part1.append(ev)
            if ev.type == "response.function_call_arguments.delta":
                break
        tool_stream.close()
        tool_rid = part1[0].response.id
        part2 = list(
            api.responses.retrieve(
                tool_rid, stream=True, starting_after=part1[-1].sequence_number
            )
        )
        tool_all = part1 + part2
        assert [e.sequence_number for e in tool_all] == list(range(len(tool_all)))
        assert tool_all[-1].type == "response.completed"
        arg_deltas = [
            e.delta for e in tool_all if e.type == "response.function_call_arguments.delta"
        ]
        assert len(arg_deltas) >= 2
        assert json.loads("".join(arg_deltas)) == {"code": long_code, "count": 4}
        fc_item = tool_all[-1].response.output[0]
        assert fc_item.type == "function_call" and fc_item.name == "lookup"

        engine.delay = 0
        engine.output = "tool resumed ok"
        cont = api.responses.create(
            model=model.id,
            previous_response_id=tool_rid,
            input=[{"type": "function_call_output", "call_id": fc_item.call_id, "output": "ok"}],
            reasoning={"effort": "none"},
        )
        assert cont.output_text == "tool resumed ok"

        # 5) Terminal states: incomplete (max_output_tokens) and failed (mid-stream failure).
        engine.output = "word " * 40
        engine.delay = 0.01
        inc = api.responses.create(
            model=model.id,
            input="cut short",
            background=True,
            max_output_tokens=2,
            reasoning={"effort": "none"},
        )
        inc_events = list(api.responses.retrieve(inc.id, stream=True))
        assert inc_events[-1].type == "response.incomplete"
        assert inc_events[-1].response.status == "incomplete"
        assert inc_events[-1].response.incomplete_details.reason == "max_output_tokens"

        engine.output = "hello world token three four five"
        engine.fail_after = 2
        engine.delay = 0.01
        fail_bg = api.responses.create(
            model=model.id,
            input="will fail",
            background=True,
            reasoning={"effort": "none"},
        )
        fail_events = list(api.responses.retrieve(fail_bg.id, stream=True))
        assert fail_events[-1].type == "response.failed"
        assert fail_events[-1].response.status == "failed"
        assert fail_events[-1].response.error is not None
        engine.fail_after = None

        # 6) Live cancellation delivers response.cancelled to active GET stream & post-cancel replay.
        engine.output = "slow " * 200
        engine.delay = 0.02
        cancel_bg = api.responses.create(
            model=model.id,
            input="cancel live",
            background=True,
            reasoning={"effort": "none"},
        )

        def watch_until_terminal(resp_id: str):
            with make_client(urls["openai"], key) as sub_api:
                return list(sub_api.responses.retrieve(resp_id, stream=True))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            watcher = pool.submit(watch_until_terminal, cancel_bg.id)
            time.sleep(0.08)
            assert api.responses.cancel(cancel_bg.id).status == "cancelled"
            cancel_events = watcher.result(timeout=5)
        assert cancel_events[-1].type == "response.cancelled"
        assert [e.sequence_number for e in cancel_events] == list(range(len(cancel_events)))
        replay_cancel = list(
            api.responses.retrieve(cancel_bg.id, stream=True, starting_after=0)
        )
        assert replay_cancel[-1].type == "response.cancelled"

        # 7) Concurrent reconnects at different cursors while one subscriber disconnects early.
        engine.output = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        engine.delay = 0.025
        conc_bg = api.responses.create(
            model=model.id,
            input="concurrent",
            background=True,
            reasoning={"effort": "none"},
        )

        def sub_full(after):
            with make_client(urls["openai"], key) as sub_api:
                kwargs = {"stream": True}
                if after is not None:
                    kwargs["starting_after"] = after
                return list(sub_api.responses.retrieve(conc_bg.id, **kwargs))

        def sub_drop_early():
            with make_client(urls["openai"], key) as sub_api:
                s = sub_api.responses.retrieve(conc_bg.id, stream=True)
                first = next(iter(s))
                s.close()
                return first.type

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_all = pool.submit(sub_full, None)
            f_after0 = pool.submit(sub_full, 0)
            f_all2 = pool.submit(sub_full, None)
            f_drop = pool.submit(sub_drop_early)
            assert f_drop.result(timeout=5) == "response.created"
            ev_all = f_all.result(timeout=5)
            ev_after0 = f_after0.result(timeout=5)
            ev_all2 = f_all2.result(timeout=5)

        assert ev_all[-1].type == "response.completed"
        assert [e.sequence_number for e in ev_all] == [e.sequence_number for e in ev_all2]
        assert [e.sequence_number for e in ev_after0] == [e.sequence_number for e in ev_all[1:]]
        assert ev_after0[-1].response.output_text == engine.output

