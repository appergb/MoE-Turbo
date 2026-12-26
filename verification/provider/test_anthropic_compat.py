"""Comprehensive Anthropic SDK interoperability tests: Messages, Streaming, Parse, Tools, Caching."""

from __future__ import annotations

import base64
import io
import time

import anthropic
import httpx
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
    "<tool_call>\n<function=lookup>\n<parameter=code>\n042\n</parameter>\n"
    "<parameter=count>\n4\n</parameter>\n</function>\n</tool_call>"
)
CALL_FETCH = (
    "<tool_call>\n<function=fetch>\n<parameter=url>\nlocal://a\n</parameter>\n"
    "</function>\n</tool_call>"
)
TOOL_LOOKUP = {"name": "lookup", "description": "Look up code", "input_schema": SCHEMA}
TOOL_FETCH = {
    "name": "fetch",
    "description": "Fetch doc",
    "input_schema": {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
        "additionalProperties": False,
    },
}


class StructuredResult(BaseModel):
    code: str
    count: int


def make_client(url: str, key: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(base_url=url, api_key=key, max_retries=0, timeout=10)


def tiny_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 120, 220)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_anthropic_models_parse_structured_and_stop_sequences(service):
    engine, model, urls, key, _ = service
    with make_client(urls["anthropic"], key) as api:
        info = api.models.retrieve(model.id)
        assert info.id == model.id
        assert info.max_input_tokens == model.capacity
        with pytest.raises(anthropic.NotFoundError):
            api.models.retrieve("nonexistent-model")

        # Structured output via messages.parse() (fixes missing json_schema name bug!).
        engine.output = '{"code":"A1","count":9}'
        parsed = api.messages.parse(
            model=model.id,
            max_tokens=128,
            messages=[{"role": "user", "content": "Give JSON"}],
            thinking={"type": "disabled"},
            output_format=StructuredResult,
        )
        assert parsed.parsed_output == StructuredResult(code="A1", count=9)

        # Structured output streaming via messages.stream(..., output_format=...)
        with api.messages.stream(
            model=model.id,
            max_tokens=128,
            messages=[{"role": "user", "content": "Give JSON"}],
            thinking={"type": "disabled"},
            output_format=StructuredResult,
        ) as stream:
            final = stream.get_final_message()
            assert final.parsed_output == StructuredResult(code="A1", count=9)

        # Stop sequence returns stop_reason == "stop_sequence" and stop_sequence == matched string.
        engine.output = "hello STOP trailing"
        stopped = api.messages.create(
            model=model.id,
            max_tokens=128,
            messages=[{"role": "user", "content": "Stop test"}],
            thinking={"type": "disabled"},
            stop_sequences=[" STOP"],
        )
        assert stopped.content[0].text == "hello"
        assert stopped.stop_reason == "stop_sequence"
        assert stopped.stop_sequence == " STOP"

        # max_tokens truncation sets stop_reason == "max_tokens".
        engine.output = "one two three four five six seven eight nine ten"
        truncated = api.messages.create(
            model=model.id,
            max_tokens=2,
            messages=[{"role": "user", "content": "Cut short"}],
            thinking={"type": "disabled"},
        )
        assert truncated.stop_reason == "max_tokens"


def test_anthropic_thinking_budget_adaptive_and_prefix_reuse(service):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    with make_client(urls["anthropic"], key) as api:
        # thinking.type=enabled with budget_tokens maps to Qwen4 effort (low for <2048).
        engine.output = "internal chain</think>final answer"
        res = api.messages.create(
            model=model.id,
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": "System instructions.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": "First question"}],
            thinking={"type": "enabled", "budget_tokens": 1024},
        )
        assert "Reasoning effort is set to low." in model.codec.decode(engine.last.ids)
        assert [b.type for b in res.content] == ["thinking", "text"]
        assert res.content[0].thinking == "internal chain"
        assert res.content[1].text == "final answer"
        first_ids = list(engine.last.ids)

        # Turn 2 replays assistant thinking + text blocks -> exact KV prefix reuse + usage accounting!
        engine.output = "next chain</think>second answer"
        with api.messages.stream(
            model=model.id,
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": "System instructions.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": res.content},
                {"role": "user", "content": "Follow up"},
            ],
            thinking={"type": "enabled", "budget_tokens": 1024},
        ) as stream:
            turn2 = stream.get_final_message()
        assert turn2.content[0].type == "thinking"
        assert turn2.content[1].text == "second answer"
        assert engine.last.ids[: len(first_ids)] == first_ids
        assert turn2.usage.cache_read_input_tokens >= len(first_ids)
        assert turn2.usage.cache_creation_input_tokens == 0
        assert (
            turn2.usage.input_tokens + turn2.usage.cache_read_input_tokens == len(engine.last.ids)
        )

        # Adaptive thinking with output_config.effort = "max" maps to xhigh.
        engine.output = "deep</think>max answer"
        res_max = api.messages.create(
            model=model.id,
            max_tokens=256,
            messages=[{"role": "user", "content": "Hard problem"}],
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
        )
        assert "Reasoning effort is set to xhigh." in model.codec.decode(engine.last.ids)
        assert res_max.content[1].text == "max answer"

        # budget_tokens >= max_tokens rejected cleanly with 400.
        with pytest.raises(anthropic.BadRequestError):
            api.messages.create(
                model=model.id,
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
                thinking={"type": "enabled", "budget_tokens": 1024},
            )

        with pytest.raises(anthropic.BadRequestError):
            api.messages.create(
                model=model.id,
                max_tokens=2048,
                messages=[
                    {"role": "user", "content": "redacted history"},
                    {
                        "role": "assistant",
                        "content": [{"type": "redacted_thinking", "data": "opaque"}],
                    },
                ],
                thinking={"type": "enabled", "budget_tokens": 1024},
            )

        for budget in (1, 1023):
            with pytest.raises(anthropic.BadRequestError):
                api.messages.create(
                    model=model.id,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": "too small"}],
                    thinking={"type": "enabled", "budget_tokens": budget},
                )

        with pytest.raises(anthropic.BadRequestError):
            api.messages.create(
                model=model.id,
                max_tokens=2048,
                messages=[
                    {"role": "user", "content": "signed history"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "opaque",
                                "signature": "opaque-signature",
                            }
                        ],
                    },
                ],
                thinking={"type": "enabled", "budget_tokens": 1024},
            )


def test_anthropic_multiturn_tools_parallel_images_and_errors(service):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    with make_client(urls["anthropic"], key) as api:
        # Parallel tool_use + reversed tool_result order + reversed tool declarations -> stable prefix.
        engine.output = CALL_LOOKUP + CALL_FETCH
        first = api.messages.create(
            model=model.id,
            max_tokens=256,
            messages=[{"role": "user", "content": "Call both"}],
            tools=[TOOL_LOOKUP, TOOL_FETCH],
            tool_choice={"type": "any"},
            thinking={"type": "disabled"},
        )
        assert first.stop_reason == "tool_use"
        assert [b.name for b in first.content] == ["lookup", "fetch"]
        first_ids = list(engine.last.ids)

        # Turn 2: reversed tools + reversed tool_results including image block in tool_result!
        engine.output = "all handled"
        second = api.messages.create(
            model=model.id,
            max_tokens=256,
            messages=[
                {"role": "user", "content": "Call both"},
                {"role": "assistant", "content": first.content},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": first.content[1].id,
                            "content": [
                                {"type": "text", "text": "FETCH_RES"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": tiny_png_b64(),
                                    },
                                },
                            ],
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": first.content[0].id,
                            "content": "LOOKUP_RES",
                            "is_error": True,
                        },
                    ],
                },
            ],
            tools=[TOOL_FETCH, TOOL_LOOKUP],
            thinking={"type": "disabled"},
        )
        assert second.content[0].text == "all handled"
        assert engine.last.ids[: engine.last.prefix] == first_ids[: engine.last.prefix]
        decoded = model.codec.decode(engine.last.ids)
        assert decoded.index("LOOKUP_RES") < decoded.index("FETCH_RES")
        assert len(engine.last.image_keys) == 1

        # count_tokens matches actual prompt tokens with system + tools + thinking.
        counted = api.messages.count_tokens(
            model=model.id,
            system="You are helpful.",
            messages=[{"role": "user", "content": "Count me"}],
            tools=[TOOL_LOOKUP],
            thinking={"type": "disabled"},
        )
        engine.output = "counted"
        actual = api.messages.create(
            model=model.id,
            max_tokens=64,
            system="You are helpful.",
            messages=[{"role": "user", "content": "Count me"}],
            tools=[TOOL_LOOKUP],
            thinking={"type": "disabled"},
        )
        assert counted.input_tokens == len(engine.last.ids)
        assert (
            actual.usage.input_tokens + actual.usage.cache_read_input_tokens
            == counted.input_tokens
        )

        # disable_parallel_tool_use rejects 2 calls with 502.
        engine.output = CALL_LOOKUP + CALL_FETCH
        with pytest.raises(anthropic.InternalServerError):
            api.messages.create(
                model=model.id,
                max_tokens=256,
                messages=[{"role": "user", "content": "One only"}],
                tools=[TOOL_LOOKUP, TOOL_FETCH],
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                thinking={"type": "disabled"},
            )

        # Hosted Anthropic tools (e.g. web_search) rejected with 400 (no silent fabrication!).
        with pytest.raises(anthropic.BadRequestError):
            api.messages.create(
                model=model.id,
                max_tokens=64,
                messages=[{"role": "user", "content": "search"}],
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
            )

        # Missing anthropic-version header rejected with 400.
        raw = httpx.post(
            urls["anthropic"] + "/v1/messages",
            headers={"x-api-key": key},
            json={
                "model": model.id,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            },
            trust_env=False,
        )
        assert raw.status_code == 400
        assert raw.json()["type"] == "error"


def test_anthropic_midstream_error_and_disconnect_cancel(service):
    engine, model, urls, key, _ = service
    with make_client(urls["anthropic"], key) as api:
        # Mid-stream failure emits event: error -> Anthropic SDK raises APIStatusError.
        engine.output = "alpha beta gamma delta"
        engine.fail_after = 2
        with (
            pytest.raises(anthropic.APIStatusError),
            api.messages.stream(
                model=model.id,
                max_tokens=64,
                messages=[{"role": "user", "content": "fail"}],
                thinking={"type": "disabled"},
            ) as stream,
        ):
            list(stream.text_stream)
        engine.fail_after = None

        # Early close cancels engine promptly.
        engine.output = "token " * 400
        engine.delay = 0.02
        before_stopped = engine.stopped
        with api.messages.stream(
            model=model.id,
            max_tokens=256,
            messages=[{"role": "user", "content": "slow"}],
            thinking={"type": "disabled"},
        ) as stream:
            first_text = next(iter(stream.text_stream))
            assert first_text
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and engine.stopped == before_stopped:
            time.sleep(0.02)
        assert engine.stopped > before_stopped


def test_anthropic_chunked_unicode_tool_args_and_forced_tool_errors(service):
    engine, model, urls, key, _ = service
    long_code = "007-中文🚀-\nline2-" + ("y" * 220)
    big_call = (
        f"<tool_call>\n<function=lookup>\n<parameter=code>\n{long_code}\n</parameter>\n"
        "<parameter=count>\n7\n</parameter>\n</function>\n</tool_call>"
    )
    with make_client(urls["anthropic"], key) as api:
        # >200-char Unicode/newline/leading-zero arguments streamed via partial input_json_delta.
        engine.output = big_call
        partial_chunks = []
        with api.messages.stream(
            model=model.id,
            max_tokens=256,
            messages=[{"role": "user", "content": "big tool"}],
            tools=[TOOL_LOOKUP],
            tool_choice={"type": "tool", "name": "lookup"},
            thinking={"type": "disabled"},
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta" and event.delta.type == "input_json_delta":
                    partial_chunks.append(event.delta.partial_json)
            final = stream.get_final_message()
        assert len(partial_chunks) >= 2
        assert final.content[0].input == {"code": long_code, "count": 7}

        # tool_choice=none suppresses tool calling; model literal text is not parsed as tool_use.
        engine.output = "plain text"
        no_tool = api.messages.create(
            model=model.id,
            max_tokens=64,
            messages=[{"role": "user", "content": "no tools"}],
            tools=[TOOL_LOOKUP],
            tool_choice={"type": "none"},
            thinking={"type": "disabled"},
        )
        assert no_tool.stop_reason == "end_turn"
        assert no_tool.content[0].text == "plain text"

        # Unsupported content block (document) rejected explicitly with 400.
        with pytest.raises(anthropic.BadRequestError):
            api.messages.create(
                model=model.id,
                max_tokens=64,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "JVBERi0=",
                                },
                            }
                        ],
                    }
                ],
            )

