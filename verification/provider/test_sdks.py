from __future__ import annotations

import json
import time

import anthropic
import httpx
import openai
import pytest
from google import genai
from google.genai import types

SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["code", "count"],
    "additionalProperties": False,
}
CALL = "<tool_call>\n<function=lookup>\n<parameter=code>\n123\n</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
EXPECTED = {"code": "123", "count": 2}


def client(url, key):
    return openai.OpenAI(base_url=url + "/v1", api_key=key, max_retries=0, timeout=10)


def test_chat(service):
    engine, model, urls, key, _ = service
    with client(urls["openai"], key) as api:
        assert api.models.list().data[0].id == model.id
        args = {
            "model": model.id,
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "none",
        }
        result = api.chat.completions.create(**args)
        assert result.choices[0].message.content == engine.output
        chunks = list(
            api.chat.completions.create(**args, stream=True, stream_options={"include_usage": True})
        )
        assert chunks[-1].choices == []
        assert chunks[-1].usage.total_tokens == result.usage.total_tokens
        assert "".join(c.choices[0].delta.content or "" for c in chunks[:-1]) == engine.output
        engine.output = CALL
        tool = {"type": "function", "function": {"name": "lookup", "parameters": SCHEMA}}
        response = api.chat.completions.create(**args, tools=[tool], tool_choice="required")
        assert response.choices[0].finish_reason == "tool_calls"
        action = response.choices[0].message.tool_calls[0]
        assert json.loads(action.function.arguments) == EXPECTED
        chunks = list(api.chat.completions.create(**args, tools=[tool], stream=True))
        text = "".join(
            t.function.arguments or "" for c in chunks for t in c.choices[0].delta.tool_calls or []
        )
        assert json.loads(text) == EXPECTED
        engine.output = '{"code":"2","count":2}'
        response = api.chat.completions.create(
            **args,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
            },
        )
        assert json.loads(response.choices[0].message.content) == {"code": "2", "count": 2}


def test_responses(service):
    engine, model, urls, key, second = service
    with client(urls["openai"], key) as api:
        args = {"model": model.id, "input": "first", "reasoning": {"effort": "none"}}
        response = api.responses.create(**args)
        assert response.output_text == engine.output
        assert api.responses.retrieve(response.id).output_text == engine.output
        assert api.responses.input_items.list(response.id).data[0].role == "user"
        with client(urls["openai"], second) as other, pytest.raises(openai.NotFoundError):
            other.responses.retrieve(response.id)
        engine.output = "continued"
        events = list(
            api.responses.create(
                **{**args, "input": "next"}, previous_response_id=response.id, stream=True
            )
        )
        assert [x.type for x in events[:2]] == ["response.created", "response.in_progress"]
        assert events[-1].type == "response.completed"
        assert events[-1].response.output_text == engine.output
        decoded = model.codec.decode(engine.last.ids)
        assert "first" in decoded and "你好" in decoded and "next" in decoded
        api.responses.delete(response.id)
        with pytest.raises(openai.NotFoundError):
            api.responses.retrieve(response.id)
        engine.output = CALL
        response = api.responses.create(
            **args, tools=[{"type": "function", "name": "lookup", "parameters": SCHEMA}]
        )
        assert response.output[0].type == "function_call"
        assert json.loads(response.output[0].arguments) == EXPECTED
        engine.output = "done"
        result = api.responses.create(
            model=model.id,
            previous_response_id=response.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": response.output[0].call_id,
                    "output": "ok",
                }
            ],
            reasoning={"effort": "none"},
        )
        assert result.output_text == "done"
        assert "lookup" in model.codec.decode(engine.last.ids)


def test_conversations(service):
    engine, model, urls, key, _ = service
    with client(urls["openai"], key) as api:
        conv = api.conversations.create(items=[{"role": "user", "content": "remember me"}])
        assert api.conversations.retrieve(conv.id).id == conv.id
        api.responses.create(
            model=model.id, input="now", conversation=conv.id, reasoning={"effort": "none"}
        )
        assert len(api.conversations.items.list(conv.id).data) == 3
        assert "remember me" in model.codec.decode(engine.last.ids)
        assert api.conversations.delete(conv.id).deleted


def test_messages(service):
    engine, model, urls, key, _ = service
    with anthropic.Anthropic(
        base_url=urls["anthropic"], api_key=key, max_retries=0, timeout=10
    ) as api:
        assert api.models.list().data[0].id == model.id
        args = {
            "model": model.id,
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "disabled"},
        }
        count = api.messages.count_tokens(**args)
        result = api.messages.create(**args, max_tokens=100)
        assert result.usage.input_tokens == count.input_tokens == len(engine.last.ids)
        assert result.content[0].text == engine.output
        with api.messages.stream(**args, max_tokens=100) as stream:
            assert "".join(stream.text_stream) == engine.output
            assert stream.get_final_message().stop_reason == "end_turn"
        engine.output = CALL
        tools = [{"name": "lookup", "description": "find", "input_schema": SCHEMA}]
        with api.messages.stream(**args, max_tokens=100, tools=tools) as stream:
            message = stream.get_final_message()
            assert message.stop_reason == "tool_use"
            assert message.content[0].input == EXPECTED
        engine.output = "tool result"
        result = api.messages.create(
            **{
                **args,
                "messages": [
                    *args["messages"],
                    {"role": "assistant", "content": message.content},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": message.content[0].id,
                                "content": "found it",
                            }
                        ],
                    },
                ],
            },
            tools=tools,
            max_tokens=100,
        )
        assert result.content[0].text == "tool result"
        assert "found it" in model.codec.decode(engine.last.ids)


def google(url, key):
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(base_url=url, api_version="v1beta", timeout=10000),
    )


def test_generate_content(service):
    engine, model, urls, key, _ = service
    with google(urls["gemini"], key) as api:
        assert api.models.get(model=model.id).name == "models/" + model.id
        assert api.models.count_tokens(model=model.id, contents="hi").total_tokens > 0
        args = {
            "model": model.id,
            "contents": "hi",
            "config": {"thinking_config": {"thinking_budget": 0}},
        }
        reply = api.models.generate_content(**args)
        assert reply.text == engine.output
        stream = list(api.models.generate_content_stream(**args))
        assert "".join(chunk.text or "" for chunk in stream) == engine.output
        assert stream[-1].usage_metadata.total_token_count == reply.usage_metadata.total_token_count
        engine.output = CALL
        config = types.GenerateContentConfig(
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(name="lookup", parameters_json_schema=SCHEMA)
                    ]
                )
            ],
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        reply = api.models.generate_content(model=model.id, contents="lookup", config=config)
        assert reply.function_calls[0].args == EXPECTED


def test_interactions(service):
    engine, model, urls, key, _ = service
    with google(urls["gemini"], key) as api:
        engine.output = "ok</think>result"
        first = api.interactions.create(model=model.id, input="hi")
        assert first.output_text == "result"
        assert api.interactions.get(id=first.id).status == "completed"
        stream = list(
            api.interactions.create(
                model=model.id, input="continue", stream=True, previous_interaction_id=first.id
            )
        )
        assert stream[0].event_type == "interaction.created"
        assert stream[-1].event_type == "interaction.completed"
        assert any(e.event_type == "step.delta" for e in stream)
        assert "result" in model.codec.decode(engine.last.ids)


def test_failures_cancel(service):
    engine, model, urls, key, _ = service
    before = engine.total
    with client(urls["openai"], key) as api:
        with pytest.raises(openai.BadRequestError):
            api.chat.completions.create(
                model=model.id, messages=[{"role": "user", "content": "x"}], max_tokens=65536
            )
        assert engine.total == before
        engine.output = "abc stop now"
        row = api.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "x"}],
            reasoning_effort="none",
            stop=[" stop"],
        )
        assert row.choices[0].message.content == "abc"
        engine.output = "unfinished " * 1000
        engine.delay = 0.01
        response = api.responses.create(
            model=model.id, input="long", background=True, reasoning={"effort": "none"}
        )
        assert api.responses.cancel(response.id).status == "cancelled"
        end = time.monotonic() + 2
        while time.monotonic() < end and api.responses.retrieve(response.id).status != "cancelled":
            time.sleep(0.02)
        assert api.responses.retrieve(response.id).status == "cancelled"
    assert httpx.get(urls["openai"] + "/v1/models", trust_env=False).status_code == 401
