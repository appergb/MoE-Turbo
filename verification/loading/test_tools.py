from __future__ import annotations

import json

import pytest

from moe_turbo import Action, InvalidAnswer, load

SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["code", "count"],
    "additionalProperties": False,
}
LOOKUP = {"name": "lookup", "description": "Find a record", "parameters": SCHEMA}
WRAPPED = {"type": "function", "function": LOOKUP}
OTHER = {
    "name": "other",
    "description": "Other tool",
    "parameters": {"type": "object", "properties": {}},
}
CALL = (
    "<tool_call>\n<function=lookup>\n<parameter=code>\n123\n</parameter>\n"
    "<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
)
EXPECTED = {"code": "123", "count": 2}


@pytest.mark.parametrize("tool", [LOOKUP, WRAPPED])
def test_tool_call_roundtrip(rig, tool):
    model = load()
    try:
        rig.engine.output = CALL
        reply = model.generate("Look up 123", tools=[tool], tool_choice="required", effort="off")
        assert reply.text == ""
        assert len(reply.tool_calls) == 1
        call = reply.tool_calls[0]
        assert isinstance(call, Action)
        assert call.name == "lookup"
        assert call.arguments == EXPECTED
        assert call.id.startswith("call_")
        request = rig.engine.last
        assert request.grammar is not None
        prompt = model.runtime.codec.decode(request.ids)
        assert "lookup" in prompt
        assert "Use a declared tool for this turn." in prompt
        message = reply.message()
        assert message["role"] == "assistant"
        assert message["content"] == ""
        assert message["tool_calls"][0]["id"] == call.id
        assert message["tool_calls"][0]["type"] == "function"
        assert message["tool_calls"][0]["function"]["name"] == "lookup"
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == EXPECTED
    finally:
        model.close()


def test_tool_choice_filters_and_disables(rig):
    model = load()
    try:
        rig.engine.output = "plain"
        reply = model.generate("hi", tools=[LOOKUP], tool_choice="none", effort="off")
        assert reply.text == "plain"
        assert rig.engine.last.grammar is None
        assert "Find a record" not in model.runtime.codec.decode(rig.engine.last.ids)

        rig.engine.output = CALL
        reply = model.generate(
            "Look up 123",
            tools=[LOOKUP, OTHER],
            tool_choice={"type": "function", "name": "lookup"},
            effort="off",
        )
        assert reply.tool_calls[0].arguments == EXPECTED
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Find a record" in prompt
        assert "Other tool" not in prompt
        assert "Call the declared tool lookup for this turn." in prompt

        with pytest.raises(ValueError):
            model.generate(
                "hi", tools=[LOOKUP], tool_choice={"type": "function", "name": "missing"}
            )
    finally:
        model.close()


def test_invalid_tool_definitions_fail_before_engine(rig):
    model = load()
    try:
        with pytest.raises(ValueError):
            model.generate("hi", tools=[{"parameters": SCHEMA}])
        with pytest.raises(ValueError):
            model.generate("hi", tools=[LOOKUP, LOOKUP])
        with pytest.raises(ValueError):
            model.generate("hi", tools=[{"name": "bad", "parameters": {"type": "not-a-type"}}])
        with pytest.raises(TypeError):
            model.generate("hi", tools=["not a mapping"])
        assert rig.engine.started == 0
    finally:
        model.close()


def test_undeclared_malformed_and_parallel_tool_calls(rig):
    model = load()
    try:
        rig.engine.output = CALL
        with pytest.raises(InvalidAnswer):
            model.generate("hi", tools=[OTHER], effort="off")
        broken = "<tool_call>\n<function=lookup>\n<parameter=code>\n123\n</parameter>\n"
        rig.engine.output = broken
        with pytest.raises(InvalidAnswer):
            model.generate("hi", tools=[LOOKUP], effort="off")
        rig.engine.output = CALL + CALL
        with pytest.raises(InvalidAnswer):
            model.generate("hi", tools=[LOOKUP], parallel_tools=False, effort="off")
        rig.engine.output = "recovered"
        assert model.generate("hi", effort="off").text == "recovered"
    finally:
        model.close()


def test_chat_tool_flow_and_history(rig):
    model = load()
    try:
        chat = model.chat(system="Use tools.", tools=[WRAPPED], effort="off")
        rig.engine.output = CALL
        reply = chat.send("Look up 123")
        assert [message["role"] for message in chat.messages] == ["system", "user", "assistant"]
        assert chat.messages[2]["tool_calls"][0]["function"]["name"] == "lookup"
        call = reply.tool_calls[0]
        result = {"found": ["a", "b"]}
        message = chat.tool_result(call, result)
        assert message == {
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result),
        }
        assert chat.messages[-1] == message

        rig.engine.output = "Found two records."
        follow = chat.send()
        assert follow.text == "Found two records."
        assert [entry["role"] for entry in chat.messages] == [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Look up 123" in prompt
        assert json.dumps(result) in prompt
        assert "lookup" in prompt
        assert "Found two records." not in prompt

        rig.engine.output = "You are welcome."
        chat.send("Thanks")
        assert [entry["role"] for entry in chat.messages] == [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "user",
            "assistant",
        ]
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Found two records." in prompt
        assert "Thanks" in prompt
    finally:
        model.close()


def test_chat_stream_tool_call_and_continuation(rig):
    model = load()
    try:
        chat = model.chat(tools=[LOOKUP], effort="off")
        rig.engine.output = CALL
        first = list(chat.stream("Look up 123"))
        tool_chunks = [chunk for chunk in first if chunk.kind == "tool_call"]
        assert len(tool_chunks) == 1
        assert first[-1].kind == "done"
        call = tool_chunks[0].call
        assert call.arguments == EXPECTED
        chat.tool_result(call, "found it")
        rig.engine.output = "Done."
        rest = list(chat.stream())
        assert rest[-1].reply.text == "Done."
        assert [message["role"] for message in chat.messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "lookup" in prompt
        assert "found it" in prompt
    finally:
        model.close()


def test_chat_tool_result_errors_and_failed_send_keeps_history(rig):
    model = load()
    try:
        chat = model.chat(effort="off")
        rig.engine.output = "hello"
        chat.send("hi")
        committed = [dict(message) for message in chat.messages]
        with pytest.raises(TypeError):
            chat.tool_result("call_1", "text")
        with pytest.raises(TypeError):
            chat.tool_result(Action("lookup", {}, "call_1"), object())
        with pytest.raises(ValueError):
            chat.send("bad", temperature=9)
        with pytest.raises(ValueError):
            chat.send("too big", max_tokens=model.capacity)
        with pytest.raises(ValueError):
            chat.send(None, images=[b"x"])
        assert chat.messages == committed
    finally:
        model.close()


def test_chat_can_override_or_disable_default_tools(rig):
    model = load()
    try:
        chat = model.chat(tools=[LOOKUP], effort="off")
        rig.engine.output = "plain"
        chat.send("no tools please", tools=[])
        assert rig.engine.last.grammar is None
        assert "Find a record" not in model.runtime.codec.decode(rig.engine.last.ids)
        rig.engine.output = CALL
        chat.send("with tools", tools=[LOOKUP], tool_choice="required")
        assert rig.engine.last.grammar is not None
    finally:
        model.close()


def test_tool_result_accepts_plain_text(rig):
    model = load()
    try:
        chat = model.chat(tools=[LOOKUP], effort="off")
        rig.engine.output = CALL
        reply = chat.send("Look up")
        message = chat.tool_result(reply.tool_calls[0], "plain text output")
        assert message == {
            "role": "tool",
            "tool_call_id": reply.tool_calls[0].id,
            "content": "plain text output",
        }
    finally:
        model.close()


def test_parallel_tool_calls_decode_and_continue(rig):
    model = load()
    try:
        chat = model.chat(tools=[LOOKUP], effort="off")
        rig.engine.output = CALL + CALL
        reply = chat.send("Look up twice")
        calls = reply.tool_calls
        assert [call.arguments for call in calls] == [EXPECTED, EXPECTED]
        assert len({call.id for call in calls}) == 2
        for call in reversed(calls):
            chat.tool_result(call, call.id)
        rig.engine.output = "Both found."
        final = chat.send()
        assert final.text == "Both found."
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert prompt.index(calls[0].id) < prompt.index(calls[1].id)
    finally:
        model.close()
