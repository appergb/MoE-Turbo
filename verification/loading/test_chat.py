from __future__ import annotations

from threading import Event

import pytest

from moe_turbo import Cancelled, Chat, load


def test_messages_list_multi_turn_and_reasoning_history(rig):
    model = load()
    try:
        rig.engine.output = "secret</think>visible"
        first = model.generate([{"role": "user", "content": "Question one"}], effort="high")
        assert first.reasoning == "secret"
        assert first.text == "visible"
        history = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "My ticket is 84217."},
            first.message(),
            {"role": "user", "content": "What is my ticket?"},
        ]
        rig.engine.output = "plan</think>84217"
        second = model.generate(history, effort="high")
        assert second.text == "84217"
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Be terse." in prompt
        assert "My ticket is 84217." in prompt
        assert "secret" in prompt
        assert "visible" in prompt
        assert "What is my ticket?" in prompt
        assert len(history) == 4

        rig.engine.output = "plan</think>84217"
        model.generate(history, effort="high", preserve_thinking=False)
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "secret" not in prompt
        assert "visible" in prompt
    finally:
        model.close()


def test_chat_send_uses_defaults_and_keeps_history(rig):
    model = load()
    try:
        chat = model.chat(system="Be brief.", effort="off")
        assert isinstance(chat, Chat)
        rig.engine.output = "Hi there"
        first = chat.send("Hello")
        assert first.text == "Hi there"
        assert [message["role"] for message in chat.messages] == ["system", "user", "assistant"]
        rig.engine.output = "You said hello"
        second = chat.send("What did I say?", max_tokens=12)
        assert second.text == "You said hello"
        assert rig.engine.last.limit == 12
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Be brief." in prompt
        assert "Hello" in prompt
        assert "Hi there" in prompt
        assert "What did I say?" in prompt

        committed = [dict(message) for message in chat.messages]
        with pytest.raises(ValueError):
            chat.send("bad", temperature=10)
        assert chat.messages == committed
        empty = model.chat()
        with pytest.raises(ValueError):
            empty.send()
    finally:
        model.close()


def test_chat_stream_commits_only_on_done(rig):
    model = load()
    try:
        chat = model.chat(effort="off")
        rig.engine.output = "streamed reply text"
        chunks = list(chat.stream("Hi"))
        assert chunks[-1].kind == "done"
        assert chunks[-1].reply.text == "streamed reply text"
        assert "".join(chunk.text for chunk in chunks if chunk.kind == "text") == (
            "streamed reply text"
        )
        assert [message["role"] for message in chat.messages] == ["user", "assistant"]
        assert chat.messages[-1]["content"] == "streamed reply text"
    finally:
        model.close()


def test_chat_stream_close_and_cancel_leave_history_unchanged(rig):
    model = load()
    try:
        chat = model.chat(effort="off")
        rig.engine.output = "one"
        chat.send("Hi")
        committed = [dict(message) for message in chat.messages]
        rig.engine.output = "streaming text with several ordinary words"
        rig.engine.delay = 0.02
        before = rig.engine.stopped
        events = chat.stream("Lost turn")
        assert next(events).kind == "text"
        events.close()
        assert chat.messages == committed
        assert rig.engine.stopped == before + 1

        before = rig.engine.stopped
        cancel = Event()
        events = chat.stream("Cancelled turn", cancel=cancel)
        assert next(events).kind == "text"
        cancel.set()
        with pytest.raises(Cancelled):
            next(events)
        assert chat.messages == committed
        assert rig.engine.completed == 1
        assert rig.engine.stopped == before + 1

        rig.engine.delay = 0
        rig.engine.output = "final"
        reply = chat.send("After cancel")
        assert reply.text == "final"
        assert [message["role"] for message in chat.messages] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
    finally:
        model.close()
