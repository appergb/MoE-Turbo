from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from moe_turbo import Cancelled, CapacityError, load


def tokens(model, text):
    return model.runtime.codec.tokenize_segment(text, allow_special=True)


def test_generate_returns_reply_with_encoded_prompt(rig):
    model = load()
    try:
        output = "plan</think>hello world"
        rig.engine.output = output
        reply = model.generate("say hi")
        assert reply.text == "hello world"
        assert str(reply) == "hello world"
        assert reply.reasoning == "plan"
        assert reply.tool_calls == ()
        assert reply.finish == "stop"
        assert reply.stop_sequence is None
        assert reply.reasoning_tokens == 1
        assert reply.stats.prompt_tokens == len(rig.engine.last.ids)
        assert reply.stats.output_tokens == len(tokens(model, output)) == 4
        assert reply.message() == {
            "role": "assistant",
            "content": "hello world",
            "reasoning_content": "plan",
        }
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "say hi" in prompt
        assert rig.engine.last.limit == min(8192, model.capacity - len(rig.engine.last.ids))
        assert rig.engine.last.sampling == {}
    finally:
        model.close()


def test_stream_yields_text_chunks_then_done(rig):
    model = load()
    try:
        output = "streaming text with several ordinary words"
        rig.engine.output = output
        events = model.stream("tell me", effort="off")
        chunks = list(events)
        assert [chunk.kind for chunk in chunks[:-1]] == ["text"] * len(chunks[:-1])
        assert [chunk.kind for chunk in chunks].count("done") == 1
        assert len(chunks) == len(tokens(model, output)) + 1
        assert "".join(chunk.text for chunk in chunks[:-1]) == output
        reply = chunks[-1].reply
        assert reply.text == output
        assert reply.stats.output_tokens == len(tokens(model, output))
        assert rig.engine.completed == 1
        with pytest.raises(StopIteration):
            next(events)
    finally:
        model.close()


def test_reasoning_chunks_and_effort_off_prompt(rig):
    model = load()
    try:
        rig.engine.output = "plan</think>answer"
        chunks = list(model.stream("think", effort="high"))
        assert [chunk.kind for chunk in chunks] == ["reasoning", "text", "done"]
        assert chunks[0].text == "plan"
        assert chunks[1].text == "answer"
        reply = chunks[-1].reply
        assert reply.reasoning == "plan"
        assert reply.text == "answer"
        assert reply.reasoning_tokens == 1
        assert reply.message() == {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "plan",
        }

        rig.engine.output = "answer only"
        off = model.generate("think", effort="off")
        assert off.text == "answer only"
        assert off.reasoning == ""
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        opening = chr(60) + "think" + chr(62)
        closing = chr(60) + "/think" + chr(62)
        assert prompt.endswith("assistant\n" + opening + closing)
    finally:
        model.close()


def test_options_reach_engine_and_invalid_options_fail_early(rig):
    model = load()
    try:
        rig.engine.output = "plan</think>ok"
        reply = model.generate(
            "q",
            effort="low",
            preserve_thinking=False,
            max_tokens=7,
            temperature=0.25,
            top_p=0.9,
            top_k=40,
            min_p=0.05,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            repeat_penalty=1.1,
            seed=42,
            stop=["STOP", "END"],
        )
        assert reply.text == "ok"
        assert reply.reasoning == "plan"
        prompt = model.runtime.codec.decode(rig.engine.last.ids)
        assert "Reasoning effort is set to low." in prompt
        request = rig.engine.last
        assert request.sampling == {
            "temperature": 0.25,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.2,
            "repeat_penalty": 1.1,
            "seed": 42,
        }
        assert request.limit == 7

        started = rig.engine.started
        with pytest.raises(ValueError):
            model.generate("q", temperature=2.5)
        with pytest.raises(ValueError):
            model.generate("q", top_k=1.5)
        with pytest.raises(ValueError):
            model.generate("q", effort="extreme")
        with pytest.raises(ValueError):
            model.generate("q", max_tokens=0)
        with pytest.raises(ValueError):
            model.generate("q", stop=[""])
        with pytest.raises(ValueError):
            model.generate([])
        with pytest.raises(TypeError):
            model.generate(123)
        with pytest.raises(TypeError):
            model.stream("q", cancel=object())
        with pytest.raises(TypeError):
            model.generate("q", unknown_option=True)
        assert rig.engine.started == started
    finally:
        model.close()


def test_stop_sequence_trims_text_and_reports_match(rig):
    model = load()
    try:
        rig.engine.output = "abc stop now"
        reply = model.generate("q", effort="off", stop=" stop")
        assert reply.text == "abc"
        assert reply.stop_sequence == " stop"
        assert reply.finish == "stop"

        rig.engine.output = "abc stop now"
        chunks = list(model.stream("q", effort="off", stop=[" stop"]))
        assert "".join(chunk.text for chunk in chunks if chunk.kind == "text") == "abc"
        assert chunks[-1].kind == "done"
        assert chunks[-1].reply.stop_sequence == " stop"
    finally:
        model.close()


def test_max_tokens_finishes_with_length(rig):
    model = load()
    try:
        rig.engine.output = "streaming text with several ordinary words"
        reply = model.generate("q", effort="off", max_tokens=2)
        assert reply.stats.output_tokens == 2
        assert reply.finish == "length"
        assert reply.text == model.runtime.codec.decode(tokens(model, rig.engine.output)[:2])
    finally:
        model.close()


def test_capacity_error_does_not_start_engine_and_releases_admission(rig):
    model = load()
    try:
        with pytest.raises(CapacityError):
            model.generate("hi", max_tokens=model.capacity)
        assert rig.engine.started == 0
        rig.engine.output = "ok"
        assert model.generate("hi", effort="off").text == "ok"
    finally:
        model.close()


def test_pre_cancelled_event_stops_before_engine(rig):
    model = load()
    try:
        cancel = Event()
        cancel.set()
        with pytest.raises(Cancelled):
            model.generate("hi", cancel=cancel)
        with pytest.raises(Cancelled):
            list(model.stream("hi", cancel=cancel))
        assert rig.engine.started == 0
        rig.engine.output = "ok"
        assert model.generate("hi", effort="off").text == "ok"
    finally:
        model.close()


def test_cancel_event_mid_stream_and_reuse(rig):
    model = load()
    try:
        rig.engine.output = "streaming text with several ordinary words"
        rig.engine.delay = 0.02
        cancel = Event()
        events = model.stream("hi", effort="off", cancel=cancel)
        first = next(events)
        assert first.kind == "text"
        cancel.set()
        with pytest.raises(Cancelled):
            next(events)
        assert rig.engine.completed == 0
        assert rig.engine.stopped == 1
        rig.engine.delay = 0
        rig.engine.output = "ok"
        assert model.generate("again", effort="off").text == "ok"
        assert rig.engine.completed == 1
    finally:
        model.close()


def test_closing_stream_early_cancels_and_releases_engine(rig):
    model = load()
    try:
        rig.engine.output = "streaming text with several ordinary words"
        rig.engine.delay = 0.02
        events = model.stream("hi", effort="off")
        assert next(events).kind == "text"
        events.close()
        assert rig.engine.completed == 0
        assert rig.engine.stopped == 1
        rig.engine.delay = 0
        rig.engine.output = "ok"
        assert model.generate("again", effort="off").text == "ok"
    finally:
        model.close()


def test_break_out_of_stream_closes_engine(rig):
    model = load()
    try:
        rig.engine.output = "streaming text with several ordinary words"
        rig.engine.delay = 0.02
        for chunk in model.stream("hi", effort="off"):
            assert chunk.kind == "text"
            break
        assert rig.engine.completed == 0
        assert rig.engine.stopped == 1
    finally:
        model.close()


def test_done_releases_slot_even_if_caller_keeps_the_stream(rig):
    with load() as model:
        cancel = Event()
        events = model.stream("hi", effort="off", cancel=cancel)
        reply = next(chunk.reply for chunk in events if chunk.kind == "done")
        assert model.runtime.pending == 0
        assert model.generate("again", effort="off").text == reply.text
        assert not cancel.is_set()
        assert list(events) == []


def test_closing_model_cancels_a_paused_chat_and_leaves_history_clean(rig):
    cancel = Event()
    with load() as model:
        chat = model.chat(effort="off")
        events = chat.stream("hi", cancel=cancel)
        assert next(events).kind == "text"
        assert model.runtime.pending == 1
    assert cancel.is_set()
    assert model.runtime.pending == 0 and rig.engine.stopped == 1
    assert rig.engine.closed == rig.fake_media.closed == 1
    assert list(events) == [] and not chat.messages


def test_closing_model_waits_for_active_generation_before_releasing_engine(rig, monkeypatch):
    started = Event()
    model = load()
    run = rig.engine.run

    def blocked(request):
        started.set()
        assert request.cancel.wait(3)
        assert not rig.engine.closed
        yield from run(request)

    monkeypatch.setattr(rig.engine, "run", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(model.generate, "hi", effort="off")
        assert started.wait(3)
        model.close()
        with pytest.raises(Cancelled):
            reply.result(timeout=3)
    assert model.runtime.pending == 0
    assert rig.engine.closed == rig.engine.stopped == 1


def test_closing_model_cancels_queued_turn_behind_paused_stream(rig, monkeypatch):
    queued = Event()
    with load() as model:
        active = model.stream("first", effort="off")
        assert next(active).kind == "text"
        generate = model.runtime.generate

        def waiting(turn):
            queued.set()
            yield from generate(turn)

        monkeypatch.setattr(model.runtime, "generate", waiting)
        cancel = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            reply = pool.submit(model.generate, "second", effort="off", cancel=cancel)
            try:
                assert queued.wait(3)
                assert model.runtime.pending == 2
                model.close()
                with pytest.raises(Cancelled):
                    reply.result(timeout=3)
            finally:
                cancel.set()
                active.close()
    assert model.runtime.pending == 0 and list(active) == []
    assert rig.engine.started == rig.engine.stopped == rig.engine.closed == 1


def test_engine_failure_after_first_chunk_allows_clean_retry(rig, monkeypatch):
    with load() as model:
        chat = model.chat(effort="off")
        run = rig.engine.run

        def fails(request):
            events = run(request)
            try:
                yield next(events)
                raise RuntimeError("worker failed")
            finally:
                events.close()

        with monkeypatch.context() as patched:
            patched.setattr(rig.engine, "run", fails)
            stream = chat.stream("lost turn")
            assert next(stream).kind == "text"
            with pytest.raises(RuntimeError, match="worker failed"):
                next(stream)
        assert not chat.messages and not model.runtime.pending
        assert rig.engine.stopped == 1
        assert chat.send("retry").text == "OK"
        assert [message["content"] for message in chat.messages] == ["retry", "OK"]
