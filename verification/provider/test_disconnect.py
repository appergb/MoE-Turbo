"""Exercise foreground stream interruption and reuse of one shared local execution slot."""

import time
from contextlib import ExitStack

import pytest
from google.genai import types

from verification.provider import test_anthropic_compat as anthropic
from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


@pytest.mark.parametrize("endpoint", ["chat", "responses", "messages", "generate", "interactions"])
def test_foreground_close_releases_shared_model_before_the_next_request(service, endpoint):
    engine, model, urls, key, _ = service
    engine.output = "response " * 200
    engine.delay = 0.012
    before = engine.total
    with ExitStack() as stack:
        oai = stack.enter_context(openai.make_client(urls["openai"], key))
        prompt = [{"role": "user", "content": "ordinary test stream"}]
        if endpoint == "chat":
            stream = oai.chat.completions.create(
                model=model.id, messages=prompt, stream=True, reasoning_effort="none"
            )
            ready = lambda event: bool(event.choices and event.choices[0].delta.content)
        elif endpoint == "responses":
            stream = oai.responses.create(
                model=model.id,
                input="ordinary test stream",
                stream=True,
                reasoning={"effort": "none"},
            )
            ready = lambda event: event.type == "response.output_text.delta"
        elif endpoint == "messages":
            claude = stack.enter_context(anthropic.make_client(urls["anthropic"], key))
            stream = claude.messages.create(
                model=model.id,
                messages=prompt,
                max_tokens=500,
                stream=True,
                thinking={"type": "disabled"},
            )
            ready = lambda event: (
                event.type == "content_block_delta" and event.delta.type == "text_delta"
            )
        else:
            google = stack.enter_context(gemini.make_client(urls["gemini"], key))
            if endpoint == "generate":
                stream = google.models.generate_content_stream(
                    model=model.id,
                    contents="ordinary test stream",
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_budget=0), candidate_count=3
                    ),
                )
                ready = lambda event: bool(event.text)
            else:
                stream = google.interactions.create(
                    model=model.id,
                    input="ordinary test stream",
                    stream=True,
                    generation_config={"thinking_level": "none"},
                )
                ready = lambda event: (
                    event.event_type == "step.delta" and event.delta.type == "text"
                )
        try:
            assert any(ready(event) for event in stream)
            assert model.pending == 1
        finally:
            stream.close()
        deadline = time.monotonic() + 1.6
        while model.pending and time.monotonic() < deadline:
            time.sleep(0.01)
        assert model.pending == 0
        assert engine.last.cancel.is_set() and engine.total == engine.stopped == before + 1
        snapshot = model.measurements.snapshot()
        assert snapshot["active"] == snapshot["queued"] == 0
        engine.delay = 0
        engine.output = "OK"
        again = oai.chat.completions.create(
            model=model.id, messages=prompt, reasoning_effort="none"
        )
        assert again.choices[0].message.content == "OK"
        assert model.pending == 0 and engine.total == engine.stopped == before + 2
