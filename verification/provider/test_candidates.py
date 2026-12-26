"""One GenerateContent request owns one admission and one protected image projection."""

from contextlib import closing, contextmanager

import pytest
from google.genai import types

from verification.provider import test_gemini_compat as gemini


def candidates():
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        candidate_count=3,
        seed=4294967295,
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("existing", [False, True])
def test_candidate_usage_uses_only_the_incoming_prefix(service, stream, existing):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    prompt = "Distinct prefix " * 420
    with gemini.make_client(urls["gemini"], key) as api:
        if existing:
            api.models.generate_content(
                model=model.id,
                contents=prompt + "old",
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_budget=0)
                ),
            )
        engine.outputs = ["first", "second", "third"]
        args = {"model": model.id, "contents": prompt + "new", "config": candidates()}
        if stream:
            rows = [
                event.usage_metadata
                for event in api.models.generate_content_stream(**args)
                if event.usage_metadata
            ]
        else:
            response = api.models.generate_content(**args)
            assert [c.content.parts[0].text for c in response.candidates] == [
                "first",
                "second",
                "third",
            ]
            rows = [response.usage_metadata]
        expected = model.measurements.snapshot()["samples"][-3]["reused"]
        assert bool(expected) == existing
        assert [row.cached_content_token_count for row in rows] == [expected] * len(rows)
        assert rows[-1].candidates_token_count == 3
        assert rows[-1].total_token_count == len(engine.last.ids) + 3
        assert [r.sampling["seed"] for r in engine.history[-3:]] == [4294967295, 0, 1]


@pytest.mark.parametrize("drain", [False, True])
def test_admitted_candidates_keep_projection_across_drain(service, monkeypatch, drain):
    engine, model, urls, key, _ = service
    engine.outputs = ["first", "second", "third"]
    original = model.media.project
    generated = model.generate
    calls = []

    @contextmanager
    def track(messages, cancel):
        calls.append("enter")
        try:
            with original(messages, cancel) as projection:
                yield projection
        finally:
            calls.append("leave")

    def generate(turn):
        with closing(generated(turn)) as events:
            yield from events
        if drain and len(engine.history) == 1:
            model.drain()

    monkeypatch.setattr(model.media, "project", track)
    monkeypatch.setattr(model, "generate", generate)
    try:
        with gemini.make_client(urls["gemini"], key) as api:
            response = api.models.generate_content(
                model=model.id,
                contents=[
                    types.Part.from_bytes(data=gemini.tiny_png_bytes(), mime_type="image/png"),
                    "Read",
                ],
                config=candidates(),
            )
            assert [c.content.parts[0].text for c in response.candidates] == [
                "first",
                "second",
                "third",
            ]
    finally:
        model.resume()
    assert calls == ["enter", "leave"]
    assert model.pending == 0 and engine.stopped == engine.total
    assert engine.history[0].image_keys and len({r.image_keys for r in engine.history}) == 1
