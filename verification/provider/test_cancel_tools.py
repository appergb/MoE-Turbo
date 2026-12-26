"""Pause the real SDK stream at its first tool argument frame for deterministic cancellation."""

from threading import Event

import pytest

from serving.resources.store import Resources
from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_cancel_while_exporting_tool_arguments(service, monkeypatch, provider):
    engine, model, urls, key, _ = service
    entered, release = Event(), Event()
    append = Resources.append_stream
    flag = b"function_call_arguments.delta" if provider == "openai" else b"arguments_delta"

    def append_and_hold(self, account, kind, name, cursor, payload):
        append(self, account, kind, name, cursor, payload)
        if flag in payload and not entered.is_set():
            entered.set()
            assert release.wait(timeout=5)

    monkeypatch.setattr(Resources, "append_stream", append_and_hold)
    engine.output = openai.CALL_LOOKUP.replace("007", "中a" * 400)
    request = {
        "model": model.id,
        "input": "look up a code",
        "background": True,
        "tools": [openai.RESP_TOOL_LOOKUP],
    }
    if provider == "openai":
        with openai.make_client(urls["openai"], key) as api:
            try:
                response = api.responses.create(**request, reasoning={"effort": "none"})
                assert entered.wait(timeout=5)
                assert api.responses.cancel(response.id).status == "cancelled"
            finally:
                release.set()
            events = list(api.responses.retrieve(response.id, stream=True))
            assert events[-1].type == "response.cancelled"
            assert api.responses.retrieve(response.id).status == "cancelled"
            assert [e.sequence_number for e in events] == list(range(len(events)))
            arguments = [e for e in events if e.type == "response.function_call_arguments.delta"]
            assert len(arguments) == 1
            assert not any(e.type == "response.function_call_arguments.done" for e in events)
            assert api.responses.retrieve(response.id).output[0].status == "incomplete"
            engine.output = "OK"
            assert (
                api.responses.create(
                    model=model.id, input="retry", reasoning={"effort": "none"}
                ).output_text
                == "OK"
            )
    else:
        with gemini.make_client(urls["gemini"], key) as api:
            try:
                response = api.interactions.create(
                    **request, generation_config={"thinking_level": "none"}
                )
                assert entered.wait(timeout=5)
                assert api.interactions.cancel(id=response.id).status == "cancelled"
            finally:
                release.set()
            events = list(api.interactions.get(id=response.id, stream=True))
            assert events[-1].event_type == "interaction.status_update"
            assert events[-1].status == "cancelled"
            assert api.interactions.get(id=response.id).status == "cancelled"
            assert [e.event_id for e in events] == [str(i + 1) for i in range(len(events))]
            arguments = [
                e
                for e in events
                if e.event_type == "step.delta" and e.delta.type == "arguments_delta"
            ]
            assert len(arguments) == 1
            engine.output = "OK"
            assert (
                api.interactions.create(
                    model=model.id, input="retry", generation_config={"thinking_level": "none"}
                ).output_text
                == "OK"
            )
    assert engine.stopped == engine.total


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("invalid", [False, True])
def test_cancel_in_final_schema_check_cannot_publish_success(
    service, monkeypatch, provider, invalid
):
    from serve import server

    entered, release = Event(), Event()
    validate = server.validated_json

    def holding_validation(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return validate(*args, **kwargs)

    monkeypatch.setattr(server, "validated_json", holding_validation)
    engine, model, urls, key, _ = service
    engine.output = '{"broken":true}' if invalid else '{"code":"009","count":3}'
    request = {"model": model.id, "input": "json", "background": True}
    if provider == "openai":
        with openai.make_client(urls["openai"], key) as api:
            try:
                response = api.responses.create(
                    **request,
                    reasoning={"effort": "none"},
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "answer",
                            "schema": openai.SCHEMA,
                            "strict": True,
                        }
                    },
                )
                assert entered.wait(timeout=5)
                assert api.responses.cancel(response.id).status == "cancelled"
            finally:
                release.set()
            events = list(api.responses.retrieve(response.id, stream=True))
            assert events[-1].type == "response.cancelled"
            assert api.responses.retrieve(response.id).status == "cancelled"
            assert not any(e.type == "response.output_text.delta" for e in events)
    else:
        with gemini.make_client(urls["gemini"], key) as api:
            try:
                response = api.interactions.create(
                    **request,
                    generation_config={"thinking_level": "none"},
                    response_mime_type="application/json",
                    response_format=gemini.SCHEMA,
                )
                assert entered.wait(timeout=5)
                assert api.interactions.cancel(id=response.id).status == "cancelled"
            finally:
                release.set()
            events = list(api.interactions.get(id=response.id, stream=True))
            assert events[-1].event_type == "interaction.status_update"
            assert events[-1].status == "cancelled"
            assert api.interactions.get(id=response.id).status == "cancelled"
            assert not any(e.event_type == "step.delta" for e in events)
    assert engine.stopped == engine.total
