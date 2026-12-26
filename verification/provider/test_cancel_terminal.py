"""An already published terminal event cannot be cancelled a second time."""

from threading import Event

import pytest

from serving.resources.store import Resources
from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("failed", [False, True])
def test_published_terminal_rejects_late_cancel(service, monkeypatch, provider, failed):
    engine, model, urls, key, _ = service
    engine.output = "valid content"
    if failed:
        engine.fail_after = 1
    hold, release = Event(), Event()
    terminal = (
        (b"event: response.failed" if failed else b"event: response.completed")
        if provider == "openai"
        else (b"event: error" if failed else b"event: interaction.completed")
    )
    append = Resources.append_stream

    def pause_after_publication(self, account, kind, name, cursor, payload):
        append(self, account, kind, name, cursor, payload)
        if terminal in payload:
            hold.set()
            assert release.wait(8)

    monkeypatch.setattr(Resources, "append_stream", pause_after_publication)
    request = {"model": model.id, "background": True, "input": "finish this"}
    if provider == "openai":
        with openai.make_client(urls["openai"], key) as api:
            try:
                initial = api.responses.create(**request, reasoning={"effort": "none"})
                assert hold.wait(5)
                try:
                    late = api.responses.cancel(initial.id).status
                except openai.openai.ConflictError as exc:
                    late = exc.status_code
            finally:
                release.set()
            replay = list(api.responses.retrieve(initial.id, stream=True))
            final = api.responses.retrieve(initial.id).status
            assert replay[-1].type == ("response.failed" if failed else "response.completed")
    else:
        with gemini.make_client(urls["gemini"], key) as api:
            try:
                initial = api.interactions.create(
                    **request, generation_config={"thinking_level": "none"}
                )
                assert hold.wait(5)
                try:
                    late = api.interactions.cancel(id=initial.id).status
                except gemini.ierrors.APIError as exc:
                    late = exc.status_code
            finally:
                release.set()
            replay = list(api.interactions.get(id=initial.id, stream=True))
            final = api.interactions.get(id=initial.id).status
            assert replay[-1].event_type == ("error" if failed else "interaction.completed")
    assert final == ("failed" if failed else "completed")
    assert late == 409
