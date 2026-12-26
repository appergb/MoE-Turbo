"""Check whether terminal snapshot refusal pins a completed worker's resource."""

import time
from threading import Event

import pytest

from serving.resources.store import Resources
from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("competing", [True, False])
def test_cancel_survives_full_store(service, monkeypatch, provider, competing):
    engine, model, urls, key, _ = service
    engine.output = "abcdefgh " * 15
    resource = []
    hold, release = Event(), Event()
    opened = Resources.open_stream
    append = Resources.append_stream

    def constrained(self, account, kind, name, value, **kwargs):
        opened(self, account, kind, name, value, **kwargs)
        record = self._entries[(account, kind, name)]
        if competing:
            payload = "x" * 8192
            monkeypatch.setattr(self, "_limit", len(record.encoded) + len(payload) + 2)
            self.put(account, "held", "pin", payload, cancel=Event())
        else:
            monkeypatch.setattr(self, "_limit", len(record.encoded) + 1)
        resource.append((self, account, kind, name, self.subscribe_stream(account, kind, name)))

    def barrier(self, account, kind, name, cursor, payload):
        append(self, account, kind, name, cursor, payload)
        if (
            b"event: response.output_text.delta" in payload or b"event: step.delta" in payload
        ) and not hold.is_set():
            hold.set()
            assert release.wait(8)

    monkeypatch.setattr(Resources, "open_stream", constrained)
    monkeypatch.setattr(Resources, "append_stream", barrier)
    request = {"model": model.id, "input": "start this", "background": True}
    candidate = openai if provider == "openai" else gemini
    with candidate.make_client(urls[provider], key) as api:
        try:
            if provider == "openai":
                response = api.responses.create(**request, reasoning={"effort": "none"})
                assert hold.wait(5)
                assert api.responses.cancel(response.id).status == "cancelled"
            else:
                response = api.interactions.create(
                    **request, generation_config={"thinking_level": "none"}
                )
                assert hold.wait(5)
                assert api.interactions.cancel(id=response.id).status == "cancelled"
        finally:
            release.set()
        deadline = time.monotonic() + 3
        while model.pending and time.monotonic() < deadline:
            time.sleep(0.01)
        assert model.pending == 0 and engine.stopped == engine.total
        store, account, kind, name, sub = resource[0]
        try:
            if provider == "openai":
                assert api.responses.retrieve(name).status == "cancelled"
            else:
                assert api.interactions.get(id=name).status == "cancelled"
            assert sub.pull()[1]
            assert store.get(account, kind, name)["input"]
            store.remove(account, kind, name)
        finally:
            if competing:
                store.remove(account, "held", "pin", complete=True)
            if (account, kind, name) in store._entries:
                store.remove(account, kind, name, complete=True)
        store.clear()
