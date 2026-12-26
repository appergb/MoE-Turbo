"""Transport, error-boundary, backpressure, draining, and Resources store contract tests."""

from __future__ import annotations

import socket
import threading
import time
from urllib.parse import urlparse

import httpx
import pytest

from serving.generation.turn import Busy
from serving.resources.store import Conflict, Missing, Resources
from serving.resources.streams import StreamUnavailable


def test_resources_stream_bounds_trimming_expiration_eviction_and_isolation():
    now = [100.0]
    store = Resources(max_bytes=220, max_items=3, clock=lambda: now[0], max_stream_bytes=60)

    # Non-background stored entry has no stream attached (zero stream overhead).
    store.put("acct", "responses", "plain", {"status": "completed"}, ttl=60)
    with pytest.raises(StreamUnavailable):
        store.subscribe_stream("acct", "responses", "plain")

    # Open bounded active background stream and append frames.
    cancel = threading.Event()
    store.open_stream("acct", "responses", "bg1", {"status": "in_progress"}, ttl=20, cancel=cancel)
    woke = []
    sub_all = store.subscribe_stream("acct", "responses", "bg1")
    sub_all.listen(lambda: woke.append(1))

    store.append_stream("acct", "responses", "bg1", 0, b"e0:" + b"a" * 17)  # 20 bytes
    store.append_stream("acct", "responses", "bg1", 1, b"e1:" + b"b" * 17)  # 20 bytes
    assert len(woke) == 2
    batch, done = sub_all.pull()
    assert len(batch) == 2 and done is False

    # Account isolation: another account cannot subscribe.
    with pytest.raises(Missing):
        store.subscribe_stream("other", "responses", "bg1")

    # Active stream does not expire and cannot be deleted while cancel is attached.
    now[0] += 100
    assert store.get("acct", "responses", "bg1")["status"] == "in_progress"
    with pytest.raises(Conflict):
        store.remove("acct", "responses", "bg1")

    # Exceeding per-stream cap trims oldest events contiguously while staying within _limit.
    store.append_stream("acct", "responses", "bg1", 2, b"e2:" + b"c" * 17)  # 60 bytes total
    store.append_stream("acct", "responses", "bg1", 3, b"e3:" + b"d" * 17)  # evicts e0!
    assert store._used <= store._limit
    # Trimmed stream rejects full replay (after=None) and evicted cursor (after=0).
    with pytest.raises(StreamUnavailable):
        store.subscribe_stream("acct", "responses", "bg1")
    with pytest.raises(StreamUnavailable):
        store.subscribe_stream("acct", "responses", "bg1", after=0)
    # Retained cursors (after=1, after=2, after=3) remain resumable with zero gaps.
    sub_mid = store.subscribe_stream("acct", "responses", "bg1", after=1)
    mid_batch, mid_done = sub_mid.pull()
    assert [m[:2] for m in mid_batch] == [b"e2", b"e3"] and mid_done is False
    sub_tail = store.subscribe_stream("acct", "responses", "bg1", after=3)
    assert sub_tail.pull() == ([], False)

    # A slow subscriber that fell behind the ring buffer exits cleanly instead of skipping events.
    slow_sub = store.subscribe_stream("acct", "responses", "bg1", after=1)
    store.append_stream("acct", "responses", "bg1", 4, b"e4:" + b"e" * 17)  # evicts e1
    store.append_stream("acct", "responses", "bg1", 5, b"e5:" + b"f" * 17)  # evicts e2
    assert slow_sub.pull() == ([], True)

    # Atomic finish_stream updates snapshot, releases active lock, closes stream, and wakes listeners.
    woke_tail = []
    sub_tail.listen(lambda: woke_tail.append(1))
    store.finish_stream("acct", "responses", "bg1", {"status": "completed"}, ttl=15)
    assert len(woke_tail) == 1
    assert store.get("acct", "responses", "bg1")["status"] == "completed"
    tail_batch, tail_done = sub_tail.pull()
    assert [m[:2] for m in tail_batch] == [b"e4", b"e5"] and tail_done is True
    # Already-at-end cursor on finished stream returns empty batch and done=True.
    sub_end = store.subscribe_stream("acct", "responses", "bg1", after=5)
    assert sub_end.pull() == ([], True)

    # Expiration after completion reclaims BOTH snapshot and event stream bytes completely.
    now[0] += 20
    with pytest.raises(Missing):
        store.subscribe_stream("acct", "responses", "bg1", after=5)
    assert store._used == 0

    # Global max_bytes eviction reclaims completed stream bytes when new resources arrive.
    c2 = threading.Event()
    store.open_stream("acct", "responses", "bg2", {"s": "run"}, ttl=100, cancel=c2)
    store.append_stream("acct", "responses", "bg2", 0, b"x" * 55)
    store.finish_stream("acct", "responses", "bg2", {"s": "done"}, ttl=100)
    used_with_bg2 = store._used
    assert used_with_bg2 > 55
    store.put("acct", "responses", "big", {"pad": "p" * 160}, ttl=100)
    with pytest.raises(Missing):
        store.subscribe_stream("acct", "responses", "bg2")
    assert store._used <= store._limit
    store.remove("acct", "responses", "big")
    assert store._used == 0


def test_resources_store_ttl_lru_capacity_and_active_protection():
    now = [100.0]
    store = Resources(max_bytes=256, max_items=2, clock=lambda: now[0])

    # Invalid TTLs rejected.
    for bad_ttl in (0, -5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            store.put("acct", "responses", "r1", {"v": 1}, ttl=bad_ttl)

    # Active entry cannot be evicted, deleted, or cleared while cancel event is attached.
    ev = threading.Event()
    store.put("acct", "responses", "active", {"status": "in_progress"}, ttl=60, cancel=ev)
    with pytest.raises(Conflict):
        store.remove("acct", "responses", "active")
    with pytest.raises(Conflict):
        store.clear()

    # Inactive entry expires when clock advances; active entry does NOT expire.
    store.put("acct", "responses", "ephemeral", {"status": "completed"}, ttl=10)
    now[0] += 15
    with pytest.raises(Missing):
        store.get("acct", "responses", "ephemeral")
    assert store.get("acct", "responses", "active")["status"] == "in_progress"

    # LRU eviction drops oldest inactive item when max_items reached.
    store.put("acct", "responses", "a", {"k": 1}, ttl=100)
    store.put("acct", "responses", "b", {"k": 2}, ttl=100)
    with pytest.raises(Missing):
        store.get("acct", "responses", "a")
    assert store.get("acct", "responses", "b")["k"] == 2

    # When all slots are active, put raises Busy.
    ev2 = threading.Event()
    store.put("acct", "responses", "b", {"k": 2}, ttl=100, cancel=ev2)
    with pytest.raises(Busy):
        store.put("acct", "responses", "c", {"k": 3}, ttl=100)

    # Cancel sets the event; completing (cancel=None) allows deletion & clear.
    store.cancel("acct", "responses", "active")
    assert ev.is_set()
    store.put("acct", "responses", "active", {"status": "cancelled"}, ttl=60, cancel=None)
    with pytest.raises(Conflict):
        store.cancel("acct", "responses", "active")
    store.remove("acct", "responses", "active")
    store.put("acct", "responses", "b", {"k": 2}, ttl=100, cancel=None)
    store.clear()
    assert store.list("acct", "responses") == []


def test_http_json_and_framing_error_boundaries(service):
    _engine, model, urls, key, _ = service
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # Duplicate JSON keys rejected with 400.
    dup = httpx.post(
        urls["openai"] + "/v1/chat/completions",
        headers=headers,
        content=b'{"model":"x","model":"y","messages":[]}',
        trust_env=False,
    )
    assert dup.status_code == 400
    assert dup.json()["error"]["type"] == "invalid_request_error"

    # Non-finite JSON constants (NaN / Infinity) rejected with 400.
    nan_resp = httpx.post(
        urls["openai"] + "/v1/chat/completions",
        headers=headers,
        content=(
            f'{{"model":"{model.id}","messages":[{{"role":"user","content":"hi"}}],"temperature":NaN}}'
        ).encode(),
        trust_env=False,
    )
    assert nan_resp.status_code == 400

    # Non-object JSON body rejected with 400.
    arr_resp = httpx.post(
        urls["openai"] + "/v1/chat/completions",
        headers=headers,
        content=b"[1,2,3]",
        trust_env=False,
    )
    assert arr_resp.status_code == 400

    # Oversized Content-Length rejected with 413 before body read.
    parsed = urlparse(urls["openai"])
    with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as sock:
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {parsed.netloc}\r\n"
            f"Authorization: Bearer {key}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {(128 << 20) + 1}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        sock.sendall(req)
        raw_head = sock.recv(4096).decode("ascii", "replace")
    assert raw_head.startswith("HTTP/1.1 413")

    # Context overflow returns OpenAI code == "context_length_exceeded" BEFORE stream starts (HTTP 400).
    overflow = httpx.post(
        urls["openai"] + "/v1/chat/completions",
        headers=headers,
        json={
            "model": model.id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": model.capacity + 10,
            "stream": True,
        },
        trust_env=False,
    )
    assert overflow.status_code == 400
    assert overflow.json()["error"]["code"] == "context_length_exceeded"

    # Missing/wrong auth rejected with 401 across all 3 families in native error format.
    oai_401 = httpx.get(urls["openai"] + "/v1/models", trust_env=False)
    assert oai_401.status_code == 401 and oai_401.json()["error"]["type"] == "authentication_error"

    anth_401 = httpx.get(
        urls["anthropic"] + "/v1/models",
        headers={"anthropic-version": "2023-06-01"},
        trust_env=False,
    )
    assert anth_401.status_code == 401 and anth_401.json()["type"] == "error"

    gem_401 = httpx.get(urls["gemini"] + "/v1beta/models", trust_env=False)
    assert gem_401.status_code == 401 and gem_401.json()["error"]["status"] == "UNAUTHENTICATED"

    # Unknown Gemini API version returns 404 NOT_FOUND.
    gem_404 = httpx.get(
        urls["gemini"] + "/v99/models",
        headers={"x-goog-api-key": key},
        trust_env=False,
    )
    assert gem_404.status_code == 404 and gem_404.json()["error"]["status"] == "NOT_FOUND"


def test_draining_returns_429_across_protocols(service):
    _engine, model, urls, key, _ = service
    model.drain()
    try:
        r_oai = httpx.post(
            urls["openai"] + "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model.id,
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
            },
            trust_env=False,
        )
        assert r_oai.status_code == 429
        assert r_oai.json()["error"]["type"] == "rate_limit_error"

        r_anth = httpx.post(
            urls["anthropic"] + "/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={
                "model": model.id,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
            },
            trust_env=False,
        )
        assert r_anth.status_code == 429
        assert r_anth.json()["error"]["type"] == "rate_limit_error"

        r_gem = httpx.post(
            f"{urls['gemini']}/v1beta/models/{model.id}:generateContent",
            headers={"x-goog-api-key": key},
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            trust_env=False,
        )
        assert r_gem.status_code == 429
        assert r_gem.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    finally:
        model.resume()

    # Service resumes cleanly after drain().
    r_ok = httpx.post(
        urls["openai"] + "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model.id,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        },
        trust_env=False,
    )
    assert r_ok.status_code == 200
    assert time.monotonic() > 0
