from __future__ import annotations

import asyncio
import hashlib
import queue
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from serving.generation.ports import Completion, Projection
from windows.launch.composition import Application
from windows.launch.serve import Address, listen


class Scripted:
    slots = 1
    capacity = 32768
    output = "OK"
    delay = 0
    last = None
    reuse = 0
    stopped = 0
    total = 0
    fail_after = None
    outputs = None
    compute_reuse = False

    def __init__(self):
        self.history = []
        self._previous_ids = []

    def run(self, req):
        self.last = req
        self.history.append(req)
        self.total += 1
        text = self.outputs.pop(0) if self.outputs else self.output
        tokens = self.codec.tokenize_segment(text, allow_special=True)
        limit = min(len(tokens), req.limit)
        reused = self.reuse
        if self.compute_reuse:
            matched = 0
            for a, b in zip(self._previous_ids, req.ids, strict=False):
                if a != b:
                    break
                matched += 1
            reused = min(matched, max(0, len(req.ids) - 1))
        self._previous_ids = list(req.ids)
        try:
            for i in range(limit):
                if req.cancel.wait(self.delay):
                    return
                if self.fail_after is not None and i >= self.fail_after:
                    raise RuntimeError("Synthetic engine failure")
                yield tokens[i]
            if self.fail_after is not None and limit <= self.fail_after:
                raise RuntimeError("Synthetic engine failure")
            yield Completion(
                "length" if limit < len(tokens) else "stop",
                len(req.ids),
                limit,
                reused,
                len(req.ids) - reused,
                4,
                20,
            )
        finally:
            self.stopped += 1

    def close(self):
        pass


class Images:
    @contextmanager
    def project(self, messages, cancel):
        counts = []
        keys = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind in ("image", "image_url", "video", "video_url"):
                    counts.append(4)
                    src = part.get("source") or part.get("image_url") or part.get("video_url") or ""
                    if isinstance(src, dict):
                        src = src.get("url") or ""
                    keys.append(hashlib.sha256(str(src).encode("utf-8")).hexdigest()[:16])
        yield Projection(messages, tuple(counts), tuple(keys))

    def close(self):
        pass


@pytest.fixture(scope="session")
def network():
    root = Path(__file__).resolve().parents[2]
    app = Application(root)
    if not app.source.is_dir() and (root / ".work/polystrata/terminal").is_dir():
        app.source = root / ".work/polystrata"
    if (
        not (app.source / "terminal/serve/server.py").exists()
        or not (app.model / "encoder/tiktoken.model").exists()
    ):
        pytest.skip("SDK tests require the pinned PolyStrata and Qwen encoding assets")
    first, second = secrets.token_urlsafe(25), secrets.token_urlsafe(25)
    engine = Scripted()
    local, apps = app.bind(engine, {"a": first, "b": second}, media=Images())
    engine.codec = local.codec
    stop = asyncio.Event()
    ready = queue.Queue()

    def run():
        async def start():
            loop = asyncio.get_running_loop()
            await listen(
                apps,
                [Address(k, "127.0.0.1", 0) for k in apps],
                stop,
                ready=lambda urls: ready.put((loop, urls)),
            )

        asyncio.run(start())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    loop, urls = ready.get(timeout=15)
    try:
        yield engine, local, urls, first, second
    finally:
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=15)
        local.close()
        assert not thread.is_alive()


@pytest.fixture
def service(network):
    engine = network[0]
    engine.output = "你好 👋, hello"
    engine.delay = 0
    engine.reuse = 0
    engine.fail_after = None
    engine.outputs = None
    engine.compute_reuse = False
    engine.history.clear()
    engine._previous_ids = []
    yield network
    engine.delay = 0
    engine.fail_after = None
    engine.outputs = None
    engine.compute_reuse = False
    # A cancelled stream may be releasing its socket during teardown.
    deadline = time.monotonic() + 1
    while engine.total > engine.stopped and time.monotonic() < deadline:
        time.sleep(0.01)
