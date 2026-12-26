from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from pathlib import Path

import pytest

from inference.placement.plan import Plan
from inference.placement.settings import configure
from serving.generation.ports import Completion, Projection
from windows.launch.composition import Application

ROOT = Path(__file__).resolve().parents[2]
EMBEDDINGS = "/tmp/moe-turbo-scripted-embeddings.bin"


class Scripted:
    """Deterministic token source standing in for the native engine process."""

    def __init__(self, capacity: int):
        self.slots = 1
        self.capacity = capacity
        self.codec = None
        self.output = "OK"
        self.outputs: deque[str] = deque()
        self.delay = 0.0
        self.reuse = 0
        self.last = None
        self.requests = []
        self.started = 0
        self.completed = 0
        self.stopped = 0
        self.closed = 0

    def run(self, req):
        self.last = req
        self.requests.append(req)
        self.started += 1
        output = self.outputs.popleft() if self.outputs else self.output
        tokens = self.codec.tokenize_segment(output, allow_special=True)
        limit = min(len(tokens), req.limit)
        try:
            for index in range(limit):
                if req.cancel.wait(self.delay):
                    return
                yield tokens[index]
            self.completed += 1
            yield Completion(
                "length" if limit < len(tokens) else "stop",
                len(req.ids),
                limit,
                self.reuse,
                len(req.ids) - self.reuse,
                4.0,
                20.0,
            )
        finally:
            self.stopped += 1

    def close(self):
        self.closed += 1


class FakeMedia:
    """Local projection stand-in: every media part becomes four placeholder tokens."""

    def __init__(self):
        self.calls = []
        self.closed = 0

    @contextmanager
    def project(self, messages, cancel):
        parts = [
            part
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict)
            and part.get("type") in ("image", "image_url", "video", "video_url")
        ]
        self.calls.append(messages)
        yield Projection(
            messages,
            tuple(4 for _ in parts),
            tuple(f"key-{index}" for index in range(len(parts))),
            EMBEDDINGS if parts else None,
        )

    def close(self):
        self.closed += 1


class Rig:
    def __init__(self):
        self.engines: list[Scripted] = []
        self.media: list[FakeMedia] = []
        self.calls: list[dict] = []

    @property
    def engine(self) -> Scripted:
        return self.engines[-1]

    @property
    def fake_media(self) -> FakeMedia:
        return self.media[-1]


@pytest.fixture
def rig(monkeypatch):
    root = ROOT
    source = root / ".work" / "upstream" / "polystrata"
    if not (source / "terminal" / "serve" / "server.py").is_file():
        source = root / ".work" / "polystrata"
    if (
        not (source / "terminal" / "serve" / "server.py").is_file()
        or not (root / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file()
    ):
        pytest.skip("Scripted loading tests need Qwen encoding assets and pinned PolyStrata")

    state = Rig()
    assemble = Application.local

    def local(self, plan, label="native"):
        if self.source == root / ".work/upstream/polystrata":
            self.source = source
        state.calls.append(
            {
                "root": self.root,
                "model": self.model,
                "source": self.source,
                "exe": self.exe,
                "plan": plan,
                "label": label,
            }
        )
        engine = Scripted(plan.context)
        engine.slots = plan.concurrency
        media = FakeMedia()
        monkeypatch.setattr(self, "executor", lambda plan, label: engine)
        monkeypatch.setattr(self, "vision", lambda plan: media)
        runtime, formats = assemble(self, plan, label)
        engine.codec = runtime.codec
        state.engines.append(engine)
        state.media.append(media)
        return runtime, formats

    # Keep scripted turns independent of the developer's installed plan. The
    # installation tests exercise real hardware selection against a temporary root.
    monkeypatch.setattr(Application, "installed_plan", lambda self, opts: configure(Plan(), opts))
    monkeypatch.setattr(Application, "local", local)
    return state
