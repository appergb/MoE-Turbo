"""The model service owns these ports. No protocol SDK or hardware handles enter here."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from threading import Event
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    ids: list[int]
    limit: int
    sampling: dict
    cancel: Event = field(default_factory=Event)
    media: str | None = None
    prefix: int = 0
    image_pad: int | None = None
    image_keys: tuple[str, ...] = ()
    grammar: tuple | None = None
    request_id: str | None = None


@dataclass(frozen=True)
class Completion:
    finish: str
    prompt_tokens: int
    output_tokens: int
    reused: int
    read: int
    prefill_ms: float
    decode_ms: float
    accepted: int = 0
    offered: int = 0
    expert_hits: int = 0
    expert_requests: int = 0


class Executor(Protocol):
    capacity: int
    slots: int

    def run(self, request: Generation) -> Iterator[int | Completion]: ...
    def close(self) -> None: ...


class Codec(Protocol):
    def render(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str = "high",
        preserve_thinking: bool = True,
    ) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


@dataclass(frozen=True)
class Action:
    name: str
    arguments: dict
    id: str


@dataclass(frozen=True)
class Delta:
    kind: str
    text: str = ""
    call: Action | None = None


@dataclass(frozen=True)
class Answer:
    stats: Completion
    stop_sequence: str | None
    reasoning_tokens: int


class Decoder(Protocol):
    reasoning_tokens: int

    def push(self, token: int) -> list[Delta]: ...
    def finish(self, reason: str) -> list[Delta]: ...


@dataclass(frozen=True)
class Projection:
    messages: list[dict]
    counts: tuple[int, ...] = ()
    keys: tuple[str, ...] = ()
    file: str | None = None


@dataclass(frozen=True)
class Encoded:
    ids: list[int]
    prefix: int
    pad: int | None = None


class ChatCodec(Codec, Protocol):
    def encode_chat(
        self, projection: Projection, tools: list[dict], effort: str, preserve: bool
    ) -> Encoded: ...
    def decoder(self, thinking: bool, tools: list[dict]) -> Decoder: ...


class Media(Protocol):
    def project(
        self, messages: list[dict], cancel: Event
    ) -> AbstractContextManager[Projection]: ...
    def close(self) -> None: ...


class Measurements(Protocol):
    def begin(self) -> None: ...
    def end(
        self, seconds: float, first: float | None, stats: Completion | None, cancelled: bool
    ) -> None: ...
