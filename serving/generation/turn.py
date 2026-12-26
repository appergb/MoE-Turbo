"""Single local use case shared by the wire protocols and the native Python API."""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from threading import BoundedSemaphore, Event, Lock

from .ports import (
    Answer,
    ChatCodec,
    Completion,
    Delta,
    Encoded,
    Executor,
    Generation,
    Measurements,
    Media,
    Projection,
)


class CapacityError(ValueError):
    pass


class Busy(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


class InvalidAnswer(RuntimeError):
    pass


@dataclass(frozen=True)
class Request:
    messages: list[dict]
    tools: list[dict] = field(default_factory=list)
    effort: str = "high"
    preserve_thinking: bool = True
    limit: int | None = None
    sampling: dict = field(default_factory=dict)
    stops: tuple[str, ...] = ()
    required: str | None = None
    parallel: bool = True
    grammar: tuple | None = None

    def __post_init__(self):
        if not self.messages:
            raise ValueError("At least one input message is required")
        if self.effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("Unsupported reasoning effort")
        if self.limit is not None and (type(self.limit) is not int or self.limit < 1):
            raise ValueError("The output token limit must be a positive integer")
        if any(not isinstance(x, str) or not x for x in self.stops):
            raise ValueError("Stop sequences must be nonempty strings")
        for key, value in self.sampling.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {key}")
        names = [tool.get("name") for tool in self.tools]
        if any(not n or not isinstance(n, str) for n in names) or len(set(names)) != len(names):
            raise ValueError("Function names must be present and unique")
        if self.required and (not names or self.required != "*" and self.required not in names):
            raise ValueError("A required function must be declared")


@dataclass(frozen=True)
class Turn:
    request: Request
    encoded: Encoded
    projection: Projection
    limit: int
    cancel: Event


class StopFilter:
    def __init__(self, sequences: tuple[str, ...]):
        self.stops = sequences
        self.tail = ""
        self.match = None

    def feed(self, text: str) -> str:
        if not self.stops:
            return text
        value = self.tail + text
        self.tail = ""
        found = [(i, s) for s in self.stops if (i := value.find(s)) >= 0]
        if found:
            i, self.match = min(found, key=lambda x: x[0])
            return value[:i]
        # Only a proper prefix of a stop can cross a token boundary.
        keep = max(
            (
                n
                for s in self.stops
                for n in range(1, min(len(s), len(value) + 1))
                if value.endswith(s[:n])
            ),
            default=0,
        )
        if keep:
            self.tail = value[-keep:]
            return value[:-keep]
        return value

    def drain(self) -> list[Delta]:
        pending, self.tail = self.tail, ""
        return [Delta("content", pending)] if pending else []


def _accepted(fn, names):
    """Keyword names accepted by an optional observation hook, or that are usable."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return frozenset()
    if any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
        return frozenset(names)
    return frozenset(
        name
        for name in names
        if name in parameters and parameters[name].kind != inspect.Parameter.POSITIONAL_ONLY
    )


class _Hooks:
    """Optional fine-grained measurements; legacy begin/end objects keep working."""

    def __init__(self, measurements):
        self.wait = getattr(measurements, "wait", None)
        self.pending = getattr(measurements, "pending", None)
        self.draining = getattr(measurements, "draining", None)
        self.progress = None
        progress = getattr(measurements, "progress", None)
        if callable(progress):
            accepted = _accepted(progress, ("observation", "output", "read", "body"))
            if accepted:
                self.progress = (progress, accepted)
        end = measurements.end
        self.end = (end, _accepted(end, ("body", "observation")))


def _body_delta(delta: Delta) -> bool:
    if delta.kind == "reasoning":
        return False
    if delta.kind == "content":
        return bool(delta.text)
    return delta.call is not None or bool(delta.text)


class LocalModel:
    def __init__(
        self,
        model: str,
        codec: ChatCodec,
        executor: Executor,
        media: Media,
        measurements: Measurements,
        queue_size: int = 32,
        *,
        clock=None,
    ):
        self.id = model
        self.codec = codec
        self.executor = executor
        self.media = media
        self.measurements = measurements
        self._hooks = _Hooks(measurements)
        self._clock = clock if clock is not None else (lambda: time.monotonic())
        self.capacity = executor.capacity
        self._admission = BoundedSemaphore(queue_size + executor.slots)
        self._slots = BoundedSemaphore(executor.slots)
        self._gate = Lock()
        self._accepting = True
        self._requests = set()

    @property
    def pending(self):
        with self._gate:
            return len(self._requests)

    def _notify_pending(self):
        if callable(self._hooks.pending):
            self._hooks.pending(self.pending)

    def _observe(self, observation, *, output=0, read=0, body=None):
        hook = self._hooks.progress
        if hook is None:
            return
        fn, accepted = hook
        values = {}
        if output and "output" in accepted:
            values["output"] = output
        if read and "read" in accepted:
            values["read"] = read
        if body is not None and "body" in accepted:
            values["body"] = body
        if not values:
            return
        if "observation" in accepted:
            values["observation"] = observation
        fn(**values)

    def _finish(self, observation, seconds, first, stats, cancelled, body):
        fn, accepted = self._hooks.end
        values = {}
        if "body" in accepted:
            values["body"] = body
        if "observation" in accepted:
            values["observation"] = observation
        fn(seconds, first, stats, cancelled, **values)

    def drain(self, *, cancel=False):
        with self._gate:
            self._accepting = False
            if cancel:
                for request in self._requests:
                    request.set()
        if callable(self._hooks.draining):
            self._hooks.draining(True)

    def resume(self):
        with self._gate:
            self._accepting = True
        if callable(self._hooks.draining):
            self._hooks.draining(False)

    @contextmanager
    def prepare(self, request: Request, cancel: Event, *, count=False) -> Iterator[Turn]:
        with self._gate:
            if not self._accepting:
                raise Busy("The service is draining")
            if not self._admission.acquire(False):
                raise Busy("The local queue is full")
            self._requests.add(cancel)
        self._notify_pending()
        try:
            if cancel.is_set():
                raise Cancelled()
            with self.media.project(request.messages, cancel) as projection:
                encoded = self.codec.encode_chat(
                    projection, request.tools, request.effort, request.preserve_thinking
                )
                room = self.capacity - len(encoded.ids)
                limit = request.limit if request.limit is not None else min(8192, room)
                if not count and (limit < 1 or limit > room):
                    raise CapacityError(
                        f"Input ({len(encoded.ids)} tokens) and requested output exceed the active "
                        f"context of {self.capacity} tokens. Input is never shortened."
                    )
                yield Turn(request, encoded, projection, limit, cancel)
        finally:
            with self._gate:
                self._requests.discard(cancel)
                self._admission.release()
            self._notify_pending()

    def count(self, request: Request, cancel: Event) -> int:
        with self.prepare(request, cancel, count=True) as turn:
            return len(turn.encoded.ids)

    def generate(self, turn: Turn) -> Iterator[Delta | Answer]:
        queued_at = self._clock()
        while not self._slots.acquire(timeout=0.1):
            if turn.cancel.is_set():
                raise Cancelled()
        waited = self._clock() - queued_at
        if callable(self._hooks.wait):
            self._hooks.wait(waited)
        start = self._clock()
        first = body = result = None
        observation = self.measurements.begin()
        try:
            if turn.cancel.is_set():
                raise Cancelled()
            for item in self._decode(turn, observation):
                elapsed = self._clock() - start
                if isinstance(item, Delta):
                    if first is None:
                        first = elapsed
                    if body is None and _body_delta(item):
                        body = elapsed
                        self._observe(observation, body=body)
                else:
                    result = item.stats
                yield item
        finally:
            self._slots.release()
            self._finish(
                observation,
                self._clock() - start,
                first,
                result,
                turn.cancel.is_set(),
                body,
            )

    def _decode(self, turn: Turn, observation=None) -> Iterator[Delta | Answer]:
        req = turn.request
        decoder = self.codec.decoder(req.effort != "off", req.tools)
        tokens = calls = 0
        stops = StopFilter(req.stops)
        gen = Generation(
            turn.encoded.ids,
            turn.limit,
            req.sampling,
            turn.cancel,
            turn.projection.file,
            turn.encoded.prefix,
            turn.encoded.pad,
            turn.projection.keys,
            req.grammar,
        )
        final = None
        if turn.cancel.is_set():
            raise Cancelled()
        # Count prompt tokens as provisional fresh input; end() reconciles with stats.read.
        self._observe(observation, read=len(turn.encoded.ids))
        with closing(self.executor.run(gen)) as stream:
            for token in stream:
                if turn.cancel.is_set():
                    raise Cancelled()
                if isinstance(token, Completion):
                    final = token
                    deltas = decoder.finish(token.finish)
                else:
                    tokens += 1
                    self._observe(observation, output=1)
                    deltas = decoder.push(token)
                for event in deltas:
                    if event.kind == "content":
                        if output := stops.feed(event.text):
                            yield Delta("content", output)
                        if stops.match:
                            break
                    else:
                        yield from stops.drain()
                        if event.call:
                            calls += 1
                            if (not req.parallel and calls > 1) or req.required not in (
                                None,
                                "*",
                                event.call.name,
                            ):
                                raise InvalidAnswer("Model returned an unexpected function")
                        yield event
                if stops.match:
                    # Closing the generator signals the engine without cancelling the HTTP stream.
                    if final is None:
                        final = Completion("stop", len(gen.ids), tokens, 0, 0, 0, 0)
                    else:
                        final = replace(final, finish="stop")
                    break
                if final is not None:
                    break
        if turn.cancel.is_set():
            raise Cancelled()
        if final is None:
            raise InvalidAnswer("No terminal completion from the engine")
        if req.required and final.finish == "stop" and not calls:
            raise InvalidAnswer("The requested function call was not produced")
        yield from stops.drain()
        yield Answer(final, stops.match, decoder.reasoning_tokens)

    def close(self):
        try:
            self.media.close()
        finally:
            self.executor.close()
