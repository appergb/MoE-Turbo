"""Direct in-process generation over the application's local model runtime."""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from threading import Event, Lock
from typing import TYPE_CHECKING, Any, Literal, Self

from inference.placement.plan import Plan
from serving.generation.constraints import Formats, Prepared
from serving.generation.constraints import effort as normalize_effort
from serving.generation.constraints import sampling as normalize_sampling
from serving.generation.constraints import stops as normalize_stops
from serving.generation.ports import Action, Answer, Completion
from serving.generation.turn import LocalModel

if TYPE_CHECKING:
    from .chat import Chat


@dataclass(frozen=True)
class Reply:
    """One completed assistant turn with its deltas, tool calls and engine stats."""

    text: str
    reasoning: str
    tool_calls: tuple[Action, ...]
    finish: str
    stop_sequence: str | None
    stats: Completion
    reasoning_tokens: int

    def __str__(self) -> str:
        return self.text

    def message(self) -> dict:
        """Return the assistant turn in the canonical chat message format."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments, ensure_ascii=False, allow_nan=False
                        ),
                    },
                }
                for call in self.tool_calls
            ]
        return message


@dataclass(frozen=True)
class Chunk:
    """One incremental stream event; the final `done` chunk carries the Reply."""

    kind: Literal["text", "reasoning", "tool_call", "done"]
    text: str = ""
    call: Action | None = None
    reply: Reply | None = None


class _ActiveStream:
    """Serialize generator advancement and shutdown, without blocking cancellation."""

    def __init__(self, chunks: Generator[Chunk, None, None], cancel: Event):
        self.cancel = cancel
        self._chunks = chunks
        self._lock = Lock()

    def advance(self) -> Chunk | None:
        with self._lock:
            return next(self._chunks, None)

    def close(self) -> None:
        with self._lock:
            self._chunks.close()


def _conversation(messages: str | Sequence[Mapping[str, Any]]) -> list[dict]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, Sequence) and not isinstance(messages, (bytes, bytearray)):
        items = [dict(message) if isinstance(message, Mapping) else message for message in messages]
        if all(isinstance(message, dict) for message in items):
            return items
    raise TypeError("messages must be a string or a sequence of message mappings")


def _tool_definitions(tools: Sequence[Mapping[str, Any]] | None) -> list[dict]:
    definitions = []
    for tool in tools or ():
        if not isinstance(tool, Mapping):
            raise TypeError("Each tool must be a mapping")
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            definitions.append(dict(tool["function"]))
        else:
            definitions.append(dict(tool))
    return definitions


class Model:
    """The loaded local model; create it with `moe_turbo.load()`."""

    def __init__(self, runtime: LocalModel, formats: Formats, plan: Plan):
        self.runtime = runtime
        self.plan = plan
        self.id = runtime.id
        self.capacity = runtime.capacity
        self._formats = formats
        self._closed = False
        self._gate = Lock()
        self._active: set[_ActiveStream] = set()

    @property
    def closed(self) -> bool:
        return self._closed

    def stream(
        self,
        messages: str | Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tools: bool = True,
        effort: str = "high",
        preserve_thinking: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        stop: str | Sequence[str] | None = None,
        cancel: Event | None = None,
    ) -> Generator[Chunk, None, None]:
        """Yield text, reasoning and tool-call chunks, then one `done` chunk.

        A string is sent as a single user message; a message sequence is encoded
        as-is. Passing `cancel` lets another thread stop generation, and closing
        the returned iterator early also cancels it.
        """
        if self._closed:
            raise RuntimeError("Model is closed")
        if cancel is not None and not isinstance(cancel, Event):
            raise TypeError("cancel must be a threading.Event")
        prepared = self._prepare(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tools=parallel_tools,
            effort=effort,
            preserve_thinking=preserve_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stop=stop,
        )
        return self._run(prepared, cancel)

    def generate(self, messages: str | Sequence[Mapping[str, Any]], **options: Any) -> Reply:
        """Return the completed Reply; accepts the same options as `stream`."""
        reply = None
        events = self.stream(messages, **options)
        try:
            for chunk in events:
                if chunk.kind == "done":
                    reply = chunk.reply
        finally:
            events.close()
        if reply is None:
            raise RuntimeError("Generation finished without a reply")
        return reply

    def chat(
        self,
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **options: Any,
    ) -> Chat:
        """Start a multi-turn conversation bound to this model."""
        from .chat import Chat

        return Chat(self, system=system, tools=tools, **options)

    def close(self) -> None:
        """Cancel all streams before releasing the engine and media resources."""
        with self._gate:
            if self._closed:
                return
            self._closed = True
            streams, self._active = self._active, set()
        with ExitStack() as cleanup:
            cleanup.callback(self.runtime.close)
            # Signal every queued and running request before waiting for any one of them.
            for stream in streams:
                stream.cancel.set()
                cleanup.callback(stream.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _prepare(
        self,
        messages: str | Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | Mapping[str, Any] | None,
        parallel_tools: bool,
        effort: str,
        preserve_thinking: bool,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        min_p: float | None,
        frequency_penalty: float | None,
        presence_penalty: float | None,
        repeat_penalty: float | None,
        seed: int | None,
        stop: str | Sequence[str] | None,
    ) -> Prepared:
        return self._formats.request(
            _conversation(messages),
            _tool_definitions(tools),
            choice=tool_choice,
            parallel=parallel_tools,
            effort=normalize_effort(effort),
            preserve_thinking=preserve_thinking,
            limit=max_tokens,
            sampling=normalize_sampling(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "frequency_penalty": frequency_penalty,
                    "presence_penalty": presence_penalty,
                    "repeat_penalty": repeat_penalty,
                    "seed": seed,
                }
            ),
            stops=normalize_stops(stop),
        )

    def _run(self, prepared: Prepared, cancel: Event | None) -> Generator[Chunk, None, None]:
        event = cancel if cancel is not None else Event()
        stream = _ActiveStream(self._chunks(prepared, event), event)
        with self._gate:
            if self._closed:
                raise RuntimeError("Model is closed")
            self._active.add(stream)
        try:
            with closing(stream):
                while (chunk := stream.advance()) is not None:
                    if chunk.kind == "done":
                        break
                    yield chunk
        finally:
            with self._gate:
                self._active.discard(stream)
        # A consumer may retain the iterator indefinitely after receiving the reply.
        if chunk is not None:
            yield chunk

    def _chunks(self, prepared: Prepared, event: Event) -> Generator[Chunk, None, None]:
        done = False
        with self.runtime.prepare(prepared.request, event) as turn:
            events = self._formats.checked(prepared, self.runtime.generate(turn))
            try:
                text: list[str] = []
                reasoning: list[str] = []
                calls: list[Action] = []
                for item in events:
                    if isinstance(item, Answer):
                        reply = Reply(
                            "".join(text),
                            "".join(reasoning),
                            tuple(calls),
                            item.stats.finish,
                            item.stop_sequence,
                            item.stats,
                            item.reasoning_tokens,
                        )
                        done = True
                        yield Chunk("done", reply=reply)
                        return
                    if item.call is not None:
                        calls.append(item.call)
                        yield Chunk("tool_call", call=item.call)
                    elif item.kind == "reasoning":
                        reasoning.append(item.text)
                        yield Chunk("reasoning", text=item.text)
                    else:
                        text.append(item.text)
                        yield Chunk("text", text=item.text)
            except GeneratorExit:
                if not done:
                    event.set()
                raise
            finally:
                events.close()
