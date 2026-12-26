"""Multi-turn conversation history over a loaded Model."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from serving.generation.ports import Action

from .media import image as image_part
from .model import Chunk, Reply

if TYPE_CHECKING:
    from .model import Model


def _image_sources(images: Any) -> list[Any]:
    if images is None:
        return []
    if isinstance(images, (str, bytes, bytearray, memoryview, Mapping, os.PathLike)):
        return [images]
    return list(images)


class Chat:
    """Accumulates user, assistant and tool turns for repeated requests."""

    def __init__(
        self,
        model: Model,
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **options: Any,
    ):
        self.model = model
        self.tools = tuple(tools or ())
        self.options = options
        self.messages: list[dict] = []
        if system is not None:
            self.messages.append({"role": "system", "content": system})

    def send(self, content: Any = None, *, images: Any = None, **options: Any) -> Reply:
        """Append a user turn (unless content is None) and return the reply.

        Passing content=None continues from the current history, for example
        after adding tool results with `tool_result`.
        """
        updates = self._updates(content, images)
        history = self.messages + updates
        if not history:
            raise ValueError("At least one message is required")
        reply = self.model.generate(history, **self._options(options))
        self.messages.extend(updates)
        self.messages.append(reply.message())
        return reply

    def stream(self, content: Any = None, *, images: Any = None, **options: Any) -> Iterator[Chunk]:
        """Stream a reply like `Model.stream`; history commits only on `done`."""
        updates = self._updates(content, images)
        history = self.messages + updates
        if not history:
            raise ValueError("At least one message is required")
        events = self.model.stream(history, **self._options(options))
        return self._stream(events, updates)

    def tool_result(self, call: Action, content: Any) -> dict:
        """Append the output of a tool call as a tool message."""
        if not isinstance(call, Action):
            raise TypeError("call must be an Action from Reply.tool_calls")
        if isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, ensure_ascii=False, allow_nan=False)
        message = {"role": "tool", "tool_call_id": call.id, "content": text}
        self.messages.append(message)
        return message

    def _options(self, overrides: Mapping[str, Any]) -> dict:
        options = {**self.options, **overrides}
        if "tools" not in options and self.tools:
            options["tools"] = self.tools
        return options

    def _updates(self, content: Any, images: Any) -> list[dict]:
        sources = _image_sources(images)
        if content is None:
            if sources:
                raise ValueError("Images require text or content parts")
            return []
        if isinstance(content, str):
            if not sources:
                return [{"role": "user", "content": content}]
            parts: list[Any] = [{"type": "text", "text": content}]
        elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
            if sources:
                raise ValueError("Pass images inside content parts or through images=, not both")
            parts = [dict(part) if isinstance(part, Mapping) else part for part in content]
        else:
            raise TypeError("content must be a string, a list of content parts, or None")
        parts.extend(image_part(source) for source in sources)
        return [{"role": "user", "content": parts}]

    def _stream(self, events: Iterator[Chunk], updates: list[dict]) -> Iterator[Chunk]:
        try:
            for chunk in events:
                if chunk.kind == "done":
                    self.messages.extend(updates)
                    self.messages.append(chunk.reply.message())
                yield chunk
        finally:
            events.close()
