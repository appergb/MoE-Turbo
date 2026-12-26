"""Only real control IDs delimit Qwen blocks. Literal markup in code is ordinary text."""

from __future__ import annotations

import codecs
import uuid

from serving.generation.ports import Action, Delta
from serving.generation.turn import InvalidAnswer


class AssistantDecoder:
    def __init__(self, codec, thinking: bool, tools: list[dict], decode_call):
        self._codec = codec
        self._tools = {tool["name"]: tool for tool in tools}
        self._decode_call = decode_call
        self._think = thinking
        self._buffer = None
        self.reasoning_tokens = 0
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._think_close = codec.special["</think>"]
        self._begin = codec.special["<tool_call>"]
        self._end = codec.special["</tool_call>"]
        self._eos = {codec.special["<|im_end|>"], codec.special["<|endoftext|>"]}

    def _flush(self) -> list[Delta]:
        tail = self._utf8.decode(b"", final=True)
        self._utf8.reset()
        return [Delta("reasoning" if self._think else "content", tail)] if tail else []

    def _call(self, ids: list[int]) -> Delta:
        try:
            (parsed,) = self._codec.parse(ids)["tool_calls"]
            schema = self._tools[parsed["name"]]
            arguments = parsed["arguments"]
            if self._decode_call:
                arguments = self._decode_call(self._codec.decode(ids[1:-1]), schema)
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidAnswer("Malformed or undeclared tool call") from exc
        call = Action(parsed["name"], arguments, "call_" + uuid.uuid4().hex[:24])
        return Delta("tool_call", call=call)

    def push(self, token: int) -> list[Delta]:
        if token in self._eos:
            return []
        if self._buffer is not None:
            self._buffer.append(token)
            if token == self._end:
                block, self._buffer = self._buffer, None
                return [self._call(block)]
            return []
        if self._think:
            if token == self._think_close:
                result = self._flush()
                self._think = False
                return result
            self.reasoning_tokens += 1
        elif token == self._begin and self._tools:
            self._buffer = [token]
            return self._flush()
        text = self._utf8.decode(self._codec.bpe.decode_single_token_bytes(token))
        return [Delta("reasoning" if self._think else "content", text)] if text else []

    def finish(self, reason: str) -> list[Delta]:
        if self._buffer is not None and reason != "length":
            raise InvalidAnswer("The response ended inside a tool call")
        return self._flush()
