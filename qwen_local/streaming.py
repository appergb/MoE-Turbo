"""Incremental conversion of Qwen4 control-delimited turns to public API channels."""

import codecs
import json
import re

from qwen_local.lowbit_engine import Decode


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class ToolDeltas:
    """Emit only irreversible JSON prefixes. The checkpoint parser validates the full call.

    A Qwen function uses <parameter=k> lines. String data (especially code)
    can be forwarded immediately except for a possible trailing XML delimiter.
    Ambiguous scalar, object and array types need their full value first.
    """

    function = re.compile(r"^\r?\n<function=([^\r\n>]+)>\r?\n")
    param = re.compile(r"^<parameter=([^\r\n>]+)>\r?\n")
    end = re.compile(r"\r?\n</parameter>")
    tail = len("\r\n</parameter>")

    def __init__(self, tools, sink):
        self.schema = {
            t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools
        }
        self.sink = sink
        self.reset()

    def reset(self):
        self.buf = ""
        self.name = None
        self.key = None
        self.string = False
        self.keys = set()
        self.disabled = False

    def feed(self, text):
        if self.disabled:
            return
        self.buf += text
        if self.name is None:
            match = self.function.match(self.buf)
            if not match:
                if len(self.buf) > 512:
                    self.disabled = True
                return
            self.name = match[1]
            if self.name not in self.schema:
                self.disabled = True
                return
            self.buf = self.buf[match.end() :]
            self.sink.begin_tool(self.name)
        while self.buf:
            if self.key is None:
                self.buf = self.buf.lstrip("\r\n")
                match = self.param.match(self.buf)
                if not match:
                    if len(self.buf) > 512 or self.buf.startswith("</function>"):
                        self.disabled = True
                    return
                self.key = match[1]
                if self.key in self.keys:
                    self.disabled = True
                    return
                spec = self.schema[self.name].get(self.key)
                self.string = isinstance(spec, dict) and spec.get("type") == "string"
                prefix = ("," if self.keys else "{") + encoded(self.key) + ":"
                self.keys.add(self.key)
                self.sink.tool_delta(prefix + ('"' if self.string else ""))
                self.buf = self.buf[match.end() :]
            match = self.end.search(self.buf)
            if not match:
                if self.string and len(self.buf) > self.tail:
                    self.sink.tool_delta(encoded(self.buf[: -self.tail])[1:-1])
                    self.buf = self.buf[-self.tail :]
                return
            value = self.buf[: match.start()]
            if self.string:
                self.sink.tool_delta(encoded(value)[1:])
            else:
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
                self.sink.tool_delta(encoded(value))
            self.key = None
            self.buf = self.buf[match.end() :]


class TokenStream(Decode):
    """Split at control IDs, never at literal tags in code or partial UTF-8 bytes."""

    def __init__(self, tok, effort, on_text, tick, *, sink=None, tools=()):
        super().__init__(tok, effort, stream=False)
        self.on_text = on_text
        self.sink = sink
        self.tick = tick
        self.tool = False
        self.in_tool = False
        self.sent_text = False
        self.utf8 = codecs.getincrementaldecoder("utf8")(errors="replace")
        self.fragments = ToolDeltas(tools, sink) if tools and sink else None

    def result(self, begin):
        # A token budget can end in the middle of a UTF-8 character. Flush
        # the same replacement character the final tokenizer decode uses.
        self._emit(self.utf8.decode(b"", final=True), self.answer is None)
        return super().result(begin)

    def _emit(self, chunk, thinking):
        if not chunk:
            return
        if thinking:
            if self.sink:
                self.sink.reasoning(chunk)
        elif self.in_tool and self.fragments:
            self.fragments.feed(chunk)
        elif not self.tool and self.on_text:
            self.sent_text = True
            self.on_text(chunk)

    def token(self, token):
        thinking = self.answer is None
        super().token(token)
        if self.tick:
            self.tick(len(self.ids))
        if not self.on_text and not self.sink:
            if not thinking and token == 248058:
                self.tool = True
            return
        if token in (248044, 248046, 248069) or (not thinking and token in (248058, 248059)):
            self._emit(self.utf8.decode(b"", final=True), thinking)
            self.utf8.reset()
            if token == 248069 and thinking and self.sink:
                self.sink.end_reasoning()
            if not thinking and token == 248058:
                self.tool = self.in_tool = True
                if self.fragments:
                    self.fragments.reset()
            if not thinking and token == 248059:
                self.in_tool = False
            return
        self._emit(self.utf8.decode(self.tok.model.decode_single_token_bytes(token)), thinking)
