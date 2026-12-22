"""Incremental conversion of Qwen4 control-delimited turns to public API channels."""

import codecs
import re
from collections import deque

from qwen_local.lowbit_engine import Decode

_STRUCTURED_CHARS = frozenset("|-{}[]:,\"0123456789\t+=─│┌┐└┘├┤┬┴┼")


class LoopGuard:
    """Zero-overhead sliding-window runaway degeneration detector.

    Operates purely on integer token IDs on the hot path and requires sustained
    contiguous verbatim cycling (>= 64 consecutive tokens) or extreme entropy
    collapse (< 10% unique across 128 tokens) so legitimate code, Markdown,
    ASCII diagrams, JSON, and tables never false-trigger.
    """

    def __init__(
        self,
        *,
        window: int = 128,
        min_cycle_tokens: int = 64,
        max_period: int = 32,
        min_unique_ratio: float = 0.10,
        json_mode: bool = False,
    ):
        self.window = window
        self.min_cycle_tokens = min_cycle_tokens
        self.max_period = max_period
        self.min_unique_ratio = min_unique_ratio
        self.json_mode = json_mode
        self.buf: deque[int] = deque(maxlen=window)
        self.counts: dict[int, int] = {}
        self.tripped: str | None = None

    def _is_structured(self, tok) -> bool:
        if self.json_mode:
            return True
        if tok is None:
            return False
        text = tok.model.decode(list(self.buf))
        if not text:
            return False
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 2 and sum(ln.startswith("|") and ln.endswith("|") for ln in lines) * 2 >= len(lines):
            return True
        # Numeric lists can use very few distinct tokenizer IDs while advancing normally.
        numbers = re.findall(r"(?<!\w)[0-9]{1,12}(?!\w)", text)
        if len(numbers) >= 8 and all(int(b) == int(a) + 1 for a, b in zip(numbers[1:-2], numbers[2:-1])):
            return True
        non_ws = [ch for ch in text if not ch.isspace()]
        if not non_ws:
            return False
        return sum(ch in _STRUCTURED_CHARS for ch in non_ws) / len(non_ws) >= 0.45

    @staticmethod
    def _detect_contiguous_cycle(seq: list[int], min_cycle_tokens: int, max_period: int) -> str | None:
        n = len(seq)
        if n < min_cycle_tokens:
            return None
        for period in range(1, min(max_period, n // 3) + 1):
            min_reps = max(3 if period >= 17 else 4, (min_cycle_tokens + period - 1) // period)
            need = period * min_reps
            if n < need:
                continue
            pat = seq[n - period : n]
            matched = True
            for r in range(2, min_reps + 1):
                start = n - r * period
                if seq[start : start + period] != pat:
                    matched = False
                    break
            if matched:
                return f"cycle_{period}x{min_reps}"
        return None

    def feed(self, token_id: int, tok=None, *, in_tool: bool = False) -> str | None:
        if self.tripped is not None:
            return self.tripped
        if len(self.buf) == self.window:
            old = self.buf[0]
            c = self.counts[old] - 1
            if c == 0:
                del self.counts[old]
            else:
                self.counts[old] = c
        self.buf.append(token_id)
        self.counts[token_id] = self.counts.get(token_id, 0) + 1

        if in_tool or self.json_mode:
            return None
        n_buf = len(self.buf)
        reason = None
        if n_buf >= self.min_cycle_tokens:
            seq = list(self.buf)
            reason = self._detect_contiguous_cycle(seq, self.min_cycle_tokens, self.max_period)
        if reason is None and n_buf == self.window and (len(self.counts) / n_buf) < self.min_unique_ratio:
            reason = f"unique_ratio<{self.min_unique_ratio:.2f}"
        if reason is not None and not self._is_structured(tok):
            self.tripped = reason
            return reason
        return None


class TokenStream(Decode):
    def __init__(self, tok, effort, on_text, tick, *, sink=None, loop_guard=None, on_loop=None):
        super().__init__(tok, effort, stream=False)
        self.on_text = on_text
        self.sink = sink
        self.tick = tick
        self.loop_guard = loop_guard
        self.on_loop = on_loop
        self.tool = False
        self.in_tool = False
        self.sent_text = False
        self.utf8 = codecs.getincrementaldecoder("utf8")(errors="replace")

    def result(self, begin):
        self._emit(self.utf8.decode(b"", final=True), self.answer is None)
        return super().result(begin)

    def _emit(self, chunk, thinking):
        if not chunk:
            return
        if thinking:
            if self.sink:
                self.sink.reasoning(chunk)
        elif not self.tool and self.on_text:
            self.sent_text = True
            self.on_text(chunk)

    def token(self, token):
        thinking = self.answer is None
        super().token(token)
        if self.loop_guard is not None and token not in (248044, 248046, 248069, 248058, 248059):
            reason = self.loop_guard.feed(token, self.tok, in_tool=self.in_tool)
            if reason is not None and self.on_loop is not None:
                self.on_loop(reason)
        if self.tick:
            self.tick(len(self.ids))
        if token in (248044, 248046, 248069) or (not thinking and token in (248058, 248059)):
            self._emit(self.utf8.decode(b"", final=True), thinking)
            self.utf8.reset()
            if token == 248069 and thinking and self.sink:
                self.sink.end_reasoning()
            if not thinking and token == 248058:
                self.tool = self.in_tool = True
            if not thinking and token == 248059:
                self.in_tool = False
            return
        if (thinking and self.sink) or (not thinking and not self.tool and self.on_text):
            self._emit(self.utf8.decode(self.tok.model.decode_single_token_bytes(token)), thinking)
