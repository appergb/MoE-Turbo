"""Bounded anonymous observations. The collector never receives prompts or credentials."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from threading import Lock

from monitoring.health.trace import EngineTrace
from serving.generation.ports import Completion

HISTORY_SECONDS = 900


@dataclass
class _Observation:
    read: int = 0
    output: int = 0
    body: float | None = None
    queue: float = 0.0
    buckets: dict[int, list[int]] = field(default_factory=dict)


class Meters:
    def __init__(
        self,
        clock=time.monotonic,
        history=180,
        *,
        wall=None,
        trace=None,
        load_s: float | None = None,
        warm_s: float | None = None,
    ):
        self._clock = clock
        self._wall = wall if wall is not None else (lambda: time.time())
        self._born = clock()
        self._lock = Lock()
        self._samples = deque(maxlen=history)
        self._series: dict[int, list[int]] = {}
        self._busy = self._pending = self._succeeded = self._errors = self._cancelled = 0
        self._read = self._reused = self._output = 0
        self._last = None
        self._origin: int | None = None
        self._local = threading.local()
        self._draining = False
        self._load_s = load_s
        self._warm_s = warm_s
        self._trace = (
            trace if isinstance(trace, EngineTrace) or trace is None else EngineTrace(trace)
        )

    def _observations(self) -> list[_Observation]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def _current(self, observation=None) -> _Observation | None:
        if isinstance(observation, _Observation):
            return observation
        stack = getattr(self._local, "stack", None)
        return stack[-1] if stack else None

    def pending(self, count: int) -> None:
        with self._lock:
            self._pending = max(0, int(count))

    def draining(self, value: bool = True) -> None:
        with self._lock:
            self._draining = bool(value)

    def timings(self, *, load_s: float | None = None, warm_s: float | None = None) -> None:
        with self._lock:
            if load_s is not None:
                self._load_s = float(load_s)
            if warm_s is not None:
                self._warm_s = float(warm_s)

    def attach_trace(self, source) -> None:
        trace = source if isinstance(source, EngineTrace) or source is None else EngineTrace(source)
        with self._lock:
            self._trace = trace

    def wait(self, seconds: float) -> None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            self._local.wait = 0.0
            return
        if not math.isfinite(seconds) or seconds <= 0:
            self._local.wait = 0.0
            return
        self._local.wait = float(seconds)

    def begin(self):
        with self._lock:
            self._busy += 1
        observation = _Observation(queue=max(0.0, float(getattr(self._local, "wait", 0.0))))
        self._local.wait = 0.0
        self._observations().append(observation)
        return observation

    def _bucket(self, second: int) -> list[int]:
        bucket = self._series.get(second)
        if bucket is None:
            bucket = self._series[second] = [0, 0]
            if self._origin is None:
                self._origin = second
            self._prune(second)
        return bucket

    def _prune(self, now_second: int) -> None:
        cutoff = now_second - HISTORY_SECONDS
        for key in [key for key in self._series if key <= cutoff]:
            del self._series[key]

    @staticmethod
    def _count(value) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0
        if not math.isfinite(value) or value <= 0:
            return 0
        return int(value)

    def progress(
        self,
        *,
        output: int = 0,
        read: int = 0,
        body: float | None = None,
        observation=None,
    ) -> None:
        output = self._count(output)
        read = self._count(read)
        if body is not None:
            if (
                isinstance(body, bool)
                or not isinstance(body, (int, float))
                or not math.isfinite(body)
                or body < 0
            ):
                body = None
            else:
                body = float(body)
        if not output and not read and body is None:
            return
        with self._lock:
            current = self._current(observation)
            if current is None:
                return
            if body is not None and current.body is None:
                current.body = body
            if output or read:
                second = int(self._wall())
                bucket = self._bucket(second)
                bucket[0] += read
                bucket[1] += output
                current.read += read
                current.output += output
                self._read += read
                self._output += output
                contributed = current.buckets.setdefault(second, [0, 0])
                contributed[0] += read
                contributed[1] += output

    def _remove_provisional(self, observation: _Observation) -> None:
        for second, (read, output) in observation.buckets.items():
            bucket = self._series.get(second)
            if bucket is None:
                continue
            bucket[0] = max(0, bucket[0] - read)
            bucket[1] = max(0, bucket[1] - output)
            if not bucket[0] and not bucket[1]:
                del self._series[second]

    def _reconcile(self, observation: _Observation, index: int, difference: int, now: int) -> None:
        if not difference:
            return
        if difference > 0:
            bucket = self._bucket(now)
            bucket[index] += difference
            return
        need = -difference
        for second in sorted(observation.buckets, reverse=True):
            if need <= 0:
                break
            bucket = self._series.get(second)
            if bucket is None:
                continue
            take = min(need, bucket[index])
            bucket[index] -= take
            need -= take
            if not bucket[0] and not bucket[1]:
                del self._series[second]
        if need > 0:
            for second in sorted(self._series, reverse=True):
                bucket = self._series[second]
                take = min(need, bucket[index])
                bucket[index] -= take
                need -= take
                if not bucket[0] and not bucket[1]:
                    del self._series[second]
                if need <= 0:
                    break

    def end(
        self,
        seconds: float,
        first: float | None,
        stats: Completion | None,
        cancelled: bool,
        *,
        body: float | None = None,
        observation=None,
    ):
        if isinstance(observation, _Observation):
            stack = getattr(self._local, "stack", None)
            if stack:
                try:
                    stack.remove(observation)
                except ValueError:
                    pass
            current = observation
        else:
            stack = getattr(self._local, "stack", None)
            current = stack.pop() if stack else _Observation()
        if (
            body is not None
            and current.body is None
            and (
                not isinstance(body, bool)
                and isinstance(body, (int, float))
                and math.isfinite(body)
                and body >= 0
            )
        ):
            current.body = float(body)
        now = int(self._wall())
        with self._lock:
            self._busy = max(0, self._busy - 1)
            if stats is None:
                self._remove_provisional(current)
                self._read = max(0, self._read - current.read)
                self._output = max(0, self._output - current.output)
                if cancelled:
                    self._cancelled += 1
                else:
                    self._errors += 1
                return
            read = max(0, int(stats.read))
            output = max(0, int(stats.output_tokens))
            read_delta = read - current.read
            output_delta = output - current.output
            self._reconcile(current, 0, read_delta, now)
            self._reconcile(current, 1, output_delta, now)
            self._succeeded += 1
            self._read = max(0, self._read + read_delta)
            self._reused += stats.reused
            self._output = max(0, self._output + output_delta)
            self._last = asdict(stats)
            queue = current.queue
            infer = seconds
            queue_ms = round(queue * 1000, 2)
            infer_ms = round(infer * 1000, 2)
            self._samples.append(
                {
                    "number": self._succeeded,
                    "input": stats.prompt_tokens,
                    "reused": stats.reused,
                    "output": stats.output_tokens,
                    "time": round(self._clock() - self._born, 3),
                    "queue_ms": queue_ms,
                    "infer_ms": infer_ms,
                    "total_ms": round(queue_ms + infer_ms, 2),
                    "ttft_ms": round(first * 1000, 2) if first is not None else None,
                    "body_ms": round(current.body * 1000, 2) if current.body is not None else None,
                    "prefill": _rate(
                        min(stats.read, stats.prompt_tokens - stats.reused), stats.prefill_ms
                    ),
                    "decode": _rate(stats.output_tokens, stats.decode_ms),
                    "prefix": _pct(stats.reused, stats.prompt_tokens),
                    "draft": _pct(stats.accepted, stats.offered),
                    "experts": _pct(stats.expert_hits, stats.expert_requests),
                }
            )

    def snapshot(self):
        engine = self._trace.snapshot() if self._trace is not None else {}
        with self._lock:
            now = self._wall()
            second = int(now)
            self._prune(second)
            samples = list(self._samples)
            ttft = sorted(x["ttft_ms"] for x in samples if x["ttft_ms"] is not None)
            series = []
            if self._series:
                start = max(self._origin, second - HISTORY_SECONDS + 1)
                for at in range(start, second + 1):
                    values = self._series.get(at)
                    series.append(
                        (at, int(values[0]) if values else 0, int(values[1]) if values else 0)
                    )
            active = self._busy
            return {
                "now": round(now, 3),
                "uptime_s": int(self._clock() - self._born),
                "active": active,
                "queued": max(0, self._pending - active),
                "status": "draining" if self._draining else ("busy" if active else "online"),
                "completed": self._succeeded,
                "errors": self._errors,
                "cancelled": self._cancelled,
                "read": self._read,
                "reused": self._reused,
                "tokens": self._output,
                "prefix_pct": _pct(self._reused, self._read + self._reused),
                "ttft_p95": ttft[math.ceil(0.95 * len(ttft)) - 1] if ttft else None,
                "load_s": self._load_s,
                "warm_s": self._warm_s,
                "samples": samples,
                "last": self._last,
                "series": series,
                "engine": engine,
            }


def _rate(n, ms):
    return round(n * 1000 / ms, 2) if n > 0 and ms > 0 else None


def _pct(a, b):
    return round(100 * a / b, 2) if b > 0 else None
