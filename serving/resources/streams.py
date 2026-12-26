"""Bounded, thread-safe, in-memory resumable event streams for background resources."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from typing import Protocol


class StreamUnavailable(ValueError):
    """Raised when a resource has no resumable event stream or the cursor is outside retention."""


class Subscription(Protocol):
    """Transport-facing pull/wakeup contract (keeps HTTP transport decoupled from storage)."""

    def pull(self) -> tuple[list[bytes], bool]: ...

    def listen(self, callback: Callable[[], None]) -> None: ...

    def unlisten(self, callback: Callable[[], None]) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class _EventRecord:
    cursor: int | str
    payload: bytes


class EventStream:
    """Contiguous suffix of pre-encoded event frames shared across concurrent subscribers.

    All mutating and reading methods MUST be called while holding the owning store's lock.
    """

    def __init__(self) -> None:
        self._events: deque[_EventRecord] = deque()
        self._cursors: dict[int | str, int] = {}
        self._base_index: int = 0
        self._bytes: int = 0
        self._trimmed: bool = False
        self._done: bool = False
        self._listeners: set[Callable[[], None]] = set()

    @property
    def bytes(self) -> int:
        return self._bytes

    @property
    def done(self) -> bool:
        return self._done

    @property
    def trimmed(self) -> bool:
        return self._trimmed

    def can_trim(self) -> bool:
        return bool(self._events)

    def trim_oldest(self) -> int:
        record = self._events.popleft()
        self._cursors.pop(record.cursor, None)
        self._base_index += 1
        self._bytes -= len(record.payload)
        self._trimmed = True
        return len(record.payload)

    def drop_all(self, *, advance: int = 0) -> int:
        freed = self._bytes
        self._base_index += len(self._events) + advance
        self._events.clear()
        self._cursors.clear()
        self._bytes = 0
        self._trimmed = True
        return freed

    def append(self, cursor: int | str, payload: bytes) -> None:
        idx = self._base_index + len(self._events)
        self._events.append(_EventRecord(cursor, payload))
        self._cursors[cursor] = idx
        self._bytes += len(payload)

    def resolve_start(self, after: int | str | None) -> int:
        if after is None:
            if self._trimmed:
                raise StreamUnavailable(
                    "Earlier events for this stream are no longer retained in memory"
                )
            return 0
        pos = self._cursors.get(after)
        if pos is not None:
            return pos + 1
        if self._trimmed:
            raise StreamUnavailable(
                "Requested event cursor is unknown or no longer retained in memory"
            )
        raise StreamUnavailable("Unknown event cursor")

    def close(self) -> list[Callable[[], None]]:
        self._done = True
        return list(self._listeners)

    def snapshot_listeners(self) -> list[Callable[[], None]]:
        return list(self._listeners)

    def add_listener(self, callback: Callable[[], None]) -> None:
        if not self._done:
            self._listeners.add(callback)

    def remove_listener(self, callback: Callable[[], None]) -> None:
        self._listeners.discard(callback)


class StreamSubscription:
    """Zero-copy cursor over a shared EventStream."""

    def __init__(self, lock: RLock, stream: EventStream, start_index: int) -> None:
        self._lock = lock
        self._stream = stream
        self._next_index = start_index
        self._closed = False

    def pull(self) -> tuple[list[bytes], bool]:
        with self._lock:
            if self._closed:
                return [], True
            stream = self._stream
            if self._next_index < stream._base_index:
                # Subscriber fell behind the bounded ring buffer; end cleanly instead of skipping.
                self._closed = True
                return [], True
            offset = self._next_index - stream._base_index
            total = len(stream._events)
            if offset < total:
                batch = [stream._events[i].payload for i in range(offset, total)]
                self._next_index = stream._base_index + total
                return batch, stream.done
            return [], stream.done

    def listen(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if not self._closed:
                self._stream.add_listener(callback)

    def unlisten(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._stream.remove_listener(callback)

    def close(self) -> None:
        with self._lock:
            self._closed = True


def notify_listeners(listeners: list[Callable[[], None]]) -> None:
    for callback in listeners:
        try:
            callback()
        except Exception as exc:  # noqa: BLE001 - listener wakeup must never break producer
            logging.getLogger("moe-turbo").debug(
                "Stream listener notification skipped (%s)", type(exc).__name__
            )
