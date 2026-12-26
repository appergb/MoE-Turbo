"""Ephemeral, account-scoped resources with bounded residency and atomic state transitions."""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Event, RLock

from serving.generation.turn import Busy

from .streams import EventStream, StreamSubscription, StreamUnavailable, notify_listeners


class Missing(LookupError):
    pass


class Conflict(ValueError):
    pass


@dataclass
class _Entry:
    encoded: bytes
    expires: float
    cancel: Event | None
    stream: EventStream | None = None
    finishing: bool = False


class Resources:
    def __init__(
        self,
        max_bytes=128 << 20,
        max_items=2048,
        clock=time.monotonic,
        *,
        max_stream_bytes: int | None = None,
    ):
        self._clock = clock
        self._limit = max_bytes
        self._stream_limit = (
            min(max_bytes, 16 << 20) if max_stream_bytes is None else min(max_bytes, max_stream_bytes)
        )
        self._items = max_items
        self._used = 0
        self._entries = OrderedDict()
        self._lock = RLock()

    @staticmethod
    def _entry_bytes(entry: _Entry) -> int:
        return len(entry.encoded) + (entry.stream.bytes if entry.stream is not None else 0)

    def _drop(self, key):
        entry = self._entries.pop(key)
        self._used -= self._entry_bytes(entry)
        if entry.stream is not None:
            return entry.stream.close()
        return []

    def _expire(self):
        now = self._clock()
        listeners = []
        for key, entry in list(self._entries.items()):
            if entry.expires <= now and entry.cancel is None:
                listeners.extend(self._drop(key))
        return listeners

    def _evict_inactive(self, needed_bytes: int, needed_items: int, *, keep_key=None):
        listeners = self._expire()
        size = self._used + needed_bytes
        count = len(self._entries) + needed_items
        evict = []
        for candidate, entry in self._entries.items():
            if size <= self._limit and count <= self._items:
                break
            if candidate != keep_key and entry.cancel is None:
                evict.append(candidate)
                size -= self._entry_bytes(entry)
                count -= 1
        return evict, size, count, listeners

    def _encode_checked(self, name, value, ttl) -> bytes:
        if (
            not isinstance(name, str)
            or not name
            or type(ttl) not in (int, float)
            or not math.isfinite(ttl)
            or ttl <= 0
        ):
            raise ValueError("Invalid resource identifier or time to live")
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        if len(encoded) > self._limit:
            raise ValueError("Resource exceeds the configured store capacity")
        return encoded

    def put(self, account, kind, name, value, *, ttl=86400, cancel=None):
        encoded = self._encode_checked(name, value, ttl)
        key = (account, kind, name)
        listeners = []
        with self._lock:
            old = self._entries.get(key)
            old_bytes = self._entry_bytes(old) if old else 0
            evict, size, count, exp_listeners = self._evict_inactive(
                len(encoded) - old_bytes, 0 if old else 1, keep_key=key
            )
            listeners.extend(exp_listeners)
            if size > self._limit or count > self._items:
                raise Busy("All resource slots are active")
            for candidate in evict:
                listeners.extend(self._drop(candidate))
            if old is not None:
                self._used -= old_bytes
                if old.stream is not None:
                    listeners.extend(old.stream.close())
            self._entries[key] = _Entry(encoded, self._clock() + ttl, cancel)
            self._entries.move_to_end(key)
            self._used += len(encoded)
        if listeners:
            notify_listeners(listeners)

    def open_stream(self, account, kind, name, value, *, ttl=86400, cancel=None):
        """Create/replace a stored resource with an attached bounded resumable event stream."""
        encoded = self._encode_checked(name, value, ttl)
        key = (account, kind, name)
        listeners = []
        with self._lock:
            old = self._entries.get(key)
            old_bytes = self._entry_bytes(old) if old else 0
            evict, size, count, exp_listeners = self._evict_inactive(
                len(encoded) - old_bytes, 0 if old else 1, keep_key=key
            )
            listeners.extend(exp_listeners)
            if size > self._limit or count > self._items:
                raise Busy("All resource slots are active")
            for candidate in evict:
                listeners.extend(self._drop(candidate))
            if old is not None:
                self._used -= old_bytes
                if old.stream is not None:
                    listeners.extend(old.stream.close())
            self._entries[key] = _Entry(encoded, self._clock() + ttl, cancel, EventStream())
            self._entries.move_to_end(key)
            self._used += len(encoded)
        if listeners:
            notify_listeners(listeners)

    def append_stream(self, account, kind, name, cursor: int | str, payload: bytes) -> None:
        """Append a pre-encoded event frame to an active resource's stream within memory bounds."""
        key = (account, kind, name)
        size = len(payload)
        listeners = []
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.stream is None or entry.stream.done:
                return
            stream = entry.stream
            if size > self._stream_limit or size > self._limit:
                self._used -= stream.drop_all(advance=1)
                listeners.extend(stream.snapshot_listeners())
            else:
                while stream.bytes + size > self._stream_limit and stream.can_trim():
                    self._used -= stream.trim_oldest()
                if self._used + size > self._limit:
                    evict, _, _, exp_listeners = self._evict_inactive(size, 0, keep_key=key)
                    listeners.extend(exp_listeners)
                    for candidate in evict:
                        listeners.extend(self._drop(candidate))
                    while self._used + size > self._limit and stream.can_trim():
                        self._used -= stream.trim_oldest()
                if self._used + size > self._limit:
                    # Cannot fit without exceeding global limit while all other entries are active.
                    self._used -= stream.drop_all(advance=1)
                    listeners.extend(stream.snapshot_listeners())
                else:
                    stream.append(cursor, payload)
                    self._used += size
                    listeners.extend(stream.snapshot_listeners())
        if listeners:
            notify_listeners(listeners)

    def finish_stream(self, account, kind, name, value, *, ttl=86400) -> None:
        """Atomically persist final resource snapshot, release active lock, and close event stream."""
        encoded = self._encode_checked(name, value, ttl)
        key = (account, kind, name)
        listeners = []
        try:
            with self._lock:
                old = self._entries.get(key)
                if old is None:
                    # Fallback if entry was somehow absent: store completed value directly.
                    self.put(account, kind, name, value, ttl=ttl, cancel=None)
                    return
                stream = old.stream
                delta = len(encoded) - len(old.encoded)
                if delta > 0:
                    evict, _, _, exp_listeners = self._evict_inactive(delta, 0, keep_key=key)
                    listeners.extend(exp_listeners)
                    for candidate in evict:
                        listeners.extend(self._drop(candidate))
                    if stream is not None:
                        while self._used + delta > self._limit and stream.can_trim():
                            self._used -= stream.trim_oldest()
                if self._used + delta > self._limit:
                    if stream is not None:
                        listeners.extend(stream.close())
                    raise Busy("All resource slots are active")
                self._used += delta
                old.encoded = encoded
                old.expires = self._clock() + ttl
                old.cancel = None
                self._entries.move_to_end(key)
                if stream is not None:
                    listeners.extend(stream.close())
        finally:
            if listeners:
                notify_listeners(listeners)

    def subscribe_stream(
        self, account, kind, name, *, after: int | str | None = None
    ) -> StreamSubscription:
        """Open a zero-copy subscription to an account-scoped resource's event stream."""
        with self._lock:
            entry = self._get(account, kind, name)
            if entry.stream is None:
                raise StreamUnavailable("This resource does not have a resumable event stream")
            start = entry.stream.resolve_start(after)
            return StreamSubscription(self._lock, entry.stream, start)

    def _get(self, account, kind, name):
        listeners = self._expire()
        if listeners:
            notify_listeners(listeners)
        entry = self._entries.get((account, kind, name))
        if entry is None:
            raise Missing("Unknown or expired resource")
        return entry

    def get(self, account, kind, name):
        with self._lock:
            return json.loads(self._get(account, kind, name).encoded)

    def list(self, account, kind):
        with self._lock:
            listeners = self._expire()
            rows = [
                json.loads(v.encoded)
                for (a, k, _), v in self._entries.items()
                if a == account and k == kind
            ]
        if listeners:
            notify_listeners(listeners)
        return rows

    def update(self, account, kind, name, change, *, ttl=None):
        with self._lock:
            current = self._get(account, kind, name)
            updated = change(json.loads(current.encoded))
            remaining = max(1, current.expires - self._clock()) if ttl is None else ttl
            self.put(account, kind, name, updated, ttl=remaining, cancel=current.cancel)
            return updated

    def begin_finish(self, account, kind, name) -> bool:
        """Stop accepting cancellation and report whether a previous request won the race."""
        with self._lock:
            entry = self._get(account, kind, name)
            entry.finishing = True
            return entry.cancel is not None and entry.cancel.is_set()

    def cancel(self, account, kind, name):
        with self._lock:
            entry = self._get(account, kind, name)
            if not entry.cancel or entry.finishing:
                raise Conflict("The request has already ended")
            entry.cancel.set()
            return json.loads(entry.encoded)

    def remove(self, account, kind, name, *, complete=False):
        listeners = []
        with self._lock:
            entry = self._get(account, kind, name)
            if entry.cancel and not complete:
                raise Conflict("Cancel the active request before deletion")
            listeners = self._drop((account, kind, name))
        if listeners:
            notify_listeners(listeners)

    def clear(self):
        listeners = []
        with self._lock:
            if any(entry.cancel for entry in self._entries.values()):
                raise Conflict("Cannot clear resources while requests are active")
            for entry in self._entries.values():
                if entry.stream is not None:
                    listeners.extend(entry.stream.close())
            self._entries.clear()
            self._used = 0
        if listeners:
            notify_listeners(listeners)
