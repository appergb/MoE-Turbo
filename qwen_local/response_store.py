"""Bounded Responses resources scoped strictly per authenticated tenant."""

import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import parse_qs

from qwen_local.api_protocol import uid
from qwen_local.config import load_config, repo_path
from qwen_local.dispatch import Cancelled
from qwen_local.vision import Picture

RUNTIME_CONFIG = load_config()
MAX_RESPONSE_EVENTS = 4096
TERMINAL_EVENTS = frozenset((
    "response.completed",
    "response.incomplete",
    "response.failed",
))


def inputs(body):
    raw = body.get("input")
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [dict(role="user", content=raw)]
    items = []
    for value in raw:
        item = dict(value)
        if item.get("type", "message") == "message":
            item.setdefault("type", "message")
            if isinstance(item.get("content"), str):
                item["content"] = [dict(type="input_text", text=item["content"])]
        item.setdefault("id", uid("item"))
        items.append(item)
    return items


def weight(x):
    if isinstance(x, Picture):
        return len(x.record) + len(x.source_png or b"")
    if isinstance(x, list):
        return sum(map(weight, x))
    if isinstance(x, dict):
        return sum(map(weight, x.values()))
    return 4 * len(x) if isinstance(x, str) else 32


class Record:
    def __init__(self, job, channel, body, session, auto_session):
        self.job = job
        self.scope = job.scope
        self.session = session
        self.auto_session = auto_session
        self.ident = channel.base["id"]
        self.background = body.get("background", False)
        self.result = dict(channel.base, status="queued" if self.background else "in_progress")
        self.cv = threading.Condition()
        self.done = False
        self.inputs = inputs(body) if body.get("store", True) else []
        self.stream = body.get("stream", False)
        self.ended = False
        self.events = []
        self._event_offset = 0
        self.messages = []
        self.video = None
        self.finished = 0
        self.size = 0
        self._persist = None

    def emit(self, data, event):
        with self.cv:
            self.events.append((data, event))
            self.ended = event in TERMINAL_EVENTS
            while len(self.events) > MAX_RESPONSE_EVENTS:
                drop = next(
                    (index for index, (_, name) in enumerate(self.events)
                     if name not in TERMINAL_EVENTS),
                    None,
                )
                if drop is None:
                    break
                del self.events[drop]
                self._event_offset += 1
            self.cv.notify_all()

    def follow(self, send, keepalive, after=-1):
        cursor = after + 1
        send(None)
        with keepalive():
            while True:
                with self.cv:
                    cursor = max(cursor, self._event_offset)
                    i = cursor - self._event_offset
                    if i >= len(self.events):
                        if self.ended:
                            return
                        self.cv.wait(1)
                        continue
                    data, event = self.events[i]
                send(data, event)
                cursor += 1
                if event in TERMINAL_EVENTS:
                    return

    def complete(self, result, messages=None, video=None):
        persist = None
        with self.cv:
            if self.done:
                return
            if self.job.cancelled.is_set() and result["status"] in ("completed", "incomplete"):
                raise Cancelled
            self.messages = messages or []
            self.video = video
            self.result = result
            self.done = True
            self.finished = time.monotonic()
            self.size = weight(self.messages) + weight(self.inputs) + weight(result) + len(self.events) * 560
            persist = self._persist
            self.cv.notify_all()
        if persist:
            try:
                persist(self)
            except OSError as exc:
                print("response persistence warning", str(exc)[:160], flush=True)

    def cancel(self):
        with self.cv:
            if not self.done:
                self.job.cancelled.set()
                if not self.cv.wait_for(
                    lambda: self.done,
                    timeout=RUNTIME_CONFIG["server"]["cancel_timeout_seconds"],
                ):
                    raise RuntimeError("Cancellation acknowledgement timed out")
            return self.result

    def input_page(self, params):
        args = parse_qs(params)
        items = self.inputs[:]
        if args.get("order", ["desc"])[0] == "desc":
            items.reverse()
        if "after" in args:
            ids = [v["id"] for v in items]
            try:
                offset = ids.index(args["after"][0]) + 1
            except ValueError:
                raise ValueError("Unknown input item in 'after'") from None
            items = items[offset:]
        n = max(1, min(int(args.get("limit", [20])[0]), 100))
        return dict(
            object="list",
            data=items[:n],
            has_more=len(items) > n,
            first_id=items[0]["id"] if items else None,
            last_id=items[:n][-1]["id"] if items else None,
        )


class ResponseStore:
    def __init__(self, path: str | Path | None = None):
        self.lock = threading.RLock()
        self.records = OrderedDict()
        self.path = Path(path) if path is not None else repo_path(RUNTIME_CONFIG["paths"]["response_store_file"])
        self._load()

    @staticmethod
    def _json_safe(value):
        try:
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return False
        return True

    def _snapshot(self, record):
        snapshot = dict(
            version=1,
            ident=record.ident,
            scope=list(record.scope),
            session=record.session,
            auto_session=record.auto_session,
            background=record.background,
            stream=record.stream,
            result=record.result,
            inputs=record.inputs,
            messages=record.messages,
            video=record.video,
            events=[[data, event] for data, event in record.events],
            event_offset=record._event_offset,
        )
        return snapshot if self._json_safe(snapshot) else None

    def _write_locked(self):
        snapshots = []
        for record in self.records.values():
            if record.done:
                snapshot = self._snapshot(record)
                if snapshot is not None:
                    snapshots.append(snapshot)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temp.write_text(json.dumps(snapshots, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temp, self.path)

    @staticmethod
    def _restore(snapshot):
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
            return None
        required = ("ident", "scope", "result", "messages", "inputs", "events")
        if any(key not in snapshot for key in required):
            return None
        record = object.__new__(Record)
        record.job = None
        record.ident = snapshot["ident"]
        record.scope = tuple(snapshot["scope"])
        record.session = snapshot.get("session", "")
        record.auto_session = snapshot.get("auto_session", record.ident)
        record.background = bool(snapshot.get("background"))
        record.stream = bool(snapshot.get("stream"))
        record.result = snapshot["result"]
        record.cv = threading.Condition()
        record.done = True
        record.inputs = snapshot["inputs"]
        record.ended = True
        record.events = [tuple(item) for item in snapshot["events"]]
        record._event_offset = max(0, int(snapshot.get("event_offset", 0)))
        while len(record.events) > MAX_RESPONSE_EVENTS:
            drop = next(
                (index for index, (_, name) in enumerate(record.events)
                 if name not in TERMINAL_EVENTS),
                None,
            )
            if drop is None:
                break
            del record.events[drop]
            record._event_offset += 1
        record.messages = snapshot["messages"]
        record.video = snapshot.get("video")
        record.finished = time.monotonic()
        record.size = weight(record.messages) + weight(record.inputs) + weight(record.result) + len(record.events) * 560
        record._persist = None
        return record

    def _load(self):
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError):
            return
        if not isinstance(raw, list):
            return
        for snapshot in raw:
            record = self._restore(snapshot)
            if record is not None:
                self.records[record.ident] = record

    def _persist_record(self, record):
        with self.lock:
            if record.ident in self.records:
                self._write_locked()

    def prune(self, revoke_lan=False):
        with self.lock:
            used = count = 0
            now = time.monotonic()
            changed = False
            for key, record in reversed(list(self.records.items())):
                if revoke_lan and record.scope[0] == "lan":
                    del self.records[key]
                    changed = True
                elif record.done:
                    used += record.size
                    count += 1
                    if count > 128 or now - record.finished > 3600 or (count > 1 and used > 256 << 20):
                        del self.records[key]
                        changed = True
            if changed:
                self._write_locked()

    def clear(self):
        with self.lock:
            self.records.clear()
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def add(self, record):
        with self.lock:
            self.prune()
            record._persist = self._persist_record if record.background else None
            self.records[record.ident] = record
            if record.done:
                self._write_locked()

    def remove(self, record):
        with self.lock:
            self.records.pop(record.ident, None)
            self._write_locked()

    def lookup(self, ident, scope, session=""):
        with self.lock:
            self.prune()
            record = self.records.get(ident)
            if not record or record.scope != scope or (session and session != record.session):
                raise LookupError("Response unavailable. Resend the input history.")
            self.records.move_to_end(ident)
            return record

    def previous(self, ident, scope, session):
        if not ident:
            return None
        rec = self.lookup(ident, scope, session)
        if rec.result["status"] not in ("completed", "incomplete"):
            raise ValueError("Previous response is not complete")
        return dict(
            id=ident,
            messages=rec.messages,
            video=rec.video,
            auto_session=rec.auto_session,
            session=rec.session,
        )
