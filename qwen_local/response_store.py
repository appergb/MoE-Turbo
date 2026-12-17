"""Bounded, process-local Responses resources. A response ID is never shared across client scopes."""

import threading
import time
from collections import OrderedDict
from urllib.parse import parse_qs

from qwen_local.api_protocol import uid
from qwen_local.dispatch import Cancelled
from qwen_local.vision import Picture


def inputs(body):
    raw = body.get("input")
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
        return len(x.record)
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
        self.messages = []
        self.video = None
        self.finished = 0
        self.size = 0

    def emit(self, data, event):
        with self.cv:
            self.events.append((data, event))
            self.ended = event in (
                "response.completed",
                "response.incomplete",
                "response.failed",
            )
            self.cv.notify_all()

    def follow(self, send, keepalive, after=-1):
        i = max(0, after + 1)
        send(None)
        with keepalive():
            while True:
                with self.cv:
                    if i >= len(self.events):
                        if self.ended:
                            return
                        self.cv.wait(1)
                        continue
                    data, event = self.events[i]
                send(data, event)
                i += 1
                if event in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    return

    def complete(self, result, messages=None, video=None):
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
            self.cv.notify_all()

    def cancel(self):
        with self.cv:
            if not self.done:
                self.job.cancelled.set()
                if not self.cv.wait_for(lambda: self.done, timeout=35):
                    raise RuntimeError("Cancellation acknowledgement timed out")
            return self.result

    def input_page(self, params):
        args = parse_qs(params)
        items = self.inputs[:]
        if args.get("order", ["desc"])[0] == "desc":
            items.reverse()
        if "after" in args:
            ids = [v["id"] for v in items]
            items = items[ids.index(args["after"][0]) + 1 :]
        n = max(1, min(int(args.get("limit", [20])[0]), 100))
        return dict(
            object="list",
            data=items[:n],
            has_more=len(items) > n,
            first_id=items[0]["id"] if items else None,
            last_id=items[:n][-1]["id"] if items else None,
        )


class ResponseStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.records = OrderedDict()

    def prune(self, revoke_lan=False):
        with self.lock:
            used = count = 0
            now = time.monotonic()
            for key, record in reversed(list(self.records.items())):
                if revoke_lan and record.scope[0] == "lan":
                    del self.records[key]
                elif record.done:
                    used += record.size
                    count += 1
                    if count > 128 or now - record.finished > 3600 or (count > 1 and used > 256 << 20):
                        del self.records[key]

    def clear(self):
        with self.lock:
            self.records.clear()

    def add(self, record):
        with self.lock:
            self.prune()
            self.records[record.ident] = record

    def remove(self, record):
        with self.lock:
            self.records.pop(record.ident, None)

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
