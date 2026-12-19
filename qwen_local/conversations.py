"""Tenant-scoped OpenAI Conversations resource (/v1/conversations) and /v1/responses/compact."""

import secrets
import threading
import time
from collections import OrderedDict
from urllib.parse import parse_qs

from qwen_local.vision import Picture


def _conv_uid(prefix: str = "conv") -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def _validate_metadata(meta) -> dict[str, str]:
    if meta is None:
        return {}
    if not isinstance(meta, dict) or len(meta) > 16:
        raise ValueError("metadata must be an object with at most 16 key-value pairs")
    out: dict[str, str] = {}
    for k, v in meta.items():
        if not isinstance(k, str) or not 1 <= len(k) <= 64:
            raise ValueError("metadata keys must be strings of 1 to 64 characters")
        if not isinstance(v, str) or len(v) > 512:
            raise ValueError("metadata values must be strings of at most 512 characters")
        out[k] = v
    return out


def _estimate_bytes(obj) -> int:
    if isinstance(obj, Picture):
        return len(obj.record) + len(obj.source_png or b"")
    if isinstance(obj, list):
        return sum(_estimate_bytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_estimate_bytes(k) + _estimate_bytes(v) for k, v in obj.items())
    if isinstance(obj, str):
        return len(obj) * 2
    return 32


class Conversation:
    def __init__(self, scope: tuple, metadata: dict | None = None, items: list | None = None):
        self.id = _conv_uid("conv")
        self.scope = scope
        self.created_at = int(time.time())
        self.metadata = _validate_metadata(metadata)
        self.items: list[dict] = []
        self.messages: list[dict] = []
        self.auto_session = self.id
        self.updated_at = time.monotonic()
        if items:
            self.append_public_items(items)

    def to_dict(self) -> dict:
        return dict(
            id=self.id,
            object="conversation",
            created_at=self.created_at,
            metadata=dict(self.metadata),
        )

    def append_public_items(self, raw_items: list) -> list[dict]:
        if not isinstance(raw_items, list) or len(raw_items) > 256:
            raise ValueError("Expected an items array of up to 256 items")
        added = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                raise ValueError("Each conversation item must be an object")
            item = dict(raw)
            kind = item.setdefault("type", "message")
            item.setdefault("id", _conv_uid("msg" if kind == "message" else "item"))
            if kind == "message":
                item.setdefault("status", "completed")
                if isinstance(item.get("content"), str):
                    ctype = "output_text" if item.get("role") == "assistant" else "input_text"
                    item["content"] = [dict(type=ctype, text=item["content"])]
            self.items.append(item)
            added.append(item)
        self.updated_at = time.monotonic()
        return added

    def size_bytes(self) -> int:
        return _estimate_bytes(self.items) + _estimate_bytes(self.messages) + 512


class ConversationStore:
    MAX_CONVERSATIONS = 256
    MAX_TOTAL_BYTES = 128 << 20
    TTL_SECONDS = 7200

    def __init__(self):
        self.lock = threading.RLock()
        self.records: "OrderedDict[str, Conversation]" = OrderedDict()

    def prune(self):
        now = time.monotonic()
        with self.lock:
            total = 0
            count = 0
            for cid, conv in reversed(list(self.records.items())):
                sz = conv.size_bytes()
                total += sz
                count += 1
                if (
                    count > self.MAX_CONVERSATIONS
                    or now - conv.updated_at > self.TTL_SECONDS
                    or (count > 1 and total > self.MAX_TOTAL_BYTES)
                ):
                    del self.records[cid]

    def create(self, scope: tuple, body: dict | None = None) -> dict:
        body = body or {}
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object")
        conv = Conversation(scope, body.get("metadata"), body.get("items"))
        with self.lock:
            self.prune()
            self.records[conv.id] = conv
        return conv.to_dict()

    def lookup(self, scope: tuple, conv_id: str) -> Conversation:
        with self.lock:
            self.prune()
            conv = self.records.get(conv_id)
            if conv is None or conv.scope != scope:
                raise LookupError(f"Conversation '{conv_id}' not found.")
            conv.updated_at = time.monotonic()
            self.records.move_to_end(conv_id)
            return conv

    def update(self, scope: tuple, conv_id: str, body: dict) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            if "metadata" in body:
                conv.metadata = _validate_metadata(body["metadata"])
            return conv.to_dict()

    def delete(self, scope: tuple, conv_id: str) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            del self.records[conv.id]
            return dict(id=conv_id, object="conversation.deleted", deleted=True)

    def add_items(self, scope: tuple, conv_id: str, body: dict) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            added = conv.append_public_items(body.get("items") or [])
            return dict(
                object="list",
                data=added,
                first_id=added[0]["id"] if added else None,
                last_id=added[-1]["id"] if added else None,
                has_more=False,
            )

    def list_items(self, scope: tuple, conv_id: str, query: str) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            args = parse_qs(query)
            items = list(conv.items)
            if args.get("order", ["desc"])[0] == "desc":
                items.reverse()
            if "after" in args:
                ids = [x["id"] for x in items]
                after_id = args["after"][0]
                if after_id not in ids:
                    raise LookupError("Unknown cursor in after")
                items = items[ids.index(after_id) + 1 :]
            limit = max(1, min(int(args.get("limit", [20])[0]), 100))
            page = items[:limit]
            return dict(
                object="list",
                data=page,
                has_more=len(items) > limit,
                first_id=page[0]["id"] if page else None,
                last_id=page[-1]["id"] if page else None,
            )

    def get_item(self, scope: tuple, conv_id: str, item_id: str) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            for it in conv.items:
                if it.get("id") == item_id:
                    return it
            raise LookupError(f"Item '{item_id}' not found in conversation.")

    def delete_item(self, scope: tuple, conv_id: str, item_id: str) -> dict:
        with self.lock:
            conv = self.lookup(scope, conv_id)
            for idx, it in enumerate(conv.items):
                if it.get("id") == item_id:
                    del conv.items[idx]
                    return conv.to_dict()
            raise LookupError(f"Item '{item_id}' not found in conversation.")
