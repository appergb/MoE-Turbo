"""Request-side contract for local, synchronous protocol adapters."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Event, Lock

from pydantic import TypeAdapter, ValidationError

from serving.generation.ports import Answer, Delta
from serving.generation.turn import Busy, LocalModel
from serving.resources.store import Missing


@dataclass(frozen=True)
class Context:
    account: str
    cancel: Event = field(default_factory=Event)


class InvalidRequest(ValueError):
    pass


@lru_cache(maxsize=16)
def _adapter(spec):
    return TypeAdapter(spec)


def _error_field(exc: ValidationError) -> str:
    try:
        first = exc.errors(include_input=False)[0]
    except (IndexError, TypeError):
        return ""
    loc = [str(p) for p in first.get("loc") or () if not str(p).startswith(("function-", "typed-dict"))]
    return ".".join(loc[:6])


def validate(spec, value: dict):
    # SDK types use Iterable for many parameters. Serializing materializes the
    # validated iterators, including deferred validation of nested content.
    try:
        adapter = _adapter(spec)
        validated = adapter.validate_python(value)
        adapter.dump_json(validated, warnings=False)
    except ValidationError as exc:
        field_name = _error_field(exc)
        detail = f" ({field_name})" if field_name else ""
        raise InvalidRequest(f"Request does not match the provider schema{detail}") from exc
    except (TypeError, ValueError) as exc:
        raise InvalidRequest("Request does not match the provider schema") from exc


@dataclass(frozen=True)
class Operation:
    run: Callable[[], Iterator[dict]]
    collect: Callable[[Iterator[dict]], dict]
    stream: bool = False
    framing: str = "events"

    def packets(self):
        with closing(self.run()) as items:
            if self.stream:
                yield from items
            else:
                yield self.collect(items)


def once(result: Callable[[], dict]) -> Operation:
    def generate():
        yield result()

    return Operation(generate, next)


def done(answer: Answer):
    state = answer.stats
    return {
        "finish": state.finish,
        "prompt_tokens": state.prompt_tokens,
        "completion_tokens": state.output_tokens,
        "reasoning_tokens": answer.reasoning_tokens,
        "reused": state.reused,
        "stop_sequence": answer.stop_sequence,
    }


def split_call(event: Delta):
    if event.call:
        yield Delta("tool_start", call=event.call)
        value = json.dumps(
            event.call.arguments, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        for start in range(0, len(value), 128):
            yield Delta("tool_args", value[start : start + 128], event.call)
    yield event


class LocalEvents:
    """Minimal service interface consumed by upstream's native event writers."""

    def __init__(self, model: LocalModel, formats, prepared, turn):
        self.model = model
        self.formats = formats
        self.prepared = prepared
        self.turn = turn
        self.engine = None
        self.last_done = None

    def model_for(self, request):
        return self.model.id

    def run(self, *args, **kwargs):
        with closing(self.model.generate(self.turn)) as stream:
            for item in self.formats.checked(self.prepared, stream):
                if isinstance(item, Answer):
                    self.last_done = done(item)
                    yield "done", self.last_done
                else:
                    for part in split_call(item):
                        yield "event", part


class ToolOrders:
    """Shared by the protocol adapters of one model installation."""

    def __init__(self):
        self.entries: OrderedDict[tuple[str, frozenset[str]], tuple[str, ...]] = OrderedDict()
        self.lock = Lock()


class Provider:
    def __init__(self, model, formats, resources, wire, tool_orders: ToolOrders):
        self.model = model
        self.formats = formats
        self.resources = resources
        self.wire = wire
        self._tool_orders = tool_orders.entries
        self._tool_orders_lock = tool_orders.lock

    def check_model(self, name):
        if name not in (self.model.id, "models/" + self.model.id):
            raise Missing("Model is not installed")

    def finish_resource(self, account, kind, name, state, *, field, background):
        save = self.resources.finish_stream if background else self.resources.put
        try:
            save(account, kind, name, state)
        except (Busy, ValueError):
            if state[field]["status"] != "cancelled":
                raise
            # The initial snapshot already fit. Under pressure retain it without partial output.
            compact = self.resources.get(account, kind, name)
            compact[field]["status"] = "cancelled"
            save(account, kind, name, compact)

    def order_tools(self, account: str, tools: list[dict] | None) -> list[dict]:
        """Keep per-account tool declaration order stable for identical tool-name sets."""
        if not tools or len(tools) < 2:
            return list(tools or [])
        names = [t.get("name") for t in tools]
        if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            return list(tools)
        key = (account, frozenset(names))
        with self._tool_orders_lock:
            order = self._tool_orders.get(key)
            if order is None:
                self._tool_orders[key] = tuple(names)
                if len(self._tool_orders) > 256:
                    self._tool_orders.popitem(last=False)
                return list(tools)
            self._tool_orders.move_to_end(key)
        pos = {name: idx for idx, name in enumerate(order)}
        return sorted(tools, key=lambda t: pos[t["name"]])

    def prepare(self, ctx, prepared):
        return self.model.prepare(prepared.request, ctx.cancel)

    def events(self, prepared, turn):
        return LocalEvents(self.model, self.formats, prepared, turn)
