"""Interactions has its own state, step types and native event vocabulary."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from contextlib import closing

from serving.generation.constraints import effort, sampling, stops
from serving.generation.ports import Answer
from serving.generation.turn import Cancelled
from serving.resources.store import Conflict
from serving.transport.http import error as http_error
from serving.transport.http import frame
from serving.transport.operation import Operation, Provider

from .content import calls, chat_messages, function, shape, text_part, uri

_CONTENT_KINDS = ("text", "image", "video")


def now():
    return dt.datetime.now(dt.UTC).isoformat().replace("+00:00", "Z")


def _parts(content, resolve):
    if isinstance(content, str):
        return [text_part(content)]
    result = []
    for part in content or []:
        if not isinstance(part, dict):
            raise TypeError("Unsupported interaction content")
        kind = part.get("type")
        if kind == "text":
            result.append(text_part(part["text"]))
        elif kind in ("image", "video"):
            if key := part.get("uri"):
                result.append(resolve(key))
            else:
                result.append(
                    uri(
                        part.get("mime_type") or ("image/png" if kind == "image" else "video/mp4"),
                        part["data"],
                    )
                )
        else:
            raise ValueError("Unsupported interaction content")
    return result


def _function_result_content(result, resolve):
    if isinstance(result, str):
        return result
    if isinstance(result, list) and result and all(
        isinstance(p, dict) and p.get("type") in _CONTENT_KINDS for p in result
    ):
        return _parts(result, resolve)
    return json.dumps(result, ensure_ascii=False)


def input_messages(raw, resolve):
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if isinstance(raw, dict):
        if raw.get("type") in _CONTENT_KINDS:
            return [{"role": "user", "content": _parts([raw], resolve)}]
        raw = [raw]
    if not isinstance(raw, list):
        raise TypeError("Expected typed content or steps")
    if not raw:
        raise ValueError("Interaction input must not be empty")
    if any(not isinstance(s, dict) for s in raw):
        raise TypeError("Expected typed content or steps")
    if all(s.get("type") in _CONTENT_KINDS for s in raw):
        return [{"role": "user", "content": _parts(raw, resolve)}]
    rows = []
    pending = {}

    def flush():
        if pending:
            rows.append({"role": "assistant", **pending})
            pending.clear()

    for step in raw:
        kind = step.get("type", step.get("role"))
        if kind in ("user_input", "system_input", "user", "system"):
            flush()
            rows.append(
                {
                    "role": "user" if kind.startswith("user") else "system",
                    "content": _parts(step["content"], resolve),
                }
            )
        elif kind in ("model_output", "model"):
            pending.setdefault("content", []).extend(_parts(step.get("content"), resolve))
        elif kind == "thought":
            chunk = "".join(x.get("text", "") for x in step.get("summary") or [])
            if chunk:
                pending["reasoning_content"] = pending.get("reasoning_content", "") + chunk
        elif kind == "function_call":
            pending.setdefault("tool_calls", []).append(
                {
                    "id": step["id"],
                    "type": "function",
                    "function": {"name": step["name"], "arguments": step.get("arguments") or {}},
                }
            )
        elif kind == "function_result":
            flush()
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": step["call_id"],
                    "name": step.get("name"),
                    "content": _function_result_content(step["result"], resolve),
                }
            )
        else:
            raise ValueError("Unsupported interaction step")
    flush()
    return rows


def _parse_response_format(body: dict):
    fmt = body.get("response_format")
    if isinstance(fmt, list):
        if len(fmt) != 1:
            raise ValueError("Only one text response format can be selected")
        fmt = fmt[0]
    if fmt is None:
        return shape(body.get("response_mime_type"), None)
    if not isinstance(fmt, dict):
        raise TypeError("response_format must be an object")
    kind = fmt.get("type")
    if kind in ("audio", "image", "video"):
        raise ValueError("Only text response formats are supported")
    if kind == "text":
        return shape(fmt.get("mime_type") or body.get("response_mime_type"), fmt.get("schema"))
    return shape(body.get("response_mime_type") or "application/json", fmt)


class Interactions(Provider):
    def __init__(self, *args, resolve):
        super().__init__(*args)
        self.resolve = resolve

    def create(self, ctx, body):
        if body.get("agent") and not body.get("model"):
            raise ValueError("Hosted agents are unavailable on this local deployment")
        self.check_model(body.get("model"))
        if any(str(m).lower() != "text" for m in body.get("response_modalities") or ()):
            raise ValueError("Only text response modality is supported")
        resolve = lambda s: self.resolve(ctx.account, s)
        history = []
        previous = body.get("previous_interaction_id")
        if previous:
            old = self.resources.get(ctx.account, "interactions", previous)
            if old["interaction"]["status"] not in ("completed", "requires_action", "incomplete"):
                raise Conflict("Interaction is not ready for continuation")
            history = list(old["history"])
        cache_messages = []
        cached_tools = []
        if key := body.get("cached_content"):
            cache = self.resources.get(ctx.account, "cachedContents", key)["request"]
            if body.get("system_instruction") is not None and cache.get("systemInstruction") is not None:
                raise ValueError("A cached instruction cannot be redefined")
            if body.get("tools") and cache.get("tools"):
                raise ValueError("A cached tool set cannot be redefined")
            prefix = list(cache.get("contents") or [])
            if sys_inst := cache.get("systemInstruction"):
                if isinstance(sys_inst, str):
                    prefix.insert(0, {"role": "system", "parts": [{"text": sys_inst}]})
                else:
                    prefix.insert(0, {**sys_inst, "role": "system"})
            cache_messages = chat_messages(prefix, resolve)
            if cache.get("tools"):
                cached_tools, _ = calls(cache.get("toolConfig"), cache["tools"])
        history = history + input_messages(body["input"], resolve)
        system = body.get("system_instruction")
        messages = ([{"role": "system", "content": system}] if system else []) + cache_messages + history
        config = body.get("generation_config") or {}
        raw_tools = body.get("tools") or []
        if any(not isinstance(t, dict) or t.get("type") != "function" for t in raw_tools):
            raise ValueError("Only local functions can be declared")
        declared_tools = [function(t) for t in raw_tools] if raw_tools else cached_tools
        declared_tools = self.order_tools(ctx.account, declared_tools)
        choice = config.get("tool_choice")
        if isinstance(choice, dict):
            spec = choice.get("allowed_tools", choice)
            allowed = spec.get("tools") or []
            if allowed:
                names = {x if isinstance(x, str) else x.get("name") for x in allowed}
                if names - {t["name"] for t in declared_tools}:
                    raise ValueError("Undeclared tool selected")
                declared_tools = [t for t in declared_tools if t["name"] in names]
            choice = spec.get("mode", "auto")
        response_format = _parse_response_format(body)
        prepared = self.formats.request(
            messages,
            declared_tools,
            response_format=response_format,
            choice="auto" if choice == "validated" else choice,
            limit=config.get("max_output_tokens"),
            effort=effort(config.get("thinking_level")),
            sampling=sampling(config),
            stops=stops(config.get("stop_sequences")),
        )
        store = body.get("store") is not False
        is_bg = bool(body.get("background"))
        is_stream = bool(body.get("stream"))
        if is_bg and not store:
            raise ValueError("Background interactions must be stored")

        def run():
            with self.prepare(ctx, prepared) as turn:
                key = "int_" + uuid.uuid4().hex
                data = {
                    "id": key,
                    "object": "interaction",
                    "model": self.model.id,
                    "status": "in_progress",
                    "created": now(),
                    "steps": [],
                }
                if previous:
                    data["previous_interaction_id"] = previous
                state = {"history": history, "interaction": data, "input": body.get("input")}
                seq = index = 0

                def event(tag, **fields):
                    nonlocal seq
                    seq += 1
                    return {"event_id": str(seq), "event_type": tag, **fields}

                def record(ev):
                    self.resources.append_stream(
                        ctx.account, "interactions", key, ev["event_id"], frame(ev, "events")
                    )

                def emit(tag, **fields):
                    ev = event(tag, **fields)
                    if is_bg:
                        record(ev)
                    return ev

                def finalize(final_ev=None):
                    if is_bg:
                        record(final_ev)
                    if store:
                        self.finish_resource(
                            ctx.account,
                            "interactions",
                            key,
                            state,
                            field="interaction",
                            background=is_bg,
                        )

                def begin_finish():
                    if store:
                        return self.resources.begin_finish(ctx.account, "interactions", key)
                    return ctx.cancel.is_set()

                if is_bg:
                    self.resources.open_stream(
                        ctx.account, "interactions", key, state, cancel=ctx.cancel
                    )
                elif store:
                    self.resources.put(ctx.account, "interactions", key, state, cancel=ctx.cancel)
                kind = None
                step = None
                called = False
                # Track full assistant output internally so hidden thinking still preserves KV prefix.
                internal_thoughts: list[str] = []
                internal_texts: list[str] = []
                internal_calls: list[dict] = []
                try:
                    yield emit("interaction.created", interaction={**data, "steps": []})
                    with closing(self.model.generate(turn)) as stream:
                        for item in self.formats.checked(prepared, stream):
                            if ctx.cancel.is_set():
                                raise Cancelled()
                            if isinstance(item, Answer):
                                if step:
                                    yield emit("step.stop", index=index)
                                    step = None
                                if begin_finish():
                                    raise Cancelled()
                                stats = item.stats
                                cached = min(max(0, stats.reused), stats.prompt_tokens)
                                out_tokens = max(0, stats.output_tokens - item.reasoning_tokens)
                                data.update(
                                    status="incomplete"
                                    if stats.finish == "length"
                                    else "requires_action"
                                    if called
                                    else "completed",
                                    updated=now(),
                                    usage={
                                        "total_input_tokens": stats.prompt_tokens,
                                        "total_cached_tokens": cached,
                                        "total_output_tokens": out_tokens,
                                        "total_thought_tokens": item.reasoning_tokens,
                                        "total_tokens": stats.prompt_tokens + stats.output_tokens,
                                    },
                                )
                                data["output_text"] = "".join(
                                    p["text"]
                                    for s in data["steps"]
                                    if s["type"] == "model_output"
                                    for p in s["content"]
                                )
                                assistant_turn = {}
                                if internal_texts:
                                    assistant_turn["content"] = [text_part("".join(internal_texts))]
                                if internal_thoughts:
                                    assistant_turn["reasoning_content"] = "".join(internal_thoughts)
                                if internal_calls:
                                    assistant_turn["tool_calls"] = internal_calls
                                state["history"] = (
                                    history + [{"role": "assistant", **assistant_turn}]
                                    if assistant_turn
                                    else history
                                )
                                final_ev = event("interaction.completed", interaction=data)
                                finalize(final_ev)
                                yield final_ev
                                return
                            if item.kind == "reasoning":
                                internal_thoughts.append(item.text)
                                if config.get("thinking_summaries") == "none":
                                    continue
                            elif call := item.call:
                                internal_calls.append(
                                    {
                                        "id": call.id,
                                        "type": "function",
                                        "function": {"name": call.name, "arguments": call.arguments},
                                    }
                                )
                            else:
                                internal_texts.append(item.text)
                            if item.kind != kind or item.call:
                                if step:
                                    yield emit("step.stop", index=index)
                                    index += 1
                                kind = item.kind
                                if call := item.call:
                                    called = True
                                    step = {
                                        "type": "function_call",
                                        "name": call.name,
                                        "id": call.id,
                                        "arguments": call.arguments,
                                    }
                                elif kind == "reasoning":
                                    step = {"type": "thought", "summary": [text_part("")]}
                                else:
                                    step = {"type": "model_output", "content": [text_part("")]}
                                data["steps"].append(step)
                                start = {**step}
                                if item.call:
                                    start["arguments"] = {}
                                elif kind == "reasoning":
                                    start["summary"] = []
                                else:
                                    start["content"] = []
                                yield emit("step.start", index=index, step=start)
                            if item.call:
                                serialized = json.dumps(
                                    item.call.arguments,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    allow_nan=False,
                                )
                                for offset in range(0, len(serialized), 128):
                                    if ctx.cancel.is_set():
                                        raise Cancelled()
                                    yield emit(
                                        "step.delta",
                                        index=index,
                                        delta={
                                            "type": "arguments_delta",
                                            "arguments": serialized[offset : offset + 128],
                                        },
                                    )
                            elif kind == "reasoning":
                                step["summary"][0]["text"] += item.text
                                yield emit(
                                    "step.delta",
                                    index=index,
                                    delta={"type": "thought_summary", "content": text_part(item.text)},
                                )
                            else:
                                step["content"][0]["text"] += item.text
                                yield emit("step.delta", index=index, delta=text_part(item.text))
                except Exception as exc:
                    cancelled = begin_finish() or isinstance(exc, Cancelled)
                    if step and (cancelled or is_stream or is_bg):
                        yield emit("step.stop", index=index)
                        step = None
                    if cancelled:
                        data.update(status="cancelled", updated=now())
                        final_ev = event(
                            "interaction.status_update", interaction_id=key, status="cancelled"
                        )
                        finalize(final_ev)
                        yield final_ev
                        return
                    _, err_payload = http_error("gemini", exc)
                    err_info = err_payload["error"]
                    err_obj = {"code": str(err_info["status"]), "message": err_info["message"]}
                    data.update(status="failed", updated=now(), errors=[err_obj])
                    if is_stream or is_bg:
                        final_ev = event("error", error=err_obj)
                        finalize(final_ev)
                        yield final_ev
                        return
                    finalize()
                    raise
                finally:
                    if data["status"] == "in_progress":
                        status = "cancelled" if begin_finish() else "failed"
                        data.update(status=status, updated=now())
                        if is_bg:
                            if status == "cancelled":
                                final_ev = event(
                                    "interaction.status_update",
                                    interaction_id=key,
                                    status="cancelled",
                                )
                            else:
                                err_obj = {
                                    "code": "INTERNAL",
                                    "message": "Local execution failed",
                                }
                                data.setdefault("errors", [err_obj])
                                final_ev = event("error", error=err_obj)
                            finalize(final_ev)
                        else:
                            finalize()

        def collect(events):
            last = None
            for value in events:
                if "interaction" in value:
                    last = value["interaction"]
                elif value.get("event_type") == "interaction.status_update" and last is not None:
                    last["status"] = value.get("status", last["status"])
            return last

        return Operation(run, collect, is_stream)

    def subscribe(self, account: str, identifier: str, *, last_event_id: str | None = None):
        if last_event_id is not None and (not isinstance(last_event_id, str) or not last_event_id):
            raise ValueError("last_event_id must be a non-empty string")
        return self.resources.subscribe_stream(
            account, "interactions", identifier, after=last_event_id
        )
