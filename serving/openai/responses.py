"""Responses resources store original typed items, separate from the engine's exact KV reuse."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from contextlib import closing

from openai.types.responses.input_token_count_params import InputTokenCountParams
from openai.types.responses.response_create_params import ResponseCreateParams

from serving.generation.constraints import effort, sampling
from serving.generation.turn import Cancelled
from serving.resources.store import Conflict, Missing
from serving.transport.http import error as http_error
from serving.transport.http import frame
from serving.transport.operation import Operation, Provider, once, validate

_VIDEO_KINDS = ("input_video", "video_url", "video")


def _id(prefix):
    return prefix + "_" + uuid.uuid4().hex[:24]


def items(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = [{"role": "user", "content": value}]
    if not isinstance(value, list) or any(not isinstance(i, dict) for i in value):
        raise ValueError("Input must be a string or an array of items")
    out = []
    for row in value:
        data = {**row}
        if "role" in row:
            data.setdefault("type", "message")
            if isinstance(row.get("content"), str):
                kind = "output_text" if row["role"] == "assistant" else "input_text"
                data["content"] = [{"type": kind, "text": row["content"]}]
        data.setdefault("id", _id("item"))
        out.append(data)
    return out


def page(rows, *, limit=20, order="desc", after=None, before=None):
    if not 1 <= limit <= 100 or order not in ("asc", "desc"):
        raise ValueError("Invalid pagination options")
    ordered = list(rows) if order == "asc" else list(reversed(rows))
    ids = [r["id"] for r in ordered]
    try:
        start = ids.index(after) + 1 if after else 0
        end = ids.index(before) if before else len(ordered)
    except ValueError as exc:
        raise ValueError("Unknown pagination cursor") from exc
    selected = ordered[start:end][:limit]
    return {
        "object": "list",
        "data": selected,
        "has_more": start + len(selected) < end,
        "first_id": selected[0]["id"] if selected else None,
        "last_id": selected[-1]["id"] if selected else None,
    }


def _extract_video_items(prompt: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Replace video parts with placeholder text for upstream parser, then restore as media."""
    cleaned = []
    overrides: dict[str, list[dict]] = {}
    nonce = uuid.uuid4().hex
    for row in prompt:
        content = row.get("content")
        if (
            row.get("type") == "message"
            and isinstance(content, list)
            and any(isinstance(p, dict) and p.get("type") in _VIDEO_KINDS for p in content)
        ):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                kind = p.get("type")
                if kind in _VIDEO_KINDS:
                    src = p.get("video_url") or p.get("source") or ""
                    if isinstance(src, dict):
                        src = src.get("url") or ""
                    if not isinstance(src, str) or not src:
                        raise ValueError("Missing video URL")
                    parts.append({"type": "video", "source": src})
                elif kind in ("input_image", "image_url", "image"):
                    src = p.get("image_url") or p.get("source") or ""
                    if isinstance(src, dict):
                        src = src.get("url") or ""
                    parts.append({"type": "image", "source": src})
                elif kind in (
                    "input_text",
                    "output_text",
                    "text",
                    "summary_text",
                    "reasoning_text",
                ):
                    parts.append({"type": "text", "text": p.get("text") or ""})
                elif kind == "refusal":
                    parts.append({"type": "text", "text": p.get("refusal") or ""})
                else:
                    raise ValueError(f"Unsupported content part type: {kind}")
            token = f"__moe_video_{nonce}_{len(overrides)}__"
            overrides[token] = parts
            cleaned.append({**row, "content": [{"type": "input_text", "text": token}]})
            continue
        cleaned.append(row)
    return cleaned, overrides


def _normalize_choice(tools: list[dict], choice):
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "allowed_tools":
            allowed = []
            for entry in choice.get("tools") or ():
                if not isinstance(entry, dict):
                    raise TypeError("Each allowed_tools entry must be an object")
                name = entry.get("name") or (entry.get("function") or {}).get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("Each allowed tool must specify a name")
                allowed.append(name)
            declared = {t["name"] for t in tools}
            if any(name not in declared for name in allowed):
                raise ValueError("A selected tool must be declared")
            allowed_set = set(allowed)
            tools = [t for t in tools if t["name"] in allowed_set]
            mode = choice.get("mode", "auto")
            if mode not in ("auto", "required", "none"):
                raise ValueError("Unsupported allowed_tools mode")
            return tools, mode
        if kind == "custom":
            name = choice.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("A forced custom tool needs a name")
            return tools, {"type": "function", "name": name}
    return tools, choice


def _validation_body(body: dict) -> dict:
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") == "off":
        return {**body, "reasoning": {**reasoning, "effort": "none"}}
    return body


class Responses(Provider):
    def create(self, ctx, body, *, count=False, connection=None):
        check_body = _validation_body(body)
        if count:
            validate(InputTokenCountParams, check_body)
        else:
            validate(ResponseCreateParams, check_body)
        model_name = body["model"] if "model" in body and body["model"] is not None else self.model.id
        self.check_model(model_name)
        if body.get("top_logprobs") is not None:
            raise ValueError("This execution backend does not expose sampled log probabilities")
        include = list(body.get("include") or ())
        if "message.output_text.logprobs" in include:
            raise ValueError("This execution backend does not expose sampled log probabilities")
        encrypted = "reasoning.encrypted_content" in include
        if body.get("image"):
            raise ValueError("Image generation is not supported")
        max_tool_calls = body.get("max_tool_calls")
        if max_tool_calls is not None and (type(max_tool_calls) is not int or max_tool_calls < 1):
            raise ValueError("max_tool_calls must be a positive integer")
        previous = body.get("previous_response_id")
        conversation = body.get("conversation")
        if isinstance(conversation, dict):
            conversation = conversation.get("id")
        if previous and conversation:
            raise ValueError("Specify either conversation or previous_response_id")
        old = []
        if previous:
            if connection is not None and previous in connection:
                state = connection[previous]
            else:
                state = self.resources.get(ctx.account, "responses", previous)
            if state["response"]["status"] not in ("completed", "incomplete"):
                raise Conflict("The previous response is not available for continuation")
            old = state["input"] + state["response"]["output"]
        if conversation:
            old = self.resources.get(ctx.account, "conversations", conversation)["items"]
        fresh = items(body.get("input"))
        prompt = old + fresh
        if not prompt and not (count and body.get("instructions")):
            raise ValueError("An input item is required")
        api = self.wire.responses_api
        cleaned_prompt, video_overrides = _extract_video_items(prompt)
        req = {**body, "input": cleaned_prompt}
        if req.get("truncation") not in ("disabled", None):
            raise ValueError("Automatic truncation is disabled")
        if req.get("prompt"):
            raise ValueError("Supply explicit instructions and input")
        messages = api.input_messages(req)
        if video_overrides:
            messages = [
                {**m, "content": video_overrides[m["content"]]}
                if isinstance(m.get("content"), str) and m["content"] in video_overrides
                else m
                for m in messages
            ]
        tools, names, skipped = api.request_tools(req)
        if skipped:
            raise ValueError("Hosted tools are unavailable. Declare a local function instead.")
        ordered_tools = self.order_tools(ctx.account, tools)
        selected_tools, choice = _normalize_choice(ordered_tools, req.get("tool_choice"))
        fmt = (req.get("text") or {}).get("format")
        if fmt and fmt.get("type") == "json_schema":
            fmt = {"type": "json_schema", "json_schema": fmt}
        parallel = req.get("parallel_tool_calls", True)
        if max_tool_calls == 1:
            parallel = False
        prepared = self.formats.request(
            messages,
            selected_tools,
            choice=choice,
            parallel=parallel,
            response_format=fmt,
            effort=effort((req.get("reasoning") or {}).get("effort")),
            limit=req.get("max_output_tokens"),
            sampling=sampling(req),
        )
        if count:
            return once(
                lambda: {
                    "object": "response.input_tokens",
                    "input_tokens": self.model.count(prepared.request, ctx.cancel),
                }
            )
        store = body.get("store", True) is not False
        is_bg = bool(body.get("background"))
        is_stream = bool(req.get("stream"))
        warmup = connection is not None and body.get("generate") is False
        if is_bg and not store:
            raise ValueError("Background responses must be stored")

        def remember_ws(rid, state):
            if connection is None:
                return
            connection[rid] = state
            if isinstance(connection, OrderedDict):
                connection.move_to_end(rid)
                while len(connection) > 64:
                    connection.popitem(last=False)

        def run():
            with self.prepare(ctx, prepared) as turn:
                writer = api.Assembler(
                    req, self.model.id, len(turn.encoded.ids), names, encrypted, False
                )
                writer.response.update(
                    store=store,
                    previous_response_id=previous,
                    metadata=body.get("metadata") or {},
                    background=is_bg,
                )
                if conversation:
                    writer.response["conversation"] = {"id": conversation}
                rid = writer.response["id"]
                state = {"input": prompt, "response": writer.response}
                if is_bg:
                    self.resources.open_stream(
                        ctx.account, "responses", rid, state, cancel=ctx.cancel
                    )
                elif store:
                    self.resources.put(ctx.account, "responses", rid, state, cancel=ctx.cancel)

                def record(ev):
                    self.resources.append_stream(
                        ctx.account, "responses", rid, ev["sequence_number"], frame(ev, "events")
                    )

                def begin_finish():
                    if store:
                        return self.resources.begin_finish(ctx.account, "responses", rid)
                    return ctx.cancel.is_set()

                def finalize(events_out):
                    if is_bg:
                        for ev in events_out:
                            record(ev)
                    if store:
                        self.finish_resource(
                            ctx.account, "responses", rid, state, field="response", background=is_bg
                        )

                finished = False
                try:
                    if is_bg:
                        for ev in writer.start():
                            record(ev)
                            yield ev
                    else:
                        yield from writer.start()
                    if warmup:
                        if begin_finish():
                            raise Cancelled()
                        terminal = writer.finish(
                            {
                                "finish": "stop",
                                "prompt_tokens": len(turn.encoded.ids),
                                "completion_tokens": 0,
                                "reasoning_tokens": 0,
                                "reused": 0,
                            }
                        )
                        if conversation:
                            self._append(ctx.account, conversation, old, fresh)
                        finalize(terminal)
                        remember_ws(rid, state)
                        finished = True
                        yield from terminal
                        return
                    with closing(self.events(prepared, turn).run()) as events:
                        for kind, event in events:
                            if ctx.cancel.is_set():
                                raise Cancelled()
                            if kind == "event":
                                if is_bg:
                                    for ev in writer.feed(event):
                                        record(ev)
                                        yield ev
                                else:
                                    yield from writer.feed(event)
                            elif kind == "done":
                                if begin_finish():
                                    raise Cancelled()
                                terminal = writer.finish(event)
                                if conversation:
                                    self._append(
                                        ctx.account,
                                        conversation,
                                        old,
                                        fresh + writer.response["output"],
                                    )
                                finalize(terminal)
                                remember_ws(rid, state)
                                finished = True
                                yield from terminal
                except Exception as exc:
                    if begin_finish() or isinstance(exc, Cancelled):
                        if writer.item is not None:
                            writer.item["status"] = "incomplete"
                            writer.item = None
                        writer.response.update(status="cancelled")
                        cancelled = writer.event("response.cancelled", response=writer.snapshot())
                        finalize([cancelled])
                        finished = True
                        yield cancelled
                        return
                    _, payload = http_error("openai", exc)
                    info = payload["error"]
                    code = info.get("code") or info.get("type") or "server_error"
                    message = info.get("message") or "Local execution failed"
                    failed = writer.failed(message, code=code)
                    finalize([failed])
                    finished = True
                    if is_stream or is_bg:
                        yield failed
                        return
                    raise
                finally:
                    if not finished and store:
                        if writer.item is not None:
                            writer.item["status"] = "incomplete"
                            writer.item = None
                        if begin_finish():
                            writer.response["status"] = "cancelled"
                            final = writer.event("response.cancelled", response=writer.snapshot())
                        else:
                            final = writer.failed("Local execution failed", code="server_error")
                        finalize([final])

        return Operation(run, api.collect, is_stream)

    def subscribe(self, account: str, rid: str, *, starting_after: int | None = None):
        if starting_after is not None and (type(starting_after) is not int or starting_after < 0):
            raise ValueError("starting_after must be a non-negative integer")
        return self.resources.subscribe_stream(account, "responses", rid, after=starting_after)

    def _append(self, account, conversation, previous, added):
        def apply(data):
            if data["items"] != previous:
                raise Conflict("Conversation changed while the response was being generated")
            data["items"].extend(added)
            return data

        return self.resources.update(account, "conversations", conversation, apply)

    def conversation(self, account, body):
        metadata = body.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be an object")
        name = _id("conv")
        record = {
            "id": name,
            "object": "conversation",
            "created_at": int(time.time()),
            "metadata": metadata,
            "items": items(body.get("items")),
        }
        self.resources.put(account, "conversations", name, record)
        return {k: v for k, v in record.items() if k != "items"}

    def change_items(self, account, name, added=None, delete=None):
        def update(record):
            if delete:
                before = len(record["items"])
                record["items"] = [x for x in record["items"] if x["id"] != delete]
                if len(record["items"]) == before:
                    raise Missing("Unknown conversation item")
            if added:
                record["items"].extend(added)
            return record

        return self.resources.update(account, "conversations", name, update)
