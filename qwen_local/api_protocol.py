"""OpenAI-compatible multimodal Chat Completions and Responses."""

import secrets
import time

from qwen_local.session import MODEL, ModelOutputError, as_text


def uid(kind):
    return kind + "_" + secrets.token_hex(12)


def video_request(body, saved):
    """Map video_read to local sampling, or hand metadata and frame reads to the caller."""
    tools = body.get("tools") or []
    video = [t for t in tools if t.get("type") == "video_read"]
    mode = video[0].get("execution") if video else None
    if video and (len(video) != 1 or mode not in ("client", "server")):
        raise ValueError("Use one video_read tool with client or server execution")
    items = body.get("input")
    pending = saved.get("video") if saved else None
    if not isinstance(items, list):
        if pending:
            raise ValueError("Expected video tool output")
        return None
    requested = None
    output = None
    for item in items:
        if item.get("role") == "user" and isinstance(item.get("content"), list):
            for i, p in enumerate(item["content"]):
                if not isinstance(p, dict) or p.get("type") != "input_video_reference":
                    continue
                if mode and mode != p.get("execution"):
                    raise ValueError("Inconsistent video execution")
                if p.get("execution") != "client":
                    continue
                ident = p.get("video_id")
                if (
                    mode != "client"
                    or requested
                    or pending
                    or not isinstance(ident, str)
                    or not 1 <= len(ident.encode()) <= 64
                    or p.get("file_id")
                ):
                    raise ValueError("Use one client video_id with the client video_read tool")
                requested = ident
                item["content"][i] = dict(type="input_text", text="[Video frames follow in time order]")
        if (
            item.get("type") in ("video_metadata_call", "video_read_call")
            and item.get("execution") == "client"
        ):
            pending = item
            requested = None
            output = None
        if pending and item.get("type") == pending["type"] + "_output":
            if item["call_id"] != pending["call_id"] or item.get("execution", "client") != "client":
                raise ValueError("Video output does not match its call")
            output = item["output"]
    if pending and output is None:
        raise ValueError("Expected the matching video call output")
    if requested:
        return dict(
            type="video_metadata_call",
            id=uid("vm"),
            call_id=uid("call"),
            execution="client",
            video_id=requested,
        )
    if pending and isinstance(output, dict):
        if pending["type"] == "video_metadata_call":
            duration = output.get("duration_seconds")
            if (
                not 0 < duration <= 600
                or not 0 < output["source_fps"]
                or min(output["width"], output["height"]) < 1
            ):
                raise ValueError("Invalid client video metadata or duration over 600s")
            fps = min(2.0, 12.0 / duration, output["source_fps"])
            return dict(
                type="video_read_call",
                id=uid("vr"),
                call_id=uid("call"),
                execution="client",
                video_id=pending["video_id"],
                status="completed",
                start_seconds=0,
                end_seconds=duration,
                modalities=["frames"],
                frames=dict(fps=fps),
            )
        frames = output.get("frames") or []
        if not 1 <= len(frames) <= 12 or any(
            not pending["start_seconds"] <= f["timestamp_seconds"] < pending["end_seconds"] for f in frames
        ):
            raise ValueError("Supply 1 to 12 frames in the requested interval")
    return None


def to_chat(body, saved, content=as_text):
    prior = body.get("previous_response_id")
    messages = []
    if prior:
        if saved is None or saved["id"] != prior:
            raise LookupError("previous_response_id is unavailable. Resend the full input history.")
        messages.extend(saved["messages"])
    raw = body.get("input")
    if isinstance(raw, str):
        raw = [dict(role="user", content=raw)]
    if not isinstance(raw, list):
        raise ValueError("Expected text or an input array")
    reasoning = ""
    for item in raw:
        kind = item.get("type", "message")
        if kind == "reasoning":
            # Pi replays completed reasoning items with store=false. Only real
            # local content (never opaque signatures or summaries) is re-encoded.
            reasoning = "".join(
                p["text"]
                for p in item.get("content") or []
                if p.get("type") == "reasoning_text" and isinstance(p.get("text"), str)
            )
            continue
        if kind == "message":
            convert = content if item["role"] in ("user", "tool") else as_text
            m = dict(role=item["role"], content=convert(item["content"]))
            if reasoning and item["role"] == "assistant":
                m["reasoning_content"] = reasoning
            reasoning = ""
            messages.append(m)
        elif kind == "function_call":
            call = dict(
                type="function",
                id=item["call_id"],
                function=dict(name=item["name"], arguments=item["arguments"]),
            )
            if not reasoning and messages and messages[-1]["role"] == "assistant":
                # Prior responses may be used as branch points by a later request.
                prev = messages[-1]
                messages[-1] = dict(prev, tool_calls=[*prev.get("tool_calls", []), call])
            else:
                messages.append(
                    dict(
                        role="assistant",
                        content=None,
                        tool_calls=[call],
                        **({"reasoning_content": reasoning} if reasoning else {}),
                    )
                )
                reasoning = ""
        elif kind == "function_call_output":
            messages.append(dict(role="tool", tool_call_id=item["call_id"], content=content(item["output"])))
        elif kind == "video_read_call_output":
            data = item["output"]
            if isinstance(data, str):
                messages.append(dict(role="user", content=data))
                continue
            if data.get("audio") or not data.get("frames"):
                raise ValueError("Provide video frames without audio")
            parts = []
            last = -1
            for frame in data["frames"]:
                stamp = frame["timestamp_seconds"]
                if not (0 <= stamp < 1e9 and stamp > last):
                    raise ValueError("Frame timestamps must increase")
                last = stamp
                parts.extend(
                    [
                        dict(type="input_text", text=f"[{stamp}s]"),
                        dict(type="input_image", image_url=frame["image_url"]),
                    ]
                )
            messages.append(dict(role="user", content=content(parts)))
        elif kind == "video_metadata_call_output":
            import json

            messages.append(dict(role="user", content=json.dumps(item["output"], ensure_ascii=False)))
        elif kind in ("video_read_call", "video_metadata_call"):
            if item.get("status", "completed") != "completed" or not any(
                x.get("type") == kind + "_output" and x.get("call_id") == item.get("call_id") for x in raw
            ):
                raise ValueError("Replay requires the completed video call output")
        elif kind != "reasoning":
            raise ValueError("Unsupported input item " + str(kind))
    req = {
        k: body[k]
        for k in (
            "model",
            "tools",
            "tool_choice",
            "seed",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "store",
            "parallel_tool_calls",
        )
        if k in body
    }
    instructions = body.get("instructions")
    if req.get("tools"):
        req["tools"] = [t for t in req["tools"] if t.get("type") != "video_read"]
    if instructions is not None and not isinstance(instructions, str):
        raise ValueError("Expected instructions as text")
    if body.get("conversation") or body.get("prompt"):
        raise ValueError(
            "Hosted prompt templates and conversation objects are unavailable. Use previous_response_id."
        )
    req["response_format"] = (body.get("text") or {}).get("format") or {"type": "text"}
    req["messages"] = ([dict(role="system", content=instructions)] if instructions else []) + messages
    req["max_completion_tokens"] = body.get("max_output_tokens")
    req["reasoning_effort"] = (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort")
    return req, messages


class FunctionStream:
    """Keep a single stable identity for each call. Only finish validated JSON."""

    def init_tools(self):
        self.calls = []
        self.on_tool_start = None
        self.on_reasoning_start = None

    def begin_tool(self, name, call_id=None):
        if not self.calls and self.on_tool_start:
            self.on_tool_start()
        item = dict(
            id=uid("fc"),
            call_id=call_id or uid("call"),
            name=name,
            arguments="",
            type="function_call",
            status="in_progress",
        )
        self.calls.append((item, []))
        self.open_call(item, len(self.calls) - 1)

    def tool_delta(self, chunk):
        if not chunk:
            return
        item, chunks = self.calls[-1]
        chunks.append(chunk)
        self.call_delta(item, len(self.calls) - 1, chunk)

    def reconcile(self, calls, complete):
        if not complete:
            return
        if len(self.calls) > len(calls):
            raise ModelOutputError("Extra streamed function calls")
        for idx, call in enumerate(calls):
            function = call["function"]
            if idx >= len(self.calls):
                self.begin_tool(function["name"], call["id"])
            item, chunks = self.calls[idx]
            prefix = "".join(chunks)
            args = function["arguments"]
            if function["name"] != item["name"] or not args.startswith(prefix):
                raise ModelOutputError("Function call and wire representation disagree")
            call["id"] = item["call_id"]
            if len(args) > len(prefix):
                self.call_delta(item, idx, args[len(prefix) :])
            self.close_call(dict(item, arguments=args, status="completed"), idx)

    def close_call(self, item, index):
        pass


class Chat(FunctionStream):
    def __init__(self, body, send):
        self.base = dict(id="chatcmpl-" + secrets.token_hex(12), model=MODEL, created=int(time.time()))
        self.usage = bool((body.get("stream_options") or {}).get("include_usage"))
        self.send = send
        self.init_tools()
        self.thought = False

    def chunk(self, delta, finish=None):
        if self.send:
            self.send(
                dict(
                    self.base,
                    object="chat.completion.chunk",
                    choices=[dict(index=0, delta=delta, finish_reason=finish)],
                )
            )

    def start(self):
        self.chunk({"role": "assistant", "content": ""})

    def reasoning(self, text):
        if not self.thought and self.on_reasoning_start:
            self.on_reasoning_start()
        self.thought = True
        self.chunk({"reasoning_content": text})

    def end_reasoning(self):
        pass

    def text(self, text):
        self.chunk({"content": text})

    def open_call(self, item, index):
        self.chunk(
            dict(
                tool_calls=[
                    dict(
                        type="function",
                        index=index,
                        id=item["call_id"],
                        function=dict(name=item["name"], arguments=""),
                    )
                ]
            )
        )

    def call_delta(self, item, index, chunk):
        self.chunk(dict(tool_calls=[dict(index=index, function=dict(arguments=chunk))]))

    def finish(self, reply, finish, usage, stats):
        if not self.send:
            return dict(
                self.base,
                object="chat.completion",
                choices=[dict(index=0, message=reply, finish_reason=finish)],
                usage=usage,
                local_metrics=stats,
            )
        if reply.get("tool_calls") and not self.calls:
            # A buffered completion can safely publish a complete call at once.
            for i, c in enumerate(reply["tool_calls"]):
                self.chunk({"tool_calls": [dict(c, index=i)]})
        else:
            self.reconcile(reply.get("tool_calls", []), finish != "length")
        self.chunk({}, finish)
        if self.usage:
            self.send(dict(self.base, object="chat.completion.chunk", choices=[], usage=usage))
        self.send("[DONE]")


class Responses(FunctionStream):
    def __init__(self, body, send):
        self.base = dict(
            id=uid("resp"),
            model=MODEL,
            created_at=int(time.time()),
            object="response",
            output=[],
            status="in_progress",
            parallel_tool_calls=body.get("parallel_tool_calls", True),
            tool_choice=body.get("tool_choice", "auto"),
            tools=body.get("tools", []),
            previous_response_id=body.get("previous_response_id"),
            error=None,
            incomplete_details=None,
            instructions=body.get("instructions"),
            store=body.get("store", True),
            background=body.get("background", False),
            metadata=body.get("metadata") or {},
            reasoning=body.get("reasoning") or dict(effort=body.get("reasoning_effort") or "xhigh"),
            max_output_tokens=body.get("max_output_tokens"),
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            prompt_cache_key=body.get("prompt_cache_key"),
            text=body.get("text") or {"format": {"type": "text"}},
            usage=None,
        )
        self.send = send
        self.seq = 0
        self.message = self.reason = None
        self.init_tools()
        self.output = []
        self.thought = []
        self.body_parts = []
        self.before_terminal = None

    def event(self, kind, **fields):
        if self.before_terminal and kind in ("response.completed", "response.incomplete"):
            self.before_terminal(fields["response"])
        if self.send:
            self.send(dict(type=kind, sequence_number=self.seq, **fields), kind)
            self.seq += 1

    def start(self):
        self.event("response.created", response=self.base)
        self.event("response.in_progress", response=self.base)

    def video_call(self, call):
        self.start()
        self.event("response.output_item.added", output_index=0, item=call)
        self.event("response.output_item.done", output_index=0, item=call)
        result = dict(self.base, status="completed", output=[call], completed_at=int(time.time()))
        self.event("response.completed", response=result)
        return result

    def reasoning(self, text):
        if self.reason is None:
            if self.on_reasoning_start:
                self.on_reasoning_start()
            self.reason = dict(id=uid("rs"), type="reasoning", summary=[], content=[], status="in_progress")
            self.event("response.output_item.added", output_index=len(self.output), item=self.reason)
        self.thought.append(text)
        self.event(
            "response.reasoning_text.delta",
            item_id=self.reason["id"],
            output_index=len(self.output),
            content_index=0,
            delta=text,
        )

    def end_reasoning(self, status="completed"):
        if self.reason is None:
            return
        text = "".join(self.thought)
        self.event(
            "response.reasoning_text.done",
            item_id=self.reason["id"],
            output_index=len(self.output),
            content_index=0,
            text=text,
        )
        self.commit(dict(self.reason, content=[dict(type="reasoning_text", text=text)], status=status))
        self.reason = None

    def commit(self, item):
        index = len(self.output)
        self.output.append(item)
        self.event("response.output_item.done", output_index=index, item=item)

    def begin_text(self):
        self.end_reasoning()
        self.message = dict(id=uid("msg"), status="in_progress", role="assistant", type="message", content=[])
        self.event("response.output_item.added", output_index=len(self.output), item=self.message)
        self.event(
            "response.content_part.added",
            item_id=self.message["id"],
            output_index=len(self.output),
            content_index=0,
            part=dict(type="output_text", text="", annotations=[], logprobs=[]),
        )

    def text(self, text):
        if not self.message:
            self.begin_text()
        self.body_parts.append(text)
        self.event(
            "response.output_text.delta",
            item_id=self.message["id"],
            output_index=len(self.output),
            content_index=0,
            delta=text,
            logprobs=[],
        )

    def close_text(self, status="completed"):
        if self.message is None:
            return
        text = "".join(self.body_parts)
        part = dict(type="output_text", text=text, annotations=[], logprobs=[])
        fields = dict(item_id=self.message["id"], output_index=len(self.output), content_index=0)
        self.event("response.output_text.done", **fields, text=text, logprobs=[])
        self.event("response.content_part.done", **fields, part=part)
        self.commit(dict(self.message, content=[part], status=status))
        self.message = None

    def open_call(self, item, index):
        self.end_reasoning()
        self.close_text()
        if not index:
            self.call_offset = len(self.output)
        self.event("response.output_item.added", output_index=self.call_offset + index, item=item)

    def call_delta(self, item, index, chunk):
        self.event(
            "response.function_call_arguments.delta",
            item_id=item["id"],
            output_index=self.call_offset + index,
            delta=chunk,
        )

    def close_call(self, item, index):
        self.event(
            "response.function_call_arguments.done",
            item_id=item["id"],
            output_index=self.call_offset + index,
            name=item["name"],
            arguments=item["arguments"],
        )
        self.commit(item)

    def finish(self, reply, finish, usage, stats):
        status = "completed" if finish in ("stop", "tool_calls") else "incomplete"
        if not self.thought and reply.get("reasoning_content"):
            self.reasoning(reply["reasoning_content"])
        self.end_reasoning(status)
        text = reply.get("content") or ""
        if text and not self.body_parts:
            self.text(text)
        if self.body_parts and "".join(self.body_parts) != text:
            raise ModelOutputError("Answer did not match streamed text")
        self.close_text(status)
        self.reconcile(reply.get("tool_calls", []), status == "completed")
        output = self.output
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        metrics = dict(
            input_tokens=usage["prompt_tokens"],
            input_tokens_details=dict(
                cached_tokens=cached, cache_write_tokens=usage["prompt_tokens"] - cached
            ),
            output_tokens=usage["completion_tokens"],
            output_tokens_details=usage["completion_tokens_details"],
            total_tokens=usage["total_tokens"],
        )
        result = dict(
            self.base,
            status=status,
            output=output,
            usage=metrics,
            local_metrics=stats,
            completed_at=int(time.time()),
        )
        if status == "incomplete":
            result["incomplete_details"] = {"reason": "max_output_tokens"}
        self.event("response." + status, response=result)
        return result
