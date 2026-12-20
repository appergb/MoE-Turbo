"""Full OpenAI Responses API (2025-2026) wire protocol & bidirectional Qwen4 adapter."""

import json
import secrets
import time

from qwen_local.conversations import _validate_metadata
from qwen_local.session import DEFAULT_EFFORT, MODEL, ModelOutputError, as_text

ALLOWED_INCLUDE = frozenset(
    {
        "reasoning.encrypted_content",
        "message.input_image.image_url",
        "file_search_call.results",
        "web_search_call.results",
        "code_interpreter_call.outputs",
    }
)
ALLOWED_SERVICE_TIERS = frozenset({"auto", "default", "flex", "priority", "scale"})
ALLOWED_SUMMARY = frozenset({None, "auto", "concise", "detailed"})
ALLOWED_TRUNCATION = frozenset({"disabled", "auto"})
ALLOWED_VERBOSITY = frozenset({None, "low", "medium", "high"})


def uid(kind: str) -> str:
    return kind + "_" + secrets.token_hex(12)


def _summarize_thought(text: str, mode: str) -> str:
    clean = text.strip()
    if not clean or mode in ("auto", "detailed"):
        return text
    # "concise": extract crisp first + concluding thought lines within ~360 chars
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(clean) <= 360 or len(lines) <= 2:
        return clean[:360]
    head = lines[0][:170]
    tail = lines[-1][:170]
    return f"{head} ... {tail}" if head != tail else head


def validate_include(include) -> set[str]:
    if include is None:
        return set()
    if not isinstance(include, list) or not all(isinstance(x, str) for x in include):
        raise ValueError("include must be an array of strings")
    for item in include:
        if item == "message.output_text.logprobs":
            raise ValueError(f"Model {MODEL} does not expose sampled token logprobs in include")
        if item not in ALLOWED_INCLUDE:
            raise ValueError(f"Unsupported include value: {item}")
    return set(include)


def normalize_public_tools(tools) -> list[dict]:
    """Validate and canonicalize tools in standard flat Responses API format."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    seen_names: set[str] = set()
    public_tools: list[dict] = []
    for t in tools:
        if not isinstance(t, dict):
            raise ValueError("Each tool definition must be an object")
        kind = t.get("type", "function")
        if kind == "video_read":
            public_tools.append(dict(t))
            continue
        if kind != "function":
            raise ValueError(
                f"Hosted tool '{kind}' is not available on this self-hosted Qwen4 endpoint. "
                "Register client/server functions with type='function'."
            )
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Function tool is missing a valid 'name'")
        if name in seen_names:
            raise ValueError(f"Duplicate function tool name: '{name}'")
        seen_names.add(name)
        params = fn.get("parameters") if fn.get("parameters") is not None else {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            raise ValueError(f"Function '{name}' parameters must be a JSON Schema object")
        strict = fn.get("strict", False)
        if not isinstance(strict, bool):
            raise ValueError(f"Function '{name}' strict must be boolean")
        public_tools.append(
            dict(
                type="function",
                name=name,
                description=fn.get("description") or "",
                parameters=params,
                strict=strict,
            )
        )
    return public_tools


def normalize_public_tool_choice(tool_choice, public_tools: list[dict]):
    """Support 'none', 'auto', 'required', {'type':'function','name':...}, and {'type':'allowed_tools',...}."""
    if tool_choice is None:
        return "auto", public_tools, "auto"
    fn_names = {t["name"] for t in public_tools if t.get("type") == "function"}
    if isinstance(tool_choice, str):
        if tool_choice not in ("none", "auto", "required"):
            raise ValueError("Invalid tool_choice string; expected 'none', 'auto', or 'required'")
        if tool_choice == "required" and not fn_names:
            raise ValueError("tool_choice='required' requires at least one function tool")
        return tool_choice, ([] if tool_choice == "none" else public_tools), tool_choice
    if not isinstance(tool_choice, dict):
        raise ValueError("Invalid tool_choice")
    kind = tool_choice.get("type")
    if kind == "function":
        name = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice.get("function"), dict) else tool_choice.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Function tool_choice requires 'name'")
        if name not in fn_names:
            raise ValueError(f"tool_choice function '{name}' is not in tools")
        filtered = [t for t in public_tools if t.get("type") != "function" or t["name"] == name]
        return dict(type="function", name=name), filtered, "required"
    if kind == "allowed_tools":
        mode = tool_choice.get("mode", "auto")
        if mode not in ("auto", "required"):
            raise ValueError("allowed_tools mode must be 'auto' or 'required'")
        allowed_list = tool_choice.get("tools")
        if not isinstance(allowed_list, list) or not allowed_list:
            raise ValueError("allowed_tools requires a non-empty 'tools' list")
        allowed_names = set()
        canonical_refs = []
        for entry in allowed_list:
            if not isinstance(entry, dict) or entry.get("type", "function") != "function" or not entry.get("name"):
                raise ValueError("Each allowed_tools entry must specify type='function' and name")
            if entry["name"] not in fn_names:
                raise ValueError(f"allowed_tools references undeclared function '{entry['name']}'")
            allowed_names.add(entry["name"])
            canonical_refs.append(dict(type="function", name=entry["name"]))
        filtered = [t for t in public_tools if t.get("type") != "function" or t["name"] in allowed_names]
        return dict(type="allowed_tools", mode=mode, tools=canonical_refs), filtered, mode
    raise ValueError(f"Unsupported tool_choice type: {kind}")


def normalize_text_config(text_field) -> tuple[dict, dict]:
    """Return (public_text_echo, internal_response_format)."""
    if text_field is None:
        return {"format": {"type": "text"}}, {"type": "text"}
    if not isinstance(text_field, dict):
        raise ValueError("text must be an object")
    verbosity = text_field.get("verbosity")
    if verbosity not in ALLOWED_VERBOSITY:
        raise ValueError("text.verbosity must be 'low', 'medium', or 'high'")
    fmt = text_field.get("format") or {"type": "text"}
    if not isinstance(fmt, dict):
        raise ValueError("text.format must be an object")
    fkind = fmt.get("type", "text")
    if fkind == "text":
        pub_fmt = {"type": "text"}
        internal_fmt = {"type": "text"}
    elif fkind == "json_object":
        pub_fmt = {"type": "json_object"}
        internal_fmt = {"type": "json_object"}
    elif fkind == "json_schema":
        schema = (fmt.get("json_schema") or {}).get("schema") if isinstance(fmt.get("json_schema"), dict) else fmt.get("schema")
        name = (fmt.get("json_schema") or {}).get("name") if isinstance(fmt.get("json_schema"), dict) else fmt.get("name") or "response_schema"
        desc = fmt.get("description")
        strict = fmt.get("strict", False)
        if not isinstance(schema, dict):
            raise ValueError("json_schema format requires a 'schema' object")
        if not isinstance(name, str) or not 1 <= len(name) <= 64:
            raise ValueError("json_schema format requires a 'name' of 1 to 64 characters")
        if not isinstance(strict, bool):
            raise ValueError("json_schema 'strict' must be boolean")
        pub_fmt = dict(type="json_schema", name=name, description=desc, schema=schema, strict=strict)
        internal_fmt = dict(type="json_schema", schema=schema)
    else:
        raise ValueError("text.format.type must be 'text', 'json_object', or 'json_schema'")
    pub_text = {"format": pub_fmt}
    if verbosity is not None:
        pub_text["verbosity"] = verbosity
    return pub_text, internal_fmt


def video_request(body, saved):
    """Map video_read to local sampling, or hand metadata and frame reads to the caller."""
    tools = body.get("tools") or []
    video = [t for t in tools if isinstance(t, dict) and t.get("type") == "video_read"]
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
        if not isinstance(item, dict):
            continue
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


def _assistant_text(content_field) -> str:
    if content_field is None:
        return ""
    if isinstance(content_field, str):
        return content_field
    if not isinstance(content_field, list):
        raise ValueError("Assistant content must be string or content part array")
    parts = []
    for p in content_field:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") in ("output_text", "input_text", "text"):
            if not isinstance(p.get("text"), str):
                raise ValueError("Text content part requires string 'text'")
            parts.append(p["text"])
        elif isinstance(p, dict) and p.get("type") == "refusal":
            parts.append(str(p.get("refusal") or ""))
        else:
            raise ValueError("Unsupported assistant content part")
    return "".join(parts)


def to_chat(body: dict, saved: dict | None, content=as_text, *, scope: tuple = ("local", ""), item_lookup=None):
    """Convert standard OpenAI Responses request body into internal Qwen4 session payload."""
    if body.get("prompt"):
        raise ValueError("Hosted prompt templates are not supported on self-hosted endpoints. Pass instructions/input.")
    if body.get("previous_response_id") and body.get("conversation"):
        raise ValueError("Pass either 'previous_response_id' or 'conversation', not both.")

    validate_include(body.get("include"))
    _validate_metadata(body.get("metadata"))

    truncation = body.get("truncation") or "disabled"
    if truncation not in ALLOWED_TRUNCATION:
        raise ValueError("truncation must be 'disabled' or 'auto'")

    service_tier = body.get("service_tier") or "auto"
    if service_tier not in ALLOWED_SERVICE_TIERS:
        raise ValueError("Invalid service_tier")

    max_tool_calls = body.get("max_tool_calls")
    if max_tool_calls is not None and (type(max_tool_calls) is not int or max_tool_calls < 1):
        raise ValueError("max_tool_calls must be a positive integer")

    reasoning_cfg = body.get("reasoning")
    if reasoning_cfg is not None and not isinstance(reasoning_cfg, dict):
        raise ValueError("reasoning must be an object")
    summary_mode = (reasoning_cfg or {}).get("summary")
    if summary_mode not in ALLOWED_SUMMARY:
        raise ValueError("reasoning.summary must be 'auto', 'concise', 'detailed', or null")

    public_tools = normalize_public_tools(body.get("tools"))
    _, filtered_tools, effective_tool_choice = normalize_public_tool_choice(
        body.get("tool_choice"), public_tools
    )
    pub_text, internal_format = normalize_text_config(body.get("text"))

    messages: list[dict] = []
    prior_call_ids: set[str] = set()
    completed_call_ids: set[str] = set()
    if saved is not None:
        for prev in saved["messages"]:
            prev_content = prev.get("content")
            cloned = dict(prev, content=list(prev_content)) if isinstance(prev_content, list) else dict(prev)
            messages.append(cloned)
            for tc in cloned.get("tool_calls") or ():
                if tc.get("id"):
                    prior_call_ids.add(tc["id"])
            if cloned.get("role") == "tool" and cloned.get("tool_call_id"):
                completed_call_ids.add(str(cloned["tool_call_id"]))

    raw = body.get("input")
    if raw is None and saved is not None and saved.get("is_conversation"):
        raw = []
    elif isinstance(raw, str):
        raw = [dict(role="user", content=raw)]
    if not isinstance(raw, list):
        raise ValueError("Expected 'input' as a string or array of items")

    # Resolve item_reference entries before walking items
    expanded_raw: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("Each input item must be an object")
        if entry.get("type") == "item_reference":
            ref_id = entry.get("id")
            if not isinstance(ref_id, str) or not ref_id:
                raise ValueError("item_reference requires string 'id'")
            if item_lookup is None:
                raise LookupError(f"Referenced item '{ref_id}' is unavailable")
            expanded_raw.append(item_lookup(ref_id))
        else:
            expanded_raw.append(entry)

    reasoning = ""
    pending_call_ids: set[str] = prior_call_ids - completed_call_ids
    current_call_ids: set[str] = set()

    for item in expanded_raw:
        kind = item.get("type", "message")
        if kind == "reasoning":
            text_piece = ""
            if item.get("content"):
                text_piece = "".join(
                    p["text"]
                    for p in item.get("content") or []
                    if isinstance(p, dict)
                    and p.get("type") in ("reasoning_text", "text")
                    and isinstance(p.get("text"), str)
                )
            if not text_piece and item.get("summary"):
                text_piece = "".join(
                    p["text"]
                    for p in item.get("summary") or []
                    if isinstance(p, dict)
                    and p.get("type") == "summary_text"
                    and isinstance(p.get("text"), str)
                )
            if text_piece:
                reasoning = (reasoning + "\n" + text_piece).strip() if reasoning else text_piece
            continue

        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer", "tool"):
                raise ValueError(f"Invalid message role: {role!r}")
            if role == "assistant":
                m = dict(role="assistant", content=_assistant_text(item.get("content")))
                if reasoning:
                    m["reasoning_content"] = reasoning
            elif role in ("user", "tool"):
                m = dict(role=role, content=content(item.get("content")))
                if role == "tool":
                    m["tool_call_id"] = str(item.get("tool_call_id") or item.get("call_id") or "")
            else:
                m = dict(role=role, content=as_text(item.get("content")))
            reasoning = ""
            messages.append(m)
        elif kind == "function_call":
            call_id = item.get("call_id") or item.get("id")
            name = item.get("name")
            arguments = item.get("arguments", "{}")
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                raise ValueError("function_call input item requires 'call_id' and 'name'")
            if call_id in prior_call_ids or call_id in current_call_ids:
                raise ValueError(f"function_call call_id '{call_id}' was already used")
            current_call_ids.add(call_id)
            pending_call_ids.add(call_id)
            call = dict(
                type="function",
                id=call_id,
                function=dict(name=name, arguments=arguments),
            )
            if not reasoning and messages and messages[-1]["role"] == "assistant":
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
            cid = item.get("call_id")
            if not isinstance(cid, str) or not cid:
                raise ValueError("function_call_output requires 'call_id'")
            if cid not in pending_call_ids:
                raise ValueError(f"function_call_output call_id '{cid}' has no matching function_call in input")
            pending_call_ids.remove(cid)
            messages.append(dict(role="tool", tool_call_id=cid, content=content(item.get("output"))))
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
            messages.append(dict(role="user", content=json.dumps(item["output"], ensure_ascii=False)))
        elif kind in ("video_read_call", "video_metadata_call"):
            if item.get("status", "completed") != "completed" or not any(
                x.get("type") == kind + "_output" and x.get("call_id") == item.get("call_id")
                for x in expanded_raw
            ):
                raise ValueError("Replay requires the completed video call output")
        else:
            raise ValueError("Unsupported input item " + str(kind))

    instructions = body.get("instructions")
    instr_msgs: list[dict] = []
    if instructions is not None:
        if isinstance(instructions, str):
            if instructions:
                instr_msgs.append(dict(role="developer", content=instructions))
        elif isinstance(instructions, list):
            for ins in instructions:
                if isinstance(ins, dict) and ins.get("role") in ("system", "developer"):
                    instr_msgs.append(dict(role=ins["role"], content=as_text(ins.get("content"))))
                else:
                    raise ValueError("instructions array items must have role 'system' or 'developer'")
        else:
            raise ValueError("Expected instructions as string or system/developer message array")

    verbosity = pub_text.get("verbosity")
    if verbosity in ("low", "high") and internal_format.get("type") == "text":
        v_note = (
            "Keep your final response concise and direct."
            if verbosity == "low"
            else "Provide a thorough, comprehensive, and detailed response."
        )
        instr_msgs.append(dict(role="developer", content=v_note))

    req = {
        k: body[k]
        for k in (
            "model",
            "seed",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "store",
            "parallel_tool_calls",
        )
        if k in body and body[k] is not None
    }
    fn_tools = [t for t in filtered_tools if t.get("type") == "function"]
    if fn_tools or effective_tool_choice != "auto":
        req["tools"] = fn_tools
        req["tool_choice"] = effective_tool_choice
    req["truncation"] = truncation
    req["max_tool_calls"] = max_tool_calls
    req["response_format"] = internal_format
    req["messages"] = instr_msgs + messages
    req["max_completion_tokens"] = body.get("max_output_tokens")
    req["reasoning_effort"] = (reasoning_cfg or {}).get("effort") or body.get("reasoning_effort")
    return req, messages


class FunctionStream:
    """Keep a single stable identity for each call. Only finish validated JSON."""

    def init_tools(self, max_tool_calls: int | None = None):
        self.calls = []
        self.max_tool_calls = max_tool_calls
        self.on_tool_start = None
        self.on_reasoning_start = None

    def begin_tool(self, name, call_id=None):
        if self.max_tool_calls is not None and len(self.calls) >= self.max_tool_calls:
            return False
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
        return True

    def tool_delta(self, chunk):
        if not chunk or not self.calls:
            return
        if self.max_tool_calls is not None and len(self.calls) > self.max_tool_calls:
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


class Responses(FunctionStream):
    def __init__(self, body: dict, send, *, scope: tuple = ("local", ""), conv_id: str | None = None):
        public_tools = [t for t in normalize_public_tools(body.get("tools")) if t.get("type") == "function"]
        pub_tool_choice, _, _ = normalize_public_tool_choice(body.get("tool_choice"), public_tools)
        pub_text, _ = normalize_text_config(body.get("text"))
        reasoning_in = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        effort_val = reasoning_in.get("effort") or body.get("reasoning_effort") or DEFAULT_EFFORT or "high"
        summary_val = reasoning_in.get("summary")
        thinking_on = effort_val not in ("none", "off")
        temp_default = 1.0 if thinking_on else 0.7
        top_p_default = 0.95 if thinking_on else 0.8

        self.scope = scope
        self.include = validate_include(body.get("include"))
        self.summary_mode = summary_val
        self.started_stream = False
        self.base = dict(
            id=uid("resp"),
            object="response",
            created_at=int(time.time()),
            completed_at=None,
            status="queued" if body.get("background") else "in_progress",
            incomplete_details=None,
            model=MODEL,
            previous_response_id=body.get("previous_response_id"),
            conversation={"id": conv_id} if conv_id else None,
            instructions=body.get("instructions"),
            output=[],
            error=None,
            tools=public_tools,
            tool_choice=pub_tool_choice,
            truncation=body.get("truncation") or "disabled",
            parallel_tool_calls=body.get("parallel_tool_calls", True),
            text=pub_text,
            top_p=body.get("top_p") if body.get("top_p") is not None else top_p_default,
            presence_penalty=body.get("presence_penalty") if body.get("presence_penalty") is not None else 0.0,
            frequency_penalty=body.get("frequency_penalty") if body.get("frequency_penalty") is not None else 0.0,
            top_logprobs=0,
            temperature=body.get("temperature") if body.get("temperature") is not None else temp_default,
            reasoning=dict(effort=effort_val, summary=summary_val),
            usage=None,
            max_output_tokens=body.get("max_output_tokens"),
            max_tool_calls=body.get("max_tool_calls"),
            store=body.get("store", True),
            background=body.get("background", False),
            service_tier=body.get("service_tier") or "default",
            metadata=_validate_metadata(body.get("metadata")),
            user=body.get("user"),
            safety_identifier=body.get("safety_identifier"),
            prompt_cache_key=body.get("prompt_cache_key"),
        )
        self.send = send
        self.seq = 0
        self.message = self.reason = None
        self.summary_streaming = False
        self.init_tools(body.get("max_tool_calls"))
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

    def emit_queued(self):
        self.event("response.queued", response=dict(self.base, status="queued"))

    def start(self):
        if self.started_stream:
            return
        self.started_stream = True
        self.base["status"] = "in_progress"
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
            out_idx = len(self.output)
            self.event("response.output_item.added", output_index=out_idx, item=self.reason)
            self.event(
                "response.content_part.added",
                item_id=self.reason["id"],
                output_index=out_idx,
                content_index=0,
                part=dict(type="reasoning_text", text=""),
            )
            if self.summary_mode in ("auto", "detailed"):
                self.summary_streaming = True
                self.event(
                    "response.reasoning_summary_part.added",
                    item_id=self.reason["id"],
                    output_index=out_idx,
                    summary_index=0,
                    part=dict(type="summary_text", text=""),
                )
        out_idx = len(self.output)
        self.thought.append(text)
        self.event(
            "response.reasoning_text.delta",
            item_id=self.reason["id"],
            output_index=out_idx,
            content_index=0,
            delta=text,
        )
        if self.summary_streaming:
            self.event(
                "response.reasoning_summary_text.delta",
                item_id=self.reason["id"],
                output_index=out_idx,
                summary_index=0,
                delta=text,
            )

    def end_reasoning(self, status="completed", *, thinking_ids: list[int] | None = None):
        if self.reason is None:
            return
        out_idx = len(self.output)
        text = "".join(self.thought)
        content_part = dict(type="reasoning_text", text=text)
        self.event(
            "response.reasoning_text.done",
            item_id=self.reason["id"],
            output_index=out_idx,
            content_index=0,
            text=text,
        )
        self.event(
            "response.content_part.done",
            item_id=self.reason["id"],
            output_index=out_idx,
            content_index=0,
            part=content_part,
        )
        summaries = []
        if self.summary_mode in ("auto", "detailed", "concise") and text.strip():
            sum_txt = _summarize_thought(text, self.summary_mode)
            sum_part = dict(type="summary_text", text=sum_txt)
            if not self.summary_streaming:
                self.event(
                    "response.reasoning_summary_part.added",
                    item_id=self.reason["id"],
                    output_index=out_idx,
                    summary_index=0,
                    part=dict(type="summary_text", text=""),
                )
                self.event(
                    "response.reasoning_summary_text.delta",
                    item_id=self.reason["id"],
                    output_index=out_idx,
                    summary_index=0,
                    delta=sum_txt,
                )
            self.event(
                "response.reasoning_summary_text.done",
                item_id=self.reason["id"],
                output_index=out_idx,
                summary_index=0,
                text=sum_txt,
            )
            self.event(
                "response.reasoning_summary_part.done",
                item_id=self.reason["id"],
                output_index=out_idx,
                summary_index=0,
                part=sum_part,
            )
            summaries.append(sum_part)
            self.summary_streaming = False

        final_item = dict(
            self.reason,
            summary=summaries,
            content=[content_part],
            status=status,
        )
        self.commit(final_item)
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
        reply.pop("_thinking_ids", None)
        if not self.thought and reply.get("reasoning_content"):
            self.reasoning(reply["reasoning_content"])
        if self.reason is not None:
            self.end_reasoning(status)
        text = reply.get("content") or ""
        if text and not self.body_parts:
            self.text(text)
        if self.body_parts and "".join(self.body_parts) != text:
            raise ModelOutputError("Answer did not match streamed text")
        self.close_text(status)
        calls = reply.get("tool_calls", [])
        if self.max_tool_calls is not None:
            calls = calls[: self.max_tool_calls]
        self.reconcile(calls, status == "completed")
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
