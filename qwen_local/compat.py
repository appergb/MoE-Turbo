"""Stateless API adapters over the shared Responses request and event model."""

import json
import re

from qwen_local.api_protocol import uid
from qwen_local.session import MODEL, json_text

GEMINI = re.compile(r"/(?:v1beta|v1)/models/([^/:]+):(generateContent|streamGenerateContent)")
ENDPOINTS = [
    "/v1/responses",
    "/responses",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    f"/v1beta/models/{MODEL}:generateContent",
    f"/v1beta/models/{MODEL}:streamGenerateContent",
]
ENDPOINT_TYPES = [
    "responses",
    "openai-response",
    "chat-completions",
    "completions",
    "anthropic-messages",
    "gemini",
]


def protocol(route):
    if route in ("/v1/chat/completions", "/chat/completions"):
        return "chat"
    if route in ("/v1/completions", "/completions"):
        return "completion"
    if route in ("/v1/messages", "/messages", "/v1/messages/count_tokens"):
        return "anthropic"
    if GEMINI.fullmatch(route):
        return "gemini"
    return "responses"


def _parts(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError("Expected text or a list of content blocks")
    out = []
    for block in value:
        kind = block.get("type")
        if kind == "text":
            out.append(dict(type="input_text", text=block["text"]))
        elif kind in ("image", "document"):
            src = block["source"]
            if src["type"] == "url":
                url = src["url"]
            elif src["type"] == "base64":
                url = f"data:{src['media_type']};base64,{src['data']}"
            else:
                raise ValueError("Unsupported media source")
            out.append(
                dict(type="input_image", image_url=url)
                if kind == "image"
                else dict(type="input_file", file_url=url, filename="document.pdf")
            )
        else:
            raise ValueError("Unsupported content block")
    return out


def _call(ident, name, arguments):
    return dict(type="function_call", call_id=ident, name=name, arguments=arguments)


def _messages(messages, anthropic):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected non-empty messages")
    items = []
    for m in messages:
        role, value = m["role"], m.get("content")
        if not anthropic:
            if role == "tool":
                items.append(dict(type="function_call_output", call_id=m["tool_call_id"], output=value))
                continue
            if role == "assistant" and m.get("reasoning_content"):
                items.append(
                    dict(type="reasoning", content=[dict(type="reasoning_text", text=m["reasoning_content"])])
                )
            if value is not None or not m.get("tool_calls"):
                items.append(dict(role=role, content=value))
            for call in m.get("tool_calls") or []:
                if role != "assistant" or call.get("type", "function") != "function":
                    raise ValueError("Expected assistant function calls")
                fn = call["function"]
                items.append(_call(call["id"], fn["name"], fn["arguments"]))
            continue
        if role not in ("assistant", "user"):
            raise ValueError("Expected user or assistant messages")
        if isinstance(value, str):
            items.append(dict(role=role, content=value))
            continue
        parts = []
        for block in value:
            kind = block["type"]
            if role == "assistant" and kind == "tool_use":
                if parts:
                    items.append(dict(role=role, content=_parts(parts)))
                    parts = []
                items.append(_call(block["id"], block["name"], block["input"]))
            elif role == "user" and kind == "tool_result":
                output = _parts(block.get("content", ""))
                if block.get("is_error"):
                    output = ["Tool error: ", *([output] if isinstance(output, str) else output)]
                items.append(dict(type="function_call_output", call_id=block["tool_use_id"], output=output))
            elif role == "assistant" and kind in ("thinking", "redacted_thinking"):
                continue
            else:
                parts.append(block)
        if parts:
            items.append(dict(role=role, content=_parts(parts)))
    return items


def _gemini_schema(schema):
    # The protobuf Schema enum uses uppercase names. Keep property names and enum values intact.
    if not isinstance(schema, dict):
        raise ValueError("Expected a schema object")
    out = dict(schema)
    if isinstance(out.get("type"), str):
        out["type"] = out["type"].lower()
    if "properties" in out:
        out["properties"] = {k: _gemini_schema(v) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _gemini_schema(out["items"])
    return out


def _gemini(body, match):
    model, action = match.groups()
    cfg = body.get("generationConfig") or {}
    if cfg.get("candidateCount", 1) != 1 or cfg.get("stopSequences"):
        raise ValueError("Only one candidate without custom stops is supported")
    items, pending = [], {}
    for msg in body["contents"]:
        role = {"user": "user", "model": "assistant"}[msg.get("role", "user")]
        parts = []
        for part in msg["parts"]:
            if parts and ("functionCall" in part or "functionResponse" in part):
                items.append(dict(role=role, content=parts))
                parts = []
            if "text" in part:
                if not part.get("thought"):
                    parts.append(dict(type="input_text", text=part["text"]))
            elif "inlineData" in part:
                data = part["inlineData"]
                parts.append(
                    dict(type="input_image", image_url=f"data:{data['mimeType']};base64,{data['data']}")
                )
            elif "functionCall" in part and role == "assistant":
                fn = part["functionCall"]
                ident = fn.get("id") or uid("call")
                pending.setdefault(fn["name"], []).append(ident)
                items.append(_call(ident, fn["name"], fn.get("args", {})))
            elif "functionResponse" in part and role == "user":
                fn = part["functionResponse"]
                ids = pending.get(fn["name"], [])
                ident = fn.get("id") or (ids[0] if ids else None)
                if ident not in ids:
                    raise ValueError("No matching function call")
                ids.remove(ident)
                items.append(
                    dict(type="function_call_output", call_id=ident, output=json_text(fn["response"]))
                )
            else:
                raise ValueError("Unsupported Gemini part")
        if parts:
            items.append(dict(role=role, content=parts))
    tools = []
    for group in body.get("tools") or []:
        for fn in group["functionDeclarations"]:
            tools.append(
                dict(
                    type="function",
                    name=fn["name"],
                    description=fn.get("description"),
                    parameters=fn.get("parametersJsonSchema") or _gemini_schema(fn.get("parameters", {})),
                )
            )
    choice = (body.get("toolConfig") or {}).get("functionCallingConfig", {})
    mode = {"AUTO": "auto", "ANY": "required", "NONE": "none"}[choice.get("mode", "AUTO")]
    if choice.get("allowedFunctionNames"):
        mode = dict(
            type="allowed_tools",
            mode=mode,
            tools=[dict(type="function", name=n) for n in choice["allowedFunctionNames"]],
        )
    system = "".join(p["text"] for p in body.get("systemInstruction", {}).get("parts", []))
    result = dict(
        model=model,
        input=items,
        instructions=system,
        stream=action == "streamGenerateContent",
        store=False,
        temperature=cfg.get("temperature"),
        top_p=cfg.get("topP"),
        top_k=cfg.get("topK"),
        max_output_tokens=cfg.get("maxOutputTokens"),
        tools=tools,
        tool_choice=mode,
    )
    if cfg.get("responseMimeType") == "application/json":
        schema = cfg.get("responseJsonSchema") or _gemini_schema(cfg.get("responseSchema", {}))
        result["text"] = {
            "format": dict(type="json_schema", schema=schema) if schema else dict(type="json_object")
        }
    return result


def normalize(kind, route, body):
    if kind == "gemini":
        return _gemini(body, GEMINI.fullmatch(route))
    anthropic = kind == "anthropic"
    if (
        body.get("n", 1) != 1
        or body.get("stop")
        or body.get("stop_sequences")
        or body.get("logprobs")
        or body.get("echo")
        or body.get("suffix")
        or body.get("best_of", 1) != 1
    ):
        raise ValueError("Only one completion without custom stops, echo, suffix or logprobs is supported")
    if body.get("background"):
        raise ValueError("Background mode requires /v1/responses")
    if kind == "completion":
        items = body.get("prompt")
        if not isinstance(items, str):
            raise ValueError("Expected one text prompt")
    else:
        items = _messages(body.get("messages"), anthropic)
    result = {
        k: body[k]
        for k in (
            "model",
            "stream",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "seed",
            "presence_penalty",
            "parallel_tool_calls",
            "reasoning_effort",
            "reasoning",
            "prompt_cache_key",
            "chat_template_kwargs",
            "enable_thinking",
            "tools",
            "tool_choice",
        )
        if k in body
    }
    result.update(
        input=items, store=False, max_output_tokens=body.get("max_completion_tokens", body.get("max_tokens"))
    )
    if body.get("response_format"):
        result["text"] = {"format": body["response_format"]}
    if anthropic:
        if body.get("system"):
            result["instructions"] = [dict(role="system", content=_parts(body["system"]))]
        result["tools"] = [
            dict(
                type="function",
                name=t["name"],
                description=t.get("description"),
                parameters=t["input_schema"],
                strict=t.get("strict", False),
            )
            for t in body.get("tools") or []
        ]
        choice = body.get("tool_choice") or {"type": "auto"}
        result["tool_choice"] = (
            dict(type="function", name=choice["name"])
            if choice["type"] == "tool"
            else {"none": "none", "any": "required", "auto": "auto"}[choice["type"]]
        )
        if choice.get("disable_parallel_tool_use"):
            result["parallel_tool_calls"] = False
        if body.get("thinking"):
            result["enable_thinking"] = {"enabled": True, "adaptive": True, "disabled": False}[
                body["thinking"]["type"]
            ]
        config = body.get("output_config") or {}
        if config.get("format"):
            result["text"] = {"format": config["format"]}
        if config.get("effort"):
            result["reasoning_effort"] = config["effort"]
    return result


def error_body(kind, code, error):
    if kind == "anthropic":
        error_type = {
            500: "api_error",
            502: "api_error",
            503: "overloaded_error",
            413: "request_too_large",
        }.get(code, error["type"])
        return dict(type="error", error=dict(type=error_type, message=error["message"], code=error["code"]))
    if kind == "gemini":
        status = {
            400: "INVALID_ARGUMENT",
            401: "UNAUTHENTICATED",
            403: "PERMISSION_DENIED",
            404: "NOT_FOUND",
            429: "RESOURCE_EXHAUSTED",
            503: "UNAVAILABLE",
        }.get(code, "INTERNAL")
        return dict(error=dict(code=code, message=error["message"], status=status))
    return dict(error=error)


def _content(response):
    text, calls = [], []
    for item in response["output"]:
        if item["type"] == "message":
            text.extend(p["text"] for p in item["content"])
        elif item["type"] == "function_call":
            calls.append(item)
    return "".join(text), calls


class Chat:
    def __init__(self, send, body, *, legacy=False):
        self.send = send
        self.legacy = legacy
        self.include_usage = (body.get("stream_options") or {}).get("include_usage", False)
        self.ident = uid("cmpl" if legacy else "chatcmpl")
        self.index = 0

    def packet(self, response, choices, usage=None, *, stream=False):
        kind = (
            "text_completion" if self.legacy else ("chat.completion.chunk" if stream else "chat.completion")
        )
        out = dict(
            id=self.ident,
            object=kind,
            created=response["created_at"],
            model=response["model"],
            choices=choices,
        )
        if usage or (stream and self.include_usage):
            out["usage"] = usage
        return out

    @staticmethod
    def call(item):
        return dict(
            id=item["call_id"], type="function", function=dict(name=item["name"], arguments=item["arguments"])
        )

    def chunk(self, delta, finish=None):
        choice = dict(index=0, finish_reason=finish, logprobs=None)
        if self.legacy:
            choice["text"] = delta.get("content", "")
        else:
            choice["delta"] = delta
        self.send(self.packet(self.base, [choice], stream=True))

    def event(self, data, event):
        if event == "response.created":
            self.base = data["response"]
            if not self.legacy:
                self.chunk(dict(role="assistant", content=""))
        elif event == "response.output_text.delta":
            self.chunk(dict(content=data["delta"]))
        elif event == "response.reasoning_text.delta" and not self.legacy:
            self.chunk(dict(reasoning_content=data["delta"]))
        elif event == "response.output_item.done" and data["item"]["type"] == "function_call":
            self.chunk(dict(tool_calls=[dict(self.call(data["item"]), index=self.index)]))
            self.index += 1
        elif event in ("response.completed", "response.incomplete"):
            result = self.render(data["response"])
            self.chunk({}, result["choices"][0]["finish_reason"])
            if self.include_usage:
                self.send(self.packet(self.base, [], result["usage"], stream=True))
            self.send("[DONE]")

    def render(self, response):
        text, calls = _content(response)
        metrics = response["usage"]
        usage = dict(
            prompt_tokens=metrics["input_tokens"],
            completion_tokens=metrics["output_tokens"],
            total_tokens=metrics["total_tokens"],
            prompt_tokens_details=metrics["input_tokens_details"],
            completion_tokens_details=metrics["output_tokens_details"],
        )
        reason = "length" if response["status"] == "incomplete" else ("tool_calls" if calls else "stop")
        choice = dict(index=0, finish_reason=reason, logprobs=None)
        if self.legacy:
            choice["text"] = text
        else:
            message = dict(role="assistant", content=text or None)
            if calls:
                message["tool_calls"] = [self.call(c) for c in calls]
            for item in response["output"]:
                if item["type"] == "reasoning":
                    message["reasoning_content"] = "".join(p["text"] for p in item["content"])
            choice["message"] = message
        return self.packet(response, [choice], usage)


class Messages:
    def __init__(self, send, body):
        self.send = send
        self.ident = uid("msg")
        self.index = 0
        self.open = False

    def emit(self, event, **fields):
        self.send(dict(type=event, **fields), event)

    def close(self):
        if self.open:
            self.emit("content_block_stop", index=self.index)
            self.index += 1
            self.open = False

    def event(self, data, event):
        if event == "response.created":
            self.emit("message_start", message=self.message([], None, 0, 0))
        elif event == "response.output_text.delta":
            if not self.open:
                self.emit("content_block_start", index=self.index, content_block=dict(type="text", text=""))
                self.open = True
            self.emit(
                "content_block_delta", index=self.index, delta=dict(type="text_delta", text=data["delta"])
            )
        elif event == "response.output_item.done" and data["item"]["type"] == "function_call":
            self.close()
            item = data["item"]
            self.emit(
                "content_block_start",
                index=self.index,
                content_block=dict(type="tool_use", id=item["call_id"], name=item["name"], input={}),
            )
            self.open = True
            self.emit(
                "content_block_delta",
                index=self.index,
                delta=dict(type="input_json_delta", partial_json=item["arguments"]),
            )
            self.close()
        elif event in ("response.completed", "response.incomplete"):
            self.close()
            msg = self.render(data["response"])
            self.emit(
                "message_delta",
                delta=dict(stop_reason=msg["stop_reason"], stop_sequence=None),
                usage=msg["usage"],
            )
            self.emit("message_stop")

    def message(self, blocks, reason, inputs, outputs):
        return dict(
            id=self.ident,
            type="message",
            role="assistant",
            model=MODEL,
            content=blocks,
            stop_reason=reason,
            stop_sequence=None,
            usage=dict(input_tokens=inputs, output_tokens=outputs),
        )

    def render(self, response):
        text, calls = _content(response)
        blocks = [dict(type="text", text=text)] if text else []
        blocks.extend(
            dict(type="tool_use", id=c["call_id"], name=c["name"], input=json.loads(c["arguments"]))
            for c in calls
        )
        reason = "max_tokens" if response["status"] == "incomplete" else ("tool_use" if calls else "end_turn")
        return self.message(
            blocks, reason, response["usage"]["input_tokens"], response["usage"]["output_tokens"]
        )


class Gemini:
    def __init__(self, send, body):
        self.send = send

    def event(self, data, event):
        if event == "response.output_text.delta":
            self.send(self.packet([dict(text=data["delta"])]))
        elif event in ("response.completed", "response.incomplete"):
            self.send(self.render(data["response"], stream=True))

    @staticmethod
    def packet(parts):
        return dict(candidates=[dict(index=0, content=dict(role="model", parts=parts))], modelVersion=MODEL)

    def render(self, response, stream=False):
        text, calls = _content(response)
        parts = [dict(text=text)] if text and not stream else []
        parts.extend(
            dict(functionCall=dict(id=c["call_id"], name=c["name"], args=json.loads(c["arguments"])))
            for c in calls
        )
        packet = self.packet(parts)
        packet["candidates"][0]["finishReason"] = (
            "MAX_TOKENS" if response["status"] == "incomplete" else "STOP"
        )
        usage = response["usage"]
        packet["usageMetadata"] = dict(
            promptTokenCount=usage["input_tokens"],
            candidatesTokenCount=usage["output_tokens"],
            totalTokenCount=usage["total_tokens"],
        )
        return packet


def adapter(kind, send, body):
    if kind == "completion":
        return Chat(send, body, legacy=True)
    return {"chat": Chat, "anthropic": Messages, "gemini": Gemini}[kind](send, body)
