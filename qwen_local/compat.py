"""Stateless API adapters over the shared Responses request and event model."""

import json
import re
import threading

from qwen_local import polystrata as poly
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


def _call(ident, name, arguments):
    return dict(type="function_call", call_id=ident, name=name, arguments=arguments)


def _messages(body, anthropic):
    """Delegate chat dialects to the pinned server, then attach local media and call IDs."""
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise ValueError("Expected non-empty messages")
    convert = poly.anthropic_to_messages if anthropic else poly.openai_to_messages
    # Let the gateway resolve documents and images with its existing media policy.
    # The upstream converter moves image references along with reordered tool results.
    media = {}
    def preserve(parts):
        if not isinstance(parts, list):
            return parts
        converted = []
        for block in parts:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind in ("document", "file", "input_file", "image_url", "input_image"):
                if kind == "document":
                    src = block["source"]
                    if src["type"] == "base64":
                        url = f"data:{src['media_type']};base64,{src['data']}"
                    elif src["type"] == "url":
                        url = src["url"]
                    else:
                        raise ValueError("Unsupported document source")
                    block = dict(type="input_file", file_url=url, filename="document.pdf")
                ref = uid("media")
                media[ref] = block
                block = dict(type="input_image", image_url=ref)
            elif kind == "tool_result":
                value = preserve(block.get("content", ""))
                if block.get("is_error"):
                    value = [dict(type="text", text="Tool error: "), *value] if isinstance(value, list) else "Tool error: " + value
                block = dict(block, content=value)
            converted.append(block)
        return converted

    prepared = [dict(m, content=preserve(m.get("content"))) for m in body["messages"]]
    messages, tools, options = convert(dict(body, messages=prepared))
    items = []
    for message in messages:
        role, value = message["role"], message.get("content")
        if isinstance(value, list):
            value = [media.get(p["source"], dict(type="input_image", image_url=p["source"]))
                     if p["type"] == "image" else p for p in value]
        if role == "tool":
            items.append(dict(type="function_call_output", call_id=message["tool_call_id"], output=value))
            continue
        if role == "assistant" and message.get("reasoning_content"):
            items.append(dict(type="reasoning", content=[dict(type="reasoning_text", text=message["reasoning_content"])]))
        if value or not message.get("tool_calls"):
            items.append(dict(role=role, content=value))
        for call in message.get("tool_calls") or []:
            if role != "assistant":
                raise ValueError("Expected assistant function calls")
            fn = call["function"]
            items.append(_call(call["id"], fn["name"], fn["arguments"]))
    if anthropic:
        strict = {t["name"] for t in body.get("tools") or [] if t.get("strict")}
        for t in tools or []:
            if t["name"] in strict:
                t["strict"] = True
    return items, tools, options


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
        items, tools, options = _messages(body, anthropic)
        body = dict(body, tools=tools, **options)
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


class PolyStream:
    """Adapt the worker's push callbacks to PolyStrata's pull-based event generators."""

    engine = None

    def __init__(self, send, body, kind):
        self.send = send
        self.kind = kind
        self.include_usage = (body.get("stream_options") or {}).get("include_usage", False)
        self.pending = None
        self.job = None
        self.prompt = 0
        self.stream = None

    def model_for(self, req):
        return MODEL

    def run(self, *args, **kwargs):
        # A ping yields control back to the calling worker without a helper thread.
        while True:
            if self.pending is None:
                yield "ping", None
                continue
            item, self.pending = self.pending, None
            yield item
            if item[0] == "done":
                return

    def _generator(self, prompt):
        generate = poly.anthropic_events if self.kind == "anthropic" else poly.openai_chunks
        return generate(self, {}, range(prompt), False, None, None, threading.Event())

    def _push(self, item):
        self.pending = item
        if self.stream is None:
            self.stream = self._generator(self.prompt or getattr(self.job, "prompt", 0))
        for packet in self.stream:
            if packet is None:
                break
            if self.kind == "anthropic":
                name, data = packet
                self.send(data, name)
            else:
                usage = packet.pop("usage", None)
                if self.kind == "completion":
                    packet["object"] = "text_completion"
                    for choice in packet["choices"]:
                        choice["text"] = choice.pop("delta").get("content", "")
                        choice["logprobs"] = None
                self.send(packet)
                if usage and self.include_usage:
                    self.send(dict(packet, choices=[], usage=usage))
        if item[0] == "done" and self.kind != "anthropic":
            self.send("[DONE]")

    @staticmethod
    def _call(item):
        return poly.Event("tool_call", call=poly.ToolCall(item["name"], json.loads(item["arguments"]), item["call_id"]))

    @staticmethod
    def _done(response):
        usage = response["usage"]
        return "done", dict(finish="stop" if response["status"] == "completed" else "length",
                            prompt_tokens=usage["input_tokens"], completion_tokens=usage["output_tokens"],
                            reused=usage["input_tokens_details"]["cached_tokens"])

    def event(self, data, event):
        if event == "response.output_text.delta":
            self._push(("event", poly.Event("content", data["delta"])))
        elif event == "response.reasoning_text.delta" and self.kind == "chat":
            self._push(("event", poly.Event("reasoning", data["delta"])))
        elif event == "response.output_item.done" and data["item"]["type"] == "function_call":
            self._push(("event", self._call(data["item"])))
        elif event in ("response.completed", "response.incomplete"):
            self.prompt = data["response"]["usage"]["input_tokens"]
            self._push(self._done(data["response"]))

    def render(self, response):
        packets = []
        self.prompt = response["usage"]["input_tokens"]
        self.stream = self._generator(self.prompt)
        for item in response["output"]:
            if item["type"] == "function_call":
                ev = self._call(item)
            elif item["type"] == "message":
                ev = poly.Event("content", "".join(p["text"] for p in item["content"]))
            elif item["type"] == "reasoning" and self.kind == "chat":
                ev = poly.Event("reasoning", "".join(p["text"] for p in item["content"]))
            else:
                continue
            self.pending = ("event", ev)
            packets.extend(iter(lambda: next(self.stream, None), None))
        self.pending = self._done(response)
        packets.extend(self.stream)
        if self.kind == "anthropic":
            return poly.anthropic_collect(packets)
        reply = poly.openai_collect(packets)
        reply["usage"]["completion_tokens_details"] = response["usage"]["output_tokens_details"]
        if self.kind == "completion":
            reply["object"] = "text_completion"
            for choice in reply["choices"]:
                choice["text"] = choice.pop("message")["content"]
                choice["logprobs"] = None
        return reply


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
    return Gemini(send, body) if kind == "gemini" else PolyStream(send, body, kind)
