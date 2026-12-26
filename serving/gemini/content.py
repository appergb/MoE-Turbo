"""Google Gen AI native request/response types with direct local execution."""

from __future__ import annotations

import base64
import json
import uuid
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import replace

from google.genai import types

from serving.generation.constraints import effort, sampling, stops
from serving.generation.ports import Answer
from serving.transport.operation import Operation, Provider, once


def json_schema(value):
    if isinstance(value, list):
        return [json_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, v in value.items():
        if key == "type" and isinstance(v, str):
            if v.upper() != "TYPE_UNSPECIFIED":
                result[key] = v.lower()
        elif key in ("properties", "$defs", "definitions") and isinstance(v, dict):
            result[key] = {name: json_schema(field) for name, field in v.items()}
        elif key not in ("nullable", "propertyOrdering"):
            result[key] = json_schema(v)
    if value.get("nullable"):
        if isinstance(result.get("type"), str):
            result["type"] = [result["type"], "null"]
        elif isinstance(result.get("anyOf"), list) and {"type": "null"} not in result["anyOf"]:
            result["anyOf"] = [*result["anyOf"], {"type": "null"}]
    return result


def shape(mime, schema):
    if mime and mime not in ("text/plain", "application/json"):
        raise ValueError("This model returns text or structured JSON")
    if mime == "text/plain" and schema is not None:
        raise ValueError("Structured schema requires application/json response_mime_type")
    if schema is not None:
        return {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": json_schema(schema), "strict": True},
        }
    return {"type": "json_object"} if mime == "application/json" else None


def function(tool):
    schema = tool.get("parametersJsonSchema", tool.get("parameters", {"type": "object"}))
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": json_schema(schema),
    }


def calls(config, declaration):
    tools = []
    for value in declaration:
        group = types.Tool.model_validate(value).model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
        if set(group) - {"functionDeclarations"}:
            raise ValueError(
                "Hosted Gemini tools are unavailable; declare local functionDeclarations instead"
            )
        if not group.get("functionDeclarations"):
            raise ValueError("A local function declaration is required")
        tools.extend(function(t) for t in group["functionDeclarations"])
    choice = (config or {}).get("functionCallingConfig") or {}
    allowed = choice.get("allowedFunctionNames")
    if allowed:
        if any(n not in {t["name"] for t in tools} for n in allowed):
            raise ValueError("Undeclared function selected")
        tools = [t for t in tools if t["name"] in allowed]
    mode = choice.get("mode") or "AUTO"
    if mode == "VALIDATED":
        raise ValueError("Gemini VALIDATED function calling is unavailable on this local backend")
    if mode not in ("AUTO", "NONE", "ANY", "MODE_UNSPECIFIED"):
        raise ValueError("Unknown function calling mode")
    return tools, {"NONE": "none", "ANY": "any"}.get(mode, "auto")


def text_part(s):
    return {"type": "text", "text": s}


def uri(mime, data):
    if not isinstance(mime, str) or not mime.startswith(("image/", "video/")):
        raise ValueError("Only image and video inputs are supported by this local backend")
    if not isinstance(data, str):
        data = base64.b64encode(data).decode("ascii")
    return {
        "type": "video" if mime.startswith("video/") else "image",
        "source": f"data:{mime};base64,{data}",
    }


def _function_response_content(reply, resolve):
    payload = json.dumps(reply.response if reply.response is not None else {}, ensure_ascii=False)
    extra_parts = getattr(reply, "parts", None) or []
    if not extra_parts:
        return payload
    out = [text_part(payload)]
    for sub in extra_parts:
        if blob := getattr(sub, "inline_data", None):
            if not blob.mime_type or not blob.data:
                raise ValueError("Empty inline media in function_response")
            out.append(uri(blob.mime_type, blob.data))
        elif ref := getattr(sub, "file_data", None):
            out.append(resolve(ref.file_uri))
        else:
            raise ValueError("Unsupported Gemini function_response part")
    return out


def _pair_results(calls, replies):
    """Reserve explicit results before assigning the remaining calls by name and position."""
    answered = {reply["tool_call_id"] for reply in replies}
    reserved = answered | {call["id"] for call in calls}
    available = defaultdict(deque)
    for index, call in enumerate(calls):
        if not call["id"]:
            generated = f"gemini_{index}"
            while generated in reserved:
                generated += "_"
            call["id"] = generated
        if call["id"] not in answered:
            available[call["function"]["name"]].append(call["id"])
    for reply in replies:
        if not reply["tool_call_id"]:
            ids = available[reply["name"]]
            reply["tool_call_id"] = ids.popleft() if ids else reply["name"]


def chat_messages(contents, resolve):
    messages = []
    calls, replies = [], []
    for raw in contents:
        content = types.Content.model_validate(raw)
        if content.role not in ("model", "user", "system", None):
            raise ValueError("Invalid Google content role")
        role = "assistant" if content.role == "model" else (content.role or "user")
        parts, invocations, thoughts = [], [], []

        def flush(role=role, parts=parts, invocations=invocations, thoughts=thoughts):
            if not (parts or invocations or thoughts):
                return
            data = {"role": role, "content": list(parts)}
            if thoughts:
                data["reasoning_content"] = "".join(thoughts)
            if invocations:
                data["tool_calls"] = list(invocations)
            if calls or replies:
                _pair_results(calls, replies)
                replies.clear()
            calls[:] = invocations
            messages.append(data)
            parts.clear()
            invocations.clear()
            thoughts.clear()

        for part in content.parts or []:
            if part.text is not None:
                if part.thought:
                    thoughts.append(part.text)
                else:
                    parts.append(text_part(part.text))
            elif call := part.function_call:
                if role != "assistant":
                    raise ValueError("A function call must belong to a model turn")
                if part.thought_signature is not None:
                    raise ValueError(
                        "Gemini thought signatures are not supported by this local backend"
                    )
                invocations.append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.args or {}},
                    }
                )
            elif reply := part.function_response:
                flush()
                result = {
                    "role": "tool",
                    "tool_call_id": reply.id,
                    "name": reply.name,
                    "content": _function_response_content(reply, resolve),
                }
                replies.append(result)
                messages.append(result)
            elif blob := part.inline_data:
                if not blob.mime_type or not blob.data:
                    raise ValueError("Empty inline media")
                parts.append(uri(blob.mime_type, blob.data))
            elif ref := part.file_data:
                parts.append(resolve(ref.file_uri))
            else:
                raise ValueError("Unsupported Gemini content part")
        flush()
    if calls or replies:
        _pair_results(calls, replies)
    return messages


def usage(answer):
    stats = answer.stats
    cached = min(max(0, stats.reused), stats.prompt_tokens)
    cand = max(0, stats.output_tokens - answer.reasoning_tokens)
    return {
        "promptTokenCount": stats.prompt_tokens,
        "cachedContentTokenCount": cached,
        "candidatesTokenCount": cand,
        "thoughtsTokenCount": answer.reasoning_tokens,
        "totalTokenCount": stats.prompt_tokens + stats.output_tokens,
    }


def _resolve_thinking(config: types.GenerationConfig) -> str:
    conf = config.thinking_config or types.ThinkingConfig()
    level = getattr(conf.thinking_level, "value", conf.thinking_level)
    if isinstance(level, str):
        level = level.lower()
        if level == "thinking_level_unspecified":
            level = None
    budget = conf.thinking_budget
    if budget is not None and (type(budget) is not int or budget < -1):
        raise ValueError("Invalid thinking_budget")
    if budget == 0:
        return "off"
    if level is not None:
        return effort(level)
    if budget is not None and budget > 0:
        return "low" if budget < 2048 else ("high" if budget < 8192 else "xhigh")
    return effort(None)


class Content(Provider):
    def file(self, account, identifier):
        if not isinstance(identifier, str) or not identifier.startswith("files/"):
            raise ValueError("Only local file references are accepted")
        file = self.resources.get(account, "files", identifier)
        return uri(file["info"]["mimeType"], file["data"])

    def prepare_input(self, ctx, body):
        cache = {}
        if key := body.get("cachedContent"):
            cache = self.resources.get(ctx.account, "cachedContents", key)["request"]
            if any(
                body.get(k) is not None and cache.get(k) is not None
                for k in ("systemInstruction", "tools", "toolConfig")
            ):
                raise ValueError("A cached instruction or tool set cannot be redefined")
        prefix = list(cache.get("contents") or [])
        data = {**cache, **{k: v for k, v in body.items() if v is not None}}
        if system := data.get("systemInstruction"):
            if isinstance(system, str):
                prefix.insert(0, {"role": "system", "parts": [{"text": system}]})
            else:
                prefix.insert(0, {**system, "role": "system"})
        messages = chat_messages(
            prefix + list(body.get("contents") or []), lambda s: self.file(ctx.account, s)
        )
        tools, choice = calls(data.get("toolConfig"), data.get("tools") or [])
        ordered_tools = self.order_tools(ctx.account, tools)
        raw_config = data.get("generationConfig") or {}
        config = types.GenerationConfig.model_validate(raw_config)
        if config.response_logprobs or config.logprobs is not None:
            raise ValueError("This execution backend does not expose sampled log probabilities")
        if (
            config.speech_config
            or config.audio_timestamp
            or getattr(config, "image_config", None)
            or (isinstance(raw_config, dict) and raw_config.get("imageConfig"))
        ):
            raise ValueError("Only text responses are available")
        if config.response_modalities and any(
            str(getattr(t, "value", t)).upper() != "TEXT" for t in config.response_modalities
        ):
            raise ValueError("Only text responses are available")
        think = _resolve_thinking(config)
        values = config.model_dump(mode="json", exclude_none=True)
        if config.top_k is not None and int(config.top_k) == config.top_k:
            values["top_k"] = int(config.top_k)
        fmt = shape(
            config.response_mime_type,
            values.get("response_json_schema", values.get("response_schema")),
        )
        return self.formats.request(
            messages,
            ordered_tools,
            choice=choice,
            effort=think,
            response_format=fmt,
            limit=config.max_output_tokens,
            sampling=sampling(values),
            stops=stops(config.stop_sequences),
        ), config

    def create(self, ctx, model, body, *, count=False, stream=False, alt="sse"):
        self.check_model(model)
        if stream and alt not in ("sse", "json"):
            raise ValueError("alt must be 'sse' or 'json'")
        if count and "generateContentRequest" in body:
            body = body["generateContentRequest"]
            if body.get("model"):
                self.check_model(body["model"])
        prepared, config = self.prepare_input(ctx, body)
        if count:
            return once(lambda: {"totalTokens": self.model.count(prepared.request, ctx.cancel)})
        candidates = config.candidate_count if config.candidate_count is not None else 1
        if not 1 <= candidates <= 8:
            raise ValueError("candidateCount must be between one and eight")
        thoughts = config.thinking_config and config.thinking_config.include_thoughts
        metadata = {"responseId": "gen-" + uuid.uuid4().hex, "modelVersion": self.model.id}

        def run():
            with self.model.prepare(prepared.request, ctx.cancel) as turn:
                yield from emit_candidates(turn)

        def emit_candidates(initial):
            totals = {}
            for i in range(candidates):
                turn = initial
                request = initial.request
                if i and "seed" in request.sampling:
                    request = replace(
                        request,
                        sampling={
                            **request.sampling,
                            "seed": (request.sampling["seed"] + i) % 2**32,
                        },
                    )
                    turn = replace(initial, request=request)
                with closing(self.model.generate(turn)) as events:
                    for event in self.formats.checked(prepared, events):
                        candidate = {"index": i}
                        response = {**metadata, "candidates": [candidate]}
                        if isinstance(event, Answer):
                            candidate["finishReason"] = (
                                "MAX_TOKENS" if event.stats.finish == "length" else "STOP"
                            )
                            current = usage(event)
                            if i:
                                current["cachedContentTokenCount"] = totals[
                                    "cachedContentTokenCount"
                                ]
                            for k in ("thoughtsTokenCount", "candidatesTokenCount"):
                                current[k] += totals.get(k, 0)
                            current["totalTokenCount"] = (
                                current["promptTokenCount"]
                                + current["thoughtsTokenCount"]
                                + current["candidatesTokenCount"]
                            )
                            totals = current
                            response["usageMetadata"] = current
                        else:
                            if event.kind == "reasoning" and not thoughts:
                                continue
                            if call := event.call:
                                part = {
                                    "functionCall": {
                                        "id": call.id,
                                        "name": call.name,
                                        "args": call.arguments,
                                    }
                                }
                            else:
                                part = {"text": event.text}
                                if event.kind == "reasoning":
                                    part["thought"] = True
                            candidate["content"] = {"role": "model", "parts": [part]}
                        yield response

        def collect(events):
            results = [
                {"index": i, "content": {"role": "model", "parts": []}} for i in range(candidates)
            ]
            totals = {}
            for event in events:
                chunk = event["candidates"][0]
                candidate = results[chunk["index"]]
                if "finishReason" in chunk:
                    candidate["finishReason"] = chunk["finishReason"]
                    totals = event["usageMetadata"]
                    continue
                parts = candidate["content"]["parts"]
                p = chunk["content"]["parts"][0]
                if (
                    "text" in p
                    and parts
                    and "text" in parts[-1]
                    and parts[-1].get("thought") == p.get("thought")
                ):
                    parts[-1]["text"] += p["text"]
                else:
                    parts.append(p)
            result = {**metadata, "candidates": results, "usageMetadata": totals}
            types.GenerateContentResponse.model_validate(result)
            return result

        return Operation(run, collect, stream, "data" if alt == "sse" else "array")
