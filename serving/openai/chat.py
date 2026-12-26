from __future__ import annotations

import uuid

from openai.types.chat.completion_create_params import CompletionCreateParams

from serving.generation.constraints import effort, sampling, stops
from serving.transport.operation import Operation, Provider, validate

_VIDEO_PARTS = ("video_url", "input_video", "video")
_ALLOWED_CHAT_PARTS = ("text", "input_text", "output_text", "refusal", "image_url", "input_image", "image", *_VIDEO_PARTS)


def _media_source(part: dict, kind: str) -> str:
    if kind == "video":
        src = part.get("source") or part.get("video_url") or ""
    else:
        src = part.get("video_url") or part.get("image_url") or part.get("source") or ""
    if isinstance(src, dict):
        src = src.get("url") or ""
    if not isinstance(src, str) or not src:
        raise ValueError(f"Missing media URL in {kind} content part")
    return src


def _check_and_prepare_body(body: dict) -> tuple[dict, dict[str, list[dict]]]:
    if body.get("logprobs") or body.get("top_logprobs"):
        raise ValueError("This execution backend does not expose sampled log probabilities")
    if body.get("n", 1) != 1:
        raise ValueError("This deployment supports one candidate per Chat Completions request")
    if body.get("audio") is not None:
        raise ValueError("Audio output is not supported")
    modalities = body.get("modalities")
    if modalities is not None and any(m != "text" for m in modalities):
        raise ValueError("Only text output modality is supported")
    if body.get("web_search_options") is not None:
        raise ValueError("Hosted web search is unavailable. Declare a local function instead.")
    if body.get("logit_bias"):
        raise ValueError("logit_bias is not supported by this execution backend")
    if body.get("functions") is not None or body.get("function_call") is not None:
        raise ValueError("Use tools and tool_choice instead of deprecated functions/function_call")
    for tool in body.get("tools") or ():
        if isinstance(tool, dict) and tool.get("type") not in (None, "function"):
            raise ValueError("Only local function tools are supported")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        return body, {}

    # Normalize consecutive leading system/developer text messages, preserve `reasoning`
    # alias on assistant turns, validate content part types, and carry video parts cleanly.
    normalized = []
    video_parts: dict[str, list[dict]] = {}
    nonce = uuid.uuid4().hex
    lead_sys: list[str] = []
    at_start = True

    def flush_lead():
        nonlocal at_start
        if lead_sys:
            normalized.append({"role": "system", "content": "\n\n".join(lead_sys)})
            lead_sys.clear()
        at_start = False

    for msg in raw_messages:
        if not isinstance(msg, dict):
            flush_lead()
            normalized.append(msg)
            continue
        role = msg.get("role")
        content = msg.get("content")
        if at_start and role in ("system", "developer") and isinstance(content, str):
            lead_sys.append(content)
            continue
        flush_lead()
        item = dict(msg)
        if item.get("role") == "assistant" and not item.get("reasoning_content") and item.get("reasoning"):
            item["reasoning_content"] = item["reasoning"]
        if isinstance(content, list):
            has_video = False
            rebuilt = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind is not None and kind not in _ALLOWED_CHAT_PARTS:
                    raise ValueError(f"Unsupported content part type: {kind}")
                if kind in _VIDEO_PARTS:
                    if role in ("system", "developer"):
                        raise ValueError("System messages support text content only")
                    has_video = True
                    rebuilt.append({"type": "video", "source": _media_source(part, kind)})
                elif kind in ("image_url", "input_image", "image"):
                    if role in ("system", "developer"):
                        raise ValueError("System messages support text content only")
                    src = part.get("image_url") if kind != "image" else part.get("source")
                    if isinstance(src, dict):
                        src = src.get("url") or ""
                    rebuilt.append({"type": "image", "source": src or ""})
                elif kind == "refusal":
                    rebuilt.append({"type": "text", "text": part.get("refusal") or ""})
                elif kind in ("text", "input_text", "output_text", None):
                    rebuilt.append({"type": "text", "text": part.get("text", "")})
            if has_video:
                token = f"__moe_video_{nonce}_{len(video_parts)}__"
                video_parts[token] = rebuilt
                item["content"] = token
        normalized.append(item)
    flush_lead()
    return {**body, "messages": normalized}, video_parts


def _normalize_tool_choice(tools: list[dict], choice):
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        spec = choice.get("allowed_tools") or {}
        if not isinstance(spec, dict):
            raise ValueError("allowed_tools must be an object")
        allowed = []
        for entry in spec.get("tools") or ():
            if not isinstance(entry, dict):
                raise TypeError("Each allowed_tools entry must be an object")
            name = entry.get("name") or (entry.get("function") or {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Each allowed tool must specify a function name")
            allowed.append(name)
        declared = {t["name"] for t in tools}
        if any(name not in declared for name in allowed):
            raise ValueError("A selected tool must be declared")
        allowed_set = set(allowed)
        tools = [t for t in tools if t["name"] in allowed_set]
        mode = spec.get("mode", "auto")
        if mode not in ("auto", "required", "none"):
            raise ValueError("Unsupported allowed_tools mode")
        return tools, mode
    return tools, choice


def _resolve_effort(body: dict, options: dict) -> str:
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise TypeError("chat_template_kwargs must be an object")
    raw_effort = body.get("reasoning_effort")
    if raw_effort is None or raw_effort == "":
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict):
            raw_effort = reasoning.get("effort")
    if raw_effort is None or raw_effort == "":
        raw_effort = kwargs.get("reasoning_effort")
    explicit_thinking = kwargs.get("enable_thinking")
    if explicit_thinking is None:
        explicit_thinking = body.get("enable_thinking")
    enabled = (
        explicit_thinking
        if explicit_thinking is not None
        else (options.get("enable_thinking") if raw_effort is None else None)
    )
    return effort(raw_effort, enabled=enabled)


class Chat(Provider):
    def create(self, ctx, body):
        check_body = (
            {**body, "reasoning_effort": "none"}
            if body.get("reasoning_effort") == "off"
            else body
        )
        validate(CompletionCreateParams, check_body)
        self.check_model(body.get("model"))
        norm_body, video_parts = _check_and_prepare_body(body)
        messages, tools, options = self.wire.openai_to_messages(norm_body)
        if video_parts:
            messages = [
                {**m, "content": video_parts[m["content"]]}
                if isinstance(m.get("content"), str) and m["content"] in video_parts
                else m
                for m in messages
            ]
        ordered_tools = self.order_tools(ctx.account, tools)
        selected_tools, choice = _normalize_tool_choice(ordered_tools, body.get("tool_choice"))
        kwargs = body.get("chat_template_kwargs") or {}
        limit = (
            body["max_completion_tokens"]
            if body.get("max_completion_tokens") is not None
            else body.get("max_tokens")
        )
        prepared = self.formats.request(
            messages,
            selected_tools,
            choice=choice,
            response_format=body.get("response_format"),
            parallel=body.get("parallel_tool_calls", True),
            effort=_resolve_effort(body, options),
            preserve_thinking=kwargs.get("preserve_thinking", True),
            limit=limit,
            sampling=sampling(body),
            stops=stops(body.get("stop")),
        )
        stream = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def run():
            with self.prepare(ctx, prepared) as turn:
                svc = self.events(prepared, turn)
                for chunk in self.wire.openai_chunks(
                    svc,
                    body,
                    turn.encoded.ids,
                    prepared.request.effort != "off",
                    prepared.request.tools,
                    turn.limit,
                    ctx.cancel,
                ):
                    if chunk is None:
                        continue
                    if "usage" in chunk:
                        usage = chunk["usage"]
                        prompt_tokens = usage.get("prompt_tokens", len(turn.encoded.ids))
                        cached = min(
                            max(0, (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                            prompt_tokens,
                        )
                        reasoning_tokens = int((svc.last_done or {}).get("reasoning_tokens") or 0)
                        usage["prompt_tokens_details"] = {"cached_tokens": cached}
                        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
                        if stream:
                            usage = chunk.pop("usage")
                            yield chunk
                            if include_usage:
                                yield {**chunk, "choices": [], "usage": usage}
                        else:
                            yield chunk
                    else:
                        yield chunk

        def collect(chunks):
            result = self.wire.openai_collect(chunks)
            result["choices"][0]["message"].setdefault("refusal", None)
            return result

        return Operation(run, collect, stream, "chat")
