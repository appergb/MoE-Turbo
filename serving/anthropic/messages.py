from __future__ import annotations

from anthropic.types.message_count_tokens_params import MessageCountTokensParams
from anthropic.types.message_create_params import MessageCreateParams

from serving.generation.constraints import effort, sampling, stops
from serving.transport.operation import Operation, Provider, once, validate

_ALLOWED_BLOCKS = frozenset(
    {"text", "image", "thinking", "redacted_thinking", "tool_use", "tool_result"}
)
_ALLOWED_TOOL_RESULT_BLOCKS = frozenset({"text", "image"})


def _check_request(body: dict, *, count: bool) -> None:
    if body.get("container") or body.get("mcp_servers"):
        raise ValueError("Hosted containers and server MCP tools are unavailable")
    for tool in body.get("tools") or ():
        if isinstance(tool, dict) and tool.get("type") not in (None, "custom"):
            raise ValueError("Only local custom function tools are supported")
    system = body.get("system")
    if isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and block.get("type") != "text":
                raise ValueError(f"Unsupported Anthropic system block type: {block.get('type')}")
    for msg in body.get("messages") or ():
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind not in _ALLOWED_BLOCKS:
                raise ValueError(f"Unsupported Anthropic content block type: {kind}")
            if kind == "redacted_thinking":
                raise ValueError(
                    "Anthropic redacted_thinking blocks are unavailable on this local backend"
                )
            if kind == "thinking" and block.get("signature") not in (None, ""):
                raise ValueError(
                    "Anthropic thinking signatures are unavailable on this local backend"
                )
            if kind == "tool_result" and isinstance(block.get("content"), list):
                for sub in block["content"]:
                    if isinstance(sub, dict) and sub.get("type") not in _ALLOWED_TOOL_RESULT_BLOCKS:
                        raise ValueError(
                            f"Unsupported Anthropic tool_result block type: {sub.get('type')}"
                        )
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        budget = thinking.get("budget_tokens")
        if type(budget) is not int or budget < 1024:
            raise ValueError("thinking.budget_tokens must be an integer >= 1024")
        if not count and body.get("max_tokens") is not None and budget >= body["max_tokens"]:
            raise ValueError("thinking.budget_tokens must be less than max_tokens")


def _resolve_effort(body: dict, options: dict) -> str:
    thinking = (body.get("thinking") or {}).get("type")
    if thinking == "disabled":
        return "off"
    out = body.get("output_config") or {}
    requested = out.get("effort")
    if requested is not None:
        return effort(requested)
    if options.get("reasoning_effort") is not None:
        return effort(options["reasoning_effort"])
    return effort(None, enabled=options.get("enable_thinking"))


class Messages(Provider):
    def create(self, ctx, body, *, count=False):
        validate(MessageCountTokensParams if count else MessageCreateParams, body)
        self.check_model(body.get("model"))
        _check_request(body, count=count)
        messages, tools, options = self.wire.anthropic_to_messages(dict(body))
        ordered_tools = self.order_tools(ctx.account, tools)
        out = body.get("output_config") or {}
        choice = body.get("tool_choice") or {}
        fmt = out.get("format") or body.get("output_format")
        if fmt:
            if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
                raise ValueError("Only JSON Schema output is supported")
            if not isinstance(fmt.get("schema"), dict):
                raise ValueError("output_config.format.schema must be an object")
            fmt = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": fmt["schema"], "strict": True},
            }
        prepared = self.formats.request(
            messages,
            ordered_tools,
            choice=choice or None,
            parallel=not bool(choice.get("disable_parallel_tool_use")),
            effort=_resolve_effort(body, options),
            limit=None if count else body.get("max_tokens"),
            response_format=fmt,
            sampling=sampling(body),
            stops=stops(body.get("stop_sequences")),
        )
        if count:
            return once(lambda: {"input_tokens": self.model.count(prepared.request, ctx.cancel)})

        def run():
            with self.prepare(ctx, prepared) as turn:
                svc = self.events(prepared, turn)
                for pair in self.wire.anthropic_events(
                    svc,
                    body,
                    turn.encoded.ids,
                    prepared.request.effort != "off",
                    prepared.request.tools,
                    turn.limit,
                    ctx.cancel,
                ):
                    if pair:
                        payload = pair[1]
                        if pair[0] == "message_start":
                            payload["message"]["usage"].update(
                                cache_creation_input_tokens=0,
                                cache_read_input_tokens=0,
                            )
                        elif pair[0] == "message_delta":
                            # Report only actual reuse. The backend does not attest cache writes.
                            done_info = svc.last_done or {}
                            reused = min(
                                max(0, int(done_info.get("reused") or 0)),
                                len(turn.encoded.ids),
                            )
                            payload["usage"].update(
                                input_tokens=max(0, len(turn.encoded.ids) - reused),
                                cache_creation_input_tokens=0,
                                cache_read_input_tokens=reused,
                            )
                        yield payload

        def collect(events):
            return self.wire.anthropic_collect((e["type"], e) for e in events)

        return Operation(run, collect, bool(body.get("stream")))
