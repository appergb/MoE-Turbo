"""Typed function calling for the local Responses endpoint. No default access to tools or files."""

import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import httpx2
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict, ValidationError

from qwen_local.session import MODEL, QUANTIZATION


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[Arguments]
    run: Callable[[Arguments], Any]

    def schema(self):
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.arguments.model_json_schema(),
        }


def execute_call(registry, name, raw):
    """Validate before dispatch. Only explicitly registered callbacks can run."""
    tool = registry.get(name)
    if tool is None:
        return {"ok": False, "error": "Unknown tool. Use only listed tools."}, False
    try:
        parsed = tool.arguments.model_validate_json(raw, strict=True)
    except ValidationError as exc:
        errors = [{"field": list(e["loc"]), "reason": e["type"]} for e in exc.errors(include_input=False)]
        return {
            "ok": False,
            "error": "Invalid arguments. Correct them and try again.",
            "issues": errors,
        }, False
    # Never retry a callback after an exception. Its side effects may already have happened.
    return tool.run(parsed), True


def ask_local(
    task,
    *,
    instructions="",
    tools=(),
    max_steps=24,
    max_output_tokens=131072,
    timeout=3600,
    busy_timeout=0,
    on_turn=None,
    session=None,
):
    """Run one serial child task. Never retry a tool or an ambiguous network failure."""
    registry = {tool.name: tool for tool in tools}
    if len(registry) != len(tools):
        raise ValueError("Duplicate tool name")
    schemas = [tool.schema() for tool in tools]
    session = session or "subagent-" + uuid.uuid4().hex
    prior = None
    pending = task
    turns = []
    invalid = 0
    with OpenAI(
        base_url="http://127.0.0.1:8051/v1",
        api_key=os.getenv("QWEN_LOCAL_KEY", "local"),
        timeout=timeout,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False),
    ) as client:
        for _ in range(max_steps):
            until = time.monotonic() + busy_timeout
            while True:
                try:
                    reply = client.responses.create(
                        model=MODEL,
                        input=pending,
                        instructions=instructions,
                        previous_response_id=prior,
                        prompt_cache_key=session,
                        tools=schemas,
                        parallel_tool_calls=False,
                        reasoning={"effort": "high"},
                        max_output_tokens=max_output_tokens,
                    )
                    break
                except RateLimitError as exc:
                    delay = max(1, float(exc.response.headers.get("Retry-After", "1")))
                    if time.monotonic() + delay > until:
                        raise
                    time.sleep(delay)
            prior = reply.id
            metrics = reply.local_metrics
            if (
                metrics["quantization"] != QUANTIZATION
                or metrics["effort"] != "high"
                or metrics["ple"] != "iq4_nl"
            ):
                raise RuntimeError("Unexpected model configuration")
            turns.append(metrics)
            if on_turn:
                on_turn(metrics)
            if reply.status != "completed":
                raise RuntimeError("Model stopped before finishing the turn")
            calls = [item for item in reply.output if item.type == "function_call"]
            if not calls:
                return dict(text=reply.output_text, turns=turns, invalid_calls=invalid)
            if len(calls) != 1:
                raise RuntimeError("Expected one serial tool call")
            call = calls[0]
            result, valid = execute_call(registry, call.name, call.arguments)
            invalid += int(not valid)
            pending = [
                dict(
                    type="function_call_output",
                    call_id=call.call_id,
                    output=json.dumps(result, ensure_ascii=False, allow_nan=False),
                )
            ]
    raise RuntimeError("Subagent turn limit reached")
