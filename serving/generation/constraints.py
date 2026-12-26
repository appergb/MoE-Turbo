"""Bind existing schema and tool codecs to the exact model tokenizer."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from jsonschema import validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from .ports import Answer, Delta
from .turn import InvalidAnswer, Request


@lru_cache(maxsize=256)
def _validator(encoded: str):
    schema = json.loads(encoded)
    cls = validators.validator_for(schema)
    try:
        cls.check_schema(schema)
        return cls(schema, registry=Registry())
    except SchemaError as exc:
        raise ValueError("Invalid function schema") from exc


def _schema(tool: dict):
    value = tool.get("parameters") or {"type": "object"}
    return _validator(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True))


class ToolArguments:
    def __init__(self, parse):
        self._parse = parse

    def __call__(self, body: str, schema: dict) -> dict:
        call = self._parse(body, schema)
        if call.name != schema["name"]:
            raise InvalidAnswer("Function name mismatch")
        try:
            _schema(schema).validate(call.arguments)
            json.dumps(call.arguments, allow_nan=False)
        except (Unresolvable, ValidationError, ValueError) as exc:
            raise InvalidAnswer("Arguments do not match the declared function schema") from exc
        return call.arguments


@dataclass(frozen=True)
class Prepared:
    request: Request
    validator: object = None


class Formats:
    def __init__(self, wire, controls: dict[str, int]):
        self._wire = wire
        self._trigger = str(controls["</think>"])
        self._pair = f"{controls['<tool_call>']}:{controls['</tool_call>']}"

    def request(
        self, messages, tools=None, *, response_format=None, choice=None, **kwargs
    ) -> Prepared:
        tools = list(tools or [])
        for tool in tools:
            _schema(tool)
        required = None
        if isinstance(choice, dict):
            name = choice.get("name") or (choice.get("function") or {}).get("name")
            choice = choice.get("type")
            if choice in ("function", "tool"):
                if not name:
                    raise ValueError("A forced function needs a name")
                required = name
                tools = [tool for tool in tools if tool["name"] == name]
            elif choice not in ("any", "auto", "none"):
                raise ValueError("Unsupported tool choice")
        if choice == "none":
            tools = []
        elif choice in ("required", "any"):
            required = "*"
        elif choice not in (None, "auto", "tool", "function"):
            raise ValueError("Unknown tool choice")
        if required:
            directive = (
                "Use a declared tool for this turn."
                if required == "*"
                else f"Call the declared tool {required} for this turn."
            )
            messages = _instruct(messages, directive)
        if tools and not kwargs.get("parallel", True):
            messages = _instruct(messages, "Make at most one tool call in this turn.")
        messages, validator = self._wire.prepare_format(
            response_format, messages, with_tools=bool(tools)
        )
        trigger = self._trigger if kwargs.get("effort", "high") != "off" else None
        grammar = None
        if tools:
            built = self._wire.build_qwen_tool_call_structural_tag(tools)
            if built:
                gid, payload = built
                grammar = ((gid, "structural_tag", False, payload), trigger, self._pair)
        elif validator is not None:
            grammar = (
                (
                    validator.grammar_gid,
                    validator.grammar_kind,
                    validator.grammar_strict,
                    validator.grammar_schema_json,
                ),
                trigger,
                None,
            )
        return Prepared(
            Request(messages, tools, required=required, grammar=grammar, **kwargs), validator
        )

    def checked(self, prepared: Prepared, stream) -> Iterator[Delta | Answer]:
        if prepared.validator is None:
            yield from stream
            return
        pending = []
        called = False
        for item in stream:
            if isinstance(item, Answer):
                if not called and item.stats.finish != "length":
                    try:
                        text = self._wire.validated_json(
                            "".join(pending), prepared.validator, item.stats.finish
                        )
                    except self._wire.StructuredOutputError as exc:
                        raise InvalidAnswer("Model output violates the response schema") from exc
                    yield Delta("content", text)
                elif pending:
                    yield Delta("content", "".join(pending))
            elif item.kind == "content" and not called:
                pending.append(item.text)
                continue
            elif item.call:
                called = True
                if pending:
                    yield Delta("content", "".join(pending))
                    pending.clear()
            yield item


def _instruct(messages, text):
    messages = list(messages)
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            content = [*content, {"type": "text", "text": "\n" + text}]
        else:
            content += "\n" + text
        messages[0] = {**messages[0], "content": content}
    else:
        messages.insert(0, {"role": "system", "content": text})
    return messages


def effort(value, *, enabled: bool | None = None) -> str:
    if enabled is False:
        return "off"
    return {
        "none": "off",
        "minimal": "low",
        "medium": "high",
        "max": "xhigh",
        "extra_high": "xhigh",
        None: "high",
    }.get(value, value)


def sampling(data: dict) -> dict:
    ranges = {
        "temperature": (0, 2),
        "top_p": (0, 1),
        "top_k": (0, 248320),
        "min_p": (0, 1),
        "frequency_penalty": (-2, 2),
        "presence_penalty": (-2, 2),
        "repeat_penalty": (0, 100),
        "seed": (0, 2**32 - 1),
    }
    values = {}
    for key, (low, high) in ranges.items():
        value = data.get(key)
        if value is not None:
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"Invalid {key}")
            if key in ("top_k", "seed") and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
            values[key] = value
    return values


def stops(raw) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if raw is not None and (
        not isinstance(raw, list)
        or len(raw) > 32
        or any(not isinstance(s, str) or not 0 < len(s) <= 512 for s in raw)
    ):
        raise ValueError("Invalid stop sequences")
    return tuple(raw or ())
