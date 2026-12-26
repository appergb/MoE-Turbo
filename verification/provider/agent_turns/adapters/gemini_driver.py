"""Official Google Gen AI SDK drivers for GenerateContent and Interactions."""

from __future__ import annotations

import json
import time
from typing import Any

from google.genai import types

from ..domain import checks, scenario
from ..domain.models import CaseOutcome
from ..ports import LiveContext
from .clients import gemini_client
from .common import finish_name, result_from_issues


def _function_declaration() -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=scenario.TOOL_NAME,
        description=scenario.TOOL_DESCRIPTION,
        parameters_json_schema=scenario.NOTE_SCHEMA,
    )


def _generate_config(*, limit: int, force_tool: bool) -> types.GenerateContentConfig:
    config = types.GenerateContentConfig(
        system_instruction=scenario.SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=[_function_declaration()])],
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0,
        max_output_tokens=limit,
    )
    if force_tool:
        config.tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=[scenario.TOOL_NAME]
            )
        )
    return config


def _interaction_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "name": scenario.TOOL_NAME,
        "description": scenario.TOOL_DESCRIPTION,
        "parameters": scenario.NOTE_SCHEMA,
    }


def _has_function_call(reply: Any) -> bool:
    for candidate in reply.candidates or ():
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or ():
            if getattr(part, "function_call", None) is not None:
                return True
    return False


def _reply_finish_reason(reply: Any) -> str | None:
    reasons = [
        finish_name(getattr(candidate, "finish_reason", None))
        for candidate in reply.candidates or ()
    ]
    reasons = [reason for reason in reasons if reason is not None]
    return reasons[-1] if reasons else None


class GeminiGenerateContentDriver:
    protocol = "gemini_generate_content"

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with gemini_client(context) as api:
            call_parts: list[Any] = []
            finish_reasons: list[str] = []
            chunks = 0
            stream = api.models.generate_content_stream(
                model=context.model,
                contents=scenario.TOOL_PROMPT,
                config=_generate_config(limit=scenario.TOOL_MAX_TOKENS, force_tool=True),
            )
            try:
                for chunk in stream:
                    chunks += 1
                    for candidate in chunk.candidates or ():
                        reason = finish_name(getattr(candidate, "finish_reason", None))
                        if reason is not None:
                            finish_reasons.append(reason)
                        content = getattr(candidate, "content", None)
                        for part in getattr(content, "parts", None) or ():
                            function_call = getattr(part, "function_call", None)
                            if function_call is not None:
                                call_parts.append(function_call)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            evidence.update(
                stream_chunks=chunks,
                fragments=len(call_parts),
                finish_reasons=finish_reasons,
                arguments_mode="complete_function_call",
            )
            if not finish_reasons or finish_reasons[-1] != "STOP":
                issues.append(f"stream did not finish with STOP, got {finish_reasons!r}")
            if len(call_parts) != 1:
                issues.append(f"expected exactly one streamed function call, got {len(call_parts)}")
                return result_from_issues(issues, evidence, turns=1)
            function_call = call_parts[0]
            call_id = getattr(function_call, "id", None)
            name = getattr(function_call, "name", None)
            arguments = getattr(function_call, "args", None)
            evidence.update(call_id=call_id, tool_name=name)
            issues.extend(checks.validate_call_id(call_id))
            if name != scenario.TOOL_NAME:
                issues.append(f"unexpected tool name {name!r}")
            if getattr(function_call, "partial_args", None) and arguments is None:
                issues.append("function call streamed only partial_args without complete args")
            parsed = None
            if not isinstance(arguments, dict):
                issues.append("function call arguments must be a JSON object")
            else:
                try:
                    raw = json.dumps(
                        arguments,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                except (TypeError, ValueError) as exc:
                    issues.append(
                        f"function call arguments are not strict JSON: {type(exc).__name__}"
                    )
                else:
                    parsed, argument_issues = checks.validate_arguments(
                        raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
                    )
                    issues.extend(argument_issues)
            if issues:
                return result_from_issues(issues, evidence, turns=1)

            history = [
                types.Content(role="user", parts=[types.Part.from_text(text=scenario.TOOL_PROMPT)]),
                types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id, name=scenario.TOOL_NAME, args=parsed
                            )
                        )
                    ],
                ),
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=scenario.TOOL_NAME,
                            response=scenario.TOOL_RESULT,
                            id=call_id,
                        )
                    ],
                ),
            ]
            reply = api.models.generate_content(
                model=context.model,
                contents=history,
                config=_generate_config(limit=scenario.FINAL_MAX_TOKENS, force_tool=False),
            )
            answer = reply.text or ""
            evidence["final_answer_ok"] = checks.answer_matches(answer, scenario.FINAL_CODE)
            evidence["final_finish_reason"] = _reply_finish_reason(reply)
            if evidence["final_finish_reason"] != "STOP":
                issues.append(f"final finish_reason was {evidence['final_finish_reason']!r}")
            if _has_function_call(reply):
                issues.append("final turn unexpectedly requested another tool call")
            if not evidence["final_answer_ok"]:
                issues.append(
                    "final answer did not contain the verification code from the tool result"
                )
            return result_from_issues(issues, evidence, turns=2)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with gemini_client(context) as api:
            visible = 0
            chunks = 0
            stream = api.models.generate_content_stream(
                model=context.model,
                contents=scenario.LONG_OUTPUT_PROMPT,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    temperature=0,
                    max_output_tokens=scenario.LONG_OUTPUT_MAX_TOKENS,
                ),
            )
            try:
                for chunk in stream:
                    chunks += 1
                    if chunk.text:
                        visible += 1
                        break
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            evidence.update(visible_fragments_before_close=visible, stream_chunks=chunks)
            if visible == 0:
                return result_from_issues(
                    ["long stream ended without visible output before close"], evidence, turns=1
                )
            idle_ok, idle_ms = context.wait_idle()
            evidence.update(idle_ok=idle_ok, idle_ms=round(idle_ms))
            if not idle_ok:
                return result_from_issues(
                    ["model did not become idle after closing the streaming connection"],
                    evidence,
                    turns=1,
                )
            reply = api.models.generate_content(
                model=context.model,
                contents=scenario.PROBE_PROMPT,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                    temperature=0,
                    max_output_tokens=scenario.PROBE_MAX_TOKENS,
                ),
            )
            probe_ok = checks.answer_matches(reply.text or "", scenario.PROBE_CODE)
            evidence["probe_ok"] = probe_ok
            if not probe_ok:
                issues.append("same-instance probe after stream close did not answer 42")
            return result_from_issues(issues, evidence, turns=2)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        return CaseOutcome.not_applicable(scenario.NOT_APPLICABLE_CANCEL_STATE)


class GeminiInteractionsDriver:
    protocol = "gemini_interactions"

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with gemini_client(context) as api:
            if getattr(api, "interactions", None) is None:
                return CaseOutcome.not_applicable(
                    "Installed google-genai SDK does not expose Interactions"
                )
            started: dict[int, dict[str, Any]] = {}
            fragments: dict[int, list[str]] = {}
            event_types: dict[str, int] = {}
            created_id: str | None = None
            completed = None
            stream = api.interactions.create(
                model=context.model,
                system_instruction=scenario.SYSTEM_PROMPT,
                input=scenario.TOOL_PROMPT,
                tools=[_interaction_tool()],
                generation_config={
                    "thinking_level": "none",
                    "tool_choice": "any",
                    "temperature": 0,
                    "max_output_tokens": scenario.TOOL_MAX_TOKENS,
                },
                stream=True,
            )
            try:
                for event in stream:
                    kind = event.event_type
                    event_types[kind] = event_types.get(kind, 0) + 1
                    if kind == "interaction.created":
                        created_id = event.interaction.id
                    elif kind == "step.start":
                        step = event.step
                        if getattr(step, "type", None) == "function_call":
                            started[event.index] = {
                                "id": getattr(step, "id", None),
                                "name": getattr(step, "name", None),
                            }
                            fragments.setdefault(event.index, [])
                    elif kind == "step.delta":
                        delta = event.delta
                        if getattr(delta, "type", None) == "arguments_delta":
                            if event.index not in started:
                                issues.append(
                                    "arguments_delta arrived before function_call step start"
                                )
                            else:
                                piece = getattr(delta, "arguments", "")
                                if piece:
                                    fragments[event.index].append(piece)
                    elif kind == "interaction.completed":
                        completed = event.interaction
                    elif kind == "error":
                        issues.append("stream reported error")
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            evidence.update(
                stream_events=sum(event_types.values()),
                fragments=sum(len(parts) for parts in fragments.values()),
                event_types=event_types,
            )
            if completed is None:
                issues.append("stream never emitted interaction.completed")
                return result_from_issues(issues, evidence, turns=1)
            if created_id and completed.id != created_id:
                issues.append("interaction id changed between created and completed events")
            if started and len(started) != 1:
                issues.append(f"expected one function_call step start, got {len(started)}")
                return result_from_issues(issues, evidence, turns=1)
            if len(started) != 1:
                issues.append("stream did not start a function_call step")
                return result_from_issues(issues, evidence, turns=1)
            index = next(iter(started))
            step_start = started[index]
            raw = "".join(fragments.get(index, []))
            final_steps = [
                step for step in completed.steps if getattr(step, "type", None) == "function_call"
            ]
            if len(final_steps) != 1:
                issues.append(f"completed interaction has {len(final_steps)} function_call steps")
                return result_from_issues(issues, evidence, turns=1)
            final_step = final_steps[0]
            call_id = step_start["id"]
            evidence.update(call_id=call_id, tool_name=step_start["name"])
            if completed.status != "requires_action":
                issues.append(f"completed interaction status was {completed.status!r}")
            if final_step.id != call_id or final_step.name != step_start["name"]:
                issues.append("function_call identity changed between step start and completion")
            issues.extend(checks.validate_call_id(call_id))
            if step_start["name"] != scenario.TOOL_NAME:
                issues.append(f"unexpected tool name {step_start['name']!r}")
            if len(fragments.get(index, [])) < scenario.MIN_DELTA_FRAGMENTS:
                issues.append("tool arguments were not split across multiple stream fragments")
            parsed, argument_issues = checks.validate_arguments(
                raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
            )
            issues.extend(argument_issues)
            if parsed is not None and not checks.exact_json_equal(final_step.arguments, parsed):
                issues.append("completed step arguments disagree with streamed arguments")
            if issues:
                return result_from_issues(issues, evidence, turns=1)

            result = api.interactions.create(
                model=context.model,
                system_instruction=scenario.SYSTEM_PROMPT,
                previous_interaction_id=completed.id,
                input=[
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": scenario.TOOL_NAME,
                        "result": scenario.TOOL_RESULT,
                    }
                ],
                tools=[_interaction_tool()],
                generation_config={
                    "thinking_level": "none",
                    "temperature": 0,
                    "max_output_tokens": scenario.FINAL_MAX_TOKENS,
                },
            )
            answer = result.output_text or ""
            evidence["final_answer_ok"] = checks.answer_matches(answer, scenario.FINAL_CODE)
            evidence["final_status"] = result.status
            if result.status != "completed":
                issues.append(f"final interaction status was {result.status!r}")
            if any(getattr(step, "type", None) == "function_call" for step in result.steps):
                issues.append("final interaction unexpectedly requested another tool call")
            if not evidence["final_answer_ok"]:
                issues.append(
                    "final answer did not contain the verification code from the tool result"
                )
            return result_from_issues(issues, evidence, turns=2)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with gemini_client(context) as api:
            if getattr(api, "interactions", None) is None:
                return CaseOutcome.not_applicable(
                    "Installed google-genai SDK does not expose Interactions"
                )
            visible = 0
            events = 0
            stream = api.interactions.create(
                model=context.model,
                input=scenario.LONG_OUTPUT_PROMPT,
                generation_config={
                    "thinking_level": "none",
                    "temperature": 0,
                    "max_output_tokens": scenario.LONG_OUTPUT_MAX_TOKENS,
                },
                stream=True,
            )
            try:
                for event in stream:
                    events += 1
                    if (
                        event.event_type == "step.delta"
                        and getattr(event.delta, "type", None) == "text"
                        and getattr(event.delta, "text", "")
                    ):
                        visible += 1
                        break
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            evidence.update(visible_fragments_before_close=visible, stream_events=events)
            if visible == 0:
                return result_from_issues(
                    ["long stream ended without visible output before close"], evidence, turns=1
                )
            idle_ok, idle_ms = context.wait_idle()
            evidence.update(idle_ok=idle_ok, idle_ms=round(idle_ms))
            if not idle_ok:
                return result_from_issues(
                    ["model did not become idle after closing the streaming connection"],
                    evidence,
                    turns=1,
                )
            probe = api.interactions.create(
                model=context.model,
                input=scenario.PROBE_PROMPT,
                generation_config={
                    "thinking_level": "none",
                    "temperature": 0,
                    "max_output_tokens": scenario.PROBE_MAX_TOKENS,
                },
            )
            probe_ok = checks.answer_matches(probe.output_text or "", scenario.PROBE_CODE)
            evidence["probe_ok"] = probe_ok
            if not probe_ok:
                issues.append("same-instance probe after stream close did not answer 42")
            return result_from_issues(issues, evidence, turns=2)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with gemini_client(context) as api:
            if getattr(api, "interactions", None) is None:
                return CaseOutcome.not_applicable(
                    "Installed google-genai SDK does not expose Interactions"
                )
            interaction_id: str | None = None
            visible = 0
            events = 0
            stream = api.interactions.create(
                model=context.model,
                input=scenario.LONG_OUTPUT_PROMPT,
                generation_config={
                    "thinking_level": "none",
                    "temperature": 0,
                    "max_output_tokens": scenario.LONG_OUTPUT_MAX_TOKENS,
                },
                stream=True,
            )
            try:
                for event in stream:
                    events += 1
                    if event.event_type == "interaction.created":
                        interaction_id = event.interaction.id
                    if (
                        event.event_type == "step.delta"
                        and getattr(event.delta, "type", None) == "text"
                        and getattr(event.delta, "text", "")
                    ):
                        visible += 1
                        break
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            evidence.update(visible_fragments_before_close=visible, stream_events=events)
            if interaction_id is None:
                return result_from_issues(
                    ["interaction.created did not provide an id"], evidence, turns=1
                )
            if visible == 0:
                return result_from_issues(
                    ["long stream ended without visible output before close"], evidence, turns=1
                )
            idle_ok, idle_ms = context.wait_idle()
            evidence.update(idle_ok=idle_ok, idle_ms=round(idle_ms))
            if not idle_ok:
                return result_from_issues(
                    ["model did not become idle after closing the streaming connection"],
                    evidence,
                    turns=1,
                )
            status: str | None = None
            deadline = time.monotonic() + min(5.0, context.idle_timeout_s)
            while time.monotonic() < deadline:
                state = api.interactions.get(id=interaction_id)
                status = state.status
                if status == "cancelled":
                    break
                if status in ("completed", "failed", "incomplete"):
                    break
                time.sleep(context.poll_s)
            evidence["cancel_status"] = status
            if status != "cancelled":
                issues.append(f"closed streaming interaction status was {status!r}, not cancelled")
            cleanup_ok = False
            if status == "cancelled":
                api.interactions.delete(id=interaction_id)
                try:
                    api.interactions.get(id=interaction_id)
                    cleanup_ok = False
                except Exception as exc:  # noqa: BLE001 - verify resource deletion across SDK errors
                    cleanup_ok = getattr(exc, "status_code", None) == 404
                    if not cleanup_ok:
                        evidence["cleanup_error_status"] = getattr(exc, "status_code", None)
            evidence["cleanup_ok"] = cleanup_ok
            if status == "cancelled" and not cleanup_ok:
                issues.append("cancelled interaction was not deleted cleanly")
            return result_from_issues(issues, evidence, turns=1)
