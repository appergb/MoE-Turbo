"""Official OpenAI SDK drivers for Chat Completions and Responses streaming flows."""

from __future__ import annotations

import time
from typing import Any

import openai

from ..domain import checks, scenario
from ..domain.models import CaseOutcome
from ..ports import LiveContext
from .clients import openai_client
from .common import result_from_issues


def _chat_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": scenario.TOOL_NAME,
            "description": scenario.TOOL_DESCRIPTION,
            "parameters": scenario.NOTE_SCHEMA,
        },
    }


def _response_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "name": scenario.TOOL_NAME,
        "description": scenario.TOOL_DESCRIPTION,
        "parameters": scenario.NOTE_SCHEMA,
    }


class OpenAIChatDriver:
    protocol = "openai_chat"

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with openai_client(context) as api:
            calls: dict[int, dict[str, Any]] = {}
            finish_reasons: list[str] = []
            chunks = 0
            stream = api.chat.completions.create(
                model=context.model,
                messages=[
                    {"role": "system", "content": scenario.SYSTEM_PROMPT},
                    {"role": "user", "content": scenario.TOOL_PROMPT},
                ],
                tools=[_chat_tool()],
                tool_choice={"type": "function", "function": {"name": scenario.TOOL_NAME}},
                reasoning_effort="none",
                temperature=0,
                max_completion_tokens=scenario.TOOL_MAX_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            )
            try:
                for chunk in stream:
                    chunks += 1
                    if chunk.usage is not None:
                        evidence["prompt_tokens"] = chunk.usage.prompt_tokens
                        evidence["completion_tokens"] = chunk.usage.completion_tokens
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason is not None:
                        finish_reasons.append(choice.finish_reason)
                    for tool_call in choice.delta.tool_calls or ():
                        entry = calls.setdefault(
                            tool_call.index,
                            {
                                "id": None,
                                "name": "",
                                "fragments": [],
                                "id_consistent": True,
                                "name_consistent": True,
                            },
                        )
                        if tool_call.id:
                            if entry["id"] is None:
                                entry["id"] = tool_call.id
                            elif entry["id"] != tool_call.id:
                                entry["id_consistent"] = False
                        function = tool_call.function
                        if function is not None:
                            if function.name:
                                if not entry["name"]:
                                    entry["name"] = function.name
                                elif entry["name"] != function.name:
                                    entry["name_consistent"] = False
                            if function.arguments:
                                entry["fragments"].append(function.arguments)
            finally:
                stream.close()
            evidence["stream_chunks"] = chunks
            if finish_reasons != ["tool_calls"]:
                issues.append(f"expected finish_reason tool_calls, got {finish_reasons!r}")
            if len(calls) != 1:
                issues.append(f"expected exactly one streamed tool call, got {len(calls)}")
                return result_from_issues(issues, evidence, turns=1)
            entry = next(iter(calls.values()))
            raw = "".join(entry["fragments"])
            call_id = entry["id"]
            evidence.update(
                call_id=call_id,
                fragments=len(entry["fragments"]),
                tool_name=entry["name"],
            )
            if not entry["id_consistent"]:
                issues.append("streamed tool call id changed between chunks")
            if not entry["name_consistent"]:
                issues.append("streamed tool name changed between chunks")
            issues.extend(checks.validate_call_id(call_id))
            if entry["name"] != scenario.TOOL_NAME:
                issues.append(f"unexpected tool name {entry['name']!r}")
            if len(entry["fragments"]) < scenario.MIN_DELTA_FRAGMENTS:
                issues.append("tool arguments were not split across multiple stream fragments")
            _, argument_issues = checks.validate_arguments(
                raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
            )
            issues.extend(argument_issues)
            if issues:
                return result_from_issues(issues, evidence, turns=1)

            final = api.chat.completions.create(
                model=context.model,
                messages=[
                    {"role": "system", "content": scenario.SYSTEM_PROMPT},
                    {"role": "user", "content": scenario.TOOL_PROMPT},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": scenario.TOOL_NAME, "arguments": raw},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": scenario.TOOL_RESULT_JSON,
                    },
                ],
                tools=[_chat_tool()],
                reasoning_effort="none",
                temperature=0,
                max_completion_tokens=scenario.FINAL_MAX_TOKENS,
            )
            choice = final.choices[0]
            message = choice.message
            answer = message.content or ""
            evidence["final_answer_ok"] = checks.answer_matches(answer, scenario.FINAL_CODE)
            evidence["final_finish_reason"] = choice.finish_reason
            if choice.finish_reason != "stop":
                issues.append(f"final finish_reason was {choice.finish_reason!r}")
            if message.tool_calls:
                issues.append("final turn unexpectedly requested another tool call")
            if not evidence["final_answer_ok"]:
                issues.append(
                    "final answer did not contain the verification code from the tool result"
                )
            return result_from_issues(issues, evidence, turns=2)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with openai_client(context) as api:
            stream = api.chat.completions.create(
                model=context.model,
                messages=[{"role": "user", "content": scenario.LONG_OUTPUT_PROMPT}],
                reasoning_effort="none",
                temperature=0,
                max_completion_tokens=scenario.LONG_OUTPUT_MAX_TOKENS,
                stream=True,
            )
            visible = 0
            try:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        visible += 1
                        break
            finally:
                stream.close()
            evidence["visible_fragments_before_close"] = visible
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
            probe = api.chat.completions.create(
                model=context.model,
                messages=[{"role": "user", "content": scenario.PROBE_PROMPT}],
                reasoning_effort="none",
                temperature=0,
                max_completion_tokens=scenario.PROBE_MAX_TOKENS,
            )
            answer = probe.choices[0].message.content or ""
            probe_ok = checks.answer_matches(answer, scenario.PROBE_CODE)
            evidence["probe_ok"] = probe_ok
            if not probe_ok:
                issues.append("same-instance probe after stream close did not answer 42")
            return result_from_issues(issues, evidence, turns=2)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        return CaseOutcome.not_applicable(scenario.NOT_APPLICABLE_CANCEL_STATE)


class OpenAIResponsesDriver:
    protocol = "openai_responses"

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with openai_client(context) as api:
            added_items: list[Any] = []
            done_items: list[Any] = []
            deltas: list[str] = []
            delta_item_ids: set[str] = set()
            done_arguments: str | None = None
            events = 0
            created_id: str | None = None
            completed = None
            stream = api.responses.create(
                model=context.model,
                instructions=scenario.SYSTEM_PROMPT,
                input=scenario.TOOL_PROMPT,
                tools=[_response_tool()],
                tool_choice={"type": "function", "name": scenario.TOOL_NAME},
                reasoning={"effort": "none"},
                temperature=0,
                max_output_tokens=scenario.TOOL_MAX_TOKENS,
                stream=True,
            )
            try:
                for event in stream:
                    events += 1
                    kind = event.type
                    if kind == "response.created":
                        created_id = event.response.id
                    elif kind == "response.output_item.added":
                        if getattr(event.item, "type", None) == "function_call":
                            added_items.append(event.item)
                    elif kind == "response.function_call_arguments.delta":
                        deltas.append(event.delta)
                        item_id = getattr(event, "item_id", None)
                        if item_id:
                            delta_item_ids.add(item_id)
                    elif kind == "response.function_call_arguments.done":
                        done_arguments = getattr(event, "arguments", None)
                    elif kind == "response.output_item.done":
                        if getattr(event.item, "type", None) == "function_call":
                            done_items.append(event.item)
                    elif kind == "response.completed":
                        completed = event.response
                    elif kind in ("response.failed", "error"):
                        issues.append(f"stream reported {kind}")
            finally:
                stream.close()
            evidence["stream_events"] = events
            evidence["fragments"] = len(deltas)
            if completed is None:
                issues.append("stream never emitted response.completed")
            elif completed.status != "completed":
                issues.append(f"completed response status was {completed.status!r}")
            if not created_id or completed is None or completed.id != created_id:
                issues.append("response id changed between created and completed events")
            if len(added_items) != 1 or len(done_items) != 1:
                issues.append(
                    f"expected one added/done function_call item, got {len(added_items)}/"
                    f"{len(done_items)}"
                )
                return result_from_issues(issues, evidence, turns=1)
            added, done = added_items[0], done_items[0]
            raw = "".join(deltas)
            call_id = done.call_id
            evidence.update(call_id=call_id, tool_name=done.name)
            if added.call_id != call_id or added.name != done.name:
                issues.append("function_call identity changed between added and done items")
            if getattr(done, "id", None) and delta_item_ids and delta_item_ids != {done.id}:
                issues.append("argument deltas belonged to a different output item")
            if len(deltas) < scenario.MIN_DELTA_FRAGMENTS:
                issues.append("tool arguments were not split across multiple stream fragments")
            if done_arguments is None:
                issues.append("stream did not emit function_call_arguments.done")
            elif done_arguments != raw:
                issues.append("function_call_arguments.done disagrees with streamed deltas")
            if done.arguments != raw:
                issues.append("output_item.done arguments disagree with streamed deltas")
            completed_items = []
            if completed is not None:
                completed_items = [
                    item
                    for item in completed.output
                    if getattr(item, "type", None) == "function_call"
                ]
            if len(completed_items) != 1:
                issues.append(
                    f"completed response has {len(completed_items)} function_call output items"
                )
            else:
                final_item = completed_items[0]
                if final_item.call_id != call_id or final_item.name != done.name:
                    issues.append("completed response function_call identity disagrees")
                if final_item.arguments != raw:
                    issues.append("completed response arguments disagree with streamed deltas")
            issues.extend(checks.validate_call_id(call_id))
            if done.name != scenario.TOOL_NAME:
                issues.append(f"unexpected tool name {done.name!r}")
            _, argument_issues = checks.validate_arguments(
                raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
            )
            issues.extend(argument_issues)
            if issues:
                return result_from_issues(issues, evidence, turns=1)

            result = api.responses.create(
                model=context.model,
                instructions=scenario.SYSTEM_PROMPT,
                previous_response_id=created_id,
                input=[
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": scenario.TOOL_RESULT_JSON,
                    }
                ],
                tools=[_response_tool()],
                reasoning={"effort": "none"},
                temperature=0,
                max_output_tokens=scenario.FINAL_MAX_TOKENS,
            )
            answer = getattr(result, "output_text", "") or ""
            evidence["final_answer_ok"] = checks.answer_matches(answer, scenario.FINAL_CODE)
            evidence["final_status"] = result.status
            if result.status != "completed":
                issues.append(f"final response status was {result.status!r}")
            if any(getattr(item, "type", None) == "function_call" for item in result.output):
                issues.append("final response unexpectedly requested another tool call")
            if not evidence["final_answer_ok"]:
                issues.append(
                    "final answer did not contain the verification code from the tool result"
                )
            return result_from_issues(issues, evidence, turns=2)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with openai_client(context) as api:
            stream = api.responses.create(
                model=context.model,
                input=scenario.LONG_OUTPUT_PROMPT,
                reasoning={"effort": "none"},
                temperature=0,
                max_output_tokens=scenario.LONG_OUTPUT_MAX_TOKENS,
                stream=True,
            )
            visible = 0
            events = 0
            try:
                for event in stream:
                    events += 1
                    if event.type == "response.output_text.delta" and getattr(event, "delta", ""):
                        visible += 1
                        break
                    if event.type in ("response.completed", "response.failed", "error"):
                        break
            finally:
                stream.close()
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
            probe = api.responses.create(
                model=context.model,
                input=scenario.PROBE_PROMPT,
                reasoning={"effort": "none"},
                temperature=0,
                max_output_tokens=scenario.PROBE_MAX_TOKENS,
            )
            answer = getattr(probe, "output_text", "") or ""
            probe_ok = checks.answer_matches(answer, scenario.PROBE_CODE)
            evidence["probe_ok"] = probe_ok
            if not probe_ok:
                issues.append("same-instance probe after stream close did not answer 42")
            return result_from_issues(issues, evidence, turns=2)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with openai_client(context) as api:
            response_id: str | None = None
            visible = 0
            events = 0
            stream = api.responses.create(
                model=context.model,
                input=scenario.LONG_OUTPUT_PROMPT,
                reasoning={"effort": "none"},
                temperature=0,
                max_output_tokens=scenario.LONG_OUTPUT_MAX_TOKENS,
                stream=True,
            )
            try:
                for event in stream:
                    events += 1
                    if event.type == "response.created":
                        response_id = event.response.id
                    if event.type == "response.output_text.delta" and getattr(event, "delta", ""):
                        visible += 1
                        break
                    if event.type in ("response.completed", "response.failed", "error"):
                        break
            finally:
                stream.close()
            evidence.update(visible_fragments_before_close=visible, stream_events=events)
            if response_id is None:
                return result_from_issues(
                    ["response.created did not provide an id"], evidence, turns=1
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
                state = api.responses.retrieve(response_id)
                status = state.status
                if status == "cancelled":
                    break
                if status in ("completed", "failed", "incomplete"):
                    break
                time.sleep(context.poll_s)
            evidence["cancel_status"] = status
            if status != "cancelled":
                issues.append(f"closed streaming response status was {status!r}, not cancelled")
            cleanup_ok = False
            if status == "cancelled":
                api.responses.delete(response_id)
                try:
                    api.responses.retrieve(response_id)
                except openai.NotFoundError:
                    cleanup_ok = True
            evidence["cleanup_ok"] = cleanup_ok
            if status == "cancelled" and not cleanup_ok:
                issues.append("cancelled response was not deleted cleanly")
            return result_from_issues(issues, evidence, turns=1)
