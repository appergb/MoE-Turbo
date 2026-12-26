"""Official Anthropic SDK driver for Messages tool streaming and stream-close recovery."""

from __future__ import annotations

from typing import Any

from ..domain import checks, scenario
from ..domain.models import CaseOutcome
from ..ports import LiveContext
from .clients import anthropic_client
from .common import result_from_issues


def _messages_tool() -> dict[str, Any]:
    return {
        "name": scenario.TOOL_NAME,
        "description": scenario.TOOL_DESCRIPTION,
        "input_schema": scenario.NOTE_SCHEMA,
    }


class AnthropicMessagesDriver:
    protocol = "anthropic_messages"

    def tool_flow(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with anthropic_client(context) as api:
            blocks: dict[int, dict[str, Any]] = {}
            with api.messages.stream(
                model=context.model,
                max_tokens=scenario.TOOL_MAX_TOKENS,
                system=scenario.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": scenario.TOOL_PROMPT}],
                tools=[_messages_tool()],
                tool_choice={"type": "tool", "name": scenario.TOOL_NAME},
                thinking={"type": "disabled"},
            ) as stream:
                for event in stream:
                    if event.type == "content_block_start":
                        block = getattr(event, "content_block", None)
                        if getattr(block, "type", None) == "tool_use":
                            blocks[event.index] = {
                                "id": getattr(block, "id", None),
                                "name": getattr(block, "name", None),
                                "fragments": [],
                            }
                    elif event.type == "content_block_delta":
                        delta = event.delta
                        if getattr(delta, "type", None) == "input_json_delta":
                            entry = blocks.get(event.index)
                            if entry is None:
                                issues.append(
                                    "input_json_delta arrived before tool_use block start"
                                )
                            else:
                                piece = getattr(delta, "partial_json", "")
                                if piece:
                                    entry["fragments"].append(piece)
                message = stream.get_final_message()
            tool_blocks = [
                block for block in message.content if getattr(block, "type", None) == "tool_use"
            ]
            evidence["fragments"] = sum(len(entry["fragments"]) for entry in blocks.values())
            if message.stop_reason != "tool_use":
                issues.append(f"expected stop_reason tool_use, got {message.stop_reason!r}")
            if len(blocks) != 1 or len(tool_blocks) != 1:
                issues.append(
                    f"expected one tool_use block, got {len(blocks)} streamed/{len(tool_blocks)} final"
                )
                return result_from_issues(issues, evidence, turns=1)
            entry = next(iter(blocks.values()))
            final_block = tool_blocks[0]
            raw = "".join(entry["fragments"])
            call_id = entry["id"]
            evidence.update(call_id=call_id, tool_name=entry["name"])
            if final_block.id != call_id or final_block.name != entry["name"]:
                issues.append("tool_use identity changed between block start and final message")
            issues.extend(checks.validate_call_id(call_id))
            if entry["name"] != scenario.TOOL_NAME:
                issues.append(f"unexpected tool name {entry['name']!r}")
            if len(entry["fragments"]) < scenario.MIN_DELTA_FRAGMENTS:
                issues.append("tool arguments were not split across multiple stream fragments")
            parsed, argument_issues = checks.validate_arguments(
                raw, scenario.NOTE_SCHEMA, scenario.EXPECTED_ARGUMENTS
            )
            issues.extend(argument_issues)
            if parsed is not None and not checks.exact_json_equal(final_block.input, parsed):
                issues.append("final tool_use input disagrees with streamed arguments")
            if issues:
                return result_from_issues(issues, evidence, turns=1)

            result = api.messages.create(
                model=context.model,
                max_tokens=scenario.FINAL_MAX_TOKENS,
                system=scenario.SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": scenario.TOOL_PROMPT},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": call_id,
                                "name": scenario.TOOL_NAME,
                                "input": parsed,
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": scenario.TOOL_RESULT_JSON,
                            }
                        ],
                    },
                ],
                tools=[_messages_tool()],
                thinking={"type": "disabled"},
            )
            unexpected = [
                block for block in result.content if getattr(block, "type", None) == "tool_use"
            ]
            answer = "".join(
                block.text for block in result.content if getattr(block, "type", None) == "text"
            )
            evidence["final_answer_ok"] = checks.answer_matches(answer, scenario.FINAL_CODE)
            evidence["final_stop_reason"] = result.stop_reason
            if result.stop_reason != "end_turn":
                issues.append(f"final stop_reason was {result.stop_reason!r}")
            if unexpected:
                issues.append("final turn unexpectedly requested another tool call")
            if not evidence["final_answer_ok"]:
                issues.append(
                    "final answer did not contain the verification code from the tool result"
                )
            return result_from_issues(issues, evidence, turns=2)

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome:
        evidence: dict[str, Any] = {}
        issues: list[str] = []
        with anthropic_client(context) as api:
            visible = 0
            events = 0
            with api.messages.stream(
                model=context.model,
                max_tokens=scenario.LONG_OUTPUT_MAX_TOKENS,
                messages=[{"role": "user", "content": scenario.LONG_OUTPUT_PROMPT}],
                thinking={"type": "disabled"},
            ) as stream:
                for event in stream:
                    events += 1
                    if (
                        event.type == "content_block_delta"
                        and getattr(event.delta, "type", None) == "text_delta"
                        and event.delta.text
                    ):
                        visible += 1
                        break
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
            probe = api.messages.create(
                model=context.model,
                max_tokens=scenario.PROBE_MAX_TOKENS,
                messages=[{"role": "user", "content": scenario.PROBE_PROMPT}],
                thinking={"type": "disabled"},
            )
            answer = "".join(
                block.text for block in probe.content if getattr(block, "type", None) == "text"
            )
            probe_ok = checks.answer_matches(answer, scenario.PROBE_CODE)
            evidence["probe_ok"] = probe_ok
            if not probe_ok:
                issues.append("same-instance probe after stream close did not answer 42")
            return result_from_issues(issues, evidence, turns=2)

    def cancel_state(self, context: LiveContext) -> CaseOutcome:
        return CaseOutcome.not_applicable(scenario.NOT_APPLICABLE_CANCEL_STATE)
