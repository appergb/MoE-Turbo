from __future__ import annotations

import json

import pytest

from verification.provider.agent_turns.composition import build_drivers
from verification.provider.agent_turns.domain import checks, scenario
from verification.provider.agent_turns.domain.models import CaseStatus
from verification.provider.agent_turns.ports import LiveContext

PROTOCOLS = (
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "gemini_generate_content",
    "gemini_interactions",
)
DELTA_PROTOCOLS = {
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "gemini_interactions",
}


def scripted_tool_call() -> str:
    return (
        "<tool_call>\n<function=record_note>\n"
        "<parameter=code>\n007\n</parameter>\n"
        "<parameter=count>\n2\n</parameter>\n"
        f"<parameter=payload>\n{scenario.TOOL_PAYLOAD}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def _context(urls, key, model) -> LiveContext:
    return LiveContext(
        urls=urls,
        api_key=key,
        model=model.id,
        is_idle=lambda: model.pending == 0,
        timeout_s=15,
        idle_timeout_s=3,
        poll_s=0.01,
    )


def _drivers():
    return {driver.protocol: driver for driver in build_drivers()}


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_sdk_tool_flow_reassembles_stream_and_replays_exact_result(service, monkeypatch, protocol):
    engine, model, urls, key, _ = service
    captured = []
    original = model.prepare

    def capture(request, cancel, **kwargs):
        captured.append(request.messages)
        return original(request, cancel, **kwargs)

    monkeypatch.setattr(model, "prepare", capture)
    before_total = engine.total
    engine.outputs = [scripted_tool_call(), scenario.FINAL_CODE]
    engine.delay = 0
    outcome = _drivers()[protocol].tool_flow(_context(urls, key, model))
    assert outcome.status is CaseStatus.PASSED, outcome.reason
    assert outcome.turns == 2
    call_id = outcome.evidence["call_id"]
    assert isinstance(call_id, str) and checks.CALL_ID_PATTERN.fullmatch(call_id)
    assert outcome.evidence["fragments"] >= 1
    if protocol in DELTA_PROTOCOLS:
        assert outcome.evidence["fragments"] >= scenario.MIN_DELTA_FRAGMENTS
    assert engine.total - before_total == 2
    assert len(captured) == 2
    first_blob = json.dumps(captured[0], ensure_ascii=False, default=str)
    second_blob = json.dumps(captured[1], ensure_ascii=False, default=str)
    assert call_id not in first_blob
    if protocol != "openai_responses":
        assert call_id in second_blob
    assert scenario.FINAL_CODE in second_blob
    assert second_blob.count(scenario.FINAL_CODE) == 1
    assert scenario.TOOL_PAYLOAD in second_blob
    assert scenario.TOOL_NAME in second_blob
    decoded = model.codec.decode(engine.last.ids)
    assert scenario.TOOL_PAYLOAD in decoded
    assert scenario.FINAL_CODE in decoded


def test_sdk_tool_flow_fails_when_argument_values_drift(service):
    engine, model, urls, key, _ = service
    engine.outputs = [scripted_tool_call().replace("007", "008"), scenario.FINAL_CODE]
    engine.delay = 0
    outcome = _drivers()["openai_chat"].tool_flow(_context(urls, key, model))
    assert outcome.status is CaseStatus.FAILED
    assert "arguments" in (outcome.reason or "")
    assert outcome.passed_flag is False


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_sdk_stream_close_recovery_waits_idle_and_probes_same_instance(service, protocol):
    engine, model, urls, key, _ = service
    before_total, before_stopped = engine.total, engine.stopped
    engine.outputs = ["word " * 400, scenario.PROBE_CODE]
    engine.delay = 0.01
    outcome = _drivers()[protocol].stream_close_recovery(_context(urls, key, model))
    assert outcome.status is CaseStatus.PASSED, outcome.reason
    assert outcome.turns == 2
    assert outcome.evidence["visible_fragments_before_close"] >= 1
    assert outcome.evidence["idle_ok"] is True
    assert outcome.evidence["probe_ok"] is True
    assert outcome.evidence["idle_ms"] >= 0
    assert engine.total - before_total == 2
    assert engine.stopped - before_stopped >= 1
    assert model.pending == 0


@pytest.mark.parametrize(
    ("protocol", "expected"),
    [
        ("openai_responses", CaseStatus.PASSED),
        ("gemini_interactions", CaseStatus.PASSED),
        ("openai_chat", CaseStatus.NOT_APPLICABLE),
        ("anthropic_messages", CaseStatus.NOT_APPLICABLE),
        ("gemini_generate_content", CaseStatus.NOT_APPLICABLE),
    ],
)
def test_sdk_cancel_state_only_where_protocol_has_addressable_resources(
    service, protocol, expected
):
    engine, model, urls, key, _ = service
    before_total, before_stopped = engine.total, engine.stopped
    applicable = expected is CaseStatus.PASSED
    engine.outputs = ["word " * 400] if applicable else []
    engine.delay = 0.01 if applicable else 0
    outcome = _drivers()[protocol].cancel_state(_context(urls, key, model))
    assert outcome.status is expected
    if expected is CaseStatus.NOT_APPLICABLE:
        assert outcome.passed_flag is None
        assert outcome.reason and "stream_close_recovery" in outcome.reason
        assert engine.total == before_total
    else:
        assert outcome.turns == 1
        assert outcome.evidence["cancel_status"] == "cancelled"
        assert outcome.evidence["idle_ok"] is True
        assert outcome.evidence["cleanup_ok"] is True
        assert engine.total - before_total == 1
        assert engine.stopped - before_stopped >= 1
        assert model.pending == 0
