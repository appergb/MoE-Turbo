"""End-to-end tests for AbilityRunner, grading, real serving tool stack, and offline rescoring."""

from __future__ import annotations

import json
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import pytest

from inference.execute.polystrata import upstream
from inference.placement.plan import Plan
from moe_turbo.model import Model
from serving.generation.constraints import Formats
from serving.generation.ports import Action, Completion, Projection
from verification.ability.corpus.whitelist import SafeRepoSourceReader
from verification.ability.execution.runner import AbilityRunner, score_recorded_observations
from verification.ability.tasks.registry import ALL_TASKS, get_task, select_tasks
from verification.ability.tests.fixtures import (
    ScriptedChatModel,
    canonical_all_task_sessions,
    golden_json_response,
    make_reply,
)
from windows.launch.composition import Application

ROOT = Path(__file__).resolve().parents[3]


def test_full_11_task_suite_passes_with_canonical_scripted_model():
    model = ScriptedChatModel(canonical_all_task_sessions())
    reader = SafeRepoSourceReader(ROOT)
    runner = AbilityRunner(model, reader, effort="off", seed=42, synthetic=True)
    report = runner.run_suite(ALL_TASKS)
    data = report.to_dict()

    assert report.verdict == "pass", json.dumps(data["issues"], ensure_ascii=False, indent=2)
    assert report.exit_code == 0
    assert data["ability_summary"]["tasks_total"] == len(ALL_TASKS)
    assert data["ability_summary"]["tasks_passed"] == len(ALL_TASKS)
    assert data["ability_summary"]["repetition_flagged_turns"] == 0
    assert data["speed_separation_notice"]["ability_verdict_is_speed_independent"] is True
    assert any("synthetic=true" in item for item in data["evidence_limitations"])

    # Verify all 4 capability domains are covered and passed.
    by_domain = data["ability_summary"]["by_domain"]
    assert set(by_domain) == {
        "multi_turn_code",
        "repo_cross_file",
        "zh_reasoning",
        "strict_tools",
    }
    for info in by_domain.values():
        assert info["passed"] == info["total"]

    # Verify tool continuation turns actually sent content=None after tool_result!
    audit_session = model.created_sessions[-2]
    assert audit_session.send_options[1]["content"] is None
    assert any(m["role"] == "tool" for m in audit_session.messages)

    chain_session = model.created_sessions[-1]
    assert chain_session.send_options[1]["content"] is None
    assert chain_session.send_options[2]["content"] is None
    assert sum(1 for m in chain_session.messages if m["role"] == "tool") == 3


def test_grading_fails_closed_on_wrong_answer_bad_tool_repetition_and_truncation():
    reader = SafeRepoSourceReader(ROOT)

    # 1. Wrong JSON value & bool-as-int rejection
    zh_task = get_task("zh_logic_budget_invariant_math")
    bad_model = ScriptedChatModel(
        [
            [
                make_reply(
                    golden_json_response(
                        {
                            "kv_budget_mib": 640,
                            "expert_pool_mib": 5632,
                            "max_hot_experts": True,  # bool must NOT match int!
                            "unallocated_vram_mib": 7,
                            "prefix_utilization_pct": 99.0,
                            "overall_saving_pct": 61.875,
                            "meets_target": True,
                        }
                    ),
                    prompt_tokens=400,
                )
            ]
        ]
    )
    rep = AbilityRunner(bad_model, reader, synthetic=True).run_suite([zh_task])
    assert rep.verdict == "fail"
    assert any("json_field_mismatch:max_hot_experts" in i["message"] for i in rep.payload["issues"])

    # 2. Missing tool call skips continuation and fails closed
    tool_task = get_task("tool_strict_multi_param_plan_audit")
    no_tool_model = ScriptedChatModel([[make_reply("I will skip calling tools.", prompt_tokens=500)]])
    rep2 = AbilityRunner(no_tool_model, reader, synthetic=True).run_suite([tool_task])
    assert rep2.verdict == "fail"
    assert rep2.payload["tasks"][0]["turns"][0]["passed"] is False
    assert rep2.payload["tasks"][0]["turns"][1]["passed"] is False

    # 3. Unexpected extra tool call on continuation turn fails closed
    extra_tool_model = ScriptedChatModel(
        [
            [
                make_reply(
                    "",
                    tool_calls=(
                        Action(
                            name="audit_vram_plan",
                            arguments={
                                "gpu_vram_mib": 8192,
                                "context_tokens": 65536,
                                "kv_format": "q8_0",
                                "draft": {"mode": "dflash2", "window": 8, "exact_sampling": True},
                                "flags": ["chunked_kv", "ple_direct"],
                            },
                            id="call_1",
                        ),
                    ),
                    prompt_tokens=500,
                ),
                make_reply(
                    golden_json_response(
                        {
                            "status": "warn",
                            "projected_vram_mib": 7940,
                            "headroom_mib": 252,
                            "deficit_mib": 260,
                            "meets_reserve": False,
                            "recommended_action": "reduce_window_to_4_or_enable_kv_blocks",
                        }
                    ),
                    tool_calls=(
                        Action(name="inspect_checkpoint", arguments={"checkpoint_id": "x"}, id="call_2"),
                    ),
                    prompt_tokens=600,
                ),
            ]
        ]
    )
    rep3 = AbilityRunner(extra_tool_model, reader, synthetic=True).run_suite([tool_task])
    assert rep3.verdict == "fail"
    assert any("unexpected_tool_calls" in i["message"] for i in rep3.payload["issues"])

    # 4. Truncated output (finish="length") fails closed
    trunc_model = ScriptedChatModel(
        [[make_reply('{"faulty": ["B", "E"]}', finish="length", prompt_tokens=400)]]
    )
    rep4 = AbilityRunner(trunc_model, reader, synthetic=True).run_suite(
        [get_task("zh_logic_fault_diagnosis")]
    )
    assert rep4.verdict == "fail"
    assert any(i["code"] == "truncated_output" for i in rep4.payload["issues"])

    # 5. Truncated 16k input (< 16384 tokens) fails closed
    small_prompt_model = ScriptedChatModel(
        [[make_reply("{}", prompt_tokens=2048)]]
    )
    rep5 = AbilityRunner(small_prompt_model, reader, synthetic=True).run_suite(
        [get_task("code16k_serving_stack")]
    )
    assert rep5.verdict == "fail"
    assert any("16384" in i["message"] for i in rep5.payload["issues"])


def test_real_serving_stack_strict_tool_calling_and_continuation():
    """Exercise real Application.bind + Qwen4Codec + Formats + LocalModel + Model + Chat."""
    source = ROOT / ".work" / "upstream" / "polystrata"
    if not (source / "terminal" / "serve" / "server.py").is_file():
        source = ROOT / ".work" / "polystrata"
    if (
        not (source / "terminal" / "serve" / "server.py").is_file()
        or not (ROOT / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file()
    ):
        pytest.skip("Real serving integration test requires Qwen4 encoder and pinned PolyStrata")

    class _FakeMedia:
        @contextmanager
        def project(self, messages, cancel):
            del cancel
            yield Projection(messages)

        def close(self):
            pass

    class _ScriptedWireExecutor:
        def __init__(self, outputs: list[str]):
            self.slots = 1
            self.capacity = 32768
            self.codec = None
            self._outputs = deque(outputs)
            self.seen_prompts: list[str] = []

        def run(self, req):
            self.seen_prompts.append(self.codec.decode(req.ids))
            raw = self._outputs.popleft()
            toks = self.codec.tokenize_segment(raw, allow_special=True)
            limit = min(len(toks), req.limit)
            yield from toks[:limit]
            yield Completion("stop", len(req.ids), limit, 0, len(req.ids), 2.0, 8.0)

        def close(self):
            pass

    call_xml = (
        "<tool_call>\n"
        "<function=audit_vram_plan>\n"
        "<parameter=gpu_vram_mib>\n8192\n</parameter>\n"
        "<parameter=context_tokens>\n65536\n</parameter>\n"
        "<parameter=kv_format>\nq8_0\n</parameter>\n"
        "<parameter=draft>\n"
        '{"mode": "dflash2", "window": 8, "exact_sampling": true}\n'
        "</parameter>\n"
        "<parameter=flags>\n"
        '["chunked_kv", "ple_direct"]\n'
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    final_json = golden_json_response(
        {
            "status": "warn",
            "projected_vram_mib": 7940,
            "headroom_mib": 252,
            "deficit_mib": 260,
            "meets_reserve": False,
            "recommended_action": "reduce_window_to_4_or_enable_kv_blocks",
        }
    )

    app = Application(ROOT)
    app.source = source
    executor = _ScriptedWireExecutor([call_xml, final_json])
    local, _ = app.bind(executor, {"test": "a" * 32}, media=_FakeMedia())
    executor.codec = local.codec
    model = Model(local, Formats(upstream(source), local.codec.special), Plan())
    try:
        runner = AbilityRunner(model, SafeRepoSourceReader(ROOT), effort="off", synthetic=True)
        report = runner.run_suite([get_task("tool_strict_multi_param_plan_audit")])
        assert report.verdict == "pass", report.to_dict()
        # Confirm Turn 2 prompt contained the real tool result inside Qwen4's native tool block.
        assert len(executor.seen_prompts) == 2
        assert "reduce_window_to_4_or_enable_kv_blocks" in executor.seen_prompts[1]
        assert "<|im_start|>tool" in executor.seen_prompts[1]
    finally:
        model.close()


def test_offline_score_recorded_observations_roundtrip_and_incomplete_detection():
    model = ScriptedChatModel(canonical_all_task_sessions())
    reader = SafeRepoSourceReader(ROOT)
    live_report = AbilityRunner(model, reader, synthetic=True).run_suite(ALL_TASKS)
    recorded = live_report.payload["observations"]

    rescored = score_recorded_observations(ALL_TASKS, recorded, metadata=live_report.payload["metadata"])
    assert rescored.verdict == "pass"
    assert rescored.payload["ability_summary"]["tasks_passed"] == len(ALL_TASKS)

    # Missing a task yields verdict='incomplete' (exit code 2).
    partial = {k: v for k, v in recorded.items() if k != "zh_logic_fault_diagnosis"}
    inc = score_recorded_observations(select_tasks(suite="zh_reasoning"), partial)
    assert inc.verdict == "incomplete"
    assert inc.exit_code == 2
