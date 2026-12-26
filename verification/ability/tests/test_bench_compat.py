"""Tests proving 16k natural-code benchmark JSONL compatibility with verification.acceptance."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.codec import Qwen4Codec
from verification.ability.corpus.whitelist import SafeRepoSourceReader
from verification.ability.execution.bench_export import run_corpus_benchmark
from verification.ability.tasks.registry import select_tasks
from verification.ability.tests.fixtures import (
    CODE16K_GOLDEN_OUTPUTS,
    ScriptedBenchExecutor,
    synthetic_bench_config,
)
from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.domain.models import AcceptanceOptions
from verification.acceptance.evaluate import evaluate_cohort
from verification.state_probe.live import reproduce

ROOT = Path(__file__).resolve().parents[3]


def _require_codec() -> Qwen4Codec:
    if not (ROOT / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file():
        pytest.skip("Qwen4 encoder assets not present")
    return Qwen4Codec(ROOT / ".runtime" / "model")


def test_bench_corpus_emits_valid_verification_acceptance_jsonl_and_passes_ability(tmp_path: Path):
    codec = _require_codec()
    reader = SafeRepoSourceReader(ROOT)
    tasks = select_tasks(suite="code16k")

    warmup_reply = (
        "Step 1: validate every immutable field type and range. "
        "Step 2: verify mutually exclusive cache options and context limits. "
        "Step 3: freeze the configuration object so downstream modules cannot mutate policy state."
    )
    outputs = [warmup_reply, *(CODE16K_GOLDEN_OUTPUTS[t.id] for t in tasks)]
    executor = ScriptedBenchExecutor(codec, outputs, capacity=32768, prefill_ms=5.0, decode_ms=12.0)
    jsonl_path = tmp_path / "code16k-bench.jsonl"

    ability_report = run_corpus_benchmark(
        executor,
        codec,
        reader,
        tasks,
        config_record=synthetic_bench_config(context=32768),
        ready_elapsed_s=1.25,
        benchmark_jsonl_path=jsonl_path,
        effort="off",
        seed=42,
        limit=1024,
        warmup=1,
        save_ids=True,
        diagnostic=True,
    )

    assert ability_report.verdict == "pass", ability_report.to_dict()
    assert ability_report.exit_code == 0
    assert ability_report.payload["ability_summary"]["tasks_passed"] == 4
    assert ability_report.payload["speed_separation_notice"]["benchmark_jsonl"] == str(jsonl_path)

    records = [json.loads(line) for line in jsonl_path.read_text("utf-8").splitlines()]
    config = records[0]
    for sample in (r for r in records if r["phase"] == "measured"):
        ids, digest = reproduce(codec, config, sample, corpus_root=ROOT)
        assert digest == sample["input_sha256"] and len(ids) == sample["input"]
    with pytest.raises(ValueError, match="reproduced"):
        reproduce(codec, config, {**sample, "input_sha256": "0" * 64}, corpus_root=ROOT)
    with pytest.raises(ValueError, match="complete measured"):
        reproduce(codec, config, sample, length=1024, corpus_root=ROOT)

    # Validate the emitted benchmark JSONL directly with verification.acceptance!
    acceptance = evaluate_cohort(
        [jsonl_path],
        JsonlReportReader(),
        AcceptanceOptions(
            min_cold_input_tokens=16384,
            min_output_tokens=64,
            min_repeats=1,
            min_warmup=1,
            require_warmup=True,
            strict_cold_plan=True,
            check_determinism=True,
        ),
    )
    acc = acceptance.report.to_dict()
    assert acceptance.report.verdict == "pass", acc["rejections"] + acc["incomplete_reasons"]
    assert acceptance.report.exit_code == 0
    assert acc["rejections"] == []
    assert acc["cold_prefix"]["runs"] == 4
    assert acc["single_decode"]["runs"] == 4
    assert acc["accounting"]["warmup_rows"] == 1
    assert acc["accounting"]["token_rows"] == 5
    # Acceptance honestly discloses synthetic fixture + performance-only scope.
    lim_codes = {item["code"] for item in acc["evidence_limitations"]}
    assert "synthetic_fixture_data" in lim_codes
    assert "performance_only_no_quality_gate" in lim_codes


def test_ability_verdict_is_decoupled_from_speed_fast_wrong_answers_fail_ability(tmp_path: Path):
    codec = _require_codec()
    reader = SafeRepoSourceReader(ROOT)
    task = select_tasks(task_ids=["code16k_serving_stack"])[0]

    # Fast, syntactically valid JSON with >= 64 tokens, but WRONG factual values!
    wrong_json = (
        "```json\n"
        '{"capacity_error_http_status": 500, "capacity_error_openai_code": "wrong_code", '
        '"busy_http_status": 503, "invalid_answer_http_status": 500, '
        '"default_output_limit_cap": 1024, "default_queue_size": 8, '
        '"bridge_queue_maxsize": 4, "default_store_max_bytes_mib": 64, '
        '"tool_args_chunk_size": 64, "max_stop_sequences": 8, '
        '"tool_order_cache_limit": 16, '
        '"summary": "This answer is fast and cleanly formatted JSON but factually wrong across every field."}\n'
        "```"
    )
    executor = ScriptedBenchExecutor(codec, [wrong_json], capacity=32768, prefill_ms=1.0, decode_ms=2.0)
    jsonl_path = tmp_path / "fast-wrong.jsonl"

    ability = run_corpus_benchmark(
        executor,
        codec,
        reader,
        [task],
        config_record=synthetic_bench_config(context=32768),
        ready_elapsed_s=0.5,
        benchmark_jsonl_path=jsonl_path,
        limit=1024,
    )
    # Ability MUST fail!
    assert ability.verdict == "fail"
    assert ability.exit_code == 1

    # Meanwhile verification.acceptance evaluates pure timing integrity without claiming ability.
    acceptance = evaluate_cohort(
        [jsonl_path],
        JsonlReportReader(),
        AcceptanceOptions(min_cold_input_tokens=16384, min_output_tokens=64, min_repeats=1),
    )
    assert acceptance.report.verdict == "pass"


def test_timing_never_includes_file_io_and_capacity_shortfall_never_truncates(tmp_path: Path):
    codec = _require_codec()
    base_reader = SafeRepoSourceReader(ROOT)
    task = select_tasks(task_ids=["code16k_serving_stack"])[0]

    class SlowReader:
        def read_whitelisted(self, rel_path: str):
            time.sleep(0.015)  # 8 files = ~120 ms I/O delay BEFORE timed()
            return base_reader.read_whitelisted(rel_path)

    executor = ScriptedBenchExecutor(
        codec,
        [CODE16K_GOLDEN_OUTPUTS[task.id]],
        capacity=32768,
        prefill_ms=4.0,
        decode_ms=10.0,
    )
    jsonl_path = tmp_path / "timing-isolated.jsonl"
    report = run_corpus_benchmark(
        executor,
        codec,
        SlowReader(),
        [task],
        config_record=synthetic_bench_config(context=32768),
        ready_elapsed_s=0.5,
        benchmark_jsonl_path=jsonl_path,
        limit=1024,
    )
    assert report.verdict == "pass"
    # Engine wall_ms must stay far below the ~120ms file-reading delay.
    assert report.payload["tasks"][0]["timing_non_gate"]["wall_ms"] < 80.0

    # Context smaller than 16k + limit MUST fail closed and NEVER truncate!
    tiny_executor = ScriptedBenchExecutor(codec, [CODE16K_GOLDEN_OUTPUTS[task.id]], capacity=16384)
    with pytest.raises(ValueError, match="never truncated"):
        run_corpus_benchmark(
            tiny_executor,
            codec,
            base_reader,
            [task],
            config_record=synthetic_bench_config(context=16384),
            ready_elapsed_s=0.5,
            benchmark_jsonl_path=tmp_path / "too-small.jsonl",
            limit=1024,
        )
    assert tiny_executor.requests == []
