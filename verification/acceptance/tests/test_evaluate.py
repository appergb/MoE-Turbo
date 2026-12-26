"""Tests for single-cohort evaluation, strict metric separation, and rejection rules."""

from __future__ import annotations

import json
from pathlib import Path

from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.domain.models import AcceptanceOptions
from verification.acceptance.evaluate import evaluate_cohort

from .fixtures import make_config, make_hardware, make_plan, make_ready, make_sample, write_jsonl

READER = JsonlReportReader()


def test_cold_prefix_and_single_decode_repeat_mean_vs_total_tokens_per_s(tmp_path: Path) -> None:
    # Two runs with different output lengths/durations so repeat_mean != total_tokens_per_s:
    # Run 0: 100 tok / 0.5 s = 200 tok/s
    # Run 1: 300 tok / 3.0 s = 100 tok/s
    # repeat_mean = (200 + 100) / 2 = 150.0 tok/s
    # total_tokens_per_s = (100 + 300) / (0.5 + 3.0) = 400 / 3.5 = 114.2857 tok/s
    # total_steps_per_s  = (99 + 299) / 3.5 = 398 / 3.5 = 113.7143 tok/s
    report_path = write_jsonl(
        tmp_path / "clean.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(phase="warmup", index=1, input_tokens=2048, output_tokens=100, prefill_ms=500.0, decode_ms=500.0),
            make_sample(
                phase="measured",
                run=0,
                index=2,
                input_tokens=2048,
                output_tokens=100,
                limit=100,
                prefill_ms=500.0,   # 4096 tok/s
                decode_ms=500.0,    # 200 tok/s
            ),
            make_sample(
                phase="measured",
                run=1,
                index=3,
                input_tokens=2048,
                output_tokens=300,
                limit=300,
                prefill_ms=1000.0,  # 2048 tok/s
                decode_ms=3000.0,   # 100 tok/s
            ),
        ],
    )
    res = evaluate_cohort(
        [report_path],
        READER,
        AcceptanceOptions(min_output_tokens=64, min_repeats=2, min_warmup=1),
    ).report

    assert res.verdict == "pass"
    assert res.exit_code == 0

    cold_tps = res.payload["cold_prefix"]["overall"]["prefill_tps"]
    assert cold_tps["n"] == 2
    assert cold_tps["repeat_mean"] == 3072.0
    # Total cold prefill = 4096 tokens / 1.5 s = 2730.6667 tok/s
    assert abs(cold_tps["total_tokens_per_s"] - (4096.0 / 1.5)) < 1e-3

    dec_tps = res.payload["single_decode"]["overall"]["decode_tps"]
    assert dec_tps["n"] == 2
    assert dec_tps["repeat_mean"] == 150.0
    assert abs(dec_tps["total_tokens_per_s"] - (400.0 / 3.5)) < 1e-3
    assert abs(dec_tps["total_steps_per_s"] - (398.0 / 3.5)) < 1e-3
    assert dec_tps["ci95_low"] is not None and dec_tps["ci95_high"] is not None

    # Peak is strictly isolated and flagged not_for_baseline_gate.
    peak = res.payload["peak"]
    assert peak["not_for_baseline_gate"] is True
    assert peak["cold_prefill_tps"]["value"] == 4096.0
    assert peak["single_decode_tps"]["value"] == 200.0

    # Evidence limitations must explicitly disclose synthetic data and missing provenance.
    lim_codes = {item["code"] for item in res.payload["evidence_limitations"]}
    assert "synthetic_fixture_data" in lim_codes
    assert "missing_weights_digest" in lim_codes
    assert "missing_environment_telemetry" in lim_codes
    assert "decode_first_token_boundary" in lim_codes
    assert "performance_only_no_quality_gate" in lim_codes


def test_peak_cannot_pass_baseline_gate(tmp_path: Path) -> None:
    # Run 0 peaks at 220 tok/s, Run 1 is 100 tok/s; repeat_mean = 160, total = 256 / 1.8618 = 137.5 < 150.
    report_path = write_jsonl(
        tmp_path / "peak_trap.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1, input_tokens=16384, output_tokens=128, prefill_ms=4000.0, decode_ms=128000 / 220.0),
            make_sample(run=1, index=2, input_tokens=16384, output_tokens=128, prefill_ms=4000.0, decode_ms=1280.0),
        ],
    )
    res = evaluate_cohort(
        [report_path],
        READER,
        AcceptanceOptions(min_repeats=2, min_decode_tps=150.0, min_prefill_tps=3000.0),
    ).report

    assert res.verdict == "fail"
    assert res.exit_code == 1
    assert any(r["code"] == "threshold_not_met" for r in res.payload["rejections"])
    assert res.payload["peak"]["single_decode_tps"]["value"] > 200.0


def test_replay_isolated_and_determinism_verified(tmp_path: Path) -> None:
    toks = [11, 22, 33, 44] * 20  # 80 tokens
    good_path = write_jsonl(
        tmp_path / "replay_ok.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(phase="measured", run=0, index=1, input_tokens=2048, output_ids=toks, limit=80, reused=0, prefill_ms=600.0, decode_ms=500.0),
            make_sample(phase="replay", run=0, index=1, input_tokens=2048, output_ids=toks, limit=80, reused=2047, read=1, prefill_ms=15.0, decode_ms=490.0),
            {"phase": "tokens", "index": 1, "stage": "measured", "token_ids": toks},
            make_sample(phase="measured", run=1, index=2, input_tokens=2048, output_ids=toks, limit=80, reused=0, prefill_ms=610.0, decode_ms=505.0),
        ],
    )
    res = evaluate_cohort([good_path], READER, AcceptanceOptions(min_repeats=2)).report
    assert res.verdict == "pass"
    assert res.payload["cold_prefix"]["runs"] == 2
    assert res.payload["single_decode"]["runs"] == 2
    assert res.payload["replay"]["runs"] == 1
    assert abs(res.payload["replay"]["reuse_ratio"] - (2047 / 2048)) < 1e-5
    assert res.payload["determinism"]["checked_pairs"] == 1
    assert res.payload["determinism"]["mismatched_pairs"] == 0

    # Now mutate replay output hash -> must reject determinism_mismatch!
    bad_path = write_jsonl(
        tmp_path / "replay_bad.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(phase="measured", run=0, index=1, input_tokens=2048, output_ids=toks, limit=80, reused=0, prefill_ms=600.0, decode_ms=500.0),
            make_sample(phase="replay", run=0, index=1, input_tokens=2048, output_ids=[99] + toks[1:], limit=80, reused=2047, read=1, prefill_ms=15.0, decode_ms=490.0),
        ],
    )
    bad_res = evaluate_cohort([bad_path], READER, AcceptanceOptions(min_repeats=1)).report
    assert bad_res.verdict == "fail"
    assert any(r["code"] == "determinism_mismatch" for r in bad_res.payload["rejections"])


def test_concurrent_strictly_separated_and_unverified_batch_rejected(tmp_path: Path) -> None:
    # 1. Valid overlapping concurrent wave: strictly isolated in `concurrent`, NOT in `single_decode`!
    conc_ok = write_jsonl(
        tmp_path / "conc_ok.jsonl",
        [
            make_config(plan=make_plan(concurrency=2)),
            make_ready(slots=2),
            make_sample(
                phase="measured", run=0, index=1, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=500.0, decode_ms=1000.0, concurrency=2, slot=0,
                concurrent_group="w0", wall_start_ms=0.0, wall_end_ms=1500.0,
            ),
            make_sample(
                phase="measured", run=0, index=2, input_tokens=2048, output_tokens=100, limit=100,
                prefill_ms=520.0, decode_ms=1020.0, concurrency=2, slot=1,
                concurrent_group="w0", wall_start_ms=10.0, wall_end_ms=1600.0,
            ),
        ],
    )
    res = evaluate_cohort([conc_ok], READER, AcceptanceOptions(min_repeats=2)).report
    assert res.verdict == "pass"
    assert res.payload["single_decode"]["runs"] == 0
    assert res.payload["cold_prefix"]["runs"] == 0
    assert res.payload["concurrent"]["runs"] == 2
    assert res.payload["concurrent"]["not_single_request"] is True
    # Aggregate wall decode = 200 tokens / 1.6 s = 125.0 tok/s
    assert res.payload["concurrent"]["aggregate_wall_decode_tps"] == 125.0

    # 2. Plan concurrency=2 without wave/slot metadata -> rejected!
    conc_fake = write_jsonl(
        tmp_path / "conc_fake.jsonl",
        [
            make_config(plan=make_plan(concurrency=2)),
            make_ready(slots=2),
            make_sample(phase="measured", run=0, index=1, input_tokens=2048, output_tokens=100, limit=100),
            make_sample(phase="measured", run=1, index=2, input_tokens=2048, output_tokens=100, limit=100),
        ],
    )
    res_fake = evaluate_cohort([conc_fake], READER, AcceptanceOptions(min_repeats=2)).report
    assert res_fake.verdict == "fail"
    assert any(r["code"] == "concurrency_violation" for r in res_fake.payload["rejections"])

    # 3. Non-overlapping intervals inside a concurrent_group -> rejected!
    conc_seq = write_jsonl(
        tmp_path / "conc_seq.jsonl",
        [
            make_config(plan=make_plan(concurrency=2)),
            make_ready(slots=2),
            make_sample(
                phase="measured", run=0, index=1, input_tokens=2048, output_tokens=100, limit=100,
                concurrency=2, slot=0, concurrent_group="w0", wall_start_ms=0.0, wall_end_ms=1000.0,
            ),
            make_sample(
                phase="measured", run=0, index=2, input_tokens=2048, output_tokens=100, limit=100,
                concurrency=2, slot=1, concurrent_group="w0", wall_start_ms=1050.0, wall_end_ms=2050.0,
            ),
        ],
    )
    res_seq = evaluate_cohort([conc_seq], READER, AcceptanceOptions(min_repeats=2)).report
    assert res_seq.verdict == "fail"
    assert any(r["code"] == "concurrency_violation" for r in res_seq.payload["rejections"])


def test_rejects_short_samples_stealth_hits_failures_and_ignored_records(tmp_path: Path) -> None:
    # Short sample (output_tokens=12 < 64)
    p_short = write_jsonl(
        tmp_path / "short.jsonl",
        [make_config(), make_ready(), make_sample(output_tokens=12, limit=128, finish="stop")],
    )
    r_short = evaluate_cohort([p_short], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_short.verdict == "fail"
    assert any(r["code"] == "short_sample" for r in r_short.payload["rejections"])

    # Stealth cache hit 1: reused > 0 in measured cold run
    p_reused = write_jsonl(
        tmp_path / "reused.jsonl",
        [make_config(), make_ready(), make_sample(reused=512, read=1536)],
    )
    r_reused = evaluate_cohort([p_reused], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_reused.verdict == "fail"
    assert any(r["code"] == "stealth_cache_hit" for r in r_reused.payload["rejections"])

    # Stealth cache hit 2: duplicate input_sha256 in same session
    p_dup = write_jsonl(
        tmp_path / "dup_in.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1, input_label="same_prompt"),
            make_sample(run=1, index=2, input_label="same_prompt"),
        ],
    )
    r_dup = evaluate_cohort([p_dup], READER, AcceptanceOptions(min_repeats=2)).report
    assert r_dup.verdict == "fail"
    assert any(r["code"] == "stealth_cache_hit" for r in r_dup.payload["rejections"])

    # Stealth cache hit 3: prefill_tps inflated with cached tokens / disagrees with fresh/prefill_ms
    p_infl = write_jsonl(
        tmp_path / "inflated.jsonl",
        [make_config(), make_ready(), make_sample(prefill_ms=500.0, prefill_tps=9999.0)],
    )
    r_infl = evaluate_cohort([p_infl], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_infl.verdict == "fail"
    assert any(r["code"] == "stealth_cache_hit" for r in r_infl.payload["rejections"])

    # Stealth cache hit 4: trace pin_restore in cold-only session
    p_trace_hit = write_jsonl(
        tmp_path / "trace_hit.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1),
            {"phase": "trace", "events": [{"kind": "pin_restore", "reused": 1024}]},
        ],
    )
    r_trace = evaluate_cohort([p_trace_hit], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_trace.verdict == "fail"
    assert any(r["code"] == "stealth_cache_hit" for r in r_trace.payload["rejections"])

    # Failure record + nonfinite + recall failure
    p_fail = write_jsonl(
        tmp_path / "fail.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(case="recall", recall={"at_5_50_95": [True, False, True], "ordered_json": False}),
            {"phase": "failure", "error": "OOM", "type": "RuntimeError"},
        ],
    )
    r_fail = evaluate_cohort([p_fail], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_fail.verdict == "fail"
    codes = {r["code"] for r in r_fail.payload["rejections"]}
    assert "failure_record" in codes
    assert "recall_failure" in codes

    # Ignored records: unknown phase, malformed JSON, summary hiding a dropped run
    p_ign = write_jsonl(
        tmp_path / "ignored.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1),
            {"phase": "mystery_custom_phase", "x": 1},
            "{bad json line",
            {"phase": "summary", "case": "code", "input": 2048, "runs": 2, "failed": 0, "decode_tps": {"n": 1, "mean": 160.0}},
        ],
    )
    r_ign = evaluate_cohort([p_ign], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_ign.verdict == "fail"
    assert sum(1 for r in r_ign.payload["rejections"] if r["code"] == "ignored_record") >= 3


def test_rejects_hardware_model_and_policy_mixing(tmp_path: Path) -> None:
    base_file = write_jsonl(
        tmp_path / "a.jsonl",
        [make_config(), make_ready(), make_sample(run=0, index=1)],
    )
    # Volatile free_mib difference on same static hardware MUST be allowed!
    same_hw_diff_free = write_jsonl(
        tmp_path / "b_same_hw.jsonl",
        [
            make_config(hardware=make_hardware(free_mib=6100, available_mib=19000)),
            make_ready(),
            make_sample(run=1, index=2),
        ],
    )
    ok = evaluate_cohort([base_file, same_hw_diff_free], READER, AcceptanceOptions(min_repeats=2)).report
    assert ok.verdict == "pass"

    # Different GPU -> hardware_mismatch
    diff_gpu = write_jsonl(
        tmp_path / "c_gpu.jsonl",
        [make_config(hardware=make_hardware(gpu="Other GPU 16GB")), make_ready(), make_sample(run=1, index=2)],
    )
    r_hw = evaluate_cohort([base_file, diff_gpu], READER, AcceptanceOptions(min_repeats=2)).report
    assert r_hw.verdict == "fail"
    assert any(r["code"] == "hardware_mismatch" for r in r_hw.payload["rejections"])

    # Different model -> model_mismatch
    diff_model = write_jsonl(
        tmp_path / "d_model.jsonl",
        [make_config(model="synthetic/other-model"), make_ready(), make_sample(run=1, index=2)],
    )
    r_mod = evaluate_cohort([base_file, diff_model], READER, AcceptanceOptions(min_repeats=2)).report
    assert r_mod.verdict == "fail"
    assert any(r["code"] == "model_mismatch" for r in r_mod.payload["rejections"])

    # Different strategy -> policy_mismatch
    diff_strat = write_jsonl(
        tmp_path / "e_strat.jsonl",
        [make_config(plan=make_plan(strategy="tiles")), make_ready(), make_sample(run=1, index=2)],
    )
    r_pol = evaluate_cohort([base_file, diff_strat], READER, AcceptanceOptions(min_repeats=2)).report
    assert r_pol.verdict == "fail"
    assert any(r["code"] == "policy_mismatch" for r in r_pol.payload["rejections"])


def test_routing_metrics_and_trace_invariants(tmp_path: Path) -> None:
    good_trace = write_jsonl(
        tmp_path / "trace_ok.jsonl",
        [
            make_config(plan=make_plan(diagnostic=True)),
            make_ready(),
            make_sample(run=0, index=1, expert_hits=800, expert_requests=1000, accepted=30, offered=60),
            {
                "phase": "trace",
                "events": [
                    {
                        "kind": "request_done",
                        "reused": 0,
                        "gpu_experts": 800,
                        "cpu_experts": 200,
                        "ahead_sent": 50,
                        "ahead_used": 40,
                        "swapped_experts": 12,
                        "host_hints": 20,
                        "host_correct": 15,
                        "runahead_issued": 7,
                        "runahead_hit": 4,
                        "runahead_waste": 1,
                        "runahead_read_bytes": 16384,
                        "runahead_trips": 2,
                        "route_wait_ms": 4.5,
                        "stage_wait_ms": 2.0,
                        "cpu_ms": 18.0,
                    }
                ],
            },
        ],
    )
    res = evaluate_cohort([good_trace], READER, AcceptanceOptions(min_repeats=1)).report
    assert res.verdict == "pass"
    sd_r = res.payload["routing"]["single_decode"]
    assert sd_r["expert_hit_rate"] == 0.8
    assert sd_r["draft_accept_rate"] == 0.5
    tr = res.payload["routing"]["trace"]["request_done"]
    assert tr["ahead_use_rate"] == 0.8
    assert tr["host_hint_accuracy"] == 0.75
    assert tr["runahead_route_match_rate"] == 0.8
    assert tr["runahead_hint_bytes"] == 16384
    assert tr["runahead_trips"] == 2
    assert tr["swapped_experts"] == 12

    # Invalid routing counter (ahead_used > ahead_sent) -> rejected!
    bad_trace = write_jsonl(
        tmp_path / "trace_bad.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1),
            {"phase": "trace", "events": [{"kind": "request_done", "reused": 0, "ahead_sent": 10, "ahead_used": 11}]},
        ],
    )
    bad = evaluate_cohort([bad_trace], READER, AcceptanceOptions(min_repeats=1)).report
    assert bad.verdict == "fail"
    assert any(r["code"] == "routing_invariant_error" for r in bad.payload["rejections"])

    for invalid in (
        {"runahead_issued": 1, "runahead_hit": 1, "runahead_waste": 1},
        {"runahead_hit": 1},
        {"runahead_read_bytes": -1},
    ):
        trace = [json.loads(line) for line in good_trace.read_text("utf-8").splitlines()]
        trace[-1]["events"] = [{"kind": "request_done", "reused": 0, **invalid}]
        path = write_jsonl(tmp_path / "bad_runahead.jsonl", trace)
        bad = evaluate_cohort([path], READER, AcceptanceOptions(min_repeats=1)).report
        assert bad.verdict == "fail"
        assert any(r["code"] == "routing_invariant_error" for r in bad.payload["rejections"])


def test_insufficient_repeats_yields_incomplete_not_pass(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "few.jsonl",
        [make_config(), make_ready(), make_sample(run=0, index=1), make_sample(run=1, index=2)],
    )
    res = evaluate_cohort([p], READER, AcceptanceOptions(min_repeats=10)).report
    assert res.verdict == "incomplete"
    assert res.exit_code == 2
    assert any(i["code"] == "insufficient_repeats" for i in res.payload["incomplete_reasons"])


def test_edge_cases_nan_eos_mix_strict_cold_tokens_tamper_and_trace_truncation(
    tmp_path: Path,
) -> None:
    # 1. NaN JSON constant rejected
    p_nan = write_jsonl(
        tmp_path / "nan.jsonl",
        [
            make_config(),
            make_ready(),
            '{"phase":"measured","case":"code","run":0,"input":2048,"index":1,"finish":"length","prompt_tokens":2048,"output_tokens":128,"reused":0,"read":2048,"prefill_ms":NaN,"decode_ms":800.0,"accepted":0,"offered":0,"expert_hits":0,"expert_requests":0,"input_sha256":"'
            + "a" * 64
            + '","output_sha256":"'
            + "b" * 64
            + '","limit":128,"wall_ms":1000.0}',
        ],
    )
    r_nan = evaluate_cohort([p_nan], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_nan.verdict == "fail"
    assert any(r["code"] == "ignored_record" for r in r_nan.payload["rejections"])

    # 2. EOS mixing rejected by default, allowed with limitation when allow_eos_mix=True
    p_eos = write_jsonl(
        tmp_path / "eos_mix.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1, finish="length"),
            make_sample(run=1, index=2, finish="stop"),
        ],
    )
    r_eos_strict = evaluate_cohort([p_eos], READER, AcceptanceOptions(min_repeats=2)).report
    assert r_eos_strict.verdict == "fail"
    assert any(r["code"] == "eos_mode_mixed" for r in r_eos_strict.payload["rejections"])

    r_eos_allow = evaluate_cohort(
        [p_eos], READER, AcceptanceOptions(min_repeats=2, allow_eos_mix=True)
    ).report
    assert r_eos_allow.verdict == "pass"
    assert any(i["code"] == "eos_mode_mixed" for i in r_eos_allow.payload["evidence_limitations"])

    # 3. Strict cold plan rejects prefix_mib > 0
    p_pref = write_jsonl(
        tmp_path / "pref_mib.jsonl",
        [make_config(plan=make_plan(prefix_mib=512)), make_ready(), make_sample(run=0, index=1)],
    )
    r_pref = evaluate_cohort(
        [p_pref], READER, AcceptanceOptions(min_repeats=1, strict_cold_plan=True)
    ).report
    assert r_pref.verdict == "fail"
    assert any(r["code"] == "stealth_cache_hit" for r in r_pref.payload["rejections"])

    # 4. Tampered tokens record disagreements + ttft_ms < prefill_ms + trace deque cap truncation
    p_tamper = write_jsonl(
        tmp_path / "tamper.jsonl",
        [
            make_config(),
            make_ready(),
            make_sample(run=0, index=1, output_ids=[1, 2, 3, 4] * 20, prefill_ms=500.0, ttft_ms=100.0),
            {"phase": "tokens", "index": 1, "stage": "measured", "token_ids": [9, 9, 9, 9] * 20},
            {
                "phase": "trace",
                "events": [{"kind": "decode_window", "gpu_experts": 1, "cpu_experts": 0}] * 4096,
            },
        ],
    )
    r_tamper = evaluate_cohort([p_tamper], READER, AcceptanceOptions(min_repeats=1)).report
    assert r_tamper.verdict == "fail"
    rej_codes = {r["code"] for r in r_tamper.payload["rejections"]}
    assert "determinism_mismatch" in rej_codes
    assert "stealth_cache_hit" in rej_codes
    lim_codes = {i["code"] for i in r_tamper.payload["evidence_limitations"]}
    assert "trace_ring_buffer_truncated" in lim_codes



def test_retrieval_requires_the_right_format_and_all_three_positions(tmp_path: Path):
    def grade(case, recall, **fields):
        path = write_jsonl(
            tmp_path / "retrieval.jsonl",
            [make_config(), make_ready(), make_sample(case=case, recall=recall, **fields)],
        )
        return evaluate_cohort([path], READER, AcceptanceOptions(min_repeats=1)).report.to_dict()

    array = {"at_5_50_95": [True] * 3, "ordered_json": True}
    obj = {"at_5_50_95": [True] * 3, "exact_object": True}
    assert grade("recall-object", obj, grammar_id="abc")["verdict"] == "pass"
    assert grade("recall", array)["verdict"] == "pass"
    for bad in (
        grade("recall-object", None, grammar_id="abc"),
        grade("recall-object", array, grammar_id="abc"),
        grade("recall-object", obj),
        grade("recall-object", obj, grammar_id="  "),
        grade("recall-object", {**obj, "exact_object": False}, grammar_id="abc"),
        grade("recall", None),
        grade("recall", obj),
        grade("recall", {**array, "at_5_50_95": [True]}),
        grade("recall", {**array, "at_5_50_95": [1, True, True]}),
        grade("recall", {**array, "at_5_50_95": [True, False, True]}),
    ):
        assert "recall_failure" in [e["code"] for e in bad["rejections"]]
