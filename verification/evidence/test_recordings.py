import gzip
import hashlib
import json
from itertools import pairwise
from pathlib import Path

from verification.acceptance.adapters import JsonlReportReader
from verification.acceptance.domain.models import AcceptanceOptions
from verification.acceptance.evaluate import evaluate_cohort
from verification.kv.spill.traffic import summarize as kv_traffic

DATA = Path(__file__).parent / "rtx4070-laptop"


def test_archived_reports_validate_uncompressed_bytes():
    recorded = json.loads((DATA / "digests.json").read_text("utf-8"))
    assert set(recorded) == {
        p.name
        for p in DATA.iterdir()
        if p.suffix in (".json", ".jsonl", ".gz") and p.name != "digests.json"
    }
    for name, expected in recorded.items():
        path = DATA / name
        content = path.read_bytes()
        if name.endswith(".gz"):
            content = gzip.decompress(content)
        assert hashlib.sha256(content).hexdigest() == expected


def test_real_discovery_sample_cannot_pass_both_gates():
    result = evaluate_cohort(
        [DATA / "lookup6-ud.jsonl.gz"],
        JsonlReportReader(),
        AcceptanceOptions(
            min_prefill_tps=3000,
            min_decode_tps=150,
            min_repeats=2,
            min_warmup=1,
            target_input_length=16384,
        ),
    )
    assert len(result.valid_single_decode_rows) == len(result.valid_cold_rows) == 2
    report = result.report.to_dict()
    assert report["verdict"] == "fail"
    assert [entry["code"] for entry in report["rejections"]] == ["threshold_not_met"]
    assert report["routing"]["measured_windows"]["complete"] == 2


def _measured(name):
    with gzip.open(DATA / f"{name}.jsonl.gz", "rt", encoding="utf-8") as log:
        return [row for row in map(json.loads, log) if row["phase"] == "measured"]


def test_relinked_device_controls_use_one_binary_and_unchanged_workloads():
    reports = ("refb", "stripeb", "q8b", "q4", "joint")
    reference = _measured("ctrl11-refb")
    binaries = set()
    for name in reports:
        with gzip.open(DATA / f"ctrl11-{name}.jsonl.gz", "rt", encoding="utf-8") as stream:
            config = json.loads(stream.readline())
        binaries.add(config["binary"])
        assert config["plan"]["resident"] == 1408
        for a, b in zip(reference, _measured(f"ctrl11-{name}"), strict=True):
            assert b["read"] == 3072 and b["reused"] == 0
            assert b["output_tokens"] == 256
            for key in ("case", "input_sha256", "output_sha256", "expert_requests", "expert_hits"):
                assert a[key] == b[key]
    assert len(binaries) == 1
    gpu = json.loads((DATA / "device-11.json").read_text("utf-8"))
    assert len(gpu["passed"]) == 11
    assert len(gpu["experts"]) == 9 and len(gpu["projections"]) == 40
    for label, events in (("route", (960, 240)), ("draft", (0, 0))):
        capture = json.loads((DATA / f"state-{label}11-a-{label}11-b.json").read_text("utf-8"))
        assert capture["verdict"] == "pass"
        assert capture["candidate"]["events"] == {"router": events[0], "qsa": events[1]}


def test_layer_ready_counters_are_not_precision_verdicts():
    for name in ("f16scan11-b", "f16scan11-d", "q8scan11-b"):
        traffic = json.loads((DATA / f"traffic-{name}.json").read_text("utf-8"))
        (layers,) = traffic["kv_layers"]
        assert layers["ready"] == layers["issued"] == 9 and layers["requested"] == 10
        assert layers["ready_fraction_of_requests"] == 0.9
        assert traffic["kv_cold"][0]["ready_fraction_of_hints"] < 0.1
        reference = name.rsplit("-", 1)[0] + "-a"
        pair = json.loads((DATA / f"state-{reference}-{name}.json").read_text("utf-8"))
        output = pair["workload"]["candidate"]["output_sha256"]
        assert output == pair["workload"]["reference"]["output_sha256"]
        if name == "f16scan11-b":
            assert pair["verdict"] == "fail"
            by_category = {item["name"]: item for item in pair["categories"]}
            assert by_category["kv"]["first_mismatch"]["byte_offset"] == 28890112
            assert by_category["gdn"]["first_mismatch"]["layer_key"] == "L20P0"
        else:
            assert pair["verdict"] == "pass"


def test_ple_read_calibration_cross_checks_bytes_independently_of_throughput():
    config, plan, *runs = json.loads((DATA / "ple-read-11.json").read_text("utf-8"))
    assert config["row_bytes"] == 72 and config["rows"] == 32768
    assert "file" not in config
    assert {r["qd"] for r in runs if r["arm"] == "direct"} == set(config["qd"])
    assert {r["arm"] for r in runs} == {"native", "direct"}
    assert len({r["output_hash"] for r in runs}) == 1
    assert all(r["bytes"] == plan["expected_bytes"] and r["verified"] for r in runs)


def test_real_corpus_profiles_keep_all_four_tasks_and_any_failed_answers():
    expected = _measured("natural-corpus-v8")
    for label in ("base", "map", "prime", "wide", "pin"):
        name = f"natural11-{label}"
        answers = _measured(name)
        with gzip.open(DATA / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
            result = json.load(handle)
        assert len(answers) == result["ability_summary"]["tasks_total"] == 4
        assert result["ability_summary"]["tasks_failed"] == int(label == "prime")
        assert result["verdict"] == ("fail" if label == "prime" else "pass")
        assert sum(r["read"] for r in answers) == 75419
        for ref, got in zip(expected, answers, strict=True):
            assert ref["input_sha256"] == got["input_sha256"]
            assert got["read"] == got["prompt_tokens"] and got["reused"] == 0
            assert got["finish"] == "stop"


def test_io_comparison_counts_layer_bytes_as_well_as_sparse_block_reads():
    for precision in ("f16", "q8"):
        name = f"layers11-{precision}"
        (control,) = _measured(f"{name}-direct")
        (candidate,) = _measured(f"{name}-read")
        for key in ("input_sha256", "output_sha256", "expert_hits", "expert_requests"):
            assert control[key] == candidate[key]
        for sample in (control, candidate):
            assert sample["read"] == sample["prompt_tokens"] == 30720
            assert sample["reused"] == 0 and sample["output_tokens"] == 32
        direct, layers = (
            json.loads((DATA / f"traffic-{name}-{arm}.json").read_text("utf-8"))
            for arm in ("direct", "read")
        )
        assert direct["scope"] == layers["scope"] == "engine_lifetime"
        (preload,) = layers["kv_layers"]
        assert preload["requested"] == 40 and preload["ready"] == preload["issued"] == 36
        all_reads = preload["bytes"] + layers["kv_cold"][0]["io_bytes"]
        assert all_reads < direct["kv_cold"][0]["io_bytes"]


def test_real_source_comparisons_have_the_same_disjoint_cold_inputs():
    source = _measured("natural-corpus-v8")
    warm_weights = _measured("natural-standby-v8")
    assert len(source) == len(warm_weights) == 4
    assert len({x["input_sha256"] for x in source}) == 4
    for a, b in zip(source, warm_weights, strict=True):
        assert a["input_sha256"] == b["input_sha256"]
        assert a["case"] == b["case"]
        for row in (a, b):
            assert row["read"] == row["prompt_tokens"] == row["input"] >= 16384
            assert row["reused"] == 0 and row["finish"] == "stop"


def test_original_and_reclassified_ability_scores_are_distinct_evidence():
    with gzip.open(DATA / "ability-all-01.json.gz", "rt", encoding="utf-8") as file:
        original = json.load(file)
    with gzip.open(DATA / "ability-rescore-01.json.gz", "rt", encoding="utf-8") as file:
        rescored = json.load(file)
    assert original["ability_summary"]["tasks_passed"] == 8
    assert rescored["ability_summary"]["tasks_passed"] == 9
    assert original["verdict"] == rescored["verdict"] == "fail"


def test_handoff_fixed_routes_and_final_state_agree():
    reference = _measured("ctrl8-ref")
    for variant in ("publish", "place", "hints", "team"):
        candidate = _measured(f"ctrl8-{variant}")
        assert len(reference) == len(candidate) == 2
        for a, b in zip(reference, candidate, strict=True):
            for key in ("input_sha256", "output_sha256", "expert_requests", "expert_hits"):
                assert a[key] == b[key]
    for case in ("code", "zh", "draft"):
        name = f"state-handoff-{case}-ref-handoff-{case}-new.json"
        result = json.loads((DATA / name).read_text("utf-8"))
        assert result["verdict"] == "pass"
        by_name = {c["name"]: c["status"] for c in result["categories"]}
        assert by_name["state_raw"] == "equal"
        if case != "draft":
            assert by_name["router"] == by_name["qsa"] == "equal"
            assert result["candidate"]["events"] == {"router": 640, "qsa": 160}


def _full_forward(name, kv, rate):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as file:
        config, *progress, result = map(json.loads, file)
    assert config["plan"]["kv"] == kv and config["plan"]["prefix_mib"] == 0
    assert config["plan"]["context"] == result["capacity"] == 1048576
    assert result["phase"] == "full_forward" and result["max_plus_one_rejected"]
    assert result["input_sha256"] == config["input_sha256"]
    assert result["prompt_tokens"] == result["read"] == result["capacity"]
    assert result["reused"] == result["output_tokens"] == result["decode_ms"] == 0
    assert round(result["cold_input_tps"], 2) == rate
    assert result["cold_input_tps"] == 1000 * result["read"] / result["prefill_ms"]
    assert 0 < result["prefill_ms"] <= result["wall_s"] * 1000 + 5
    positions = [r["processed"] for r in progress]
    assert positions == sorted(set(positions)) and positions[-1] == result["capacity"]
    assert all(r["phase"] == "progress" and r["total"] == result["capacity"] for r in progress)
    return config, progress, result


def test_full_context_is_new_input_and_has_no_decode_rate():
    _full_forward("full-1m-q8-v8b.jsonl.gz", "q8_0", 651.63)


def test_fp16_full_forward_has_all_positions_and_counts_both_archive_paths():
    name = "full-1m-fp16-15b.jsonl.gz"
    config, progress, result = _full_forward(name, "fp16", 439.73)
    assert (
        config["binary"]
        == json.loads((DATA / "coverage-15b.json").read_bytes())["native_exe_sha256"]
    )
    plan = config["plan"]
    assert plan["resident"] == 128 and plan["concurrency"] == 1 and plan["chunked_kv"]
    assert (plan["kv_warm_mib"], plan["kv_prefill_mib"], plan["kv_reuse_mib"]) == (3520, 3456, 64)
    assert len(progress) == 64 and round(result["wall_s"], 2) == 2384.74
    assert min(r["sample"]["ram_available"] for r in progress) == 396
    assert max(r["sample"]["vram_used"] for r in progress) == 7527
    assert max(r["sample"]["temp_c"] for r in progress) == 55.18
    record = json.loads((DATA / "full-1m-fp16-15b-traffic.json").read_bytes())
    assert record["file"] == name
    assert (
        record["report_sha256"]
        == hashlib.sha256(gzip.decompress((DATA / name).read_bytes())).hexdigest()
    )
    traffic = kv_traffic(record["counter_lines"])
    assert traffic == record["summary"]
    (layers,) = traffic["kv_layers"]
    (blocks,) = traffic["kv_cold"]
    assert layers["ready"] == layers["issued"] == 486
    assert layers["requested"] == 540 and layers["bytes"] == 507343011840
    assert blocks["io_bytes"] == 7102464 and blocks["block_bytes"] == 8192
    assert layers["bytes"] + blocks["io_bytes"] == 507350114304


def test_ten_independent_code_runs_are_measured_against_both_thresholds():
    benchmark = DATA / "strict12-code.jsonl.gz"
    options = AcceptanceOptions(
        min_cold_input_tokens=16384,
        target_input_length=16384,
        min_output_tokens=1024,
        min_warmup=3,
        min_repeats=10,
        require_warmup=True,
        strict_cold_plan=True,
        min_prefill_tps=3000,
        min_decode_tps=150,
    )
    result = evaluate_cohort([benchmark], JsonlReportReader(), options)
    report = result.report.to_dict()
    assert report["accounting"]["warmup_rows"] == 3
    assert report["routing"]["measured_windows"]["complete"] == 10
    assert len({row.input_sha256 for row in result.valid_cold_rows}) == 10
    assert report["replay"]["runs"] == report["concurrent"]["runs"] == 0
    assert report["cold_prefix"]["overall"]["prefill_tps"]["repeat_mean"] == 3200.2967
    assert report["single_decode"]["overall"]["decode_tps"]["repeat_mean"] == 121.2096
    assert report["peak"]["single_decode_tps"]["value"] == 137.1808
    assert report["verdict"] == "fail"
    assert [x["code"] for x in report["rejections"]] == ["threshold_not_met"]


def test_cold_runahead_excludes_warmup_and_preserves_failed_quality_cases():
    answers = _measured("natural12-ref")
    for case in ("ref", "next", "ring", "nopin", "ring-pin"):
        name = f"natural12-{case}"
        with gzip.open(DATA / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
            summary = json.load(handle)["ability_summary"]
        assert summary["tasks_total"] == 4
        assert summary["tasks_failed"] == int(case in ("ring", "ring-pin"))
        for reference, actual in zip(answers, _measured(name), strict=True):
            assert actual["input_sha256"] == reference["input_sha256"]
            assert actual["reused"] == 0 and actual["read"] == actual["input"]
            assert actual["finish"] == "stop"
    result = evaluate_cohort(
        [DATA / "natural12-next.jsonl.gz"],
        JsonlReportReader(),
        AcceptanceOptions(min_repeats=1, min_warmup=1, require_warmup=True, strict_cold_plan=True),
    )
    windows = result.report.to_dict()["routing"]["measured_windows"]
    assert windows["measured"] == windows["complete"] == 4
    counts = windows["cold_prefetch"]
    assert counts["issued"] == counts["matched"] + counts["wasted"] == 26535
    assert counts["matched"] == 12551 and counts["breaker_trips"] == 38


def test_same_precision_captures_are_bound_to_activation_evidence():
    coverage = json.loads((DATA / "coverage-12.json").read_text("utf-8"))
    for key, item in coverage.items():
        if not key.startswith(("effect12-", "spec12-")):
            continue
        pair = json.loads((DATA / item["pair"]).read_text("utf-8"))
        assert pair["verdict"] == "pass"
        assert pair["workload"]["candidate"]["binary"] == item["captured_binary"]
        assert pair["workload"]["candidate"]["input"] == 16384
        if key.startswith("effect12-"):
            assert pair["reference"]["events"] == {"router": 640, "qsa": 160}
        else:
            assert pair["candidate"]["events_enabled"] is False
        if "branch" in key:
            assert "branched=0" in item["counters"][0]
    assert "fused=480 fallback=0" in coverage["effect12-gdn-prefill"]["counters"][0]
    assert "chunks=370" in coverage["effect12-aggregate-ring"]["counters"][0]
    assert "issued=9338 hit=5826" in coverage["spec12-cold-runahead"]["counters"][0]


def test_profiled_phases_refer_to_the_observed_request_only():
    (row,) = _measured("profile12-code")
    for phase, key, expected in (
        ("decode", "committed_tokens", row["output_tokens"]),
        ("prefill", "new_input_tokens", row["read"]),
    ):
        data = json.loads((DATA / f"profile12-code-{phase}.json").read_text("utf-8"))
        assert data["diagnostic_only"] and data["phase"] == phase
        assert data["requests"] == data["warmups"] == 1 and data[key] == expected
        assert data["elapsed_ms"] >= data["kernel_union_ms"] > 0
        assert abs(data["elapsed_ms"] - data["kernel_union_ms"] - data["no_kernel_ms"]) < 1e-6


def test_full_window_retrieval_accounts_for_the_reserved_generation_space():
    source = DATA / "recall-obj-1m-v12.jsonl.gz"
    with gzip.open(source, "rt", encoding="utf-8") as file:
        cfg, ready, *records = map(json.loads, file)
    assert cfg["plan"]["kv"] == "q8_0" and cfg["plan"]["resident"] == 128
    assert ready["slots"] == 1 and ready["capacity"] == 1048576
    progress = [r for r in records if r["phase"] == "progress"]
    (row,) = [r for r in records if r["phase"] == "measured"]
    assert len(progress) == 63
    assert all(p["total"] == row["input"] for p in progress)
    assert all(a["processed"] < b["processed"] for a, b in pairwise(progress))
    assert row["case"] == "recall-object" and row["grammar_id"]
    assert row["input"] + row["limit"] == ready["capacity"]
    assert row["input"] == row["read"] == row["prompt_tokens"] == 1048448
    assert row["finish"] == "stop" and row["output_tokens"] == 35 and not row["reused"]
    assert row["recall"] == {"exact_object": True, "at_5_50_95": [True] * 3}
    quality = evaluate_cohort(
        [source],
        JsonlReportReader(),
        AcceptanceOptions(
            min_repeats=1,
            min_warmup=0,
            min_output_tokens=2,
            allow_eos_mix=True,
            strict_cold_plan=True,
        ),
    )
    assert quality.report.verdict == "pass"
    assert not quality.report.to_dict()["gates"]["configured"]


def test_diagnostic_toggle_preserves_inputs_but_does_not_certify_greedy_parity():
    def load(name):
        with gzip.open(DATA / f"{name}.jsonl.gz", "rt", encoding="utf-8") as file:
            config, *records = map(json.loads, file)
        tokens = [
            record["token_ids"]
            for record in records
            if record["phase"] == "tokens" and record["stage"] == "measured"
        ]
        return config, tokens

    traced, a = load("strict12-code")
    clean, b = load("strict12-clean")
    assert traced["plan"]["diagnostic"] and not clean["plan"]["diagnostic"]
    assert traced["binary"] == clean["binary"]
    assert traced["plan"] == {**clean["plan"], "diagnostic": True}
    assert clean["environment"]["gpu_tgp_source"] == "nvidia-smi.enforced.power.limit@preload"
    assert len(a) == len(b) == 10
    for left, right in zip(_measured("strict12-code"), _measured("strict12-clean"), strict=True):
        assert left["input_sha256"] == right["input_sha256"]
        assert not left["reused"] and not right["reused"]
    offsets = [
        next((i for i, pair in enumerate(zip(x, y, strict=True), 1) if pair[0] != pair[1]), None)
        for x, y in zip(a, b, strict=True)
    ]
    assert offsets == [12, 2, 12, 40, 18, 131, 1, 2, 1, 17]


def test_fixed_execution_pairs_only_change_diagnostics_on_the_recorded_input():
    row = next(r for r in _measured("strict12-clean") if r["index"] == 10)
    for name, limit in [
        ("stable12-fixed-stable12-fixed-log", 1),
        ("stable12-step-off-stable12-step-on", 192),
        ("syncret12-a-syncret12-b", 1),
    ]:
        pair = json.loads((DATA / f"state-{name}.json").read_text("utf-8"))
        work = pair["workload"]
        assert work["reference"] == work["candidate"]
        assert work["candidate"]["input_sha256"] == row["input_sha256"]
        assert work["candidate"]["tokens"] == work["candidate"]["limit"] == limit
        expected = {} if name.startswith("syncret") else {"diagnostic": [False, True]}
        assert work["plan_changes"] == expected
        assert pair["verdict"] == "pass" and pair["candidate"]["events_enabled"] is False
        assert pair["candidate"]["position"] == row["input"] + limit - 1
        assert {s["name"] for s in pair["categories"] if s["status"] == "equal"} == {
            "gdn",
            "conv",
            "kv",
            "state_raw",
            "qsa_index_tail",
            "ple",
        }


def test_independent_fp16_repeats_preserve_the_original_disagreement():
    first = json.loads((DATA / "state-f16scan11-a-f16scan11-b.json").read_text("utf-8"))
    series = json.loads((DATA / "state-series-f16repeat12.json").read_text("utf-8"))
    assert first["verdict"] == "fail" and first["first_mismatch"]
    assert series["reference"] == first["workload"]["reference"]
    assert series["reference"]["binary"] != series["binary"]
    assert series["plan_changes"]["kv_warm_mib"] == [4096, 192]
    assert {"router", "qsa", "state_raw"} <= set(series["required"])
    assert len(series["trials"]) == series["matches"] == 8
    for trial in series["trials"]:
        assert trial["verdict"] == "pass"
        assert trial["output_sha256"] == series["reference"]["output_sha256"]
        assert trial["state"] == series["reference_state"]


def test_device_timings_remain_separate_from_model_throughput():
    suite = json.loads((DATA / "device-13a.json").read_text("utf-8"))
    assert suite["is_model_tps"] is False and suite["sm"] == 89
    assert len(set(suite["passed"])) == len(suite["passed"]) == 18
    assert {"expert_return", "gather_check", "short_rows_check_1", "gdn_striped_check"} <= set(
        suite["passed"]
    )
    assert suite["gather_parity_cases"] == 9
    assert len(suite["ready_ack"]) == 6 and len(suite["gather"]) == 10
    assert len(suite["short_rows"]) == 15 and len(suite["striped_gdn"]) == 3
    assert all(0 < t["short_us"] < t["base_us"] for t in suite["short_rows"])
    assert {t["alignment_offset"] for t in suite["short_rows_guard_offsets"]} == {0, 1, 2}


def test_nonlinear_verification_reached_real_alternatives_without_passing_parity():
    table = json.loads((DATA / "coverage-13a.json").read_text("utf-8"))
    assert len(table) == 12
    expected = {"spec13-branch-probe": 41, "spec13-branch-stress": 86, "spec13-branch-tuned": 41}
    for name, row in table.items():
        capture = json.loads((DATA / row["pair"]).read_text("utf-8"))
        work = capture["workload"]
        assert row["captured_binary"] == work["candidate"]["binary"] == work["reference"]["binary"]
        assert work["reference"]["input_sha256"] == work["candidate"]["input_sha256"]
        if name == "spec13-branch-tuned":
            assert set(work["plan_changes"]) == {"experiments", "fixed_costs"}
            assert work["plan_changes"]["fixed_costs"] == [True, False]
        else:
            assert set(work["plan_changes"]) == {"experiments"}
        if name in expected:
            assert capture["verdict"] == "fail"
            delta = capture["first_mismatch"]
            assert delta["first_different_output_token_1based"] == expected[name]
        else:
            assert capture["verdict"] == "pass" and work["reference"] == work["candidate"]
            assert all(r["status"] == "equal" for r in capture["categories"])
        if name.startswith("effect13-"):
            assert capture["candidate"]["events"] == {"router": 640, "qsa": 160}
        else:
            assert work["reference"]["tokens"] == 192 and not capture["candidate"]["events_enabled"]
    probe = table["spec13-branch-probe"]["counters"][0]
    assert "rounds=72 branched=72" in probe and "alt_hits=10 alt_tok=12" in probe
    assert "fused=480 fallback=0" in table["effect13-striped"]["counters"][0]
    assert "fast=926" in table["effect13-gather"]["counters"][0]
    assert "sort=926" in table["effect13-gather-order"]["counters"][0]
    assert "issued=9749 hit=6424" in table["spec13-cold-both"]["counters"][0]


def test_short_requests_separate_shutdown_success_from_model_repeatability():
    def report(name):
        return json.loads((DATA / (name + ".json")).read_text("utf-8"))

    one = report("state-series-join13-b")
    many = report("state-series-join13-many")
    assert one["matches"] == len(one["trials"]) == 4
    assert many["matches"] == 0 and len(many["trials"]) == 2
    assert one["reference"]["tokens"] == 1 and many["reference"]["tokens"] == 16
    for trial in many["trials"]:
        assert trial["output_sha256"] == many["reference"]["output_sha256"]
        assert trial["state"]["state_raw"] != many["reference_state"]["state_raw"]
        delta = report(f"delta-join13-many-{trial['trial']:03}")
        assert delta["first_mismatch"]["layer_key"] == "L16P0"
        assert delta["first_mismatch"]["first_section_error"]["candidate_nonfinite"] == 0

    pair = report("state-join13-a-sync13-first")
    assert pair["workload"]["reference"] == pair["workload"]["candidate"] == one["reference"]
    assert pair["verdict"] == "fail" and pair["first_mismatch"]["layer_key"] == "L25P0"
    kv = next(s for s in pair["categories"] if s["name"] == "kv")["first_mismatch"]
    assert kv["storage_location"]["position"] == 16383
    assert kv["storage_location"]["layer"] == 27
    assert kv["first_row_error"]["max_absolute"] == 0.05859375
    assert kv["first_row_error"]["changed_finite_pairs"] == 504
    longer = report("delta-join13-sync16")
    assert longer["workload"]["reference"] == many["reference"]
    assert longer["workload"]["plan_changes"] == pair["workload"]["plan_changes"]
    assert longer["first_mismatch"]["first_different_output_token_1based"] == 12
    assert report("state-sync13-return-sync13-both")["verdict"] == "pass"
    for name in ("retry", "twice"):
        sync = report("state-series-sync13-" + name)
        assert sync["matches"] == len(sync["trials"]) == 2
        assert sync["reference"] == longer["workload"]["candidate"]
        assert sync["binary"] == one["binary"] == many["binary"]


def test_cold_expert_profile_accounts_for_both_calls_and_separates_warmup():
    profile = json.loads((DATA / "bell-profile-13.json").read_text("utf-8"))
    assert profile["diagnostic_only"] and profile["cpu_gpu_overlap"]
    assert profile["scope"] == "process_including_warmup"
    assert profile["gpu_return_calls"] == profile["cpu_dispatch_calls"] == 7837
    assert sum(i["wait_ns"] for i in profile["gpu_by_rows"]) == 2003690496
    assert sum(i["merge_ns"] for i in profile["gpu_by_rows"]) == 87568384
    assert sum(i["weight_bytes"] for i in profile["cpu_by_rows"]) == 185926500352
    baseline = None
    for arm in (
        "bench",
        "bell-profile",
        "bell-fan",
        "bell-staged",
        "cold-wave",
        "short-rows",
        "cold-runahead",
    ):
        path = DATA / f"ctrl13-{arm}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as file:
            config, *rows = map(json.loads, file)
        plan = config["plan"]
        assert plan["expert_swaps"] == 0 and plan["resident"] == 1024 and plan["fixed_costs"]
        assert config["instrumentation"] == ("bell-profile" if arm == "bell-profile" else None)
        calls = [r for r in rows if r["phase"] in ("warmup", "measured")]
        assert [r["phase"] for r in calls] == ["warmup", "measured"]
        assert all(r["read"] == 16384 and r["output_tokens"] == 256 for r in calls)
        identity = [(r["input_sha256"], r["output_sha256"]) for r in calls]
        baseline = baseline or identity
        assert identity == baseline


def test_residency_publication_is_independent_of_diagnostic_timing():
    from verification.experts.residency.epoch.trace import compare_traces

    data = json.loads((DATA / "coverage-13e.json").read_text("utf-8"))
    assert len(set(data["passed"])) == len(data["passed"]) == 19
    a, b = (data["identity"][f"epoch13-{suffix}"]["trace"] for suffix in ("base", "log"))
    comparison = compare_traces(a, b)
    assert comparison == json.loads((DATA / "residency-epoch13-log.json").read_text("utf-8"))
    assert comparison["matching_initial_steps"] == 76 and comparison["first_mismatch"] is None
    assert any("entries=598 batches=10" in row for row in a)
    for variant in ("log", "pure"):
        report = json.loads(
            (DATA / f"state-epoch13-base-epoch13-{variant}.json").read_text("utf-8")
        )
        assert report["verdict"] == "pass"
        work = report["workload"]
        assert work["reference"] == work["candidate"]
        assert work["reference"]["binary"] == data["probe_exe_sha256"]
        assert work["candidate"]["tokens"] == 192
        assert all(q["status"] == "equal" for q in report["categories"])


def test_residual_chain_separates_storage_pressure_from_arithmetic():
    data = json.loads((DATA / "coverage-13e.json").read_text("utf-8"))
    captures = data["captures"]
    assert len(captures) == 16
    failures = {"guard13-room", "guard13-slim", "target13-linear"}
    assert {k for k, v in captures.items() if v["result"] == "fail"} == failures
    for name, info in captures.items():
        assert info["file"].endswith(f"-{name}.json")
        result = json.loads((DATA / info["file"]).read_text("utf-8"))
        assert info["result"] == result["verdict"]
        assert result["workload"]["candidate"]["binary"] == data["probe_exe_sha256"]
        if name in failures:
            assert result["first_mismatch"]["first_different_output_token_1based"] == 2
            assert "frozen_prefill declined=" in info["counters"][0]
        elif name.startswith("res13-"):
            assert result["candidate"]["events"] == {"router": 640, "qsa": 160}
            assert all(q["status"] == "equal" for q in result["categories"])
    counters = " ".join(captures["guard13-compact"]["counters"])
    for proof in ("fast=926", "completed=3036", "quant=1248 up=1280 mean=1280", "fused=480"):
        assert proof in counters
    assert "available=0" in captures["guard13-static-log"]["counters"][0]


def test_real_weight_cpu_reports_are_microbenchmarks_only():
    count = 0
    for suite in ("screen", "group", "kernel", "chunk", "threads"):
        result = json.loads((DATA / f"rw13-{suite}.json").read_text("utf-8"))
        assert result["is_model_tps_estimate"] is False
        assert result["all_arms_bitwise_equal"] and result["parity_mismatch_count"] == 0
        assert sum(r["cases"] for r in result["by_regime_rows"]) == 48
        count += len(result["arms"])
    assert count == 37


def test_fixed_cost_short_experiments_reproduce_both_requests_except_schedule_changes():
    report = json.loads((DATA / "compare-fixed13-combined.json").read_text("utf-8"))
    assert report["verdict"] == "pass"
    assert report["determinism"]["matched_pairs"] == report["determinism"]["checked_pairs"] == 2
    reference = _measured("fixed13-origin")
    assert len(reference) == 2
    for arm in (
        "logless",
        "combined",
        "workers",
        "tail",
        "nopin-tail",
        "prefetch",
        "again",
        "twice",
        "sync",
    ):
        for a, b in zip(reference, _measured(f"fixed13-{arm}"), strict=True):
            assert a["input_sha256"] == b["input_sha256"]
            assert b["read"] == b["prompt_tokens"] == 16384
            assert b["reused"] == 0 and b["output_tokens"] == 512
            assert (a["output_sha256"] == b["output_sha256"]) == (arm not in ("twice", "sync"))


def test_native_fp16_archive_recall_reports_ready_work_as_a_fraction_of_demand():
    suite = json.loads((DATA / "coverage-13e.json").read_text("utf-8"))
    for size in (64, 128, 256):
        name = f"tier13-recall-{size}k"
        with gzip.open(DATA / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            config = json.loads(f.readline())
        assert config["binary"] == suite["production_exe_sha256"]
        plan = config["plan"]
        assert plan["kv"] == "fp16" and plan["context"] == size * 1024
        assert plan["kv_read_rows"] == size * 128 and plan["kv_warm_mib"] == size * 6
        (row,) = _measured(name)
        assert row["reused"] == 0 and row["read"] == plan["context"] - 128
        assert row["recall"] == {"exact_object": True, "at_5_50_95": [True, True, True]}
        assert row["output_tokens"] == 35
        data = json.loads((DATA / f"traffic-{name}.json").read_text("utf-8"))
        (layers,) = data["kv_layers"]
        (cold,) = data["kv_cold"]
        assert 0 < layers["ready"] <= layers["issued"] <= layers["requested"]
        assert 0 < cold["ready"] <= cold["used"] <= cold["hints"] < cold["demanded"]
        assert cold["ready_fraction_of_all_demand"] == cold["ready"] / cold["demanded"]
        assert cold["ready_fraction_of_hints"] == cold["ready"] / cold["hints"]
        assert cold["peak_live"] == (1 + plan["kv_warm_mib"] // 176) * (176 << 20)


def test_alternate_branches_remain_separate_from_bit_equal_storage_changes():
    manifest = json.loads((DATA / "coverage-14a.json").read_text("utf-8"))
    assert manifest["device_original"]["failed"] == ["router_lens_cuda_check"]
    for suite, count in (("host", 41), ("device", 20)):
        assert len(set(manifest[suite]["passed"])) == count
        assert not manifest[suite]["failed"]
    assert "router_lens_native" in manifest["host"]["passed"]
    assert "router_lens_cuda_check" in manifest["device"]["passed"]
    first = {"v14-br-stress": 142, "v14-br-probe": 41, "v14-br-width": 41}
    assert len(manifest["captures"]) == 11
    for name, spec in manifest["captures"].items():
        pair = json.loads((DATA / spec["file"]).read_text("utf-8"))
        left, right = (pair["workload"][k] for k in ("reference", "candidate"))
        assert left["weights_sha256"] == right["weights_sha256"]
        assert left["input_sha256"] == right["input_sha256"]
        assert right["input"] == 16384 and right["tokens"] == 192
        assert right["binary"] == manifest["probe_exe_sha256"]
        assert pair["verdict"] == spec["verdict"]
        if name in first:
            assert pair["verdict"] == "fail"
            assert pair["first_mismatch"]["first_different_output_token_1based"] == first[name]
        else:
            assert pair["verdict"] == "pass"
            assert left["output_sha256"] == right["output_sha256"]
            assert all(x["status"] == "equal" for x in pair["categories"])
    for name, slots in (("v14-spill", 15), ("v14-deep", 7), ("v14-all", 7)):
        rows = manifest["captures"][name]["telemetry"]
        assert any(
            f"residual_window packs=16 slots={slots} " in r and "pinned=1" in r for r in rows
        )
    for name in ("v14-all", "v14-lens-cpu"):
        log = " ".join(manifest["captures"][name]["telemetry"])
        assert "issued=10946 route_match=7772 route_miss=3174 pending=0" in log
        assert "isa=avx-vnni layers=40" in log
    assert "issued=0 " in " ".join(manifest["captures"]["v14-lens-diag"]["telemetry"])


def test_preceding_engine_and_reference_disagreements_remain_visible():
    for label, matches in (
        ("f16", 417),
        ("heretic", 412),
        ("h16", 412),
        ("official", 415),
        ("o16", 414),
    ):
        doc = json.loads((DATA / f"quality-13-{label}.json").read_text("utf-8"))
        assert (
            doc["suite"]["expected_positions"] == 425
            and doc["suite"]["missing_positions_count"] == 0
        )
        (pair,) = doc["comparisons"]
        assert doc["verdict"] == pair["verdict"] == "fail"
        assert pair["candidate"] == "ud13_f16"
        assert pair["top1_agreement"]["matches"] == matches
        assert pair["top1_agreement"]["total"] == 425
        assert pair["kl"]["mean"] > 0


def test_fixed_placement_reference_runs_repeat_without_hiding_weight_drift():
    manifest = json.loads((DATA / "coverage-14a.json").read_text("utf-8"))
    for tag, matches in (
        ("repeat", 425),
        ("heretic", 415),
        ("official", 417),
        ("h16", 417),
        ("o16", 414),
    ):
        doc = json.loads((DATA / f"quality-14-{tag}.json").read_text("utf-8"))
        (pair,) = doc["comparisons"]
        assert pair["measured_positions"] == 425
        assert pair["top1_agreement"]["matches"] == matches
        for name, info in doc["provenance"].items():
            if name.startswith("ud14_static_"):
                assert info["executable_sha256"] == manifest["logits_exe_sha256"]
                flags = info["runtime_flags"]
                assert (
                    flags["resident"] == 1024
                    and flags["threads"] == 16
                    and flags["chunk_size"] == 128
                )
                assert flags["tail_skip"] == 0 and flags["STRATA_FREEZE_EXPERTS"] == "1"
        if tag == "repeat":
            assert doc["verdict"] == "pass"
            assert pair["max_abs_logit_diff"] == pair["kl"]["mean"] == 0
        else:
            assert doc["verdict"] == "fail" and pair["kl"]["mean"] > 0


def test_ten_cold_pairs_reproduce_all_token_ids_while_decode_remains_below_goal():
    manifest = json.loads((DATA / "coverage-14a.json").read_text("utf-8"))
    match = json.loads((DATA / "compare-strict14.json").read_text("utf-8"))
    assert match["determinism"]["matched_pairs"] == match["determinism"]["checked_pairs"] == 10
    saved = []
    for mode in ("before", "fixed"):
        with gzip.open(DATA / f"strict14-{mode}.jsonl.gz", "rt", encoding="utf-8") as f:
            records = list(map(json.loads, f))
        cfg = records[0]
        assert cfg["binary"] == manifest["native_exe_sha256"] and cfg["instrumentation"] is None
        assert not cfg["plan"]["diagnostic"] and cfg["plan"]["concurrency"] == 1
        assert cfg["plan"]["fixed_costs"] and "residency-epoch" in cfg["plan"]["experiments"]
        assert sum(r["phase"] == "warmup" for r in records) == 3
        outputs = [r for r in records if r["phase"] == "tokens" and r["stage"] == "measured"]
        rows = [r for r in records if r["phase"] == "measured"]
        assert len(rows) == len(outputs) == 10
        for row, ids in zip(rows, outputs, strict=True):
            assert (
                row["index"] == ids["index"]
                and len(ids["token_ids"]) == row["output_tokens"] == 1024
            )
            assert row["read"] == row["prompt_tokens"] == 16384 and row["reused"] == 0
            assert row["prefill_tps"] >= 3000 and row["decode_tps"] < 150
        saved.append(outputs)
        decision = json.loads((DATA / f"eval-strict14-{mode}.json").read_text("utf-8"))
        assert decision["verdict"] == "fail"
        assert [r["code"] for r in decision["rejections"]] == ["threshold_not_met"]
    assert saved[0] == saved[1]


def test_long_fp16_recall_keeps_the_verified_plan_and_cold_demand_denominators():
    run = "tier14-recall-1m"
    plan = json.loads((DATA.parents[1] / "workloads/rtx4070-1m-fp16.json").read_text("utf-8"))
    with gzip.open(DATA / f"{run}.jsonl.gz", "rt", encoding="utf-8") as source:
        config = json.loads(source.readline())
    assert config["plan"] == plan
    assert (
        config["binary"]
        == json.loads((DATA / "coverage-14a.json").read_text("utf-8"))["native_exe_sha256"]
    )
    assert plan["kv"] == "fp16" and plan["kv_read_rows"] == 32768 and plan["prefix_mib"] == 0
    (current,) = _measured(run)
    (other,) = _measured("recall-obj-1m-v12")
    for field in ("input_sha256", "output_sha256", "grammar_id", "seed", "index"):
        assert current[field] == other[field]
    assert current["read"] == current["input"] == 1048448 and current["reused"] == 0
    assert current["input"] + current["limit"] == plan["context"] == 1048576
    assert current["output_tokens"] == 35 and current["finish"] == "stop"
    assert current["recall"] == {"exact_object": True, "at_5_50_95": [True] * 3}
    info = json.loads((DATA / f"traffic-{run}.json").read_text("utf-8"))
    (cold,) = info["kv_cold"]
    (layers,) = info["kv_layers"]
    assert (
        layers["ready_fraction_of_requests"] == 648 / 960
        and layers["ready_fraction_of_hints"] == 648 / 720
    )
    assert cold["ready_fraction_of_all_demand"] == 3184 / 43242
    assert cold["ready_fraction_of_non_reused_demand"] == 3184 / (43242 - 4829)
    assert cold["ready_fraction_of_hints"] == 3184 / 3349
    assert cold["peak_live"] == (plan["kv_warm_mib"] + 176) * (1 << 20)
    ram = json.loads((DATA / f"ram-{run}.json").read_text("utf-8"))
    assert len(ram["before_mib"]) == len(ram["after_mib"]) == len(ram["floor_mib"]) == 115
    assert min(ram["before_mib"]) == 653 and min(ram["after_mib"]) == 7424
