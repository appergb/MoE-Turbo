"""Bind the CPU, GPU and scheduling observations to their original comparison scope."""

import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from inference.placement.features import diagnostic_experiment
from inference.speculation.divergence import compare_captures
from verification.workloads.run import summarize, token_digest

DATA = Path(__file__).parent / "rtx4070-laptop"
FINAL = {"gdn", "conv", "kv", "ple", "qsa_index_tail", "state_raw"}


def test_residency_changes_with_a_measured_mismatch_cannot_clear_the_gate():
    for mode in ("reclaim-select", "reclaim-workspace", "reclaim-full"):
        assert diagnostic_experiment([mode]) == mode


def _read(name):
    return json.loads((DATA / name).read_bytes())


def _state(proof, label):
    item = proof["state_experiments"][label]
    raw = (DATA / item["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item["comparison_sha256"]
    report = json.loads(raw)
    assert report["candidate"]["path"].replace("\\", "/").split("/")[-1] == label
    assert report["verdict"] == item["verdict"]
    assert report["workload"]["candidate"]["binary"] == proof["probe_exe_sha256"]
    return report


def _counters(proof, label, name):
    group = "speed_experiments" if label in proof["speed_experiments"] else "state_experiments"
    (line,) = [
        raw for raw in proof[group][label]["counter_lines"] if raw.startswith(f"moe-turbo: {name} ")
    ]
    return {k: v for k, v in (part.split("=", 1) for part in line.split() if "=" in part)}


@pytest.mark.parametrize("version", ["15a", "15b"])
def test_two_quantized_engines_are_equal_at_the_recorded_positions(version):
    proof = _read(f"coverage-{version}.json")
    quality = _read(f"quality-{version}-engine.json")
    (pair,) = quality["comparisons"]
    assert pair["reference"] == "ud14_static_a" and pair["candidate"] == f"ud{version}_static"
    a, b = (quality["provenance"][pair[side]] for side in ("reference", "candidate"))
    assert a["weights_sha256"] == b["weights_sha256"]
    assert a["executable_sha256"] != b["executable_sha256"] == proof["logits_exe_sha256"]
    assert [task["measured_positions"] for task in pair["by_task"]] == [88, 118, 110, 109]
    assert all(task["coverage"]["complete"] for task in pair["by_task"])
    assert pair["measured_positions"] == pair["top1_agreement"]["matches"] == 425
    assert pair["max_abs_logit_diff"] == pair["kl"]["max"] == pair["rmse"]["global_rms"] == 0
    assert pair["next_token_nll"]["max_abs_delta_nll"] == 0


def test_measured_dispatch_matches_the_reference_output_and_the_six_final_states():
    proof = _read("coverage-15a.json")
    anchor = _state(proof, "v15-linear")
    assert anchor["verdict"] == "pass" and not anchor["workload"]["plan_changes"]
    assert (
        anchor["workload"]["reference"]["binary"] == _read("coverage-14d.json")["probe_exe_sha256"]
    )
    for mode, (counter, required) in {
        "balance-all": ("cold_balance", {"mode": "fused", "fused_calls": "392996"}),
        "balance-probe": ("cold_balance", {"mode": "observe", "would_fuse_calls": "392996"}),
        "cold-drain": ("cold_drain", {"fine": "8", "active_calls": "3036"}),
        "drain-fine": ("cold_drain", {"fine": "4", "active_calls": "3036"}),
        "early-all-defer": ("early_dispatch", {"mode": "all_defer_shgate", "return_hits": "400"}),
        "early-bell-defer": (
            "early_dispatch",
            {"mode": "bell_defer_shgate", "shgate_defer": "360"},
        ),
        "early-bell": ("early_dispatch", {"mode": "bell", "dev_rings": "2999"}),
        "projection-ctas-4": ("verify_q8", {"grid": "4", "device_execs": "2963"}),
        "projection-ctas-8": ("verify_q8", {"grid": "8", "device_execs": "2963"}),
    }.items():
        label = f"v15-{mode}"
        report = _state(proof, label)
        counts = _counters(proof, label, counter)
        assert required.items() <= counts.items()
        if counter == "cold_drain":
            for phase in ("gu", "down"):
                assert int(counts[phase + "_done"]) == int(counts[phase + "_units"]) > 0
        assert report["reference"] == anchor["candidate"]
        assert report["verdict"] == "pass"
        changes = report["workload"]["plan_changes"]
        assert set(changes) == {"experiments"}
        base, trial = changes["experiments"]
        assert base == ["cold-q6", "parallel-bell"] and mode in set(trial).difference(base)
        run = report["workload"]["candidate"]
        assert run == report["workload"]["reference"] == anchor["workload"]["candidate"]
        assert run["binary"] == proof["probe_exe_sha256"]
        assert (run["input"], run["tokens"]) == (16384, 192)
        assert report["candidate"]["events"] == {"router": 0, "qsa": 0}
        assert {r["name"] for r in report["categories"] if r["status"] == "equal"} == FINAL


def test_failures_remain_visible_even_if_synthetic_transfer_passed():
    proof = _read("coverage-15a.json")
    assert len(proof["host"]["passed"]) == 55 and not proof["host"]["failed"]
    assert len(proof["gpu"]["passed"]) == 24
    assert proof["gpu"]["failed"] == ["active_rows_cuda_check"]
    failure = proof["gpu"]["activation_failure"]["lines"]
    assert failure[0] == "gate_q8_bytes equal (4608 elements)"
    assert failure[1].startswith("down unequal=4429/16384 ")
    assert failure[2].startswith("merge unequal=613/2048 ")
    stream = proof["state_experiments"]["v15-stream-experts"]
    assert "layers=40 chunks=120" in stream["counter_lines"][0]
    state = _state(proof, "v15-stream-experts")
    assert stream["verdict"] == state["verdict"] == "fail"
    assert state["first_mismatch"]["first_different_output_token_1based"] == 18
    assert {r["name"] for r in state["categories"] if r["status"] == "different"} == FINAL


def test_unpinned_aggregation_diverges_before_any_token_changes():
    proof = _read("coverage-15a.json")
    for label in ("ev15-grid8", "ev15-stream", "ev15-pin-stream"):
        state = _state(proof, label)
        for side in ("reference", "candidate"):
            assert state[side]["events"] == {"router": 640, "qsa": 160}
        assert state["workload"]["reference"] == state["workload"]["candidate"]
        assert state["workload"]["candidate"]["tokens"] == 16
        by_name = {c["name"]: c for c in state["categories"]}
        assert set(by_name) == FINAL | {"router", "qsa"}
        if label == "ev15-stream":
            assert state["verdict"] == "fail"
            assert by_name["router"]["first_mismatch"]["event_key"] == {
                "layer": 1,
                "position": 16383,
            }
            assert by_name["qsa"]["first_mismatch"]["event_key"] == {"layer": 3, "position": 16383}
        else:
            assert state["verdict"] == "pass"
            assert all(c["status"] == "equal" for c in by_name.values())
    assert _counters(proof, "ev15-grid8", "early_dispatch")["dev_rings"] == "0"
    assert _counters(proof, "v15-grid8-bell", "early_dispatch")["dev_rings"] == "2999"
    for label, executed in (("ev15-grid8", "618"), ("v15-grid8-bell", "2963")):
        state = _state(proof, label)
        assert state["verdict"] == "pass"
        control, trial = state["workload"]["plan_changes"]["experiments"]
        assert set(trial).difference(control) == {
            "early-bell",
            "early-trace",
            "projection-ctas-8",
            "verify-q8",
        }
        count = _counters(proof, label, "verify_q8")
        assert (count["grid"], count["device_ok"], count["device_execs"]) == ("8", "1", executed)


def test_three_trial_sweep_and_ten_formal_measurements_are_separate():
    proof = _read("coverage-15a.json")
    with gzip.open(DATA / "cold14d-formal.jsonl.gz", "rt", encoding="utf-8") as f:
        previous = list(map(json.loads, f))
    results = {}
    for name, item in proof["speed_experiments"].items():
        raw = gzip.decompress((DATA / (name + ".jsonl.gz")).read_bytes())
        assert hashlib.sha256(raw).hexdigest() == item["report_sha256"]
        cfg, *body = map(json.loads, raw.splitlines())
        assert cfg["binary"] == proof["native_exe_sha256"]
        for key in ("seed", "weights_sha256", "draft_sha256", "model"):
            assert cfg[key] == previous[0][key]
        if name == "cold15a-grid8":
            old = set(previous[0]["plan"]["experiments"])
            assert set(cfg["plan"]["experiments"]) == (
                old - {"bell-fan"} | {"verify-q8", "projection-ctas-8", "early-bell"}
            )
            projection = _counters(proof, name, "verify_q8")
            assert projection["grid"] == "8" and projection["device_execs"] == "145066"
            assert _counters(proof, name, "early_dispatch")["pre_bell_hits"] == "360"
        assert not cfg["plan"]["diagnostic"] and not cfg["instrumentation"]
        assert cfg["plan"]["concurrency"] == 1
        runs = [row for row in body if row["phase"] in ("measured", "warmup")]
        assert len(runs) == (13 if name == "cold15a-grid8" else 6)
        assert sum(row["phase"] == "warmup" for row in runs) == 3
        assert all(row["input"] == row["read"] == 16384 and not row["reused"] for row in runs)
        assert all(row["output_tokens"] == 1024 and row["finish"] == "length" for row in runs)
        tokens = [row for row in body if row["phase"] == "tokens"]
        assert len(tokens) == len(runs) and all(len(t["token_ids"]) == 1024 for t in tokens)
        results[name] = [
            (r["input_sha256"], r["seed"], ids) for r, ids in zip(runs, tokens, strict=True)
        ]
    full = results.pop("cold15a-grid8")
    assert [(sha, seed) for sha, seed, _ in full] == [
        (r["input_sha256"], r["seed"]) for r in previous if r["phase"] in ("warmup", "measured")
    ]
    assert [ids for _, _, ids in full] == [r for r in previous if r["phase"] == "tokens"]
    assert len(results) == 9 and all(run == full[:6] for run in results.values())
    assert _read("compare-grid15a.json")["determinism"]["matched_pairs"] == 10
    gate = _read("eval-cold15a-grid8.json")["gates"]["per_length"]["16384"]
    assert gate["prefill_pass"] and not gate["decode_pass"]
    assert (gate["prefill_balanced_mean"], gate["decode_balanced_mean"]) == (3464.1625, 123.3739)


def test_15b_state_reports_distinguish_fallback_from_successful_execution():
    proof = _read("coverage-15b.json")
    assert len(proof["gpu"]["passed"]) == 26 and not proof["gpu"]["failed"]
    assert len(proof["host"]["passed"]) == 59 and not proof["host"]["failed"]
    assert "active_rows_cuda_check" in proof["gpu"]["passed"]
    assert "cold_pairs_parity" in proof["host"]["passed"]
    assert proof["rollback"]["result"].startswith("12 passed")
    assert len(proof["state_experiments"]) == 23
    failures = {}
    for name in proof["state_experiments"]:
        state = _state(proof, name)
        sample = state["workload"]["candidate"]
        assert sample["input"] == 16384 and state["candidate"]["checkpoint_dtype"] == "f32"
        if state["verdict"] == "fail":
            failures[name] = state["first_mismatch"]["first_different_output_token_1based"]
            assert state["first_mismatch"]["field"] == "output_sha256"
            continue
        assert state["verdict"] == "pass" and state["first_mismatch"] is None
        categories = FINAL
        if name == "v15b-step1-pairs":
            categories = FINAL | {"router", "qsa"}
            assert state["candidate"]["events"] == {"router": 640, "qsa": 160}
            assert _counters(proof, name, "cold_pairs")["attempts"] == "0"
        else:
            assert state["candidate"]["events"] == {"router": 0, "qsa": 0}
        assert {c["name"] for c in state["categories"] if c["status"] == "equal"} == categories
        assert state["workload"]["reference"]["output_sha256"] == sample["output_sha256"]
    expected = {}
    for mode, first, resident in (("select", 2, 2013), ("workspace", 8, 2090), ("full", 8, 2090)):
        expected["ram15b-reclaim-" + mode] = first
        expected["ram15b-bound-" + mode] = 25
        assert proof["residency"]["ram15b-reclaim-" + mode]["initial_experts"] == resident
        bound = proof["residency"]["ram15b-bound-" + mode]
        assert (bound["pool_mib"], bound["initial_experts"]) == (4010, 2009)
    assert failures == expected
    baseline = proof["residency"]["ram15b-original"]
    assert (baseline["pool_mib"], baseline["initial_experts"]) == (4010, 2009)
    trace = proof["state_experiments"]
    fallback = trace["v15b-whole-fallback"]["counter_lines"]
    assert "bypass=" in fallback[0] and "wins=0 layers=0 chunks=0" in fallback[1]
    (active,) = trace["v15b-pinned-prefetch"]["counter_lines"]
    assert "wins=1 layers=40 chunks=304" in active and "exp=9216(pin=2057 bnc=7159)" in active
    pair = _counters(proof, "v15b-pairs", "cold_pairs")
    assert (pair["gu_calls"], pair["down_calls"]) == ("120544", "557056")
    for mode in ("active-rows", "active-rows-wide", "active-rows-static"):
        ctr = _counters(proof, "v15b-" + mode, "active_rows")
        assert ctr["dev_execs"] == "3040" and ctr["invalid"] == "0"
    for width in (32, 64, 128):
        counters = _counters(proof, f"v15b-step{width}", "verify_q8")
        assert counters["spacing"] == str(width) and counters["device_execs"] == "2963"


def test_15b_committed_and_proposed_rows_include_every_route():
    proof = _read("coverage-15b.json")
    captures = proof["branch_captures"]
    raw = {}
    for mode in ("lin", "tree", "pairs", "hot"):
        record = captures[mode]
        body = gzip.decompress((DATA / record["file"]).read_bytes())
        assert hashlib.sha256(body).hexdigest() == record["uncompressed_sha256"]
        rows = raw[mode] = list(map(json.loads, body.splitlines()))
        assert len({r["round"] for r in rows}) == 16
        assert len(rows) == (80 if mode == "tree" else 54)
        assert all(len(r["layers"]) == 40 for r in rows)
        for r in rows:
            assert [l["l"] for l in r["layers"]] == list(range(40))
            assert all(l["route"]["k"] == len(l["route"]["ids"]) == 8 for l in r["layers"])
        assert sum(r["committed"] for r in rows) == record["committed"]
        assert sum(r["committed"] and r["branched"] for r in rows) == record["branched_committed"]
        result = compare_captures(
            raw["lin"], rows, pos_min=16384, pos_max=16416, require_tree=mode == "tree"
        )
        assert asdict(result) == record["compare"]
        if mode == "tree":
            assert result.tree_branched_positions == 17 and result.prefix_mismatched_positions == 15
            assert (result.logical_pos, result.layer, result.kind) == (
                16384,
                3,
                "layer_out_numeric",
            )
            assert result.upstream_ffn_in_equal and not result.route_id_mismatches
        else:
            assert result.verdict == "PASS" and result.exact_positions == record["committed"] == 32
            assert rows == raw["lin"]
    pair = _counters(proof, "v15b-inspect-pairs", "cold_pairs")
    assert pair["gu_calls"] == "40246" and pair["down_calls"] == "187776"
    assert _counters(proof, "v15b-inspect-hot", "active_rows")["dev_execs"] == "1200"


def test_15b_equal_outputs_do_not_hide_logit_drift_or_missing_single_steps():
    evidence = _read("alignment-15b.json")
    assert set(evidence) == {
        "v15b-rc",
        "v15b-unative",
        "v15b-umma",
        "v15b-longu",
        "v15b-longm",
    }
    for name, case in evidence.items():
        captures = []
        for key in ("lin", "tree"):
            raw = gzip.decompress((DATA / case[key]["file"]).read_bytes())
            assert hashlib.sha256(raw).hexdigest() == case[key]["sha256"]
            captures.append(list(map(json.loads, raw.splitlines())))
        raw = (DATA / case["state"]["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == case["state"]["sha256"]
        state = json.loads(raw)
        work = state["workload"]
        assert work["reference"] == work["candidate"]
        assert work["candidate"]["binary"] == _read("coverage-15b.json")["probe_exe_sha256"]
        assert state["verdict"] == "pass"
        assert {c["name"] for c in state["categories"] if c["status"] == "equal"} == FINAL
        assert not state["candidate"]["events_enabled"]
        base, tree = map(set, work["plan_changes"]["experiments"])
        assert tree == base | {"branch-probe", "commit-all"}
        long_run = name.startswith("v15b-long")
        assert work["candidate"]["tokens"] == (192 if long_run else 64)
        assert case["checked_length"] == (192 if long_run else 32)
        length = case["checked_length"]
        result = compare_captures(
            *captures, require_tree=True, pos_min=16384, pos_max=16384 + length
        )
        assert asdict(result) == case["compare"]
        if name == "v15b-rc":
            assert {"align-rowdot", "diverge-conv"} <= base
            assert (result.verdict, result.kind) == ("DIVERGENCE", "logit_top1_bits")
            assert result.logical_pos == 16404 and result.exact_positions == 31
            assert result.linear_argmax == result.tree_argmax == 23
            assert result.linear_top1_logit_bits != result.tree_top1_logit_bits
        elif long_run:
            assert "align-uniform" in base
            assert result.verdict == "INCONCLUSIVE" and result.kind == "missing_row"
            assert result.logical_pos == 16453
            assert result.exact_positions == result.comparable_positions == 150
            assert (result.missing_linear_positions, result.missing_tree_positions) == (40, 35)
        else:
            assert "align-uniform" in base
            assert result.verdict == "PASS" and result.exact_positions == 32
            assert result.tree_branched_positions == 18


def test_15b_speed_trials_reproduce_all_warmup_and_measured_ids():
    proof = _read("coverage-15b.json")
    with gzip.open(DATA / "cold15a-grid8.jsonl.gz") as handle:
        original = list(map(json.loads, handle))
    runs = [r for r in original if r["phase"] in ("measured", "warmup")][:6]
    tokens = [r for r in original if r["phase"] == "tokens"][:6]
    assert len(proof["speed_experiments"]) == 9
    for name, trial in proof["speed_experiments"].items():
        raw = gzip.decompress((DATA / trial["file"]).read_bytes())
        assert hashlib.sha256(raw).hexdigest() == trial["report_sha256"]
        cfg, ready, *pairs, summary = map(json.loads, raw.splitlines())
        assert cfg["binary"] == proof["native_exe_sha256"] and ready["slots"] == 1
        assert not cfg["plan"]["diagnostic"] and not cfg["plan"]["prefix_mib"]
        assert cfg["instrumentation"] == diagnostic_experiment(cfg["plan"]["experiments"])
        assert cfg["weights_sha256"] == original[0]["weights_sha256"]
        assert cfg["draft_sha256"] == original[0]["draft_sha256"]
        assert pairs[1::2] == tokens and len(pairs) == 12
        for before, after, saved in zip(runs, pairs[::2], tokens, strict=True):
            assert after["phase"] == before["phase"] == saved["stage"]
            assert (
                after["input_sha256"] == before["input_sha256"] and after["seed"] == before["seed"]
            )
            assert after["read"] == after["input"] == 16384 and after["reused"] == 0
            assert after["output_tokens"] == 1024 and after["finish"] == "length"
            assert token_digest(saved["token_ids"]) == after["output_sha256"]
            assert after["prefill_tps"] == 16384000 / after["prefill_ms"]
            assert after["decode_tps"] == 1024000 / after["decode_ms"]
        assert summary == {"phase": "summary", "case": "code", "input": 16384, **summarize(pairs)}
        assert summary["runs"] == 3 and summary["decode_tps"]["mean"] < 150
        assert _counters(proof, name, "verify_q8")["device_ok"] == "1"
