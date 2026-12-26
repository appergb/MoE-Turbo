"""Keep cold-block diagnostics and ordinary generation on distinct evidence tracks."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.codec import Qwen4Codec
from verification.kv.spill.traffic import summarize
from verification.workloads.recall import check_object
from verification.workloads.run import summarize as summarize_samples
from verification.workloads.run import token_digest

DATA = Path(__file__).parent / "rtx4070-laptop"
MODES = (
    "baseline",
    "kv-exact",
    "kv-overlap",
    "kv-claim",
    "kv-claim-gaps",
    "kv-anticipate",
    "kv-gaps",
)


def _record(label):
    log = json.loads((DATA / f"traffic-{label}.json").read_bytes())
    source = log.pop("source")
    assert summarize(source["counter_lines"]) == log
    report = DATA / source["report"]
    if report.suffix == ".jsonl":
        raw = gzip.decompress(report.with_suffix(".jsonl.gz").read_bytes())
    else:
        raw = report.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["report_sha256"]
    return raw, log


def test_64k_cold_archive_overlaps_do_not_change_positions_or_final_state():
    current, prior = (
        json.loads((DATA / f"coverage-{version}.json").read_bytes())["probe_exe_sha256"]
        for version in ("15a", "14d")
    )
    control = None
    for mode in MODES:
        raw, log = _record(f"state-tier15-{mode}")
        state = json.loads(raw)
        assert state["verdict"] == "pass" and state["first_mismatch"] is None
        assert len(state["categories"]) == 8
        assert all(c["status"] == "equal" for c in state["categories"])
        for side in ("reference", "candidate"):
            assert state[side]["events"] == {"router": 960, "qsa": 240}
            assert state[side]["checkpoint_dtype"] == "f32"
            assert state[side]["rows_bytes"] == 1675033600
        sample = state["workload"]["candidate"]
        assert sample["binary"] == current
        assert (sample["input"], sample["tokens"]) == (65408, 24)
        if mode == "baseline":
            assert state["workload"]["reference"]["binary"] == prior
            control = state
            continue
        assert state["reference"] == control["candidate"]
        assert sample == control["workload"]["candidate"]
        assert state["workload"]["plan_changes"] == {"experiments": [[], [mode]]}
        (claim,) = log["kv_claim"]
        assert claim["calls"] == 240
        assert claim["projected"] == (240 if mode.startswith("kv-claim") else 0)
        (counts,) = log["kv_anticipate"]
        assert (
            counts["ready"] + counts["reuse"] + counts["late_join"] + counts["on_demand"]
            == counts["demanded"]
        )
        if mode == "kv-overlap":
            assert counts["exact_qkv_ready"] == counts["ready"] == 9331
            assert counts["demanded"] == 11971
        elif mode == "kv-anticipate":
            assert counts["exact_qkv_ready"] == 9473
            assert counts["spatial_ready"] == 5 and counts["temporal_ready"] == 0
        elif mode == "kv-claim-gaps":
            assert counts["unresolved"] == 352 and counts["ready"] == 72


def _check_generation(records):
    assert [r["phase"] for r in records] == ["ready", "measured", "tokens", "trace", "summary"]
    ready, sample, tokens, trace, summary = records
    assert ready["slots"] == 1
    assert tokens["index"] == sample["index"] == trace["after_index"]
    assert tokens["stage"] == sample["phase"]
    assert sample["output_sha256"] == token_digest(tokens["token_ids"])
    events = trace["events"]
    assert events[0]["kind"] == "dispatch_summary"
    assert events[0]["paths"]["dflash2"]["active"] is True
    assert events[-1]["kind"] == "request_done"
    assert all(e["req_id"] == sample["req_id"] for e in events[1:])
    chunks = [e for e in events if e["kind"] == "prefill_chunk"]
    windows = [e for e in events if e["kind"] == "decode_window"]
    assert events[1:-1] == chunks + windows
    assert len(windows) == 4
    done = events[-1]
    assert sum(c["chunk_tokens"] for c in chunks) == done["prompt_read"] == sample["read"]
    assert sum(w["tokens"] for w in windows) == done["generated"] == sample["output_tokens"]
    assert windows[-1]["total_generated"] == done["generated"]
    assert done["finish"] == sample["finish"]
    for key, expected in (("accepted", 20), ("offered", 29)):
        field = "drafts_" + key
        assert sum(w[field] for w in windows) == done[field] == sample[key] == expected
    for stage, key, elapsed in (
        ("decode", "output_tokens", "decode"),
        ("prefill", "read", "prompt"),
    ):
        duration = sample[stage + "_ms"]
        assert duration > 0 and abs(done[elapsed + "_ms"] - duration) <= 0.06
        assert sample[stage + "_tps"] == sample[key] * 1000 / duration
    assert summary == {
        "phase": "summary",
        "case": sample["case"],
        "input": sample["input"],
        **summarize_samples([sample]),
    }
    return sample, tokens["token_ids"]


def test_normal_draft_windows_preserve_the_64k_recall_output():
    current = json.loads((DATA / "coverage-15a.json").read_bytes())["native_exe_sha256"]
    baseline = None
    for mode in MODES:
        raw, log = _record(f"tier15-{mode}")
        cfg, *records = map(json.loads, raw.splitlines())
        assert cfg["binary"] == current
        assert cfg["plan"]["diagnostic"] and cfg["plan"]["draft"] == "dflash2"
        assert cfg["plan"]["kv"] == "fp16" and cfg["plan"]["context"] == 65536
        assert cfg["plan"]["experiments"] == ([] if mode == "baseline" else [mode])
        measured, tokens = _check_generation(records)
        assert measured["read"] == measured["input"] == 65408 and measured["reused"] == 0
        assert measured["finish"] == "stop" and len(tokens) == measured["output_tokens"] == 35
        assert measured["recall"] == {"at_5_50_95": [True, True, True], "exact_object": True}
        identity = (
            measured["input_sha256"],
            measured["grammar_id"],
            cfg["weights_sha256"],
            cfg["draft_sha256"],
            measured["seed"],
            tokens,
        )
        baseline = baseline or identity
        assert identity == baseline
        (cold,) = log["kv_cold"]
        if mode == "baseline":
            assert (cold["ready"], cold["demanded"]) == (2845, 20661)
            continue
        (claim,) = log["kv_claim"]
        assert claim["calls"] == 270
        assert claim["projected"] == (160 if mode.startswith("kv-claim") else 0)
        if mode == "kv-gaps":
            assert (cold["ready"], cold["demanded"]) == (11768, 20680)
            (detail,) = log["kv_anticipate"]
            assert detail["gap_bytes"] == 9666560
            assert detail["unresolved"] == 803
            assert detail["exact_sub_ready"] + detail["exact_qkv_ready"] == 11510


def test_saved_tokens_decode_to_the_expected_station_codes():
    model = DATA.parents[2] / ".runtime/model"
    if not (model / "encoder/tiktoken.model").is_file():
        pytest.skip("Install the pinned Qwen4 encoding to independently decode the archived IDs")
    codec = Qwen4Codec(model)
    for mode in MODES:
        raw, _ = _record(f"tier15-{mode}")
        records = list(map(json.loads, raw.splitlines()))
        (measured,) = [r for r in records if r["phase"] == "measured"]
        (tokens,) = [r["token_ids"] for r in records if r["phase"] == "tokens"]
        answer = codec.decode(tokens).removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        result = check_object(answer, measured["index"])
        assert result["exact_object"] and result == measured["recall"]


@pytest.mark.parametrize(
    "defect",
    ["disabled", "trace", "unfinished", "stage", "drafts", "window", "rate", "foreign"],
)
def test_normal_windows_reject_inconsistent_execution_evidence(defect):
    raw, _ = _record("tier15-baseline")
    rows = list(map(json.loads, raw.splitlines()))
    _, _, measured, tokens, trace, _ = rows
    events = trace["events"]
    if defect == "disabled":
        events[0]["paths"]["dflash2"]["active"] = False
    elif defect == "trace":
        rows.remove(trace)
    elif defect == "unfinished":
        events.pop()
    elif defect == "stage":
        tokens["stage"] = "warmup"
    elif defect == "drafts":
        measured["accepted"] = measured["offered"] = 0
    elif defect == "window":
        events[-2]["drafts_accepted"] += 1
    elif defect == "rate":
        measured["decode_tps"] *= 2
    elif defect == "foreign":
        events[-1]["req_id"] = "measured-2"
    with pytest.raises(AssertionError):
        _check_generation(rows[1:])
