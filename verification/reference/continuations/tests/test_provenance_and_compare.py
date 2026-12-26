"""Tests for provenance separation, incomparability warnings, thresholds, and CLI compare."""

from __future__ import annotations

import json
from pathlib import Path

from verification.reference.continuations import cli
from verification.reference.continuations.adapters.raw_store import RawContinuationSource
from verification.reference.continuations.domain.models import ContinuationThresholds
from verification.reference.continuations.domain.verifier import run_continuation_comparison
from verification.reference.continuations.tests.fixtures import (
    deterministic_row,
    make_provenance,
    make_synthetic_suite,
    sha256_label,
    write_raw_capture,
)
from verification.reference.logits import LogitThresholds
from verification.reference.streams import ComparisonSpec


def test_five_comparison_kinds_isolate_model_precision_quantization_engine_combined(
    tmp_path: Path,
) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps(suite.as_dict(), indent=2), encoding="utf-8")

    off_sha = sha256_label("official-bf16-shards")
    her_sha = sha256_label("heretic-bf16-shards")
    gguf_sha = sha256_label("heretic-ud-q4-k-xl-gguf")

    off_bf16 = write_raw_capture(
        tmp_path / "official_bf16",
        suite,
        make_provenance(
            suite,
            variant="official_bf16",
            model_family="official",
            weights_group="official_bf16",
            weights_sha256=off_sha,
            precision="bf16",
            compute_dtype="bfloat16",
            kv_dtype="none",
            backend="transformers_cpu",
            capture_mode="single_forward_logits_to_keep",
        ),
        row_fn=lambda c, s: deterministic_row(c, s, perturbation=0.0),
    )
    off_fp16 = write_raw_capture(
        tmp_path / "official_fp16",
        suite,
        make_provenance(
            suite,
            variant="official_fp16",
            model_family="official",
            weights_group="official_bf16",
            weights_sha256=off_sha,
            precision="fp16",
            compute_dtype="float16",
            kv_dtype="none",
            backend="transformers_cpu",
            capture_mode="single_forward_logits_to_keep",
        ),
        row_fn=lambda c, s: deterministic_row(c, s, perturbation=0.02),
    )
    her_bf16 = write_raw_capture(
        tmp_path / "heretic_bf16",
        suite,
        make_provenance(
            suite,
            variant="heretic_bf16",
            model_family="heretic",
            weights_group="heretic_bf16",
            weights_sha256=her_sha,
            precision="bf16",
            compute_dtype="bfloat16",
            kv_dtype="none",
            backend="transformers_cpu",
            capture_mode="single_forward_logits_to_keep",
        ),
        row_fn=lambda c, s: deterministic_row(c, s, perturbation=0.08),
    )
    llama_q = write_raw_capture(
        tmp_path / "llama_cuda",
        suite,
        make_provenance(
            suite,
            variant="llama-cuda",
            model_family="heretic",
            weights_group="weights",
            weights_sha256=gguf_sha,
            precision="ud-q4-k-xl",
            compute_dtype="quantized_gguf",
            kv_dtype="q8_0",
            backend="llama-cuda",
            capture_mode="sequential_last_logits",
        ),
        row_fn=lambda c, s: deterministic_row(
            c, s, perturbation=0.14, flip_top1=(c.sample_id == "tool_case" and s == 5)
        ),
    )
    poly_q = write_raw_capture(
        tmp_path / "candidate",
        suite,
        make_provenance(
            suite,
            variant="candidate",
            model_family="heretic",
            weights_group="weights",
            weights_sha256=gguf_sha,
            precision="ud-q4-k-xl",
            compute_dtype="quantized_gguf",
            kv_dtype="q8_0",
            backend="poly_logits_dump",
            capture_mode="poly_eval_all_logits_raw",
        ),
        row_fn=lambda c, s: deterministic_row(
            c, s, perturbation=0.15, flip_top1=(c.sample_id == "tool_case" and s == 5)
        ),
    )

    out_json = tmp_path / "report.json"
    code = cli.main(
        [
            "compare",
            "--suite",
            str(suite_path),
            "--variant",
            f"official_bf16={off_bf16}",
            "--variant",
            f"official_fp16={off_fp16}",
            "--variant",
            f"heretic_bf16={her_bf16}",
            "--variant",
            f"llama_cuda={llama_q}",
            "--variant",
            f"candidate={poly_q}",
            "--compare",
            "model_difference:official_bf16:heretic_bf16",
            "--compare",
            "precision_conversion:official_bf16:official_fp16",
            "--compare",
            "quantization:heretic_bf16:candidate",
            "--compare",
            "engine:llama_cuda:candidate",
            "--compare",
            "combined:official_bf16:candidate",
            "--max-kl",
            "5.0",
            "--max-mean-kl",
            "1.0",
            "--min-top1-agreement",
            "0.9",
            "--max-logprob-diff",
            "5.0",
            "--max-rmse",
            "2.0",
            "--max-mean-delta-nll",
            "1.0",
            "--strict-comparability",
            "--json-out",
            str(out_json),
        ]
    )
    assert code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    assert report["suite"]["expected_positions"] == 96
    assert report["suite"]["missing_positions_count"] == 0
    by_kind = {item["kind"]: item for item in report["comparisons"]}
    assert set(by_kind) == {
        "model_difference",
        "precision_conversion",
        "quantization",
        "engine",
        "combined",
    }
    assert by_kind["model_difference"]["incomparability_warnings"] == []
    assert by_kind["precision_conversion"]["incomparability_warnings"] == []
    assert any(
        w["code"] == "cross_backend_quantization_attribution"
        for w in by_kind["quantization"]["incomparability_warnings"]
    )
    assert any(
        w["code"] == "capture_mode_difference"
        for w in by_kind["engine"]["incomparability_warnings"]
    )
    assert any(
        w["code"] == "combined_end_to_end_attribution"
        for w in by_kind["combined"]["incomparability_warnings"]
    )
    # Verify per-task breakdown and worst divergence localization on quantization.
    q = by_kind["quantization"]
    assert q["measured_positions"] == 96
    assert q["next_token_nll"]["positions"] == 96
    assert len(q["by_task"]) == 4
    assert q["first_top1_divergence"]["sample_id"] == "tool_case"
    assert q["first_top1_divergence"]["step_index"] == 5
    assert q["max_divergence_positions"]["by_kl"]["sample_id"] == "tool_case"
    assert q["max_divergence_positions"]["by_kl"]["step_index"] == 5


def test_confounded_comparisons_and_non_reference_flags_emit_warnings(tmp_path: Path) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    off_dir = write_raw_capture(
        tmp_path / "official_bf16",
        suite,
        make_provenance(
            suite,
            variant="official_bf16",
            model_family="official",
            weights_group="official_bf16",
            precision="bf16",
            compute_dtype="bfloat16",
            kv_dtype="none",
            backend="transformers_cpu",
            synthetic=True,
        ),
    )
    her_fp16_dir = write_raw_capture(
        tmp_path / "heretic_fp16",
        suite,
        make_provenance(
            suite,
            variant="heretic_fp16",
            model_family="heretic",
            weights_group="heretic_bf16",
            precision="fp16",
            compute_dtype="float16",
            kv_dtype="none",
            backend="transformers_cpu",
            provenance_verified=False,
        ),
    )
    cand_bad_flags = write_raw_capture(
        tmp_path / "candidate_bad",
        suite,
        make_provenance(
            suite,
            variant="candidate",
            model_family="heretic",
            weights_group="weights",
            precision="ud-q4-k-xl",
            compute_dtype="quantized_gguf",
            kv_dtype="k8v4",
            backend="poly_logits_dump",
            capture_mode="poly_eval_all_logits_raw",
            runtime_flags={"tail_skip": 4, "STRATA_POLY_CUDA_GDN_STATE_BF16": "1"},
        ),
    )
    loose = ContinuationThresholds(
        logits=LogitThresholds(
            max_kl=5.0, max_mean_kl=5.0, min_top1_agreement=0.0, max_abs_logprob_diff=5.0
        ),
        strict_comparability=True,
    )
    report = run_continuation_comparison(
        {
            "official_bf16": RawContinuationSource("official_bf16", off_dir),
            "heretic_fp16": RawContinuationSource("heretic_fp16", her_fp16_dir),
            "candidate": RawContinuationSource("candidate", cand_bad_flags),
        },
        [
            ComparisonSpec("precision_conversion", "official_bf16", "heretic_fp16"),
            ComparisonSpec("model_difference", "official_bf16", "heretic_fp16"),
            ComparisonSpec("quantization", "official_bf16", "candidate"),
            ComparisonSpec("engine", "heretic_fp16", "candidate"),
        ],
        thresholds=loose,
        suite=suite,
    )
    assert report["verdict"] == "fail"
    assert report["exit_code"] == 1
    codes_by_kind = {
        comp["kind"]: {w["code"] for w in comp["incomparability_warnings"]}
        for comp in report["comparisons"]
    }
    assert "confounded_precision_conversion" in codes_by_kind["precision_conversion"]
    assert "synthetic_fixture_data" in codes_by_kind["precision_conversion"]
    assert "unverified_provenance" in codes_by_kind["precision_conversion"]
    assert "confounded_model_difference" in codes_by_kind["model_difference"]
    assert "confounded_model_family_in_quantization" in codes_by_kind["quantization"]
    assert "non_reference_runtime_flags" in codes_by_kind["quantization"]
    assert "confounded_engine_comparison" in codes_by_kind["engine"]


def test_missing_task_and_threshold_failures_prevent_pass(tmp_path: Path) -> None:
    suite = make_synthetic_suite(vocab_size=16, positions_per_task=24)
    prov_a = make_provenance(suite, variant="a", precision="bf16", compute_dtype="bfloat16")
    prov_b = make_provenance(suite, variant="b", precision="fp16", compute_dtype="float16")

    # Missing 1 of 4 suite tasks -> incomplete (exit 2), even if identical on the 3 present tasks.
    partial_a = write_raw_capture(
        tmp_path / "pa", suite, prov_a, only=["code_case", "logic_case", "tool_case"]
    )
    partial_b = write_raw_capture(
        tmp_path / "pb", suite, prov_b, only=["code_case", "logic_case", "tool_case"]
    )
    incomplete = run_continuation_comparison(
        {
            "a": RawContinuationSource("a", partial_a),
            "b": RawContinuationSource("b", partial_b),
        },
        [ComparisonSpec("precision_conversion", "a", "b")],
        suite=suite,
    )
    assert incomplete["verdict"] == "incomplete"
    assert incomplete["exit_code"] == 2
    assert incomplete["suite"]["missing_positions_count"] == 24

    # Filtering with only_samples=["code_case"] passes when all 24 positions of code_case match.
    filtered = run_continuation_comparison(
        {
            "a": RawContinuationSource("a", partial_a),
            "b": RawContinuationSource("b", partial_b),
        },
        [ComparisonSpec("precision_conversion", "a", "b")],
        suite=suite,
        only_samples=["code_case"],
    )
    assert filtered["verdict"] == "pass"
    assert filtered["exit_code"] == 0
    assert filtered["comparisons"][0]["measured_positions"] == 24

    # Threshold failures on RMSE / NLL delta -> fail (exit 1).
    full_a = write_raw_capture(tmp_path / "fa", suite, prov_a)
    full_b = write_raw_capture(
        tmp_path / "fb",
        suite,
        prov_b,
        row_fn=lambda c, s: deterministic_row(c, s, target_boost=2.5, perturbation=0.5),
    )
    failed = run_continuation_comparison(
        {
            "a": RawContinuationSource("a", full_a),
            "b": RawContinuationSource("b", full_b),
        },
        [ComparisonSpec("precision_conversion", "a", "b")],
        thresholds=ContinuationThresholds(
            logits=LogitThresholds(
                max_kl=5.0, max_mean_kl=5.0, min_top1_agreement=0.0, max_abs_logprob_diff=5.0
            ),
            max_rmse=0.05,
            max_mean_delta_nll=0.01,
        ),
        suite=suite,
    )
    assert failed["verdict"] == "fail"
    assert failed["exit_code"] == 1
    assert any("max_rmse" in msg for msg in failed["comparisons"][0]["failures"])
    assert any("max_mean_delta_nll" in msg for msg in failed["comparisons"][0]["failures"])
