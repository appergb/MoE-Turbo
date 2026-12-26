"""Cross-cohort baseline vs candidate comparison use case."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import SCHEMA_VERSION
from ..domain.models import (
    EXIT_CODES,
    AcceptanceOptions,
    ComparisonReport,
    Issue,
    SampleRow,
    Verdict,
)
from ..domain.policy import diff_dicts, validate_cross_cohort_comparability
from ..domain.ports import ReportReader
from ..evaluate.service import CohortEvaluation, evaluate_cohort


def _ratio(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None or base <= 0.0:
        return None
    return round(cand / base, 4)


def _compare_determinism(
    base_rows: Sequence[SampleRow],
    cand_rows: Sequence[SampleRow],
) -> tuple[dict[str, Any], list[Issue]]:
    """Pair rows on exact (phase, case, input_sha256, limit) and verify output_sha256."""
    base_map: dict[tuple[str, str, str, int], SampleRow] = {}
    for row in base_rows:
        base_map.setdefault((row.phase, row.case, row.input_sha256, row.limit), row)

    checked = 0
    matched = 0
    mismatches: list[dict[str, Any]] = []
    issues: list[Issue] = []

    for crow in cand_rows:
        key = (crow.phase, crow.case, crow.input_sha256, crow.limit)
        brow = base_map.get(key)
        if brow is None:
            continue
        checked += 1
        if (
            crow.output_sha256 == brow.output_sha256
            and crow.output_tokens == brow.output_tokens
            and crow.finish == brow.finish
        ):
            matched += 1
        else:
            detail = {
                "phase": crow.phase,
                "case": crow.case,
                "input_sha256": crow.input_sha256,
                "limit": crow.limit,
                "baseline": {
                    "source": brow.source,
                    "line": brow.line,
                    "index": brow.index,
                    "output_sha256": brow.output_sha256,
                    "output_tokens": brow.output_tokens,
                    "finish": brow.finish,
                },
                "candidate": {
                    "source": crow.source,
                    "line": crow.line,
                    "index": crow.index,
                    "output_sha256": crow.output_sha256,
                    "output_tokens": crow.output_tokens,
                    "finish": crow.finish,
                },
            }
            mismatches.append(detail)
            issues.append(
                Issue(
                    code="determinism_mismatch",
                    severity="reject",
                    message=(
                        f"Baseline vs candidate output hash mismatch on "
                        f"phase={crow.phase!r}, case={crow.case!r}, input_sha256={crow.input_sha256[:12]}..."
                    ),
                    source=crow.source,
                    line=crow.line,
                    details=detail,
                )
            )

    return (
        {
            "checked_pairs": checked,
            "matched_pairs": matched,
            "mismatched_pairs": len(mismatches),
            "mismatches": mismatches,
        },
        issues,
    )


def _bucket_speedups(
    base_eval: CohortEvaluation, cand_eval: CohortEvaluation
) -> dict[str, list[dict[str, Any]]]:
    base_payload = base_eval.report.payload
    cand_payload = cand_eval.report.payload

    cold_speedups: list[dict[str, Any]] = []
    base_cold_len = base_payload["cold_prefix"]["by_input_length"]
    cand_cold_len = cand_payload["cold_prefix"]["by_input_length"]
    for length_key in sorted(set(base_cold_len) & set(cand_cold_len), key=int):
        b_cases = base_cold_len[length_key]["cases"]
        c_cases = cand_cold_len[length_key]["cases"]
        for case in sorted(set(b_cases) & set(c_cases)):
            bp = b_cases[case]["prefill_tps"]
            cp = c_cases[case]["prefill_tps"]
            cold_speedups.append(
                {
                    "case": case,
                    "input": int(length_key),
                    "baseline_runs": b_cases[case]["runs"],
                    "candidate_runs": c_cases[case]["runs"],
                    "baseline": {
                        "repeat_mean": bp["repeat_mean"],
                        "total_tokens_per_s": bp["total_tokens_per_s"],
                    },
                    "candidate": {
                        "repeat_mean": cp["repeat_mean"],
                        "total_tokens_per_s": cp["total_tokens_per_s"],
                    },
                    "ratios": {
                        "repeat_mean": _ratio(cp["repeat_mean"], bp["repeat_mean"]),
                        "total_tokens_per_s": _ratio(
                            cp["total_tokens_per_s"], bp["total_tokens_per_s"]
                        ),
                    },
                }
            )

    decode_speedups: list[dict[str, Any]] = []
    base_dec_len = base_payload["single_decode"]["by_input_length"]
    cand_dec_len = cand_payload["single_decode"]["by_input_length"]
    for length_key in sorted(set(base_dec_len) & set(cand_dec_len), key=int):
        b_cases = base_dec_len[length_key]["cases"]
        c_cases = cand_dec_len[length_key]["cases"]
        for case in sorted(set(b_cases) & set(c_cases)):
            bd = b_cases[case]["decode_tps"]
            cd = c_cases[case]["decode_tps"]
            bo = b_cases[case]["observed_tps"]
            co = c_cases[case]["observed_tps"]
            decode_speedups.append(
                {
                    "case": case,
                    "input": int(length_key),
                    "baseline_runs": b_cases[case]["runs"],
                    "candidate_runs": c_cases[case]["runs"],
                    "baseline": {
                        "repeat_mean": bd["repeat_mean"],
                        "total_tokens_per_s": bd["total_tokens_per_s"],
                        "total_steps_per_s": bd["total_steps_per_s"],
                        "observed_repeat_mean": bo["repeat_mean"],
                    },
                    "candidate": {
                        "repeat_mean": cd["repeat_mean"],
                        "total_tokens_per_s": cd["total_tokens_per_s"],
                        "total_steps_per_s": cd["total_steps_per_s"],
                        "observed_repeat_mean": co["repeat_mean"],
                    },
                    "ratios": {
                        "repeat_mean": _ratio(cd["repeat_mean"], bd["repeat_mean"]),
                        "total_tokens_per_s": _ratio(
                            cd["total_tokens_per_s"], bd["total_tokens_per_s"]
                        ),
                        "total_steps_per_s": _ratio(
                            cd["total_steps_per_s"], bd["total_steps_per_s"]
                        ),
                        "observed_repeat_mean": _ratio(co["repeat_mean"], bo["repeat_mean"]),
                    },
                }
            )

    replay_speedups: list[dict[str, Any]] = []
    br = base_payload["replay"]
    cr = cand_payload["replay"]
    if br["runs"] > 0 and cr["runs"] > 0:
        replay_speedups.append(
            {
                "baseline_runs": br["runs"],
                "candidate_runs": cr["runs"],
                "baseline": {
                    "reuse_ratio": br["reuse_ratio"],
                    "decode_repeat_mean": br["decode_tps"]["repeat_mean"],
                    "decode_total_tokens_per_s": br["decode_tps"]["total_tokens_per_s"],
                    "ttft_median_ms": br["ttft_ms"]["median"],
                },
                "candidate": {
                    "reuse_ratio": cr["reuse_ratio"],
                    "decode_repeat_mean": cr["decode_tps"]["repeat_mean"],
                    "decode_total_tokens_per_s": cr["decode_tps"]["total_tokens_per_s"],
                    "ttft_median_ms": cr["ttft_ms"]["median"],
                },
                "ratios": {
                    "decode_repeat_mean": _ratio(
                        cr["decode_tps"]["repeat_mean"], br["decode_tps"]["repeat_mean"]
                    ),
                    "decode_total_tokens_per_s": _ratio(
                        cr["decode_tps"]["total_tokens_per_s"],
                        br["decode_tps"]["total_tokens_per_s"],
                    ),
                },
            }
        )

    conc_speedups: list[dict[str, Any]] = []
    bc = base_payload["concurrent"]
    cc = cand_payload["concurrent"]
    if bc["runs"] > 0 and cc["runs"] > 0:
        conc_speedups.append(
            {
                "baseline_slots": bc["configured_slots"],
                "candidate_slots": cc["configured_slots"],
                "baseline_runs": bc["runs"],
                "candidate_runs": cc["runs"],
                "baseline": {
                    "aggregate_wall_decode_tps": bc["aggregate_wall_decode_tps"],
                    "per_request_repeat_mean": bc["per_request_decode_tps"]["repeat_mean"],
                },
                "candidate": {
                    "aggregate_wall_decode_tps": cc["aggregate_wall_decode_tps"],
                    "per_request_repeat_mean": cc["per_request_decode_tps"]["repeat_mean"],
                },
                "ratios": {
                    "aggregate_wall_decode_tps": _ratio(
                        cc["aggregate_wall_decode_tps"], bc["aggregate_wall_decode_tps"]
                    ),
                    "per_request_repeat_mean": _ratio(
                        cc["per_request_decode_tps"]["repeat_mean"],
                        bc["per_request_decode_tps"]["repeat_mean"],
                    ),
                },
            }
        )

    return {
        "cold_prefix": cold_speedups,
        "single_decode": decode_speedups,
        "replay": replay_speedups,
        "concurrent": conc_speedups,
    }


def _routing_delta(base_eval: CohortEvaluation, cand_eval: CohortEvaluation) -> dict[str, Any]:
    br = base_eval.report.payload["routing"]
    cr = cand_eval.report.payload["routing"]

    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round(b - a, 6)

    bsd = br["single_decode"]
    csd = cr["single_decode"]
    btr = br["trace"].get("request_done", {})
    ctr = cr["trace"].get("request_done", {})
    return {
        "single_decode": {
            "baseline_expert_hit_rate": bsd["expert_hit_rate"],
            "candidate_expert_hit_rate": csd["expert_hit_rate"],
            "expert_hit_rate_delta": _diff(bsd["expert_hit_rate"], csd["expert_hit_rate"]),
            "baseline_draft_accept_rate": bsd["draft_accept_rate"],
            "candidate_draft_accept_rate": csd["draft_accept_rate"],
            "draft_accept_rate_delta": _diff(bsd["draft_accept_rate"], csd["draft_accept_rate"]),
        },
        "trace_request_done": {
            "baseline_ahead_use_rate": btr.get("ahead_use_rate"),
            "candidate_ahead_use_rate": ctr.get("ahead_use_rate"),
            "baseline_swapped_experts": btr.get("swapped_experts"),
            "candidate_swapped_experts": ctr.get("swapped_experts"),
            "baseline_route_wait_ms": btr.get("route_wait_ms_total"),
            "candidate_route_wait_ms": ctr.get("route_wait_ms_total"),
            "baseline_stage_wait_ms": btr.get("stage_wait_ms_total"),
            "candidate_stage_wait_ms": ctr.get("stage_wait_ms_total"),
        },
    }


def compare_cohorts(
    baseline_paths: Sequence[Path],
    candidate_paths: Sequence[Path],
    reader: ReportReader,
    options: AcceptanceOptions,
) -> ComparisonReport:
    """Compare same-hardware, same-model baseline and candidate cohorts."""
    options.validate()
    # Do not apply performance thresholds to baseline; apply configured thresholds to candidate only.
    base_options = AcceptanceOptions(
        min_output_tokens=options.min_output_tokens,
        min_cold_input_tokens=options.min_cold_input_tokens,
        min_repeats=options.min_repeats,
        min_warmup=options.min_warmup,
        require_warmup=options.require_warmup,
        min_prefill_tps=None,
        min_decode_tps=None,
        target_input_length=options.target_input_length,
        allow_eos_mix=options.allow_eos_mix,
        strict_cold_plan=options.strict_cold_plan,
        production_only=options.production_only,
        require_token_ids=options.require_token_ids,
        check_determinism=options.check_determinism,
        max_record_bytes=options.max_record_bytes,
    )
    base_eval = evaluate_cohort(baseline_paths, reader, base_options)
    cand_eval = evaluate_cohort(candidate_paths, reader, options)

    issues: list[Issue] = []
    policy_diff: dict[str, Any] = {}
    if base_eval.config is not None and cand_eval.config is not None:
        issues.extend(validate_cross_cohort_comparability(base_eval.config, cand_eval.config))
        policy_diff = {
            "plan_diff": diff_dicts(
                base_eval.config.policy.plan, cand_eval.config.policy.plan
            ),
            "binary_changed": base_eval.config.binary != cand_eval.config.binary,
            "baseline_binary": base_eval.config.binary,
            "candidate_binary": cand_eval.config.binary,
            "effort_diff": (
                {
                    "baseline": base_eval.config.policy.effort,
                    "candidate": cand_eval.config.policy.effort,
                }
                if base_eval.config.policy.effort != cand_eval.config.policy.effort
                else None
            ),
            "seed_diff": (
                {
                    "baseline": base_eval.config.policy.seed,
                    "candidate": cand_eval.config.policy.seed,
                }
                if base_eval.config.policy.seed != cand_eval.config.policy.seed
                else None
            ),
        }
        if base_eval.config.policy.concurrency() != cand_eval.config.policy.concurrency():
            issues.append(
                Issue(
                    code="concurrency_mismatch",
                    severity="reject",
                    message=(
                        f"Baseline concurrency ({base_eval.config.policy.concurrency()}) differs "
                        f"from candidate concurrency ({cand_eval.config.policy.concurrency()}); "
                        "do not compare concurrent aggregate throughput against single-request rates."
                    ),
                )
            )
    else:
        issues.append(
            Issue(
                code="missing_config",
                severity="incomplete",
                message="Both baseline and candidate must provide valid 'config' records.",
            )
        )

    speedups = _bucket_speedups(base_eval, cand_eval)
    if not any(speedups.values()):
        issues.append(
            Issue(
                code="no_comparable_buckets",
                severity="incomplete",
                message="No overlapping valid (case, input) buckets between baseline and candidate.",
            )
        )

    base_all = (
        *base_eval.valid_single_decode_rows,
        *base_eval.valid_replay_rows,
        *base_eval.valid_concurrent_rows,
    )
    cand_all = (
        *cand_eval.valid_single_decode_rows,
        *cand_eval.valid_replay_rows,
        *cand_eval.valid_concurrent_rows,
    )
    if options.check_determinism:
        det_section, det_issues = _compare_determinism(base_all, cand_all)
        issues.extend(det_issues)
        if det_section["checked_pairs"] == 0 and base_all and cand_all:
            issues.append(
                Issue(
                    code="no_paired_inputs_for_determinism",
                    severity="limitation",
                    message=(
                        "No shared (phase, case, input_sha256, limit) rows between baseline and candidate; "
                        "deterministic output hash parity could not be verified."
                    ),
                )
            )
    else:
        det_section = {
            "checked_pairs": 0,
            "matched_pairs": 0,
            "mismatched_pairs": 0,
            "mismatches": [],
            "disabled": True,
        }

    # Combine verdicts strictly across baseline, candidate, and cross-comparison checks.
    has_reject = (
        base_eval.report.verdict == "fail"
        or cand_eval.report.verdict == "fail"
        or any(i.severity == "reject" for i in issues)
    )
    has_incomplete = (
        base_eval.report.verdict == "incomplete"
        or cand_eval.report.verdict == "incomplete"
        or any(i.severity == "incomplete" for i in issues)
    )
    verdict: Verdict = "fail" if has_reject else ("incomplete" if has_incomplete else "pass")

    # Deduplicate combined limitations while keeping baseline/candidate sections intact.
    cross_limitations = [i.to_dict() for i in issues if i.severity == "limitation"]
    payload: dict[str, Any] = {
        "policy_diff": policy_diff,
        "speedups": speedups,
        "determinism": det_section,
        "routing_delta": _routing_delta(base_eval, cand_eval),
        "rejections": [i.to_dict() for i in issues if i.severity == "reject"],
        "incomplete_reasons": [i.to_dict() for i in issues if i.severity == "incomplete"],
        "evidence_limitations": cross_limitations,
        "baseline": base_eval.report.to_dict(),
        "candidate": cand_eval.report.to_dict(),
    }
    return ComparisonReport(
        schema_version=SCHEMA_VERSION,
        command="compare",
        verdict=verdict,
        exit_code=EXIT_CODES[verdict],
        payload=payload,
    )
