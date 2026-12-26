"""Domain invariants: compatibility checks, stealth-hit detection, and rejection rules."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from .models import (
    UPSTREAM_TRACE_DEQUE_MAXLEN,
    AcceptanceOptions,
    ConfigIdentity,
    Issue,
    ParsedReport,
    SampleRow,
)
from .statistics import token_digest

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VALID_FINISHES = frozenset({"length", "stop"})
FAILED_STATUSES = frozenset({"error", "failed", "failure", "timeout", "cancelled", "canceled"})
RATE_REL_TOL = 1e-3
TTFT_PREFILL_TOL_MS = 2.0


def is_valid_sha256(value: str) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def diff_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return per-key differences between two flat dictionaries."""
    changes: dict[str, dict[str, Any]] = {}
    for key in sorted(set(left) | set(right)):
        lv = left.get(key)
        rv = right.get(key)
        if lv != rv or type(lv) is not type(rv):
            changes[key] = {"baseline": lv, "candidate": rv}
    return changes


def validate_cohort_homogeneity(
    reports: Sequence[ParsedReport],
) -> tuple[ConfigIdentity | None, list[Issue]]:
    """Ensure every report in one cohort shares identical hardware, model, binary, and policy."""
    issues: list[Issue] = []
    configs: list[tuple[str, ConfigIdentity]] = []
    for report in reports:
        if report.config is None:
            issues.append(
                Issue(
                    code="missing_config",
                    severity="incomplete",
                    message="Report is missing a valid 'config' record.",
                    source=report.source,
                )
            )
            continue
        configs.append((report.source, report.config))

    if not configs:
        return None, issues

    anchor_source, anchor = configs[0]
    for source, cfg in configs[1:]:
        if cfg.model_key() != anchor.model_key():
            issues.append(
                Issue(
                    code="model_mismatch",
                    severity="reject",
                    message=(
                        f"Cannot merge different models/weights: {anchor.model!r} vs {cfg.model!r}."
                    ),
                    source=source,
                    line=cfg.line,
                    details={
                        "anchor_source": anchor_source,
                        "anchor": {
                            "model": anchor.model,
                            "weights_sha256": anchor.weights_sha256,
                            "draft_sha256": anchor.draft_sha256,
                        },
                        "found": {
                            "model": cfg.model,
                            "weights_sha256": cfg.weights_sha256,
                            "draft_sha256": cfg.draft_sha256,
                        },
                    },
                )
            )
        hw_diff = diff_dicts(anchor.hardware.static_fields, cfg.hardware.static_fields)
        if hw_diff:
            issues.append(
                Issue(
                    code="hardware_mismatch",
                    severity="reject",
                    message="Cannot merge reports collected on different static hardware/driver.",
                    source=source,
                    line=cfg.line,
                    details={"anchor_source": anchor_source, "diff": hw_diff},
                )
            )
        if cfg.binary != anchor.binary:
            issues.append(
                Issue(
                    code="binary_mismatch",
                    severity="reject",
                    message="Cannot merge reports from different engine binaries.",
                    source=source,
                    line=cfg.line,
                    details={
                        "anchor_source": anchor_source,
                        "anchor_binary": anchor.binary,
                        "found_binary": cfg.binary,
                    },
                )
            )
        plan_diff = diff_dicts(anchor.policy.plan, cfg.policy.plan)
        if plan_diff or cfg.policy.effort != anchor.policy.effort:
            details: dict[str, Any] = {"anchor_source": anchor_source, "plan_diff": plan_diff}
            if cfg.policy.effort != anchor.policy.effort:
                details["effort_diff"] = {
                    "baseline": anchor.policy.effort,
                    "candidate": cfg.policy.effort,
                }
            issues.append(
                Issue(
                    code="policy_mismatch",
                    severity="reject",
                    message="Cannot merge reports with different execution plans/strategies.",
                    source=source,
                    line=cfg.line,
                    details=details,
                )
            )
    return anchor, issues


def validate_cross_cohort_comparability(
    baseline: ConfigIdentity, candidate: ConfigIdentity
) -> list[Issue]:
    """Ensure baseline and candidate were measured on identical static hardware and model."""
    issues: list[Issue] = []
    if baseline.model_key() != candidate.model_key():
        issues.append(
            Issue(
                code="model_mismatch",
                severity="reject",
                message=(
                    f"Baseline model {baseline.model!r} differs from candidate "
                    f"model {candidate.model!r}; cross-model speedup is invalid."
                ),
                details={
                    "baseline": {
                        "model": baseline.model,
                        "weights_sha256": baseline.weights_sha256,
                        "draft_sha256": baseline.draft_sha256,
                    },
                    "candidate": {
                        "model": candidate.model,
                        "weights_sha256": candidate.weights_sha256,
                        "draft_sha256": candidate.draft_sha256,
                    },
                },
            )
        )
    hw_diff = diff_dicts(baseline.hardware.static_fields, candidate.hardware.static_fields)
    if hw_diff:
        issues.append(
            Issue(
                code="hardware_mismatch",
                severity="reject",
                message="Baseline and candidate have different static hardware/driver; cannot compute speedup.",
                details={"diff": hw_diff},
            )
        )
    return issues


def validate_sample_row(
    row: SampleRow,
    *,
    options: AcceptanceOptions,
    plan_concurrency: int,
    expect_cold: bool,
) -> list[Issue]:
    """Validate one warmup/measured/replay row for failures, short samples, and stealth hits."""
    issues: list[Issue] = []

    if row.error is not None and str(row.error).strip() != "":
        issues.append(
            Issue(
                code="failure_record",
                severity="reject",
                message=f"Sample row contains error: {row.error}",
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "case": row.case, "index": row.index},
            )
        )
    if row.status is not None and row.status.lower() in FAILED_STATUSES:
        issues.append(
            Issue(
                code="failure_record",
                severity="reject",
                message=f"Sample row has failed status {row.status!r}.",
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "case": row.case, "index": row.index},
            )
        )
    if row.finish not in VALID_FINISHES:
        issues.append(
            Issue(
                code="failure_record",
                severity="reject",
                message=f"Sample row terminated with non-completed finish={row.finish!r}.",
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "case": row.case, "index": row.index},
            )
        )

    if row.case in ("recall", "recall-object") or row.recall is not None:
        recall = row.recall or {}
        matches = recall.get("at_5_50_95")
        structured = row.case == "recall-object"
        correct = recall.get("exact_object" if structured else "ordered_json")
        if not (
            isinstance(matches, list)
            and len(matches) == 3
            and all(hit is True for hit in matches)
            and correct is True
            and (not structured or (row.grammar_id or "").strip())
        ):
            issues.append(
                Issue(
                    code="recall_failure",
                    severity="reject",
                    message="Recall verification check failed on measured sample.",
                    source=row.source,
                    line=row.line,
                    details={
                        "phase": row.phase,
                        "case": row.case,
                        "index": row.index,
                        "recall": row.recall,
                    },
                )
            )

    # Hash format integrity.
    if not is_valid_sha256(row.input_sha256) or not is_valid_sha256(row.output_sha256):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Sample row has invalid input_sha256 or output_sha256.",
                source=row.source,
                line=row.line,
                details={"index": row.index},
            )
        )

    # Counter invariants (prompt_tokens, reused, read, output_tokens, drafts, experts).
    if row.prompt_tokens <= 0 or row.input_tokens <= 0 or row.prompt_tokens != row.input_tokens:
        issues.append(
            Issue(
                code="counter_inconsistency",
                severity="reject",
                message=(
                    f"Prompt token mismatch: input={row.input_tokens}, "
                    f"prompt_tokens={row.prompt_tokens}."
                ),
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "index": row.index},
            )
        )
    if row.reused < 0 or row.read < 0 or row.reused > row.prompt_tokens:
        issues.append(
            Issue(
                code="counter_inconsistency",
                severity="reject",
                message=f"Invalid reused/read counters: reused={row.reused}, read={row.read}.",
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "index": row.index},
            )
        )
    elif row.reused + row.read != row.prompt_tokens:
        issues.append(
            Issue(
                code="stealth_cache_hit",
                severity="reject",
                message=(
                    f"Prompt accounting mismatch: reused ({row.reused}) + read ({row.read}) "
                    f"!= prompt_tokens ({row.prompt_tokens})."
                ),
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "index": row.index},
            )
        )

    if row.accepted < 0 or row.offered < 0 or row.accepted > row.offered:
        issues.append(
            Issue(
                code="routing_invariant_error",
                severity="reject",
                message=f"Invalid draft counters: accepted={row.accepted} > offered={row.offered}.",
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "index": row.index},
            )
        )
    if row.expert_hits < 0 or row.expert_requests < 0 or row.expert_hits > row.expert_requests:
        issues.append(
            Issue(
                code="routing_invariant_error",
                severity="reject",
                message=(
                    f"Invalid expert counters: expert_hits={row.expert_hits} > "
                    f"expert_requests={row.expert_requests}."
                ),
                source=row.source,
                line=row.line,
                details={"phase": row.phase, "index": row.index},
            )
        )

    # Timings must be strictly positive and finite for measured/replay rows.
    if row.phase in ("measured", "replay"):
        if not math.isfinite(row.decode_ms) or row.decode_ms <= 0.0:
            issues.append(
                Issue(
                    code="invalid_timing",
                    severity="reject",
                    message=f"Non-positive or non-finite decode_ms={row.decode_ms}.",
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )
        if not math.isfinite(row.prefill_ms) or row.prefill_ms < 0.0:
            issues.append(
                Issue(
                    code="invalid_timing",
                    severity="reject",
                    message=f"Invalid prefill_ms={row.prefill_ms}.",
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )
        if expect_cold and row.prefill_ms <= 0.0:
            issues.append(
                Issue(
                    code="invalid_timing",
                    severity="reject",
                    message="Cold-prefix measured sample has prefill_ms <= 0.",
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )
        if not math.isfinite(row.wall_ms) or row.wall_ms <= 0.0:
            issues.append(
                Issue(
                    code="invalid_timing",
                    severity="reject",
                    message=f"Invalid wall_ms={row.wall_ms}.",
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )
        if (
            row.ttft_ms is not None
            and row.prefill_ms > 0.0
            and row.ttft_ms + TTFT_PREFILL_TOL_MS < row.prefill_ms
        ):
            issues.append(
                Issue(
                    code="stealth_cache_hit",
                    severity="reject",
                    message=(
                        f"ttft_ms ({row.ttft_ms:.2f}) is shorter than engine prefill_ms "
                        f"({row.prefill_ms:.2f}), indicating clock/counter desync or stale last."
                    ),
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )

    # Reported prefill_tps / decode_tps consistency check (catches counting reused tokens as prefill!).
    fresh = min(row.prompt_tokens - row.reused, row.read)
    if row.prefill_tps is not None:
        if fresh <= 0 or row.prefill_ms <= 0.0:
            issues.append(
                Issue(
                    code="stealth_cache_hit",
                    severity="reject",
                    message=(
                        f"Reported prefill_tps={row.prefill_tps} despite fresh={fresh} "
                        f"and prefill_ms={row.prefill_ms}."
                    ),
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )
        else:
            expected_prefill_tps = fresh * 1000.0 / row.prefill_ms
            if not math.isclose(row.prefill_tps, expected_prefill_tps, rel_tol=RATE_REL_TOL):
                issues.append(
                    Issue(
                        code="stealth_cache_hit",
                        severity="reject",
                        message=(
                            f"Reported prefill_tps ({row.prefill_tps:.3f}) disagrees with "
                            f"fresh/prefill_ms ({expected_prefill_tps:.3f}); possible cached-token inflation."
                        ),
                        source=row.source,
                        line=row.line,
                        details={
                            "phase": row.phase,
                            "index": row.index,
                            "reported": row.prefill_tps,
                            "expected": expected_prefill_tps,
                            "reused": row.reused,
                            "read": row.read,
                        },
                    )
                )

    if row.decode_tps is not None and row.decode_ms > 0.0:
        expected_decode_tps = row.output_tokens * 1000.0 / row.decode_ms
        if not math.isclose(row.decode_tps, expected_decode_tps, rel_tol=RATE_REL_TOL):
            issues.append(
                Issue(
                    code="counter_inconsistency",
                    severity="reject",
                    message=(
                        f"Reported decode_tps ({row.decode_tps:.3f}) disagrees with "
                        f"output_tokens/decode_ms ({expected_decode_tps:.3f})."
                    ),
                    source=row.source,
                    line=row.line,
                    details={"phase": row.phase, "index": row.index},
                )
            )

    # Short sample check on measured and replay rows.
    if row.phase in ("measured", "replay") and (
        row.output_tokens <= 1 or row.output_tokens < options.min_output_tokens
    ):
        issues.append(
            Issue(
                code="short_sample",
                severity="reject",
                message=(
                    f"Sample in phase={row.phase!r} has output_tokens={row.output_tokens} < "
                    f"min_output_tokens={options.min_output_tokens}."
                ),
                source=row.source,
                line=row.line,
                details={
                    "phase": row.phase,
                    "case": row.case,
                    "index": row.index,
                    "output_tokens": row.output_tokens,
                    "limit": row.limit,
                    "finish": row.finish,
                },
            )
        )

    # Cold-prefix strict checks on measured rows.
    if row.phase == "measured":
        if expect_cold:
            if row.prompt_tokens < options.min_cold_input_tokens:
                issues.append(
                    Issue(
                        code="short_sample",
                        severity="reject",
                        message=(
                            f"Cold-prefix sample has prompt_tokens={row.prompt_tokens} < "
                            f"min_cold_input_tokens={options.min_cold_input_tokens}."
                        ),
                        source=row.source,
                        line=row.line,
                        details={"case": row.case, "index": row.index},
                    )
                )
            if row.reused > 0 or row.read != row.prompt_tokens:
                issues.append(
                    Issue(
                        code="stealth_cache_hit",
                        severity="reject",
                        message=(
                            f"Measured cold-prefix sample reused {row.reused} tokens "
                            f"(read={row.read}/{row.prompt_tokens})."
                        ),
                        source=row.source,
                        line=row.line,
                        details={
                            "case": row.case,
                            "index": row.index,
                            "reused": row.reused,
                            "read": row.read,
                            "prompt_tokens": row.prompt_tokens,
                        },
                    )
                )
        # Check concurrency field conflict between row and plan.
        if row.concurrency is not None and row.concurrency != plan_concurrency:
            issues.append(
                Issue(
                    code="concurrency_violation",
                    severity="reject",
                    message=(
                        f"Row concurrency={row.concurrency} conflicts with "
                        f"plan.concurrency={plan_concurrency}."
                    ),
                    source=row.source,
                    line=row.line,
                    details={"index": row.index},
                )
            )

    return issues


def validate_report_integrity(
    report: ParsedReport, *, require_token_ids: bool = False
) -> list[Issue]:
    """Cross-check report-level records: ready vs config, summaries, tokens, traces, duplicate cold hashes."""
    issues: list[Issue] = []

    if report.config is not None and report.ready is not None:
        plan_slots = report.config.policy.concurrency()
        if report.ready.slots != plan_slots:
            issues.append(
                Issue(
                    code="concurrency_violation",
                    severity="reject",
                    message=(
                        f"Ready slots ({report.ready.slots}) differs from "
                        f"plan.concurrency ({plan_slots})."
                    ),
                    source=report.source,
                    line=report.ready.line,
                )
            )
        plan_ctx = report.config.policy.plan.get("context")
        if (
            isinstance(plan_ctx, int)
            and not isinstance(plan_ctx, bool)
            and report.ready.capacity != plan_ctx
        ):
            issues.append(
                Issue(
                    code="policy_mismatch",
                    severity="reject",
                    message=(
                        f"Ready capacity ({report.ready.capacity}) differs from "
                        f"plan.context ({plan_ctx})."
                    ),
                    source=report.source,
                    line=report.ready.line,
                )
            )

    # Verify tokens rows match sample output_sha256 and output_tokens.
    sample_by_key: dict[tuple[int, str], SampleRow] = {}
    for row in report.samples:
        if require_token_ids and (row.index, row.phase) in sample_by_key:
            issues.append(
                Issue(
                    code="duplicate_sample_id",
                    severity="reject",
                    message=f"Repeated {row.phase} sample index {row.index}.",
                    source=report.source,
                    line=row.line,
                )
            )
        sample_by_key[(row.index, row.phase)] = row
    seen_tokens = set()
    for tok in report.tokens:
        key = tok.index, tok.stage
        if require_token_ids and key in seen_tokens:
            issues.append(
                Issue(
                    code="duplicate_output_ids",
                    severity="reject",
                    message=f"Repeated token record for {tok.stage} sample {tok.index}.",
                    source=report.source,
                    line=tok.line,
                )
            )
        seen_tokens.add(key)
        matched = sample_by_key.get(key)
        if matched is None:
            issues.append(
                Issue(
                    code="ignored_record",
                    severity="reject",
                    message=(
                        f"Orphan 'tokens' record for index={tok.index}, stage={tok.stage!r} "
                        "has no matching sample row."
                    ),
                    source=report.source,
                    line=tok.line,
                )
            )
            continue
        recomputed = token_digest(tok.token_ids)
        if len(tok.token_ids) != matched.output_tokens or recomputed != matched.output_sha256:
            issues.append(
                Issue(
                    code="determinism_mismatch",
                    severity="reject",
                    message=(
                        f"Tokens record for index={tok.index} ({tok.stage}) disagrees with "
                        "sample output_tokens/output_sha256."
                    ),
                    source=report.source,
                    line=tok.line,
                    details={
                        "expected_sha256": matched.output_sha256,
                        "recomputed_sha256": recomputed,
                        "expected_len": matched.output_tokens,
                        "actual_len": len(tok.token_ids),
                    },
                )
            )

    if require_token_ids:
        for key, sample in sample_by_key.items():
            if key not in seen_tokens:
                issues.append(
                    Issue(
                        code="missing_output_ids",
                        severity="incomplete",
                        message=f"Missing committed token IDs for {sample.phase} sample {sample.index}.",
                        source=report.source,
                        line=sample.line,
                    )
                )

    # Verify summary rows do not hide failed/dropped runs.
    measured_rows = [row for row in report.samples if row.phase == "measured"]
    by_bucket: dict[tuple[str, int], list[SampleRow]] = {}
    for row in measured_rows:
        by_bucket.setdefault((row.case, row.input_tokens), []).append(row)

    for summary in report.summaries:
        if summary.failed > 0:
            issues.append(
                Issue(
                    code="failure_record",
                    severity="reject",
                    message=(
                        f"Summary record for ({summary.case}, {summary.input_tokens}) "
                        f"reports failed={summary.failed}."
                    ),
                    source=report.source,
                    line=summary.line,
                )
            )
        actual_rows = by_bucket.get((summary.case, summary.input_tokens), [])
        if summary.runs != len(actual_rows):
            issues.append(
                Issue(
                    code="ignored_record",
                    severity="reject",
                    message=(
                        f"Summary for ({summary.case}, {summary.input_tokens}) claims "
                        f"runs={summary.runs}, but raw measured rows={len(actual_rows)}."
                    ),
                    source=report.source,
                    line=summary.line,
                )
            )
        for metric in ("decode_tps", "prefill_tps", "ttft_ms"):
            block = summary.raw.get(metric)
            if isinstance(block, dict):
                metric_n = block.get("n")
                if (
                    isinstance(metric_n, int)
                    and not isinstance(metric_n, bool)
                    and metric_n < summary.runs
                ):
                    issues.append(
                        Issue(
                            code="ignored_record",
                            severity="reject",
                            message=(
                                f"Summary {metric}.n ({metric_n}) < runs ({summary.runs}) for "
                                f"({summary.case}, {summary.input_tokens}); samples were silently dropped."
                            ),
                            source=report.source,
                            line=summary.line,
                        )
                    )

    # Detect duplicate input_sha256 among single-request cold measured rows inside one session.
    plan_concurrency = report.config.policy.concurrency() if report.config is not None else 1
    if plan_concurrency == 1:
        seen_cold_inputs: dict[str, SampleRow] = {}
        for row in measured_rows:
            prev = seen_cold_inputs.get(row.input_sha256)
            if prev is not None:
                issues.append(
                    Issue(
                        code="stealth_cache_hit",
                        severity="reject",
                        message=(
                            f"Duplicate input_sha256 across measured cold runs "
                            f"(index={prev.index} and index={row.index}) within one engine session."
                        ),
                        source=report.source,
                        line=row.line,
                        details={
                            "input_sha256": row.input_sha256,
                            "first_index": prev.index,
                            "duplicate_index": row.index,
                        },
                    )
                )
            else:
                seen_cold_inputs[row.input_sha256] = row

    # Validate trace events & detect stealth prefix reuse in cold-only sessions.
    has_replay = any(row.phase == "replay" for row in report.samples)
    for ev in report.traces:
        raw = ev.raw
        for field_name in (
            "gpu_experts",
            "cpu_experts",
            "tmac_cpu_experts",
            "batch_cached",
            "batch_staged",
            "swapped_experts",
            "ahead_sent",
            "ahead_used",
            "htod_bytes",
            "htod_count",
            "deferred_experts",
            "demand_jobs",
            "demand_h2d",
            "predicted_hits",
            "host_hints",
            "host_correct",
            "runahead_issued",
            "runahead_hit",
            "runahead_waste",
            "runahead_read_bytes",
            "runahead_trips",
        ):
            val = raw.get(field_name)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                issues.append(
                    Issue(
                        code="routing_invariant_error",
                        severity="reject",
                        message=f"Trace event {ev.kind!r} has invalid counter {field_name}={val!r}.",
                        source=ev.source,
                        line=ev.line,
                    )
                )
        proposals = ("runahead_issued", "runahead_hit", "runahead_waste")
        if any(field in raw for field in proposals):
            counts = [raw.get(name) for name in proposals]
            if not all(type(n) is int for n in counts) or (
                ev.kind == "request_done" and counts[1] + counts[2] > counts[0]
            ):
                issues.append(
                    Issue(
                        code="routing_invariant_error",
                        severity="reject",
                        message="Missing or inconsistent cold expert prediction counts.",
                        source=ev.source,
                        line=ev.line,
                    )
                )
        ahead_sent = raw.get("ahead_sent")
        ahead_used = raw.get("ahead_used")
        if (
            isinstance(ahead_sent, int)
            and not isinstance(ahead_sent, bool)
            and isinstance(ahead_used, int)
            and not isinstance(ahead_used, bool)
            and ahead_used > ahead_sent
        ):
            issues.append(
                Issue(
                    code="routing_invariant_error",
                    severity="reject",
                    message=f"Trace event has ahead_used ({ahead_used}) > ahead_sent ({ahead_sent}).",
                    source=ev.source,
                    line=ev.line,
                )
            )
        host_hints = raw.get("host_hints")
        host_correct = raw.get("host_correct")
        if (
            isinstance(host_hints, int)
            and not isinstance(host_hints, bool)
            and isinstance(host_correct, int)
            and not isinstance(host_correct, bool)
            and host_correct > host_hints
        ):
            issues.append(
                Issue(
                    code="routing_invariant_error",
                    severity="reject",
                    message=(
                        f"Trace event has host_correct ({host_correct}) > host_hints ({host_hints})."
                    ),
                    source=ev.source,
                    line=ev.line,
                )
            )
        if not has_replay:
            if ev.kind == "pin_restore":
                reused_val = raw.get("reused", 0)
                if (
                    isinstance(reused_val, int)
                    and not isinstance(reused_val, bool)
                    and reused_val > 0
                ):
                    issues.append(
                        Issue(
                            code="stealth_cache_hit",
                            severity="reject",
                            message=(
                                f"Trace records pin_restore with reused={reused_val} in a "
                                "cold-only session (no replay phase)."
                            ),
                            source=ev.source,
                            line=ev.line,
                        )
                    )
            elif ev.kind == "request_done":
                reused_val = raw.get("reused", 0)
                if (
                    isinstance(reused_val, int)
                    and not isinstance(reused_val, bool)
                    and reused_val > 0
                ):
                    issues.append(
                        Issue(
                            code="stealth_cache_hit",
                            severity="reject",
                            message=(
                                f"Trace request_done reports reused={reused_val} in a "
                                "cold-only session (no replay phase)."
                            ),
                            source=ev.source,
                            line=ev.line,
                        )
                    )

    for size in report.trace_batch_sizes:
        if size >= UPSTREAM_TRACE_DEQUE_MAXLEN:
            issues.append(
                Issue(
                    code="trace_ring_buffer_truncated",
                    severity="limitation",
                    message=(
                        f"Trace batch hit {size} events (>= upstream deque cap "
                        f"{UPSTREAM_TRACE_DEQUE_MAXLEN}); earlier trace events were likely evicted."
                    ),
                    source=report.source,
                )
            )

    return issues
