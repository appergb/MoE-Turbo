"""Single-cohort acceptance evaluation use case (pure domain orchestration)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import SCHEMA_VERSION
from ..domain.models import (
    EXIT_CODES,
    AcceptanceOptions,
    AcceptanceReport,
    ConfigIdentity,
    Issue,
    ParsedReport,
    SampleRow,
    TraceEvent,
    Verdict,
)
from ..domain.policy import (
    validate_cohort_homogeneity,
    validate_report_integrity,
    validate_sample_row,
)
from ..domain.ports import ReportReader
from ..domain.statistics import summarize_latencies, summarize_rates
from .decode import measured_windows

REPLICATION_INPUT_TOKENS = 16384
REPLICATION_OUTPUT_TOKENS = 1024
FULL_CONTEXT_TOKENS = 1048576

REQUIRED_ENV_TELEMETRY = (
    "gpu_tgp_w",
    "power_plan",
    "ram_bandwidth_gb_s",
    "pcie_link",
    "nvme_model",
    "gpu_temp_c",
    "desktop_vram_mib",
)


@dataclass(frozen=True)
class CohortEvaluation:
    report: AcceptanceReport
    parsed: tuple[ParsedReport, ...]
    config: ConfigIdentity | None
    valid_cold_rows: tuple[SampleRow, ...]
    valid_single_decode_rows: tuple[SampleRow, ...]
    valid_replay_rows: tuple[SampleRow, ...]
    valid_concurrent_rows: tuple[SampleRow, ...]


def _compute_verdict(issues: Sequence[Issue]) -> Verdict:
    if any(item.severity == "reject" for item in issues):
        return "fail"
    if any(item.severity == "incomplete" for item in issues):
        return "incomplete"
    return "pass"


def _row_provenance(row: SampleRow, value: float) -> dict[str, Any]:
    return {
        "value": round(value, 4),
        "source": row.source,
        "line": row.line,
        "case": row.case,
        "input": row.input_tokens,
        "run": row.run,
        "index": row.index,
    }


def _summarize_cold_group(rows: Sequence[SampleRow]) -> dict[str, Any]:
    per_run_prefill = [r.read * 1000.0 / r.prefill_ms for r in rows if r.prefill_ms > 0.0]
    total_prompt = sum(r.read for r in rows)
    total_prefill_s = sum(r.prefill_ms for r in rows) / 1000.0
    ttft = [r.ttft_ms for r in rows if r.ttft_ms is not None]
    prefill_ms = [r.prefill_ms for r in rows]
    return {
        "runs": len(rows),
        "total_prompt_tokens": total_prompt,
        "total_prefill_s": round(total_prefill_s, 6),
        "prefill_tps": summarize_rates(
            per_run_prefill,
            total_tokens=total_prompt,
            total_seconds=total_prefill_s,
        ),
        "prefill_ms": summarize_latencies(prefill_ms),
        "ttft_ms": summarize_latencies(ttft),
    }


def _summarize_decode_group(rows: Sequence[SampleRow]) -> dict[str, Any]:
    per_run_decode = [r.output_tokens * 1000.0 / r.decode_ms for r in rows if r.decode_ms > 0.0]
    total_out = sum(r.output_tokens for r in rows)
    total_steps = sum(max(0, r.output_tokens - 1) for r in rows)
    total_decode_s = sum(r.decode_ms for r in rows) / 1000.0

    obs_rates = [
        r.observed_tps for r in rows if r.observed_tps is not None and r.observed_tps > 0.0
    ]
    obs_steps = sum(
        max(0, r.output_tokens - 1)
        for r in rows
        if r.observed_tps is not None and r.observed_tps > 0.0
    )
    obs_s = sum(
        max(0, r.output_tokens - 1) / r.observed_tps
        for r in rows
        if r.observed_tps is not None and r.observed_tps > 0.0
    )

    ttft = [r.ttft_ms for r in rows if r.ttft_ms is not None]
    wall = [r.wall_ms for r in rows]
    gap_p50 = [r.gap_p50_ms for r in rows if r.gap_p50_ms is not None]
    gap_p95 = [r.gap_p95_ms for r in rows if r.gap_p95_ms is not None]
    gap_p99 = [r.gap_p99_ms for r in rows if r.gap_p99_ms is not None]
    finishes: dict[str, int] = defaultdict(int)
    for r in rows:
        finishes[r.finish] += 1

    return {
        "runs": len(rows),
        "finishes": dict(sorted(finishes.items())),
        "total_output_tokens": total_out,
        "total_decode_steps": total_steps,
        "total_decode_s": round(total_decode_s, 6),
        "decode_tps": summarize_rates(
            per_run_decode,
            total_tokens=total_out,
            total_seconds=total_decode_s,
            total_steps=total_steps,
        ),
        "observed_tps": summarize_rates(
            obs_rates,
            total_tokens=obs_steps if obs_s > 0.0 else None,
            total_seconds=obs_s if obs_s > 0.0 else None,
            total_steps=obs_steps if obs_s > 0.0 else None,
        ),
        "ttft_ms": summarize_latencies(ttft),
        "wall_ms": summarize_latencies(wall),
        "gap_ms": {
            "p50_median": round(summarize_latencies(gap_p50)["median"], 4) if gap_p50 else None,
            "p95_max": round(max(gap_p95), 4) if gap_p95 else None,
            "p99_max": round(max(gap_p99), 4) if gap_p99 else None,
        },
    }


def _summarize_routing_rows(rows: Sequence[SampleRow]) -> dict[str, Any]:
    hits = sum(r.expert_hits for r in rows)
    reqs = sum(r.expert_requests for r in rows)
    acc = sum(r.accepted for r in rows)
    off = sum(r.offered for r in rows)
    out = sum(r.output_tokens for r in rows)
    per_run_hit = [r.expert_hits / r.expert_requests for r in rows if r.expert_requests > 0]
    per_run_acc = [r.accepted / r.offered for r in rows if r.offered > 0]
    return {
        "runs": len(rows),
        "expert_hits": hits,
        "expert_requests": reqs,
        "expert_hit_rate": round(hits / reqs, 6) if reqs > 0 else None,
        "expert_hit_rate_per_run": summarize_rates(per_run_hit) if per_run_hit else None,
        "drafts_accepted": acc,
        "drafts_offered": off,
        "draft_accept_rate": round(acc / off, 6) if off > 0 else None,
        "draft_accept_rate_per_run": summarize_rates(per_run_acc) if per_run_acc else None,
        "accepted_per_output_token": round(acc / out, 6) if out > 0 and off > 0 else None,
    }


def _summarize_traces(traces: Sequence[TraceEvent]) -> dict[str, Any]:
    if not traces:
        return {"events": 0}
    by_kind: dict[str, int] = defaultdict(int)
    request_done: list[dict[str, Any]] = []
    decode_windows: list[dict[str, Any]] = []
    dispatch_summaries: list[dict[str, Any]] = []
    pin_restores: list[dict[str, Any]] = []

    for ev in traces:
        by_kind[ev.kind] += 1
        if ev.kind == "request_done":
            request_done.append(ev.raw)
        elif ev.kind == "decode_window":
            decode_windows.append(ev.raw)
        elif ev.kind == "dispatch_summary":
            dispatch_summaries.append(ev.raw)
        elif ev.kind == "pin_restore":
            pin_restores.append(ev.raw)

    def _sum_int(events: Sequence[dict[str, Any]], key: str) -> int:
        return sum(
            v for e in events if isinstance((v := e.get(key)), int) and not isinstance(v, bool)
        )

    def _sum_float(events: Sequence[dict[str, Any]], key: str) -> float:
        return sum(
            float(v)
            for e in events
            if isinstance((v := e.get(key)), (int, float)) and not isinstance(v, bool)
        )

    def _agg_block(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not events:
            return {"count": 0}
        gpu_exp = _sum_int(events, "gpu_experts")
        cpu_exp = _sum_int(events, "cpu_experts")
        tot_exp = gpu_exp + cpu_exp
        ahead_sent = _sum_int(events, "ahead_sent")
        ahead_used = _sum_int(events, "ahead_used")
        host_hints = _sum_int(events, "host_hints")
        host_correct = _sum_int(events, "host_correct")
        nominated = _sum_int(events, "runahead_issued")
        matched = _sum_int(events, "runahead_hit")
        unused = _sum_int(events, "runahead_waste")
        resolved = matched + unused
        rss_vals = [
            float(v)
            for e in events
            if isinstance((v := e.get("rss_mib")), (int, float)) and not isinstance(v, bool)
        ]
        swap_vals = [
            float(v)
            for e in events
            if isinstance((v := e.get("swap_used_mib")), (int, float)) and not isinstance(v, bool)
        ]
        return {
            "count": len(events),
            "gpu_experts": gpu_exp,
            "cpu_experts": cpu_exp,
            "tmac_cpu_experts": _sum_int(events, "tmac_cpu_experts"),
            "expert_vram_hit_rate": round(gpu_exp / tot_exp, 6) if tot_exp > 0 else None,
            "batch_cached": _sum_int(events, "batch_cached"),
            "batch_staged": _sum_int(events, "batch_staged"),
            "swapped_experts": _sum_int(events, "swapped_experts"),
            "ahead_sent": ahead_sent,
            "ahead_used": ahead_used,
            "ahead_use_rate": round(ahead_used / ahead_sent, 6) if ahead_sent > 0 else None,
            "htod_bytes": _sum_int(events, "htod_bytes"),
            "htod_count": _sum_int(events, "htod_count"),
            "deferred_experts": _sum_int(events, "deferred_experts"),
            "demand_jobs": _sum_int(events, "demand_jobs"),
            "demand_h2d": _sum_int(events, "demand_h2d"),
            "predicted_hits": _sum_int(events, "predicted_hits"),
            "host_hints": host_hints,
            "host_correct": host_correct,
            "host_hint_accuracy": round(host_correct / host_hints, 6) if host_hints > 0 else None,
            "runahead_issued": nominated,
            "runahead_hit": matched,
            "runahead_waste": unused,
            "runahead_route_match_rate": round(matched / resolved, 6) if resolved else None,
            "runahead_hint_bytes": _sum_int(events, "runahead_read_bytes"),
            "runahead_trips": _sum_int(events, "runahead_trips"),
            "cpu_ms_total": round(_sum_float(events, "cpu_ms"), 4),
            "route_wait_ms_total": round(_sum_float(events, "route_wait_ms"), 4),
            "stage_wait_ms_total": round(_sum_float(events, "stage_wait_ms"), 4),
            "rss_mib_max": round(max(rss_vals), 2) if rss_vals else None,
            "swap_used_mib_max": round(max(swap_vals), 2) if swap_vals else None,
        }

    return {
        "events": len(traces),
        "kinds": dict(sorted(by_kind.items())),
        "request_done": _agg_block(request_done),
        "decode_window": _agg_block(decode_windows),
        "pin_restores": len(pin_restores),
        "dispatch_summaries": dispatch_summaries,
    }


def _check_determinism_within(rows: Sequence[SampleRow]) -> tuple[dict[str, Any], list[Issue]]:
    """Verify identical (case, input_sha256, limit) rows yield identical output_sha256/finish."""
    groups: dict[tuple[str, str, int], list[SampleRow]] = defaultdict(list)
    for r in rows:
        groups[(r.case, r.input_sha256, r.limit)].append(r)

    checked = 0
    matched = 0
    mismatches: list[dict[str, Any]] = []
    issues: list[Issue] = []

    for (case, input_sha, limit), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        anchor = members[0]
        for other in members[1:]:
            checked += 1
            if (
                other.output_sha256 == anchor.output_sha256
                and other.output_tokens == anchor.output_tokens
                and other.finish == anchor.finish
            ):
                matched += 1
            else:
                detail = {
                    "case": case,
                    "input_sha256": input_sha,
                    "limit": limit,
                    "anchor": {
                        "source": anchor.source,
                        "line": anchor.line,
                        "phase": anchor.phase,
                        "index": anchor.index,
                        "output_sha256": anchor.output_sha256,
                        "output_tokens": anchor.output_tokens,
                        "finish": anchor.finish,
                    },
                    "other": {
                        "source": other.source,
                        "line": other.line,
                        "phase": other.phase,
                        "index": other.index,
                        "output_sha256": other.output_sha256,
                        "output_tokens": other.output_tokens,
                        "finish": other.finish,
                    },
                }
                mismatches.append(detail)
                issues.append(
                    Issue(
                        code="determinism_mismatch",
                        severity="reject",
                        message=(
                            f"Output hash/length/finish mismatch for identical input "
                            f"case={case!r} ({anchor.phase} vs {other.phase})."
                        ),
                        source=other.source,
                        line=other.line,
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


def _evaluate_concurrent(
    rows: Sequence[SampleRow], configured_slots: int
) -> tuple[dict[str, Any], list[Issue]]:
    issues: list[Issue] = []
    if not rows:
        return {
            "configured_slots": configured_slots,
            "runs": 0,
            "not_single_request": True,
            "waves": [],
            "aggregate_wall_decode_tps": None,
            "per_request_decode_tps": summarize_rates([]),
        }, issues

    waves_map: dict[tuple[str, str], list[SampleRow]] = defaultdict(list)
    missing_wave_rows: list[SampleRow] = []
    for r in rows:
        if r.concurrent_group is not None:
            waves_map[(r.source, r.concurrent_group)].append(r)
        else:
            missing_wave_rows.append(r)

    if missing_wave_rows:
        issues.append(
            Issue(
                code="concurrency_violation",
                severity="reject",
                message=(
                    f"{len(missing_wave_rows)} measured row(s) ran under concurrency={configured_slots} "
                    "without concurrent_group/slot wave metadata; sequential runs under --batch > 1 "
                    "are neither valid single-request baselines nor valid concurrent throughput."
                ),
                source=missing_wave_rows[0].source,
                line=missing_wave_rows[0].line,
            )
        )

    wave_summaries: list[dict[str, Any]] = []
    total_wave_tokens = 0
    total_wave_wall_s = 0.0
    valid_wave_rows: list[SampleRow] = []

    for (source, group_id), members in sorted(waves_map.items()):
        slots = {r.slot for r in members if r.slot is not None}
        if len(members) < 2 or len(slots) < 2:
            issues.append(
                Issue(
                    code="concurrency_violation",
                    severity="reject",
                    message=(
                        f"Concurrent group {group_id!r} has only {len(members)} request(s) / "
                        f"{len(slots)} distinct slot(s); cannot verify concurrency >= 2."
                    ),
                    source=source,
                    line=members[0].line,
                )
            )
            continue

        # Determine wave wall span and verify genuine temporal overlap.
        has_intervals = all(
            r.wall_start_ms is not None and r.wall_end_ms is not None for r in members
        )
        overlap_verified = False
        wave_wall_ms: float | None = None
        if has_intervals:
            intervals = sorted((float(r.wall_start_ms), float(r.wall_end_ms)) for r in members)
            if any(end <= start for start, end in intervals):
                issues.append(
                    Issue(
                        code="invalid_timing",
                        severity="reject",
                        message=f"Concurrent group {group_id!r} has wall_end_ms <= wall_start_ms.",
                        source=source,
                        line=members[0].line,
                    )
                )
                continue
            # Check that at least two requests overlapped in wall time.
            for idx in range(len(intervals) - 1):
                if intervals[idx][1] > intervals[idx + 1][0]:
                    overlap_verified = True
                    break
            if not overlap_verified:
                issues.append(
                    Issue(
                        code="concurrency_violation",
                        severity="reject",
                        message=(
                            f"Concurrent group {group_id!r} requests did not overlap in wall time "
                            "(executed sequentially)."
                        ),
                        source=source,
                        line=members[0].line,
                    )
                )
                continue
            wave_wall_ms = max(end for _, end in intervals) - min(start for start, _ in intervals)
        else:
            explicit_walls = {r.group_wall_ms for r in members if r.group_wall_ms is not None}
            if len(explicit_walls) == 1:
                candidate_wall = next(iter(explicit_walls))
                if candidate_wall > 0.0:
                    wave_wall_ms = candidate_wall
            if wave_wall_ms is None:
                issues.append(
                    Issue(
                        code="concurrency_violation",
                        severity="reject",
                        message=(
                            f"Concurrent group {group_id!r} lacks wall_start_ms/wall_end_ms "
                            "or consistent positive group_wall_ms."
                        ),
                        source=source,
                        line=members[0].line,
                    )
                )
                continue

        wave_tokens = sum(r.output_tokens for r in members)
        wave_wall_s = wave_wall_ms / 1000.0
        agg_tps = wave_tokens / wave_wall_s
        total_wave_tokens += wave_tokens
        total_wave_wall_s += wave_wall_s
        valid_wave_rows.extend(members)
        per_req = _summarize_decode_group(members)
        wave_summaries.append(
            {
                "source": source,
                "group": group_id,
                "requests": len(members),
                "distinct_slots": len(slots),
                "overlap_verified": overlap_verified,
                "wave_wall_s": round(wave_wall_s, 6),
                "total_output_tokens": wave_tokens,
                "aggregate_wall_decode_tps": round(agg_tps, 4),
                "per_request_decode_tps": per_req["decode_tps"],
                "ttft_ms": per_req["ttft_ms"],
                "gap_ms": per_req["gap_ms"],
            }
        )

    agg_overall = (
        round(total_wave_tokens / total_wave_wall_s, 4) if total_wave_wall_s > 0.0 else None
    )
    per_req_all = _summarize_decode_group(valid_wave_rows) if valid_wave_rows else None
    return (
        {
            "configured_slots": configured_slots,
            "runs": len(valid_wave_rows),
            "not_single_request": True,
            "waves": wave_summaries,
            "total_output_tokens": total_wave_tokens,
            "total_wave_wall_s": round(total_wave_wall_s, 6),
            "aggregate_wall_decode_tps": agg_overall,
            "per_request_decode_tps": (
                per_req_all["decode_tps"] if per_req_all is not None else summarize_rates([])
            ),
            "ttft_ms": (
                per_req_all["ttft_ms"] if per_req_all is not None else summarize_latencies([])
            ),
        },
        issues,
    )


def _collect_limitations(
    parsed_reports: Sequence[ParsedReport],
    config: ConfigIdentity | None,
    cold_rows: Sequence[SampleRow],
    decode_rows: Sequence[SampleRow],
    replay_rows: Sequence[SampleRow],
    concurrent_rows: Sequence[SampleRow],
    warmup_count: int,
    options: AcceptanceOptions,
) -> list[Issue]:
    limitations: list[Issue] = []

    def add(code: str, message: str, details: dict[str, Any] | None = None) -> None:
        limitations.append(
            Issue(code=code, severity="limitation", message=message, details=details or {})
        )

    if config is not None:
        if config.synthetic:
            add(
                "synthetic_fixture_data",
                "Report is marked synthetic=true; validates tool logic only and is NOT real hardware evidence.",
            )
        if config.weights_sha256 is None:
            add(
                "missing_weights_digest",
                "Config records model ID string only, without weights_sha256 (and draft_sha256 when using DFlash2).",
            )
        if config.policy.plan.get("draft") == "dflash2" and config.draft_sha256 is None:
            add(
                "missing_draft_digest",
                "Plan enables draft='dflash2' without recording draft_sha256 in config.",
            )
        if config.sampling is None and all(r.temperature is None for r in decode_rows):
            add(
                "sampling_not_recorded",
                "Sampling parameters (temperature/top_p/top_k) are not recorded in config or rows; determinism relies on runner convention.",
            )
        missing_env = [k for k in REQUIRED_ENV_TELEMETRY if k not in config.environment]
        if missing_env:
            add(
                "missing_environment_telemetry",
                "ACCEPTANCE.md comparability telemetry missing from config.environment: "
                + ", ".join(missing_env)
                + ".",
                {"missing_fields": missing_env},
            )
        if config.policy.prefix_mib() > 0 and cold_rows:
            add(
                "prefix_cache_enabled_during_cold_test",
                f"plan.prefix_mib={config.policy.prefix_mib()} was enabled during cold-prefix runs; "
                "even with reused=0, prefix capture overhead and cross-trial reuse risk apply.",
            )
        if config.policy.diagnostic():
            add(
                "diagnostic_trace_overhead",
                "plan.diagnostic=True (--trace-events) was active during timed runs; verify throughput with telemetry off.",
            )
        if config.policy.concurrency() > 1:
            add(
                "batch_expert_counters_partial",
                "The batch adapter uses thread-local completion records. BDONE does not report "
                "per-slot expert counters for its decode leg, so admission counters are not a batch hit rate.",
            )

    if any(r.case == "tool" for r in cold_rows):
        add(
            "shared_tool_prefix_risk",
            "Task 'tool' shares the system/tool declaration prefix across trials in one process; "
            "confirm cache isolation between cold-prefix trials.",
        )

    if cold_rows:
        max_cold_in = max(r.input_tokens for r in cold_rows)
        if max_cold_in < REPLICATION_INPUT_TOKENS:
            add(
                "below_replication_input_length",
                f"Maximum cold input is {max_cold_in} tokens (< {REPLICATION_INPUT_TOKENS} ACCEPTANCE.md replication point).",
            )
        if max_cold_in < FULL_CONTEXT_TOKENS:
            add(
                "not_1m_end_to_end_evidence",
                f"Maximum cold input is {max_cold_in} tokens; does not prove 1M ({FULL_CONTEXT_TOKENS}) end-to-end acceptance.",
            )

    if decode_rows:
        add(
            "decode_first_token_boundary",
            "PolyStrata decode_ms starts after prefill logits are ready: token 1 uses only sampling while tokens 2..n run n-1 decode forward steps. Both total_tokens_per_s (n/decode_s) and total_steps_per_s ((n-1)/decode_s) are reported.",
        )
        max_out = max(r.output_tokens for r in decode_rows)
        if max_out < REPLICATION_OUTPUT_TOKENS:
            add(
                "below_replication_output_length",
                f"Maximum output is {max_out} tokens (< {REPLICATION_OUTPUT_TOKENS} ACCEPTANCE.md replication target).",
            )
        if any(r.expert_requests > 0 for r in decode_rows) and not any(
            ev.kind == "decode_window" for rep in parsed_reports for ev in rep.traces
        ):
            add(
                "expert_counters_whole_request",
                "DONE expert_hits/expert_requests span the full request without decode_window TTRACE breakdown.",
            )

    if warmup_count < options.min_warmup:
        add(
            "insufficient_warmup",
            f"Observed {warmup_count} warmup sample(s) (< recommended {options.min_warmup}).",
        )

    if warmup_count > 0 and replay_rows and any(r.replay_source_phase is None for r in replay_rows):
        add(
            "warmup_replay_ambiguity",
            "Report has both warmup and replay rows without replay_source_phase; "
            "windows/launch/__main__.py emits replay rows after warmup as well as measured stages.",
        )

    if cold_rows or decode_rows or concurrent_rows:
        add(
            "performance_only_no_quality_gate",
            "Performance JSONL does not establish BF16/FP16 logit, greedy token, or paired task quality parity; "
            "run verification.reference separately.",
        )

    return limitations


def _check_gates(
    cold_by_length: dict[int, dict[str, Any]],
    decode_by_length: dict[int, dict[str, Any]],
    options: AcceptanceOptions,
) -> tuple[dict[str, Any], list[Issue]]:
    issues: list[Issue] = []
    if options.min_prefill_tps is None and options.min_decode_tps is None:
        return {"configured": False}, issues

    lengths = sorted(set(cold_by_length) | set(decode_by_length))
    if options.target_input_length is not None:
        lengths = [options.target_input_length]

    per_length: dict[str, Any] = {}
    if not lengths:
        issues.append(
            Issue(
                code="missing_gate_data",
                severity="incomplete",
                message="Performance thresholds were configured, but no valid single-request cold/decode samples exist.",
            )
        )
        return {"configured": True, "per_length": per_length}, issues

    for length in lengths:
        entry: dict[str, Any] = {"input_tokens": length}
        if options.min_prefill_tps is not None:
            cold_block = cold_by_length.get(length)
            if not cold_block or cold_block["runs"] == 0:
                entry["prefill_pass"] = False
                issues.append(
                    Issue(
                        code="missing_gate_data",
                        severity="incomplete",
                        message=f"No valid cold-prefix samples at input={length} to check --min-prefill-tps={options.min_prefill_tps}.",
                    )
                )
            else:
                # Check balanced task mean (if multi-task) and pooled total tok/s (never peak!).
                bal_mean = cold_block["balanced_prefill_tps_mean"]
                tot_tps = cold_block["pooled"]["prefill_tps"]["total_tokens_per_s"]
                passed = (
                    bal_mean is not None
                    and tot_tps is not None
                    and bal_mean >= options.min_prefill_tps
                    and tot_tps >= options.min_prefill_tps
                )
                entry["prefill_pass"] = passed
                entry["prefill_balanced_mean"] = bal_mean
                entry["prefill_total_tps"] = tot_tps
                entry["prefill_threshold"] = options.min_prefill_tps
                if not passed:
                    issues.append(
                        Issue(
                            code="threshold_not_met",
                            severity="reject",
                            message=(
                                f"Cold prefill at input={length} failed threshold "
                                f"{options.min_prefill_tps} tok/s "
                                f"(balanced_mean={bal_mean}, total={tot_tps})."
                            ),
                            details=entry,
                        )
                    )
        if options.min_decode_tps is not None:
            dec_block = decode_by_length.get(length)
            if not dec_block or dec_block["runs"] == 0:
                entry["decode_pass"] = False
                issues.append(
                    Issue(
                        code="missing_gate_data",
                        severity="incomplete",
                        message=f"No valid single-request decode samples at input={length} to check --min-decode-tps={options.min_decode_tps}.",
                    )
                )
            else:
                bal_mean = dec_block["balanced_decode_tps_mean"]
                tot_tps = dec_block["pooled"]["decode_tps"]["total_tokens_per_s"]
                passed = (
                    bal_mean is not None
                    and tot_tps is not None
                    and bal_mean >= options.min_decode_tps
                    and tot_tps >= options.min_decode_tps
                )
                entry["decode_pass"] = passed
                entry["decode_balanced_mean"] = bal_mean
                entry["decode_total_tps"] = tot_tps
                entry["decode_threshold"] = options.min_decode_tps
                if not passed:
                    issues.append(
                        Issue(
                            code="threshold_not_met",
                            severity="reject",
                            message=(
                                f"Single-request decode at input={length} failed threshold "
                                f"{options.min_decode_tps} tok/s "
                                f"(balanced_mean={bal_mean}, total={tot_tps})."
                            ),
                            details=entry,
                        )
                    )
        per_length[str(length)] = entry

    return {
        "configured": True,
        "min_prefill_tps": options.min_prefill_tps,
        "min_decode_tps": options.min_decode_tps,
        "target_input_length": options.target_input_length,
        "same_policy_cohort_enforced": True,
        "per_length": per_length,
    }, issues


def evaluate_cohort(
    paths: Sequence[Path],
    reader: ReportReader,
    options: AcceptanceOptions,
) -> CohortEvaluation:
    """Evaluate one or more JSONL reports belonging to a single hardware/model/policy cohort."""
    options.validate()
    parsed = tuple(reader.read(p, max_record_bytes=options.max_record_bytes) for p in paths)
    issues: list[Issue] = []
    for rep in parsed:
        issues.extend(rep.issues)

    config, homo_issues = validate_cohort_homogeneity(parsed)
    issues.extend(homo_issues)

    for rep in parsed:
        issues.extend(validate_report_integrity(rep, require_token_ids=options.require_token_ids))

    plan_concurrency = config.policy.concurrency() if config is not None else 1
    if options.production_only and (
        (config is not None and config.policy.diagnostic()) or any(rep.traces for rep in parsed)
    ):
        issues.append(
            Issue(
                code="diagnostic_schedule",
                severity="reject",
                message="Production throughput requires a run without diagnostic tracing.",
            )
        )
    if config is not None and options.strict_cold_plan and config.policy.prefix_mib() > 0:
        issues.append(
            Issue(
                code="stealth_cache_hit",
                severity="reject",
                message=(
                    f"--strict-cold-plan forbids plan.prefix_mib={config.policy.prefix_mib()} > 0."
                ),
            )
        )

    valid_cold_rows: list[SampleRow] = []
    valid_single_decode_rows: list[SampleRow] = []
    valid_replay_rows: list[SampleRow] = []
    valid_concurrent_rows: list[SampleRow] = []
    warmup_rows: list[SampleRow] = []
    all_valid_det_rows: list[SampleRow] = []
    all_traces: list[TraceEvent] = []

    for rep in parsed:
        all_traces.extend(rep.traces)
        for row in rep.samples:
            is_concurrent = (
                plan_concurrency > 1
                or (row.concurrency is not None and row.concurrency > 1)
                or row.concurrent_group is not None
            )
            expect_cold = row.phase == "measured" and not is_concurrent
            row_issues = validate_sample_row(
                row,
                options=options,
                plan_concurrency=plan_concurrency,
                expect_cold=expect_cold,
            )
            issues.extend(row_issues)
            has_reject = any(i.severity == "reject" for i in row_issues)
            if row.phase == "warmup":
                warmup_rows.append(row)
                continue
            if has_reject:
                continue

            all_valid_det_rows.append(row)
            if row.phase == "replay":
                valid_replay_rows.append(row)
            elif is_concurrent:
                valid_concurrent_rows.append(row)
            else:
                if row.reused == 0 and row.read == row.prompt_tokens and row.prefill_ms > 0.0:
                    valid_cold_rows.append(row)
                valid_single_decode_rows.append(row)

    # Check if there are zero measured rows across the entire cohort.
    total_measured_raw = sum(1 for rep in parsed for row in rep.samples if row.phase == "measured")
    if total_measured_raw == 0:
        issues.append(
            Issue(
                code="no_measured_samples",
                severity="incomplete",
                message="No 'measured' sample rows found in the provided report(s).",
            )
        )

    # Stratify cold_prefix by input length and (case, input).
    cold_by_bucket: dict[tuple[str, int], list[SampleRow]] = defaultdict(list)
    cold_by_len_raw: dict[int, list[SampleRow]] = defaultdict(list)
    for r in valid_cold_rows:
        cold_by_bucket[(r.case, r.input_tokens)].append(r)
        cold_by_len_raw[r.input_tokens].append(r)

    cold_by_length: dict[int, dict[str, Any]] = {}
    for length, lrows in sorted(cold_by_len_raw.items()):
        by_case = defaultdict(list)
        for r in lrows:
            by_case[r.case].append(r)
        case_summaries = {
            case: _summarize_cold_group(crows) for case, crows in sorted(by_case.items())
        }
        case_means = [
            summary["prefill_tps"]["repeat_mean"]
            for summary in case_summaries.values()
            if summary["prefill_tps"]["repeat_mean"] is not None
        ]
        cold_by_length[length] = {
            "input_tokens": length,
            "runs": len(lrows),
            "cases": case_summaries,
            "balanced_prefill_tps_mean": round(fmean(case_means), 4) if case_means else None,
            "pooled": _summarize_cold_group(lrows),
        }

    # Stratify single_decode by input length and (case, input); enforce EOS separation.
    dec_by_bucket: dict[tuple[str, int], list[SampleRow]] = defaultdict(list)
    dec_by_len_raw: dict[int, list[SampleRow]] = defaultdict(list)
    for r in valid_single_decode_rows:
        dec_by_bucket[(r.case, r.input_tokens)].append(r)
        dec_by_len_raw[r.input_tokens].append(r)

    for (case, length), brows in sorted(dec_by_bucket.items()):
        finishes = {r.finish for r in brows}
        if len(finishes) > 1:
            if options.allow_eos_mix:
                issues.append(
                    Issue(
                        code="eos_mode_mixed",
                        severity="limitation",
                        message=(
                            f"Bucket ({case}, input={length}) mixes finish modes {sorted(finishes)} "
                            "(allowed via --allow-eos-mix)."
                        ),
                    )
                )
            else:
                issues.append(
                    Issue(
                        code="eos_mode_mixed",
                        severity="reject",
                        message=(
                            f"Bucket ({case}, input={length}) mixes fixed-length ('length') and "
                            "natural EOS ('stop') completions; separate them per ACCEPTANCE.md."
                        ),
                    )
                )
        if len(brows) < options.min_repeats:
            issues.append(
                Issue(
                    code="insufficient_repeats",
                    severity="incomplete",
                    message=(
                        f"Bucket ({case}, input={length}) has {len(brows)} valid repeat(s) "
                        f"(< --min-repeats {options.min_repeats})."
                    ),
                    details={"case": case, "input": length, "runs": len(brows)},
                )
            )
        if len(brows) < 2:
            issues.append(
                Issue(
                    code="missing_confidence_interval",
                    severity="limitation",
                    message=(
                        f"Bucket ({case}, input={length}) has only {len(brows)} run; "
                        "95% confidence interval cannot be estimated."
                    ),
                )
            )

    decode_by_length: dict[int, dict[str, Any]] = {}
    for length, lrows in sorted(dec_by_len_raw.items()):
        by_case = defaultdict(list)
        for r in lrows:
            by_case[r.case].append(r)
        case_summaries = {
            case: _summarize_decode_group(crows) for case, crows in sorted(by_case.items())
        }
        case_means = [
            summary["decode_tps"]["repeat_mean"]
            for summary in case_summaries.values()
            if summary["decode_tps"]["repeat_mean"] is not None
        ]
        decode_by_length[length] = {
            "input_tokens": length,
            "runs": len(lrows),
            "cases": case_summaries,
            "balanced_decode_tps_mean": round(fmean(case_means), 4) if case_means else None,
            "pooled": _summarize_decode_group(lrows),
        }

    # Replay section (strictly isolated).
    replay_reused = sum(r.reused for r in valid_replay_rows)
    replay_read = sum(r.read for r in valid_replay_rows)
    replay_prompt = sum(r.prompt_tokens for r in valid_replay_rows)
    replay_decode_summary = _summarize_decode_group(valid_replay_rows)
    replay_section = {
        "runs": len(valid_replay_rows),
        "total_prompt_tokens": replay_prompt,
        "total_reused_tokens": replay_reused,
        "total_read_tokens": replay_read,
        "reuse_ratio": round(replay_reused / replay_prompt, 6) if replay_prompt > 0 else None,
        "prefill_ms": summarize_latencies([r.prefill_ms for r in valid_replay_rows]),
        "ttft_ms": replay_decode_summary["ttft_ms"],
        "decode_tps": replay_decode_summary["decode_tps"],
        "observed_tps": replay_decode_summary["observed_tps"],
    }

    # Concurrent section (strictly isolated).
    concurrent_section, conc_issues = _evaluate_concurrent(valid_concurrent_rows, plan_concurrency)
    issues.extend(conc_issues)
    if valid_concurrent_rows and len(valid_concurrent_rows) < options.min_repeats:
        issues.append(
            Issue(
                code="insufficient_repeats",
                severity="incomplete",
                message=(
                    f"Concurrent measured rows ({len(valid_concurrent_rows)}) < "
                    f"--min-repeats {options.min_repeats}."
                ),
            )
        )

    # Peak section (strictly isolated, NEVER used for gates).
    cold_prefill_peak = None
    if valid_cold_rows:
        best = max(valid_cold_rows, key=lambda r: r.read * 1000.0 / r.prefill_ms)
        cold_prefill_peak = _row_provenance(best, best.read * 1000.0 / best.prefill_ms)
    single_decode_peak = None
    if valid_single_decode_rows:
        best = max(valid_single_decode_rows, key=lambda r: r.output_tokens * 1000.0 / r.decode_ms)
        single_decode_peak = _row_provenance(best, best.output_tokens * 1000.0 / best.decode_ms)
    obs_candidates = [
        r for r in valid_single_decode_rows if r.observed_tps is not None and r.observed_tps > 0.0
    ]
    single_obs_peak = None
    if obs_candidates:
        best = max(obs_candidates, key=lambda r: float(r.observed_tps))
        single_obs_peak = _row_provenance(best, float(best.observed_tps))
    replay_prefill_peak = None
    replay_fresh_rows = [r for r in valid_replay_rows if r.read > 0 and r.prefill_ms > 0.0]
    if replay_fresh_rows:
        best = max(replay_fresh_rows, key=lambda r: r.read * 1000.0 / r.prefill_ms)
        replay_prefill_peak = _row_provenance(best, best.read * 1000.0 / best.prefill_ms)
    conc_agg_peak = None
    if concurrent_section["waves"]:
        best_wave = max(
            concurrent_section["waves"], key=lambda w: float(w["aggregate_wall_decode_tps"])
        )
        conc_agg_peak = {
            "value": best_wave["aggregate_wall_decode_tps"],
            "source": best_wave["source"],
            "group": best_wave["group"],
            "requests": best_wave["requests"],
        }

    peak_section = {
        "not_for_baseline_gate": True,
        "cold_prefill_tps": cold_prefill_peak,
        "single_decode_tps": single_decode_peak,
        "single_observed_tps": single_obs_peak,
        "replay_prefill_tps": replay_prefill_peak,
        "concurrent_aggregate_decode_tps": conc_agg_peak,
    }

    # Determinism check across rows in cohort (including measured vs replay).
    if options.check_determinism:
        det_section, det_issues = _check_determinism_within(all_valid_det_rows)
        issues.extend(det_issues)
    else:
        det_section = {
            "checked_pairs": 0,
            "matched_pairs": 0,
            "mismatched_pairs": 0,
            "mismatches": [],
            "disabled": True,
        }

    # Warmup requirement check.
    if options.require_warmup and len(warmup_rows) < options.min_warmup:
        issues.append(
            Issue(
                code="insufficient_warmup",
                severity="incomplete",
                message=(
                    f"Warmup count ({len(warmup_rows)}) < required --min-warmup {options.min_warmup}."
                ),
            )
        )

    # Performance gate check (same policy cohort, never peak/replay/concurrent).
    gates_section, gate_issues = _check_gates(cold_by_length, decode_by_length, options)
    issues.extend(gate_issues)

    # Evidence limitations.
    limitations = _collect_limitations(
        parsed,
        config,
        valid_cold_rows,
        valid_single_decode_rows,
        valid_replay_rows,
        valid_concurrent_rows,
        len(warmup_rows),
        options,
    )
    issues.extend(limitations)

    rejections = [i.to_dict() for i in issues if i.severity == "reject"]
    incompletes = [i.to_dict() for i in issues if i.severity == "incomplete"]
    limitation_dicts: list[dict[str, Any]] = []
    seen_lim: set[tuple[str, str]] = set()
    for i in issues:
        if i.severity == "limitation":
            key = (i.code, i.message)
            if key not in seen_lim:
                seen_lim.add(key)
                limitation_dicts.append(i.to_dict())

    verdict = _compute_verdict(issues)
    payload: dict[str, Any] = {
        "files": [rep.source for rep in parsed],
        "cohort": config.to_dict() if config is not None else None,
        "accounting": {
            "files": len(parsed),
            "total_non_empty_lines": sum(rep.total_lines for rep in parsed),
            "warmup_rows": len(warmup_rows),
            "measured_rows_raw": total_measured_raw,
            "valid_cold_prefix_rows": len(valid_cold_rows),
            "valid_single_decode_rows": len(valid_single_decode_rows),
            "valid_replay_rows": len(valid_replay_rows),
            "valid_concurrent_rows": len(valid_concurrent_rows),
            "progress_rows": sum(rep.progress_count for rep in parsed),
            "token_rows": sum(len(rep.tokens) for rep in parsed),
            "trace_events": len(all_traces),
            "summary_rows": sum(len(rep.summaries) for rep in parsed),
        },
        "cold_prefix": {
            "runs": len(valid_cold_rows),
            "overall": _summarize_cold_group(valid_cold_rows),
            "by_input_length": {str(k): v for k, v in cold_by_length.items()},
        },
        "single_decode": {
            "runs": len(valid_single_decode_rows),
            "overall": _summarize_decode_group(valid_single_decode_rows),
            "by_input_length": {str(k): v for k, v in decode_by_length.items()},
        },
        "peak": peak_section,
        "replay": replay_section,
        "concurrent": concurrent_section,
        "determinism": det_section,
        "routing": {
            "single_decode": _summarize_routing_rows(valid_single_decode_rows),
            "replay": _summarize_routing_rows(valid_replay_rows),
            "concurrent": _summarize_routing_rows(valid_concurrent_rows),
            "trace": _summarize_traces(all_traces),
            "measured_windows": measured_windows(valid_single_decode_rows, all_traces),
        },
        "gates": gates_section,
        "rejections": rejections,
        "incomplete_reasons": incompletes,
        "evidence_limitations": limitation_dicts,
    }
    report = AcceptanceReport(
        schema_version=SCHEMA_VERSION,
        command="evaluate",
        verdict=verdict,
        exit_code=EXIT_CODES[verdict],
        payload=payload,
    )
    return CohortEvaluation(
        report=report,
        parsed=parsed,
        config=config,
        valid_cold_rows=tuple(valid_cold_rows),
        valid_single_decode_rows=tuple(valid_single_decode_rows),
        valid_replay_rows=tuple(valid_replay_rows),
        valid_concurrent_rows=tuple(valid_concurrent_rows),
    )
