"""Strict JSONL parser and byte-for-byte SHA-256 parity comparator."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from ..domain.models import (
    ArmRunOutput,
    AssumptionItem,
    CaseResultRecord,
    CompareArm,
    CompareReport,
    ParityMismatch,
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class JsonlParseError(ValueError):
    """Raised when real_weight_cpu_bench JSONL output is malformed or incomplete."""


def parse_jsonl_output(
    arm: CompareArm,
    jsonl_text: str,
    *,
    wall_seconds: float,
) -> ArmRunOutput:
    """Parse and validate JSONL output emitted by one independent benchmark process."""
    session_meta: dict[str, Any] | None = None
    session_summary: dict[str, Any] | None = None
    cases: list[CaseResultRecord] = []

    for line_no, raw_line in enumerate(jsonl_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JsonlParseError(
                f"arm {arm.arm_id}: invalid JSON on line {line_no}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise JsonlParseError(f"arm {arm.arm_id}: line {line_no} is not a JSON object")

        rec = obj.get("record")
        if rec == "session_meta":
            if session_meta is not None:
                raise JsonlParseError(f"arm {arm.arm_id}: duplicate session_meta record")
            if obj.get("is_model_tps_estimate") is not False:
                raise JsonlParseError(
                    f"arm {arm.arm_id}: session_meta missing is_model_tps_estimate=false"
                )
            session_meta = obj
        elif rec == "case_result":
            quant = obj["quant"]
            logical = obj["logical_bytes"]
            timing = obj["timing_us"]
            derived = obj["derived_metrics"]
            check = obj["output_check"]
            sha = str(check["sha256"])
            if not _HEX64_RE.match(sha):
                raise JsonlParseError(f"arm {arm.arm_id}: invalid sha256 {sha!r} on line {line_no}")
            if derived.get("is_model_tps_estimate") is not False:
                raise JsonlParseError(
                    f"arm {arm.arm_id}: case_result missing is_model_tps_estimate=false"
                )
            if not (
                check.get("all_finite")
                and check.get("nonzero")
                and check.get("iters_bitwise_identical")
            ):
                raise JsonlParseError(
                    f"arm {arm.arm_id}: case {obj.get('case_id')} failed internal output checks"
                )
            cases.append(
                CaseResultRecord(
                    case_id=str(obj["case_id"]),
                    source_name=str(obj["source_name"]),
                    round_index=int(obj["round_index"]),
                    profile=str(obj["profile"]),
                    layer=int(obj["layer"]),
                    rows=int(obj["rows"]),
                    cache_regime=str(obj["cache_regime"]),
                    gate_quant=str(quant["gate"]),
                    up_quant=str(quant["up"]),
                    down_quant=str(quant["down"]),
                    fused_gate_up=bool(quant["fused_gate_up"]),
                    jobs=int(obj["jobs"]),
                    unique=int(obj["unique"]),
                    max_multiplicity=int(obj["max_multiplicity"]),
                    reuse_factor=float(obj["reuse_factor"]),
                    wave_eligible=bool(obj["wave_eligible"]),
                    expert_bytes=int(logical["expert_bytes"]),
                    unique_weight_bytes=int(logical["unique_weight_bytes"]),
                    job_weight_bytes=int(logical["job_weight_bytes"]),
                    median_us=float(timing["median_us"]),
                    min_us=float(timing["min_us"]),
                    mean_us=float(timing["mean_us"]),
                    p95_us=float(timing["p95_us"]),
                    max_us=float(timing["max_us"]),
                    unique_gb_per_s=float(derived["unique_gb_per_s"]),
                    output_sha256=sha,
                    output_bytes=int(check["output_bytes"]),
                    all_finite=bool(check["all_finite"]),
                    nonzero=bool(check["nonzero"]),
                    iters_bitwise_identical=bool(check["iters_bitwise_identical"]),
                )
            )
        elif rec == "session_summary":
            if session_summary is not None:
                raise JsonlParseError(f"arm {arm.arm_id}: duplicate session_summary record")
            if obj.get("is_model_tps_estimate") is not False:
                raise JsonlParseError(
                    f"arm {arm.arm_id}: session_summary missing is_model_tps_estimate=false"
                )
            session_summary = obj
        else:
            raise JsonlParseError(
                f"arm {arm.arm_id}: unknown record type {rec!r} on line {line_no}"
            )

    if session_meta is None:
        raise JsonlParseError(f"arm {arm.arm_id}: missing session_meta record")
    if not cases:
        raise JsonlParseError(f"arm {arm.arm_id}: zero case_result records emitted")
    if session_summary is None:
        raise JsonlParseError(f"arm {arm.arm_id}: missing session_summary record")

    return ArmRunOutput(
        arm=arm,
        wall_seconds=wall_seconds,
        session_meta=session_meta,
        case_results=tuple(cases),
        session_summary=session_summary,
    )


def verify_and_compare(
    runs: Sequence[ArmRunOutput],
    *,
    reference_arm_id: str | None = None,
) -> CompareReport:
    """Enforce exact byte-for-byte SHA-256 parity across all arms and summarize timings."""
    if not runs:
        raise ValueError("at least one ArmRunOutput is required")

    by_id = {run.arm.arm_id: run for run in runs}
    if len(by_id) != len(runs):
        raise ValueError("duplicate arm_id in runs")

    ref_id = reference_arm_id or runs[0].arm.arm_id
    if ref_id not in by_id:
        raise ValueError(f"reference_arm_id {ref_id!r} not found in arms {list(by_id)}")
    ref_run = by_id[ref_id]

    # Build reference key -> CaseResultRecord map and verify internal cross-regime parity.
    ref_map: dict[tuple[str, str], CaseResultRecord] = {}
    ref_by_case: dict[str, str] = {}
    mismatches: list[ParityMismatch] = []

    for cr in ref_run.case_results:
        key = (cr.case_id, cr.cache_regime)
        if key in ref_map:
            raise ValueError(f"reference arm {ref_id} has duplicate record for {key}")
        ref_map[key] = cr
        prev = ref_by_case.get(cr.case_id)
        if prev is None:
            ref_by_case[cr.case_id] = cr.output_sha256
        elif prev != cr.output_sha256:
            mismatches.append(
                ParityMismatch(
                    arm_id=ref_id,
                    case_id=cr.case_id,
                    cache_regime=cr.cache_regime,
                    expected_sha256=prev,
                    actual_sha256=cr.output_sha256,
                )
            )

    expected_keys = set(ref_map.keys())
    arm_maps: dict[str, dict[tuple[str, str], CaseResultRecord]] = {}
    arm_mismatched: dict[str, set[tuple[str, str]]] = {}

    for run in runs:
        aid = run.arm.arm_id
        cur_map: dict[tuple[str, str], CaseResultRecord] = {}
        bad_keys: set[tuple[str, str]] = set()
        for cr in run.case_results:
            key = (cr.case_id, cr.cache_regime)
            if key in cur_map:
                raise ValueError(f"arm {aid} has duplicate record for {key}")
            cur_map[key] = cr
        if set(cur_map.keys()) != expected_keys:
            missing = sorted(expected_keys - set(cur_map.keys()))
            extra = sorted(set(cur_map.keys()) - expected_keys)
            raise ValueError(
                f"arm {aid} case/regime set disagrees with reference {ref_id}: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for key in sorted(expected_keys):
            ref_cr = ref_map[key]
            cur_cr = cur_map[key]
            if (
                cur_cr.output_bytes != ref_cr.output_bytes
                or cur_cr.output_sha256 != ref_cr.output_sha256
            ):
                bad_keys.add(key)
                mismatches.append(
                    ParityMismatch(
                        arm_id=aid,
                        case_id=key[0],
                        cache_regime=key[1],
                        expected_sha256=ref_cr.output_sha256,
                        actual_sha256=cur_cr.output_sha256,
                    )
                )
        arm_maps[aid] = cur_map
        arm_mismatched[aid] = bad_keys

    # Group comparison cleanly by (cache_regime, rows).
    regime_row_keys = sorted(
        {(cr.cache_regime, cr.rows) for cr in ref_run.case_results},
        key=lambda x: (0 if x[0] == "page_warmed_pool" else 1, x[1]),
    )

    by_regime_rows: list[dict[str, Any]] = []
    for regime, rows in regime_row_keys:
        matching_cases = [
            cr for cr in ref_run.case_results if cr.cache_regime == regime and cr.rows == rows
        ]
        ref_sum_us = sum(cr.median_us for cr in matching_cases)
        total_jobs = sum(cr.jobs for cr in matching_cases)
        total_unique = sum(cr.unique for cr in matching_cases)
        total_unique_bytes = sum(cr.unique_weight_bytes for cr in matching_cases)

        arm_rows: list[dict[str, Any]] = []
        for run in runs:
            aid = run.arm.arm_id
            cmap = arm_maps[aid]
            arm_cases = [cmap[(cr.case_id, regime)] for cr in matching_cases]
            sum_us = sum(c.median_us for c in arm_cases)
            mean_us = sum_us / float(len(arm_cases)) if arm_cases else 0.0
            eff_gbs = (total_unique_bytes / (sum_us * 1e3)) if sum_us > 0.0 else 0.0
            speedup = (ref_sum_us / sum_us) if sum_us > 0.0 else 0.0
            group_equal = not any((c.case_id, regime) in arm_mismatched[aid] for c in arm_cases)
            arm_rows.append(
                {
                    "arm_id": aid,
                    "sum_median_us": round(sum_us, 3),
                    "mean_median_us": round(mean_us, 3),
                    "aggregate_unique_gb_per_s": round(eff_gbs, 3),
                    "speedup_vs_ref": round(speedup, 4),
                    "bitwise_equal": group_equal,
                }
            )
        by_regime_rows.append(
            {
                "cache_regime": regime,
                "rows": rows,
                "cases": len(matching_cases),
                "total_jobs": total_jobs,
                "total_unique_experts": total_unique,
                "total_unique_weight_bytes": total_unique_bytes,
                "arms": arm_rows,
            }
        )

    arms_meta = tuple(
        {
            **run.arm.to_dict(),
            "wall_seconds": round(run.wall_seconds, 3),
            "runtime": run.session_meta.get("runtime", {}),
            "page_warm": run.session_meta.get("page_warm", {}),
            "bitwise_equal_to_ref": len(arm_mismatched[run.arm.arm_id]) == 0,
        }
        for run in runs
    )

    assumptions = (
        AssumptionItem(
            id="independent_process_isolation",
            statement=(
                "Each arm executed in a fresh OS process with inherited MOE_TURBO_* and STRATA_* "
                "environment variables cleared before applying arm overrides, matching cpu_experts.cpp "
                "static-const env initialization."
            ),
        ),
        AssumptionItem(
            id="bitwise_parity_required",
            statement=(
                "Every candidate arm is checked against the reference arm via exact SHA-256 of "
                "little-endian IEEE-754 float output bytes across all cases and both cache regimes."
            ),
        ),
        AssumptionItem(
            id="microbench_not_model_tps",
            statement=(
                "Latency ratios and effective unique-weight GB/s measure isolated CPU cold-expert "
                "compute only; they are NOT end-to-end model decode tok/s and must be followed by "
                "full-engine Windows runs to verify end-to-end decode throughput."
            ),
        ),
    )

    return CompareReport(
        reference_arm_id=ref_id,
        all_arms_bitwise_equal=len(mismatches) == 0,
        parity_mismatches=tuple(mismatches),
        arms=arms_meta,
        by_regime_rows=tuple(by_regime_rows),
        assumptions_and_limitations=assumptions,
    )
