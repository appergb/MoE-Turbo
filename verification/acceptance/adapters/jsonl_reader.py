"""Bounded, line-accountable JSONL reader implementing the ReportReader port."""

from __future__ import annotations

import gzip
import json
import math
import zlib
from pathlib import Path
from typing import Any

from inference.placement.features import diagnostic_experiment

from ..domain.models import (
    STATIC_HARDWARE_FIELDS,
    ConfigIdentity,
    HardwareIdentity,
    Issue,
    ParsedReport,
    PolicySignature,
    ReadyInfo,
    SampleRow,
    SummaryRow,
    TokensRow,
    TraceEvent,
)

KNOWN_PHASES = frozenset(
    {
        "config",
        "ready",
        "progress",
        "warmup",
        "measured",
        "replay",
        "tokens",
        "trace",
        "summary",
        "failure",
    }
)


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _opt_int(record: dict[str, Any], key: str) -> tuple[int | None, bool]:
    if key not in record or record[key] is None:
        return None, True
    val = record[key]
    if _is_int(val):
        return val, True
    return None, False


def _opt_float(record: dict[str, Any], key: str) -> tuple[float | None, bool]:
    if key not in record or record[key] is None:
        return None, True
    val = record[key]
    if _is_number(val):
        return float(val), True
    return None, False


def _opt_str(record: dict[str, Any], key: str) -> tuple[str | None, bool]:
    if key not in record or record[key] is None:
        return None, True
    val = record[key]
    if isinstance(val, str):
        return val, True
    return None, False


def _parse_config(
    record: dict[str, Any], source: str, line_no: int
) -> tuple[ConfigIdentity | None, list[Issue]]:
    issues: list[Issue] = []
    plan_raw = record.get("plan")
    profiled = isinstance(plan_raw, dict) and (
        plan_raw.get("trace_steps")
        or plan_raw.get("trace_experts")
        or diagnostic_experiment(
            plan_raw.get("experiments"),
            expert_half_life=plan_raw.get("expert_half_life"),
            trades_per_round=plan_raw.get("trades_per_round"),
        )
    )
    if record.get("instrumentation") is not None or profiled:
        issues.append(
            Issue(
                code="instrumented_binary",
                severity="reject",
                message="Instrumented diagnostics cannot pass throughput acceptance.",
                source=source,
                line=line_no,
            )
        )
    model = record.get("model")
    binary = record.get("binary")
    hardware_raw = record.get("hardware")
    if (
        not isinstance(model, str)
        or not model.strip()
        or not isinstance(binary, str)
        or not binary.strip()
        or not isinstance(hardware_raw, dict)
        or not isinstance(plan_raw, dict)
    ):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config record must contain string 'model'/'binary' and object 'hardware'/'plan'.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    static_hw: dict[str, Any] = {}
    missing_hw = [k for k in STATIC_HARDWARE_FIELDS if k not in hardware_raw]
    if missing_hw:
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message=f"Config hardware missing required static fields: {', '.join(missing_hw)}.",
                source=source,
                line=line_no,
            )
        )
        return None, issues
    for k in STATIC_HARDWARE_FIELDS:
        static_hw[k] = hardware_raw[k]

    free_mib, ok_free = _opt_int(hardware_raw, "free_mib")
    avail_mib, ok_avail = _opt_int(hardware_raw, "available_mib")
    if not (ok_free and ok_avail):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config hardware free_mib/available_mib must be integers when present.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    extra_hw = {
        k: v
        for k, v in hardware_raw.items()
        if k not in STATIC_HARDWARE_FIELDS and k not in ("free_mib", "available_mib")
    }
    hardware = HardwareIdentity(
        static_fields=static_hw,
        free_mib=free_mib,
        available_mib=avail_mib,
        extra_fields=extra_hw,
    )

    effort, ok_effort = _opt_str(record, "effort")
    seed, ok_seed = _opt_int(record, "seed")
    weights_sha, ok_w = _opt_str(record, "weights_sha256")
    draft_sha, ok_d = _opt_str(record, "draft_sha256")
    if not (ok_effort and ok_seed and ok_w and ok_d):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config record has invalid effort/seed/weights_sha256/draft_sha256 field.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    sampling = record.get("sampling")
    if sampling is not None and not isinstance(sampling, dict):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config sampling must be an object when present.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    environment = record.get("environment")
    if environment is None:
        env_dict: dict[str, Any] = {}
    elif isinstance(environment, dict):
        env_dict = dict(environment)
    else:
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config environment must be an object when present.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    synthetic = record.get("synthetic", False)
    if not isinstance(synthetic, bool):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Config synthetic flag must be a boolean when present.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    policy = PolicySignature(plan=dict(plan_raw), effort=effort, seed=seed)
    return (
        ConfigIdentity(
            model=model,
            binary=binary,
            hardware=hardware,
            policy=policy,
            weights_sha256=weights_sha,
            draft_sha256=draft_sha,
            sampling=dict(sampling) if sampling is not None else None,
            environment=env_dict,
            synthetic=synthetic,
            line=line_no,
        ),
        issues,
    )


def _parse_sample(
    record: dict[str, Any], source: str, line_no: int
) -> tuple[SampleRow | None, list[Issue]]:
    issues: list[Issue] = []
    phase = record["phase"]

    # If a sample explicitly carries an error and omits timing fields, reject as failure_record.
    raw_error = record.get("error")
    if raw_error is not None and str(raw_error).strip() != "":
        issues.append(
            Issue(
                code="failure_record",
                severity="reject",
                message=f"Sample row in phase={phase!r} failed with error: {raw_error}",
                source=source,
                line=line_no,
                details={
                    "phase": phase,
                    "case": record.get("case"),
                    "index": record.get("index"),
                },
            )
        )
        return None, issues

    required_ints = (
        "run",
        "input",
        "index",
        "prompt_tokens",
        "output_tokens",
        "reused",
        "read",
        "accepted",
        "offered",
        "expert_hits",
        "expert_requests",
        "limit",
    )
    required_floats = ("prefill_ms", "decode_ms", "wall_ms")
    required_strs = ("case", "finish", "input_sha256", "output_sha256")

    for k in required_strs:
        if not isinstance(record.get(k), str):
            issues.append(
                Issue(
                    code="invalid_record",
                    severity="reject",
                    message=f"Sample row missing or non-string field {k!r}.",
                    source=source,
                    line=line_no,
                )
            )
            return None, issues
    for k in required_ints:
        if not _is_int(record.get(k)):
            issues.append(
                Issue(
                    code="invalid_record",
                    severity="reject",
                    message=f"Sample row missing or non-integer field {k!r}.",
                    source=source,
                    line=line_no,
                )
            )
            return None, issues
    for k in required_floats:
        if not _is_number(record.get(k)):
            issues.append(
                Issue(
                    code="invalid_record",
                    severity="reject",
                    message=f"Sample row missing or invalid numeric field {k!r}.",
                    source=source,
                    line=line_no,
                )
            )
            return None, issues

    opt_floats: dict[str, float | None] = {}
    for k in (
        "ttft_ms",
        "gap_p50_ms",
        "gap_p95_ms",
        "gap_p99_ms",
        "prefill_tps",
        "decode_tps",
        "observed_tps",
        "wall_start_ms",
        "wall_end_ms",
        "group_wall_ms",
        "temperature",
    ):
        val, ok = _opt_float(record, k)
        if not ok:
            issues.append(
                Issue(
                    code="invalid_record",
                    severity="reject",
                    message=f"Sample row has non-numeric optional field {k!r}.",
                    source=source,
                    line=line_no,
                )
            )
            return None, issues
        opt_floats[k] = val

    concurrency, ok_conc = _opt_int(record, "concurrency")
    slot, ok_slot = _opt_int(record, "slot")
    seed, ok_seed = _opt_int(record, "seed")
    status, ok_status = _opt_str(record, "status")
    concurrent_group, ok_cg = _opt_str(record, "concurrent_group")
    replay_source_phase, ok_rsp = _opt_str(record, "replay_source_phase")
    grammar_id, ok_grammar = _opt_str(record, "grammar_id")
    if not (ok_conc and ok_slot and ok_seed and ok_status and ok_cg and ok_rsp and ok_grammar):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Sample row has invalid optional metadata field type.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    recall = record.get("recall")
    if recall is not None and not isinstance(recall, dict):
        issues.append(
            Issue(
                code="invalid_record",
                severity="reject",
                message="Sample row recall field must be an object when present.",
                source=source,
                line=line_no,
            )
        )
        return None, issues

    return (
        SampleRow(
            source=source,
            line=line_no,
            phase=phase,
            case=record["case"],
            run=record["run"],
            input_tokens=record["input"],
            index=record["index"],
            finish=record["finish"],
            prompt_tokens=record["prompt_tokens"],
            output_tokens=record["output_tokens"],
            reused=record["reused"],
            read=record["read"],
            prefill_ms=float(record["prefill_ms"]),
            decode_ms=float(record["decode_ms"]),
            accepted=record["accepted"],
            offered=record["offered"],
            expert_hits=record["expert_hits"],
            expert_requests=record["expert_requests"],
            input_sha256=record["input_sha256"],
            output_sha256=record["output_sha256"],
            limit=record["limit"],
            wall_ms=float(record["wall_ms"]),
            ttft_ms=opt_floats["ttft_ms"],
            gap_p50_ms=opt_floats["gap_p50_ms"],
            gap_p95_ms=opt_floats["gap_p95_ms"],
            gap_p99_ms=opt_floats["gap_p99_ms"],
            prefill_tps=opt_floats["prefill_tps"],
            decode_tps=opt_floats["decode_tps"],
            observed_tps=opt_floats["observed_tps"],
            error=None,
            status=status,
            recall=dict(recall) if recall is not None else None,
            grammar_id=grammar_id,
            concurrency=concurrency,
            slot=slot,
            concurrent_group=concurrent_group,
            wall_start_ms=opt_floats["wall_start_ms"],
            wall_end_ms=opt_floats["wall_end_ms"],
            group_wall_ms=opt_floats["group_wall_ms"],
            replay_source_phase=replay_source_phase,
            temperature=opt_floats["temperature"],
            seed=seed,
        ),
        issues,
    )


class JsonlReportReader:
    """Streaming, bounded JSONL parser that accounts for every non-empty line."""

    def read(self, path: Path, *, max_record_bytes: int) -> ParsedReport:
        source = str(path)
        issues: list[Issue] = []
        if not path.is_file():
            issues.append(
                Issue(
                    code="missing_file",
                    severity="incomplete",
                    message=f"Report file does not exist or is not a regular file: {source}",
                    source=source,
                )
            )
            return ParsedReport(
                source=source,
                total_lines=0,
                config=None,
                ready=None,
                samples=(),
                tokens=(),
                traces=(),
                trace_batches=0,
                trace_batch_sizes=(),
                summaries=(),
                progress_count=0,
                issues=tuple(issues),
            )

        config: ConfigIdentity | None = None
        ready: ReadyInfo | None = None
        samples: list[SampleRow] = []
        tokens: list[TokensRow] = []
        traces: list[TraceEvent] = []
        trace_batches = 0
        trace_batch_sizes: list[int] = []
        summaries: list[SummaryRow] = []
        progress_count = 0
        non_empty_lines = 0

        try:
            with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as handle:
                line_no = 0
                while True:
                    raw = handle.readline(max_record_bytes + 1)
                    if not raw:
                        break
                    line_no += 1
                    if len(raw) > max_record_bytes and not raw.endswith(b"\n"):
                        # Drain remainder of oversized line so line numbering stays accurate.
                        while True:
                            chunk = handle.readline(max_record_bytes)
                            if not chunk or chunk.endswith(b"\n"):
                                break
                        issues.append(
                            Issue(
                                code="ignored_record",
                                severity="reject",
                                message=f"Line exceeds max_record_bytes ({max_record_bytes}).",
                                source=source,
                                line=line_no,
                            )
                        )
                        non_empty_lines += 1
                        continue
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    non_empty_lines += 1
                    try:
                        text = stripped.decode("utf-8")
                        record = json.loads(text, parse_constant=_reject_nonfinite_constant)
                    except (UnicodeDecodeError, ValueError) as exc:
                        issues.append(
                            Issue(
                                code="ignored_record",
                                severity="reject",
                                message=f"Malformed JSONL record: {exc}",
                                source=source,
                                line=line_no,
                            )
                        )
                        continue
                    if not isinstance(record, dict):
                        issues.append(
                            Issue(
                                code="ignored_record",
                                severity="reject",
                                message="JSONL line must decode to a JSON object.",
                                source=source,
                                line=line_no,
                            )
                        )
                        continue

                    phase = record.get("phase")
                    if not isinstance(phase, str) or phase not in KNOWN_PHASES:
                        issues.append(
                            Issue(
                                code="ignored_record",
                                severity="reject",
                                message=f"Unrecognized or missing phase {phase!r}; no record may be silently ignored.",
                                source=source,
                                line=line_no,
                            )
                        )
                        continue

                    if phase == "config":
                        if config is not None:
                            issues.append(
                                Issue(
                                    code="policy_mismatch",
                                    severity="reject",
                                    message="Multiple 'config' records found in a single JSONL report.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        parsed_cfg, cfg_issues = _parse_config(record, source, line_no)
                        issues.extend(cfg_issues)
                        config = parsed_cfg
                    elif phase == "ready":
                        if ready is not None:
                            issues.append(
                                Issue(
                                    code="ignored_record",
                                    severity="reject",
                                    message="Multiple 'ready' records found in a single JSONL report.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        elapsed_s = record.get("elapsed_s")
                        capacity = record.get("capacity")
                        slots = record.get("slots")
                        if not (_is_number(elapsed_s) and _is_int(capacity) and _is_int(slots)):
                            issues.append(
                                Issue(
                                    code="invalid_record",
                                    severity="reject",
                                    message="Ready record has invalid elapsed_s/capacity/slots.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        ready = ReadyInfo(
                            elapsed_s=float(elapsed_s),
                            capacity=capacity,
                            slots=slots,
                            line=line_no,
                        )
                    elif phase == "progress":
                        progress_count += 1
                    elif phase == "failure":
                        issues.append(
                            Issue(
                                code="failure_record",
                                severity="reject",
                                message=(
                                    f"Report contains failure record "
                                    f"({record.get('type', 'Error')}): {record.get('error', '')}"
                                ),
                                source=source,
                                line=line_no,
                                details={
                                    "error": record.get("error"),
                                    "type": record.get("type"),
                                },
                            )
                        )
                    elif phase in ("warmup", "measured", "replay"):
                        sample, sample_issues = _parse_sample(record, source, line_no)
                        issues.extend(sample_issues)
                        if sample is not None:
                            samples.append(sample)
                    elif phase == "tokens":
                        idx = record.get("index")
                        stage = record.get("stage")
                        ids = record.get("token_ids")
                        if not (
                            _is_int(idx)
                            and isinstance(stage, str)
                            and isinstance(ids, list)
                            and all(_is_int(t) and t >= 0 for t in ids)
                        ):
                            issues.append(
                                Issue(
                                    code="invalid_record",
                                    severity="reject",
                                    message="Tokens record has invalid index/stage/token_ids.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        tokens.append(
                            TokensRow(
                                source=source,
                                line=line_no,
                                index=idx,
                                stage=stage,
                                token_ids=tuple(ids),
                            )
                        )
                    elif phase == "trace":
                        events = record.get("events")
                        if not isinstance(events, list):
                            issues.append(
                                Issue(
                                    code="invalid_record",
                                    severity="reject",
                                    message="Trace record must have list 'events'.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        trace_batches += 1
                        trace_batch_sizes.append(len(events))
                        for ev in events:
                            if not isinstance(ev, dict) or not isinstance(ev.get("kind"), str):
                                issues.append(
                                    Issue(
                                        code="ignored_record",
                                        severity="reject",
                                        message="Trace event inside 'events' must be an object with string 'kind'.",
                                        source=source,
                                        line=line_no,
                                    )
                                )
                                continue
                            traces.append(
                                TraceEvent(
                                    source=source,
                                    line=line_no,
                                    kind=ev["kind"],
                                    raw=dict(ev),
                                )
                            )
                    elif phase == "summary":
                        case = record.get("case")
                        inp = record.get("input")
                        runs = record.get("runs")
                        failed = record.get("failed")
                        if not (
                            isinstance(case, str)
                            and _is_int(inp)
                            and _is_int(runs)
                            and _is_int(failed)
                        ):
                            issues.append(
                                Issue(
                                    code="invalid_record",
                                    severity="reject",
                                    message="Summary record has invalid case/input/runs/failed fields.",
                                    source=source,
                                    line=line_no,
                                )
                            )
                            continue
                        summaries.append(
                            SummaryRow(
                                source=source,
                                line=line_no,
                                case=case,
                                input_tokens=inp,
                                runs=runs,
                                failed=failed,
                                raw=dict(record),
                            )
                        )
        except (OSError, EOFError, zlib.error) as exc:
            issues.append(
                Issue(
                    code="missing_file",
                    severity="incomplete",
                    message=f"Could not read report file: {exc}",
                    source=source,
                )
            )

        if non_empty_lines == 0 and not any(i.code == "missing_file" for i in issues):
            issues.append(
                Issue(
                    code="empty_report",
                    severity="incomplete",
                    message="Report file contains no records.",
                    source=source,
                )
            )

        return ParsedReport(
            source=source,
            total_lines=non_empty_lines,
            config=config,
            ready=ready,
            samples=tuple(samples),
            tokens=tuple(tokens),
            traces=tuple(traces),
            trace_batches=trace_batches,
            trace_batch_sizes=tuple(trace_batch_sizes),
            summaries=tuple(summaries),
            progress_count=progress_count,
            issues=tuple(issues),
        )
