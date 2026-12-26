"""JSON and human-readable terminal presenter implementing the ReportWriter port."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt(value: float | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}{unit}"


class TextJsonPresenter:
    """Formats acceptance and comparison reports cleanly without hiding limitations."""

    def write_json(self, path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def render_summary(self, report: dict[str, Any]) -> str:
        cmd = report["command"]
        if cmd == "evaluate":
            return self._render_evaluate(report)
        if cmd == "compare":
            return self._render_compare(report)
        return json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)

    def _render_evaluate(self, report: dict[str, Any], indent: str = "") -> str:
        lines: list[str] = []
        lines.append(
            f"{indent}command={report.get('command', 'evaluate')} "
            f"verdict={report['verdict']} exit={report['exit_code']}"
        )
        cohort = report.get("cohort")
        if isinstance(cohort, dict) and cohort.get("model"):
            hw = cohort.get("hardware", {})
            pol = cohort.get("policy", {}).get("plan", {})
            lines.append(
                f"{indent}  model={cohort['model']} gpu={hw.get('gpu')} "
                f"strategy={pol.get('strategy')} draft={pol.get('draft')} "
                f"kv={pol.get('kv')} ctx={pol.get('context')} "
                f"concurrency={pol.get('concurrency')}"
            )

        cold = report.get("cold_prefix", {})
        if cold.get("runs", 0) > 0:
            pref = cold.get("overall", {}).get("prefill_tps", {})
            ttft = cold.get("overall", {}).get("ttft_ms", {})
            lines.append(
                f"{indent}  cold_prefix (n={cold['runs']}, reused=0): "
                f"repeat_mean={_fmt(pref.get('repeat_mean'), ' tok/s')} "
                f"total={_fmt(pref.get('total_tokens_per_s'), ' tok/s')} "
                f"ttft_p50={_fmt(ttft.get('median'), ' ms')} "
                f"ttft_p95={_fmt(ttft.get('p95'), ' ms')}"
            )
        else:
            lines.append(f"{indent}  cold_prefix: none")

        dec = report.get("single_decode", {})
        if dec.get("runs", 0) > 0:
            dtps = dec.get("overall", {}).get("decode_tps", {})
            otps = dec.get("overall", {}).get("observed_tps", {})
            lines.append(
                f"{indent}  single_decode (n={dec['runs']}): "
                f"repeat_mean={_fmt(dtps.get('repeat_mean'), ' tok/s')} "
                f"total={_fmt(dtps.get('total_tokens_per_s'), ' tok/s')} "
                f"steps_total={_fmt(dtps.get('total_steps_per_s'), ' tok/s')} "
                f"observed_mean={_fmt(otps.get('repeat_mean'), ' tok/s')}"
            )
        else:
            lines.append(f"{indent}  single_decode: none")

        peak = report.get("peak", {})
        peak_parts = []
        if peak.get("cold_prefill_tps"):
            peak_parts.append(f"cold_prefill={_fmt(peak['cold_prefill_tps']['value'], ' tok/s')}")
        if peak.get("single_decode_tps"):
            peak_parts.append(f"single_decode={_fmt(peak['single_decode_tps']['value'], ' tok/s')}")
        if peak.get("concurrent_aggregate_decode_tps"):
            peak_parts.append(
                f"concurrent_agg={_fmt(peak['concurrent_aggregate_decode_tps']['value'], ' tok/s')}"
            )
        if peak_parts:
            lines.append(f"{indent}  peak (NOT for baseline gate): " + ", ".join(peak_parts))

        replay = report.get("replay", {})
        if replay.get("runs", 0) > 0:
            rr = replay.get("reuse_ratio")
            rr_str = f"{rr * 100:.2f}%" if rr is not None else "n/a"
            rtps = replay.get("decode_tps", {})
            lines.append(
                f"{indent}  replay (n={replay['runs']}): reuse={rr_str} "
                f"decode_mean={_fmt(rtps.get('repeat_mean'), ' tok/s')} "
                f"decode_total={_fmt(rtps.get('total_tokens_per_s'), ' tok/s')}"
            )

        conc = report.get("concurrent", {})
        if conc.get("runs", 0) > 0:
            lines.append(
                f"{indent}  concurrent (slots={conc.get('configured_slots')}, n={conc['runs']}): "
                f"waves={len(conc.get('waves', []))} "
                f"agg_wall_decode={_fmt(conc.get('aggregate_wall_decode_tps'), ' tok/s')} "
                f"per_req_mean={_fmt(conc.get('per_request_decode_tps', {}).get('repeat_mean'), ' tok/s')}"
            )

        det = report.get("determinism", {})
        if det.get("checked_pairs", 0) > 0:
            lines.append(
                f"{indent}  determinism: checked={det['checked_pairs']} "
                f"matched={det['matched_pairs']} mismatched={det['mismatched_pairs']}"
            )

        routing = report.get("routing", {})
        sd_route = routing.get("single_decode", {})
        if sd_route.get("expert_requests", 0) > 0 or sd_route.get("drafts_offered", 0) > 0:
            exp_pct = (
                f"{sd_route['expert_hit_rate'] * 100:.2f}%"
                if sd_route.get("expert_hit_rate") is not None
                else "n/a"
            )
            acc_pct = (
                f"{sd_route['draft_accept_rate'] * 100:.2f}%"
                if sd_route.get("draft_accept_rate") is not None
                else "n/a"
            )
            lines.append(
                f"{indent}  routing (single_decode): expert_hit={exp_pct} "
                f"draft_accept={acc_pct}"
            )

        rejections = report.get("rejections", [])
        if rejections:
            lines.append(f"{indent}  rejections ({len(rejections)}):")
            for item in rejections[:10]:
                loc = f" [{item['source']}:{item['line']}]" if item.get("source") and item.get("line") else (
                    f" [{item['source']}]" if item.get("source") else ""
                )
                lines.append(f"{indent}    - {item['code']}: {item['message']}{loc}")
            if len(rejections) > 10:
                lines.append(f"{indent}    ... and {len(rejections) - 10} more")

        incompletes = report.get("incomplete_reasons", [])
        if incompletes:
            lines.append(f"{indent}  incomplete ({len(incompletes)}):")
            for item in incompletes[:10]:
                lines.append(f"{indent}    - {item['code']}: {item['message']}")

        limits = report.get("evidence_limitations", [])
        if limits:
            lines.append(f"{indent}  evidence_limitations ({len(limits)}):")
            for item in limits:
                lines.append(f"{indent}    * {item['code']}: {item['message']}")

        return "\n".join(lines)

    def _render_compare(self, report: dict[str, Any]) -> str:
        lines = [
            f"command=compare verdict={report['verdict']} exit={report['exit_code']}"
        ]
        diff = report.get("policy_diff", {})
        if diff.get("plan_diff"):
            changed = ", ".join(
                f"{k}: {v['baseline']!r}->{v['candidate']!r}"
                for k, v in diff["plan_diff"].items()
            )
            lines.append(f"  plan_diff: {changed}")
        if diff.get("binary_changed"):
            lines.append("  binary_changed: true")

        det = report.get("determinism", {})
        lines.append(
            f"  determinism: checked={det.get('checked_pairs', 0)} "
            f"matched={det.get('matched_pairs', 0)} "
            f"mismatched={det.get('mismatched_pairs', 0)}"
        )

        for section in ("cold_prefix", "single_decode", "replay", "concurrent"):
            rows = report.get("speedups", {}).get(section, [])
            if rows:
                lines.append(f"  speedups.{section}:")
                for row in rows:
                    label = (
                        f"{row['case']}@{row['input']}"
                        if "case" in row
                        else f"input={row.get('input', 'all')}"
                    )
                    parts = [
                        f"{k}={v:.3f}x"
                        for k, v in row.get("ratios", {}).items()
                        if v is not None
                    ]
                    lines.append(f"    - {label}: " + (", ".join(parts) if parts else "n/a"))

        rejections = report.get("rejections", [])
        if rejections:
            lines.append(f"  rejections ({len(rejections)}):")
            for item in rejections[:10]:
                lines.append(f"    - {item['code']}: {item['message']}")
        incompletes = report.get("incomplete_reasons", [])
        if incompletes:
            lines.append(f"  incomplete ({len(incompletes)}):")
            for item in incompletes[:10]:
                lines.append(f"{'    '}- {item['code']}: {item['message']}")

        lines.append("  baseline:")
        lines.append(self._render_evaluate(report["baseline"], indent="    "))
        lines.append("  candidate:")
        lines.append(self._render_evaluate(report["candidate"], indent="    "))
        return "\n".join(lines)
