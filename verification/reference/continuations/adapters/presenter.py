"""JSON writer and concise terminal summary presenter."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _fmt(value: float | None, precision: int = 6) -> str:
    return "n/a" if value is None else f"{value:.{precision}g}"


class JsonAndTextPresenter:
    """Implements ReportPresenterPort for machine-readable JSON and terminal summaries."""

    def write_json(self, path: Path, report: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def format_summary(self, report: Mapping[str, Any]) -> str:
        lines: list[str] = [
            f"command={report['command']} verdict={report['verdict']} exit={report['exit_code']}"
        ]
        suite = report.get("suite")
        if suite:
            lines.append(
                f"suite={suite['suite_id']} sha256={suite['suite_sha256'][:12]} "
                f"expected_positions={suite['expected_positions']} "
                f"missing={suite['missing_positions_count']}"
            )
        for comp in report.get("comparisons", ()):
            cov = comp["coverage"]
            lines.append(
                f"  [{comp['kind']}] {comp['reference']} -> {comp['candidate']}: {comp['verdict']} "
                f"(paired={cov['paired']} missing={cov['missing']} errors={cov['errors']} "
                f"uncovered={cov['uncovered']} invalid={cov['invalid']})"
            )
            nll = comp["next_token_nll"]
            lines.append(
                f"    kl(mean/max)={_fmt(comp['kl']['mean'])}/{_fmt(comp['kl']['max'])} "
                f"top1={_fmt(comp['top1_agreement']['rate'])} "
                f"rmse(mean/rms/max)={_fmt(comp['rmse']['mean'])}/"
                f"{_fmt(comp['rmse']['global_rms'])}/{_fmt(comp['rmse']['max'])} "
                f"max_abs_logit={_fmt(comp['max_abs_logit_diff'])}"
            )
            lines.append(
                f"    next_token_nll: ref={_fmt(nll['ref_mean'])} cand={_fmt(nll['cand_mean'])} "
                f"mean_delta={_fmt(nll['mean_delta_nll'])} "
                f"max_pos_delta={_fmt(nll['max_positive_delta_nll'])} "
                f"ppl_ratio={_fmt(nll['perplexity_ratio'])}"
            )
            worst_kl = comp["max_divergence_positions"].get("by_kl")
            if worst_kl:
                lines.append(
                    f"    max_diff(by_kl): {worst_kl['sample_id']}@{worst_kl['position']} "
                    f"kl={_fmt(worst_kl['kl'])} rmse={_fmt(worst_kl['rmse'])} "
                    f"delta_nll={_fmt(worst_kl['delta_nll'])} "
                    f"top1={worst_kl['ref_top1']}->{worst_kl['cand_top1']}"
                )
            for task in comp.get("by_task", ()):
                tnll = task["next_token_nll"]
                lines.append(
                    f"    task[{task['sample_id']}/{task['domain']}]: "
                    f"n={task['measured_positions']} "
                    f"kl={_fmt(task['kl']['mean'])}/{_fmt(task['kl']['max'])} "
                    f"top1={_fmt(task['top1_agreement']['rate'])} "
                    f"rmse={_fmt(task['rmse']['mean'])} "
                    f"delta_nll={_fmt(tnll['mean_delta_nll'])}"
                )
            for warn in comp.get("incomparability_warnings", ()):
                lines.append(
                    f"    warning[{warn['severity']}:{warn['code']}]: {warn['message']}"
                )
            for failure in comp.get("failures", ()):
                lines.append(f"    failure: {failure}")

        expected = report.get("expected") or {}
        if expected.get("missing_count"):
            lines.append(
                f"  expected samples missing: {expected['missing_count']} "
                f"(examples: {expected['missing_examples'][:5]})"
            )
        issues = report.get("issues") or {}
        if issues.get("total"):
            counts = ", ".join(f"{k}={v}" for k, v in issues["counts"].items())
            lines.append(f"  issues: total={issues['total']} ({counts})")
        return "\n".join(lines)
