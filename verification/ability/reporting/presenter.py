"""JSON writer and concise human summary presenter for capability acceptance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AbilityPresenter:
    """Implements ReportWriterPort cleanly without conflating ability and speed gates."""

    def write_json(self, path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def render_summary(self, report: dict[str, Any]) -> str:
        cmd = report.get("command", "ability")
        if cmd == "list":
            return self._render_list(report)
        if cmd == "inspect-corpus":
            return self._render_corpus(report)
        return self._render_suite(report)

    def _render_list(self, report: dict[str, Any]) -> str:
        lines = [
            (
                f"command=list suites={', '.join(sorted(report.get('suites', ())))} "
                f"tasks={len(report.get('tasks', ()))}"
            )
        ]
        for task in report.get("tasks", ()):
            corpus = task.get("corpus_id") or "-"
            bench = "yes" if task.get("benchmark_eligible") else "no"
            lines.append(
                f"  - {task['id']} [{task['domain']}] turns={task['turns']} "
                f"corpus={corpus} bench={bench}"
            )
        return "\n".join(lines)

    def _render_corpus(self, report: dict[str, Any]) -> str:
        lines = [
            (
                f"command=inspect-corpus verdict={report['verdict']} exit={report['exit_code']} "
                f"disjoint={report.get('all_corpora_file_disjoint')}"
            )
        ]
        for item in report.get("corpora", ()):
            toks = item.get("rendered_tokens")
            tok_str = str(toks) if toks is not None else "n/a"
            lines.append(
                f"  - {item['corpus_id']}: files={item['file_count']} "
                f"lines={item['total_lines']} tokens={tok_str} "
                f"sha256={item['corpus_sha256'][:16]}"
            )
        for issue in report.get("issues", ()):
            lines.append(f"  ! [{issue['severity']}] {issue['code']}: {issue['message']}")
        return "\n".join(lines)

    def _render_suite(self, report: dict[str, Any]) -> str:
        summary = report.get("ability_summary", {})
        lines = [
            f"command={report.get('command')} verdict={report['verdict']} exit={report['exit_code']}",
            (
                f"  ability: passed={summary.get('tasks_passed', 0)}/"
                f"{summary.get('tasks_total', 0)} "
                f"repetition_flagged_turns={summary.get('repetition_flagged_turns', 0)}"
            ),
        ]
        by_domain = summary.get("by_domain", {})
        if by_domain:
            parts = [
                f"{dom}={info['passed']}/{info['total']}"
                for dom, info in sorted(by_domain.items())
            ]
            lines.append("  domains: " + ", ".join(parts))

        for task in report.get("tasks", ()):
            timing = task.get("timing_non_gate", {})
            toks = timing.get("prompt_tokens", 0)
            out = timing.get("output_tokens", 0)
            rep_bad = sum(1 for t in task.get("turns", ()) if t["repetition"]["flagged"])
            lines.append(
                f"  - {task['task_id']} [{task['domain']}]: {task['status']} "
                f"(turns={len(task.get('turns', ()))}, in={toks}, out={out}, rep_flags={rep_bad})"
            )

        sep = report.get("speed_separation_notice", {})
        if sep.get("benchmark_jsonl"):
            lines.append(f"  benchmark_jsonl: {sep['benchmark_jsonl']}")
            lines.append(
                "  note: verify speed gates separately with "
                "`python -m verification.acceptance evaluate <benchmark.jsonl>`"
            )

        issues = report.get("issues", [])
        if issues:
            lines.append(f"  issues ({len(issues)}):")
            for item in issues[:12]:
                loc = item.get("task_id") or "-"
                if item.get("turn_index") is not None:
                    loc += f"#turn{item['turn_index']}"
                lines.append(f"    - [{loc}] {item['code']}: {item['message']}")
            if len(issues) > 12:
                lines.append(f"    ... and {len(issues) - 12} more")

        return "\n".join(lines)
