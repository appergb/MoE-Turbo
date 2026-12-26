"""Deterministic JSON persistence and concise human-readable report rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..domain.models import CompareReport, Manifest


class JsonManifestStore:
    """Concrete ``ManifestStorePort`` persisting canonical UTF-8 JSON manifests."""

    def write_manifest(self, path: Path, manifest: Manifest) -> None:
        payload = manifest.to_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8")

    def read_json(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))


class ReportPresenter:
    """Concrete ``ReportWriterPort`` for comparison reports."""

    def write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8")

    def render_compare_summary(self, report: CompareReport) -> str:
        lines: list[str] = [
            "[CPU Cold-Expert Real-Weight Microbenchmark Comparison - NOT model decode tok/s]",
            f"Reference arm: {report.reference_arm_id}",
            f"Bitwise parity across all arms: {'PASS (exact SHA-256)' if report.all_arms_bitwise_equal else 'FAIL'}",
        ]
        if report.parity_mismatches:
            lines.append(f"Parity mismatches ({len(report.parity_mismatches)}):")
            for m in report.parity_mismatches[:10]:
                lines.append(
                    f"  MISMATCH arm={m.arm_id} case={m.case_id} regime={m.cache_regime} "
                    f"expected={m.expected_sha256[:16]} actual={m.actual_sha256[:16]}"
                )

        lines.append("")
        lines.append("Arms:")
        for arm in report.arms:
            env_str = " ".join(f"{k}={v}" for k, v in sorted(arm["env"].items())) or "(default)"
            lines.append(
                f"  {arm['arm_id']:<22s} thr={arm['threads']:<2d} pin={arm['pin_workers']:<4s} "
                f"warm_next={int(arm['warm_next'])} wall={arm['wall_seconds']:.2f}s env={env_str}"
            )

        for grp in report.by_regime_rows:
            lines.append("")
            lines.append(
                f"Regime={grp['cache_regime']} | rows={grp['rows']} "
                f"(cases={grp['cases']}, jobs={grp['total_jobs']}, unique={grp['total_unique_experts']}, "
                f"unique_MiB={grp['total_unique_weight_bytes'] / (1024 * 1024):.2f})"
            )
            lines.append(
                f"  {'arm_id':<22s} {'sum_med_us':>12s} {'mean_med_us':>12s} "
                f"{'eff_GB/s':>10s} {'vs_ref':>8s} {'parity':>8s}"
            )
            for row in grp["arms"]:
                lines.append(
                    f"  {row['arm_id']:<22s} {row['sum_median_us']:>12.1f} "
                    f"{row['mean_median_us']:>12.1f} {row['aggregate_unique_gb_per_s']:>10.2f} "
                    f"{row['speedup_vs_ref']:>7.3f}x {'OK' if row['bitwise_equal'] else 'FAIL':>8s}"
                )
        return "\n".join(lines)
