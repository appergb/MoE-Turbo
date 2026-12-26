"""JSON and concise text presentation for expert residency reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:.2f}%"


def _signed_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:+.2f} pp"


def _num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _signed(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}"


class TextJsonPresenter:
    """Concrete ``ReportWriter`` strictly separating observed data from counterfactual models."""

    def write_json(self, path: Path, report: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def render_summary(self, report: dict[str, Any]) -> str:
        kind = report.get("kind")
        if kind == "observed_trace":
            return self._render_observed(report)
        if kind == "counterfactual_replay":
            return self._render_replay(report)
        if kind == "counterfactual_sweep":
            return self._render_sweep(report)
        if kind == "counterfactual_prediction":
            return self._render_predict(report)
        raise ValueError(f"unknown residency report kind: {kind!r}")

    def _render_observed(self, r: dict[str, Any]) -> str:
        meta = r["metadata"]
        win = r["window"]
        params = r["parameters"]
        m = r["metrics"]
        cost = r["estimated_cost_mib"]
        bounds = r["observed_capacity_bounds"]
        evo = r["evolution"]
        late = evo["late_minus_early"]

        lines = [
            "=== EXPERT RESIDENCY: REAL OBSERVED MTHOT TRACE (non-counterfactual) ===",
            (
                f"Source: {meta['source_name']} | trace_sha256={meta['trace_sha256'][:12]} | "
                f"MTHOT rounds={meta['mthot_rounds']} (prefixed={meta['prefixed_mthot_lines']}, "
                f"ignored_non_mthot={meta['ignored_non_mthot_lines']})"
            ),
            (
                f"Window: selected=[{win['selected_start']}:{win['selected_end']}), "
                f"warmup_skipped={win['warmup_rounds']}, "
                f"evaluated=[{win['eval_start']}:{win['selected_end']}) ({win['evaluated_rounds']} rounds)"
            ),
            "",
            "Observed Residency Metrics:",
            (
                f"  Weighted hit rate      : {_pct(m['pooled_weighted_hit_rate'])} pooled "
                f"(round mean={_pct(m['weighted_hit_rate']['mean'])}, "
                f"p50={_pct(m['weighted_hit_rate']['p50'])}, "
                f"p95={_pct(m['weighted_hit_rate']['p95'])}, "
                f"min={_pct(m['weighted_hit_rate']['min'])})"
            ),
            (
                f"  Distinct hit rate      : {_pct(m['pooled_distinct_hit_rate'])} pooled | "
                f"duplicate factor={_num(m['mean_duplicate_factor'], 3)}x"
            ),
            (
                f"  Distinct cold / round  : mean={_num(m['distinct_cold']['mean'])}, "
                f"p50={_num(m['distinct_cold']['p50'])}, "
                f"p95={_num(m['distinct_cold']['p95'])}, "
                f"max={int(m['distinct_cold']['max'])} "
                f"(total={int(m['distinct_cold']['total'])})"
            ),
            (
                f"  Slowest-layer cold     : mean={_num(m['slowest_layer_distinct_cold']['mean'])}, "
                f"p50={_num(m['slowest_layer_distinct_cold']['p50'])}, "
                f"p95={_num(m['slowest_layer_distinct_cold']['p95'])}, "
                f"max={int(m['slowest_layer_distinct_cold']['max'])} distinct cold/layer | "
                f"imbalance={_num(m['mean_layer_imbalance_ratio'])}x"
            ),
            (
                f"  Heaviest layers (mean) : {r['heaviest_layers']} | "
                f"capacity_lb(single_round_max_res)={bounds['max_single_round_resident_lb']}, "
                f"ever_observed_resident={bounds['distinct_ever_observed_resident']}"
            ),
            "",
            f"Estimated Logical Memory / Transfer Cost (assumed expert_mib={params['expert_mib']}, NOT measured speed):",
            (
                f"  Cold weight read (uniq): mean={_num(cost['cold_read_unique_mib']['mean'])} MiB/round, "
                f"p95={_num(cost['cold_read_unique_mib']['p95'])} MiB, "
                f"total={_num(cost['cold_read_unique_mib']['total'])} MiB"
            ),
            (
                f"  Cold weight read (occ) : mean={_num(cost['cold_read_occ_mib']['mean'])} MiB/round, "
                f"p95={_num(cost['cold_read_occ_mib']['p95'])} MiB"
            ),
            (
                f"  Observed swaps LB (0->1): mean={_num(cost['observed_promotions_lb']['mean'])}/round "
                f"({_num(cost['observed_promotion_transfer_lb_mib']['mean'])} MiB/round, "
                f"demotions_lb mean={_num(cost['observed_demotions_lb']['mean'])}/round)"
            ),
            "",
            "Temporal Evolution (contiguous buckets):",
        ]
        for b in evo["buckets"]:
            lines.append(
                f"  B{b['bucket_index']} [{b['start_round']}:{b['end_round']}) "
                f"hit={_pct(b['weighted_hit_rate'])} "
                f"cold={_num(b['mean_distinct_cold'])} "
                f"slowest_layer={_num(b['mean_max_layer_distinct_cold'])} "
                f"cold_mib={_num(b['mean_cold_read_unique_mib'])} "
                f"promo_lb_mib={_num(b['mean_transfer_mib'])}"
            )
        lines.append(
            f"  Late - Early           : hit={_signed_pct(late['weighted_hit_rate'])}, "
            f"cold={_signed(late['mean_distinct_cold'])}, "
            f"slowest_layer={_signed(late['mean_max_layer_distinct_cold'])}, "
            f"cold_mib={_signed(late['mean_cold_read_unique_mib'])} MiB, "
            f"promo_lb_mib={_signed(late['mean_transfer_mib'])} MiB"
        )

        segs = r["segments"]
        if segs:
            lines.append("")
            lines.append(f"Round Shape Segments (showing {min(len(segs), 8)} of {len(segs)}):")
            for seg in segs[:8]:
                lines.append(
                    f"  [{seg['start_round']}:{seg['end_round']}) ({seg['rounds']} rounds): "
                    f"layers={seg['active_layers']}, occ={seg['total_occurrences']}, "
                    f"inferred_rows={_num(seg['inferred_rows'])}, "
                    f"uniform_top_k={seg['uniform_top_k_layers']}"
                )

        lines.extend(self._render_limitations(r["assumptions_and_limitations"]))
        return "\n".join(lines)

    def _render_replay(self, r: dict[str, Any]) -> str:
        meta = r["metadata"]
        win = r["window"]
        cfg = r["config"]
        pol = cfg["policy"]
        cf = r["counterfactual"]
        sw = cf["swaps"]
        cost = cf["estimated_cost_mib"]
        obs = r["observed_reference"]
        evo = cf["evolution"]
        late = evo["late_minus_early"]

        lines = [
            "=== EXPERT RESIDENCY: COUNTERFACTUAL CAUSAL REPLAY (model simulation, NOT measured speed) ===",
            (
                f"Source: {meta['source_name']} | trace_sha256={meta['trace_sha256'][:12]} | "
                f"window=[{win['selected_start']}:{win['selected_end']}), "
                f"warmup={win['warmup_rounds']}, evaluated={win['evaluated_rounds']} rounds"
            ),
            (
                f"Model : scope={cfg['scope']}, budget={cfg['total_budget']} "
                f"(per_layer={cfg['per_layer_budget']}), init={cfg['init_mode']}, "
                f"latency={cfg['swap_latency']}, decay_units={cfg['decay_units']}"
            ),
            (
                f"Policy: half_life={pol['half_life']}, discount={pol['duplicate_discount']}, "
                f"trades={pol['trades_per_round']}, ranker={pol['ranker']}"
            ),
            "",
            "Counterfactual Model Results (strictly causal, zero future peeking):",
            (
                f"  Weighted hit rate      : {_pct(cf['pooled_weighted_hit_rate'])} pooled "
                f"(round mean={_pct(cf['weighted_hit_rate']['mean'])}, "
                f"p50={_pct(cf['weighted_hit_rate']['p50'])}, "
                f"p95={_pct(cf['weighted_hit_rate']['p95'])})"
            ),
            (
                f"  Distinct cold / round  : mean={_num(cf['distinct_cold']['mean'])}, "
                f"p95={_num(cf['distinct_cold']['p95'])}, max={int(cf['distinct_cold']['max'])}"
            ),
            (
                f"  Slowest-layer cold     : mean={_num(cf['slowest_layer_distinct_cold']['mean'])}, "
                f"p95={_num(cf['slowest_layer_distinct_cold']['p95'])}, "
                f"max={int(cf['slowest_layer_distinct_cold']['max'])} "
                f"(worst layer={cf['worst_layer_by_mean_cold']})"
            ),
            (
                f"  Swaps / round          : mean={_num(sw['per_round']['mean'])}, "
                f"p95={_num(sw['per_round']['p95'])}, max={int(sw['per_round']['max'])} "
                f"(phase1={sw['phase1_cand_total']}, phase2_once={sw['phase2_once_total']}, "
                f"empty_fills_eval={sw['empty_fills_eval_total']}, "
                f"in_flight_cold_hits={sw['in_flight_cold_hits_distinct']})"
            ),
            (
                f"  Estimated MiB / round  : cold_read_uniq={_num(cost['cold_read_unique_mib']['mean'])} MiB, "
                f"swap_h2d={_num(cost['swap_h2d_mib']['mean'])} MiB, "
                f"combined_logical={_num(cost['combined_logical_mib']['mean'])} MiB"
            ),
            (
                f"  Late - Early           : hit={_signed_pct(late['weighted_hit_rate'])}, "
                f"cold={_signed(late['mean_distinct_cold'])}, "
                f"slowest_layer={_signed(late['mean_max_layer_distinct_cold'])}, "
                f"cold_mib={_signed(late['mean_cold_read_unique_mib'])} MiB, "
                f"swap_mib={_signed(late['mean_transfer_mib'])} MiB"
            ),
            "",
            "Real Observed Reference (SAME eval window; DIFFERENT/UNKNOWN true capacity & init - informational only):",
            (
                f"  Observed weighted hit  : {_pct(obs['pooled_weighted_hit_rate'])} | "
                f"distinct_cold={_num(obs['mean_distinct_cold'])} | "
                f"slowest_layer={_num(obs['mean_max_layer_distinct_cold'])} | "
                f"cold_mib={_num(obs['mean_cold_read_unique_mib'])} MiB"
            ),
        ]
        lines.extend(self._render_limitations(r["assumptions_and_limitations"]))
        return "\n".join(lines)

    def _render_sweep(self, r: dict[str, Any]) -> str:
        meta = r["metadata"]
        win = r["window"]
        cfg = r["shared_budget_config"]
        obs = r["observed_reference"]
        base = cfg["baseline_policy"]

        lines = [
            "=== EXPERT RESIDENCY: EQUAL-BUDGET COUNTERFACTUAL SWEEP (NOT measured speed) ===",
            (
                f"Source: {meta['source_name']} | trace_sha256={meta['trace_sha256'][:12]} | "
                f"window=[{win['selected_start']}:{win['selected_end']}), "
                f"warmup={win['warmup_rounds']}, evaluated={win['evaluated_rounds']} rounds"
            ),
            (
                f"Shared Budget: scope={cfg['scope']}, budget={cfg['total_budget']} "
                f"(per_layer={cfg['per_layer_budget']}), ranker={cfg['ranker']}, "
                f"init={cfg['init_mode']}, latency={cfg['swap_latency']}, "
                f"decay={cfg['decay_units']}"
            ),
            (
                f"Equal-Budget Baseline: half={base['half_life']}, "
                f"disc={base['duplicate_discount']}, trades={base['trades_per_round']} | "
                f"sorted_by={cfg['sort_by']}"
            ),
            "",
            "  half  disc  trd  |  hit_rate   d_hit   |  cold/r  slowL  |  swaps/r  coldMiB  swapMiB  combMiB",
            "  -----------------+---------------------+-----------------+------------------------------------",
        ]
        for entry in r["entries"]:
            p = entry["policy"]
            s = entry["summary"]
            d = entry["delta_vs_equal_budget_baseline"]
            mark = "*" if entry["is_baseline"] else " "
            lines.append(
                f"{mark} {p['half_life']:4d}  {p['duplicate_discount']:4d}  {p['trades_per_round']:3d}  | "
                f"{s['pooled_weighted_hit_rate'] * 100.0:7.2f}% {d['weighted_hit_rate'] * 100.0:+6.2f}pp | "
                f"{s['mean_distinct_cold']:6.1f}  {s['mean_max_layer_distinct_cold']:5.2f}  | "
                f"{s['mean_swaps_per_round']:7.2f}  {s['mean_cold_read_unique_mib']:7.1f}  "
                f"{s['mean_swap_h2d_mib']:7.1f}  {s['mean_combined_logical_mib']:7.1f}"
            )
        lines.extend(
            [
                "",
                "Real Observed Reference (unknown live capacity/init; NOT equal-budget baseline):",
                (
                    f"  Observed weighted hit={_pct(obs['pooled_weighted_hit_rate'])}, "
                    f"distinct_cold={_num(obs['mean_distinct_cold'])}, "
                    f"slowest_layer={_num(obs['mean_max_layer_distinct_cold'])}, "
                    f"cold_mib={_num(obs['mean_cold_read_unique_mib'])} MiB"
                ),
            ]
        )
        lines.extend(self._render_limitations(r["assumptions_and_limitations"]))
        return "\n".join(lines)

    def _render_predict(self, r: dict[str, Any]) -> str:
        meta = r["metadata"]
        win = r["window"]
        cfg = r["config"]
        obs = r["observed_reference"]

        lines = [
            "=== EXPERT RESIDENCY: CAUSAL NEXT-ROUND PREDICTION WITH FULL MISS REPAIR ===",
            (
                f"Source: {meta['source_name']} | trace_sha256={meta['trace_sha256'][:12]} | "
                f"window=[{win['selected_start']}:{win['selected_end']}), "
                f"warmup={win['warmup_rounds']}, evaluated={win['evaluated_rounds']} rounds"
            ),
            (
                f"Setup : scope={cfg['scope']}, budget={cfg['total_budget']} "
                f"(per_layer={cfg['per_layer_budget']}), target={cfg['target']}, "
                f"half={cfg['half_life']}, disc={cfg['duplicate_discount']}, "
                f"decay={cfg['decay_units']}"
            ),
            "Policy: Every prediction miss is repaired on demand (0 skipped experts; wasted predictions accounted).",
            "",
            "  predictor     | w_recall  d_recall  precis | pred/r  repair/r  waste/r  slowL_rep | repMiB  wasteMiB  grossMiB  deltaMiB",
            "  --------------+----------------------------+--------------------------------------+-------------------------------------",
        ]
        for res in r["results"]:
            c = res["counts_per_round"]
            cost = res["estimated_cost_mib"]
            lines.append(
                f"  {res['predictor']:<13s} | "
                f"{res['pooled_weighted_recall'] * 100.0:7.2f}%  "
                f"{res['pooled_distinct_recall'] * 100.0:7.2f}%  "
                f"{res['pooled_precision'] * 100.0:6.2f}% | "
                f"{c['predicted_distinct']['mean']:6.1f}  "
                f"{c['repaired_miss_distinct']['mean']:8.1f}  "
                f"{c['wasted_pred_distinct']['mean']:7.1f}  "
                f"{c['slowest_layer_repaired_miss']['mean']:9.2f} | "
                f"{cost['repaired_miss_mib']['mean']:6.1f}  "
                f"{cost['wasted_pred_mib']['mean']:8.1f}  "
                f"{cost['gross_with_repair_mib']['mean']:8.1f}  "
                f"{cost['stateful_delta_mib']['mean']:8.1f}"
            )
        lines.extend(
            [
                "",
                "Real Observed Reference (same eval window, non-counterfactual):",
                (
                    f"  Observed weighted hit={_pct(obs['pooled_weighted_hit_rate'])}, "
                    f"distinct_cold={_num(obs['mean_distinct_cold'])}, "
                    f"slowest_layer={_num(obs['mean_max_layer_distinct_cold'])}"
                ),
            ]
        )
        lines.extend(self._render_limitations(r["assumptions_and_limitations"]))
        return "\n".join(lines)

    def _render_limitations(self, items: list[dict[str, str]]) -> list[str]:
        if not items:
            return []
        out = ["", "Assumptions & Limitations:"]
        for item in items:
            out.append(f"  - [{item['code']}] {item['detail']}")
        return out
