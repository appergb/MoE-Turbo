"""Convert supported schedule controls into the locked engine's experimental flags."""

from __future__ import annotations

import secrets

from inference.placement.features import (
    ACTIVE_ROWS,
    BALANCE,
    DIVERGENCE,
    DRAIN,
    EARLY_DISPATCH,
    FRONT_GRIDS,
    FRONT_WARM,
    GR_BELL_BRIDGE,
    GR_PREFILL,
    KV_ANTICIPATION,
    PAGE_PREFETCH,
    PAIRS,
    PLE_READERS,
    PROJECTION_GRIDS,
    PROJECTION_SPACING,
    RECLAIM,
    STREAMING,
    VERIFY_Q8,
)
from inference.placement.plan import Plan

_ALIGNMENT = {
    "align-previous": "attn_prep=0,qsa_uniform=0",
    "align-no-prep": "attn_prep=0",
    "align-no-qsa": "qsa_uniform=0",
    "align-width": "keep_budget=1",
    "align-rowdot": "cpu_q5k=rowdot",
    "align-scalar": "cpu_q5k=opt",
    "align-wide-mma": "wide_mma=mma",
    "align-wide-native": "wide_mma=native",
    "align-gr-mma": "gr_mma=mma",
    "align-gr-dp4a": "gr_mma=dp4a",
    "align-uniform": "cpu_q5k=rowdot,wide_mma=mma,gr_mma=mma,keep_budget=1",
    "align-matrices": "wide_mma=mma,gr_mma=mma,keep_budget=1",
    "align-trace": "trace=1,trace_max=128",
}

_EXPERIMENTS = {
    "cold-q5k-opt": ("MOE_TURBO_COLD_Q5K_OPT", "on"),
    "q5k-observe": ("MOE_TURBO_COLD_Q5K_OPT", "observe"),
    "q5k-trace": ("MOE_TURBO_COLD_Q5K_OPT_TRACE", "1"),
    **{key: ("MOE_TURBO_PLE_READERS", count) for key, count in PLE_READERS.items()},
    "kv-decode-cache": ("MOE_TURBO_KV_DECODE_CACHE", "1"),
    "kv-retain-layer": ("MOE_TURBO_KV_RETAIN_LAYER", "1"),
    **{key: ("MOE_TURBO_BRANCH_ALIGN", value) for key, value in _ALIGNMENT.items()},
    **{key: ("MOE_TURBO_GR_PREFILL", str(mask)) for key, mask in GR_PREFILL.items()},
    **{key: ("MOE_TURBO_EARLY_DISPATCH", value) for key, value in EARLY_DISPATCH.items()},
    **{key: ("MOE_TURBO_GR_BELL_BRIDGE", value) for key, value in GR_BELL_BRIDGE.items()},
    "bridge-trace": ("MOE_TURBO_GR_BELL_BRIDGE_TRACE", "1"),
    **{key: ("MOE_TURBO_FRONT_L2_WARM", value) for key, value in FRONT_WARM.items()},
    **{key: ("MOE_TURBO_FRONT_L2_GRID", value) for key, value in FRONT_GRIDS.items()},
    "front-budget-24": ("MOE_TURBO_FRONT_L2_BUDGET_MIB", "24"),
    "front-trace": ("MOE_TURBO_FRONT_L2_TRACE", "1"),
    **{key: ("MOE_TURBO_ACTIVE_ROWS", value) for key, value in ACTIVE_ROWS.items()},
    "active-rows-trace": ("MOE_TURBO_ACTIVE_ROWS_TRACE", "1"),
    **{key: ("MOE_TURBO_BRANCH_DIVERGE", value) for key, value in DIVERGENCE.items()},
    **{key: ("MOE_TURBO_COLD_BALANCE", value) for key, value in BALANCE.items()},
    "balance-trace": ("MOE_TURBO_COLD_BALANCE_TRACE", "1"),
    **{key: ("MOE_TURBO_COLD_PAIRS", value) for key, value in PAIRS.items()},
    **{key: ("MOE_TURBO_PROJECTION_SPACING", value) for key, value in PROJECTION_SPACING.items()},
    "pairs-trace": ("MOE_TURBO_COLD_PAIRS_TRACE", "1"),
    **{key: ("MOE_TURBO_COLD_PAGES", value) for key, value in PAGE_PREFETCH.items()},
    "pages-trace": ("MOE_TURBO_COLD_PAGES_TRACE", "1"),
    "early-trace": ("MOE_TURBO_EARLY_DISPATCH_TRACE", "1"),
    "parallel-bell": ("MOE_TURBO_PARALLEL_BELL", "1"),
    "bell-profile": ("MOE_TURBO_BELL_RETURN", "profile"),
    "bell-fan": ("MOE_TURBO_BELL_RETURN", "fan"),
    "bell-staged": ("MOE_TURBO_BELL_RETURN", "staged"),
    "cold-team": ("MOE_TURBO_COLD_TEAM", "1"),
    "cold-wave": ("MOE_TURBO_COLD_WAVE", "1"),
    "stripe-prefetch": ("MOE_TURBO_STRIPE_PREFETCH", "1"),
    "fused-bell": ("MOE_TURBO_FUSED_BELL", "1"),
    "zero-placeholder": ("MOE_TURBO_ZERO_PLACEHOLDER", "1"),
    "strict-lookup": ("MOE_TURBO_STRICT_LOOKUP", "1"),
    "history-agreement": ("MOE_TURBO_HISTORY_AGREEMENT", "1"),
    "commit-trace": ("MOE_TURBO_BRANCH_COMMIT", "trace=1,trace_max=128"),
    "commit-audit": ("MOE_TURBO_BRANCH_COMMIT", "trace=1,trace_max=128,audit=1,audit_max=8"),
    "commit-all": ("MOE_TURBO_BRANCH_COMMIT", "trace=1,audit=1,audit_all=1,audit_max=8"),
    "commit-fma": ("MOE_TURBO_BRANCH_COMMIT", "trace=1,conv_fma=all"),
    "commit-native": ("MOE_TURBO_BRANCH_COMMIT", "trace=1,conv_fma=off"),
    "branch-verify": ("MOE_TURBO_BRANCH_VERIFY", "1,trace=1"),
    "branch-probe": ("MOE_TURBO_BRANCH_VERIFY", "1,probe=1,trace=1"),
    "branch-tuned": (
        "MOE_TURBO_BRANCH_VERIFY",
        "1,parent_cap=0.75,min_alt=0.14,sel_pen=1.0,penalty=0.04,min_gain=1.01,replace_only=1,trace=1",
    ),
    "branch-stress": (
        "MOE_TURBO_BRANCH_VERIFY",
        "1,parent_cap=0.90,min_alt=0.05,penalty=0,min_gain=1,trace=1",
    ),
    "swap-samples": ("MOE_TURBO_SWAP_SAMPLES", "1"),
    "q8-projection": ("MOE_TURBO_Q8_PROJECTION", "1"),
    "short-rows": ("MOE_TURBO_SHORT_ROWS", "1"),
    "q4-tiles": ("MOE_TURBO_Q4_TILES", "1"),
    "gdn-prefill": ("MOE_TURBO_GDN_PREFILL", "1"),
    "gdn-striped": ("MOE_TURBO_GDN_STRIPED", "1"),
    "gather-cs": ("MOE_TURBO_PREFILL_GATHER", "1,trace=1"),
    "gather-l2": ("MOE_TURBO_PREFILL_GATHER", "1,cache=l2,trace=1"),
    "gather-order": ("MOE_TURBO_PREFILL_GATHER", "1,sort_tok=1,trace=1"),
    "gather-reverse": ("MOE_TURBO_PREFILL_GATHER", "1,order=rev,trace=1"),
    "gather-narrow": ("MOE_TURBO_PREFILL_GATHER", "1,mode=128x4,trace=1"),
    "aggregate-ring": ("MOE_TURBO_AGG_ASYNC_RING", "1,trace=1"),
    "residual-spill": ("MOE_TURBO_RESIDUAL_SPILL", "1"),
    "lens-measure": ("MOE_TURBO_ROUTER_LENS", "diag,k=4,trace=1"),
    "lens-prefetch": ("MOE_TURBO_ROUTER_LENS", "cpu,k=4,trace=1"),
    "lens-hybrid": ("MOE_TURBO_ROUTER_LENS", "hybrid,k=4,trace=1"),
    "lens-two": ("MOE_TURBO_ROUTER_LENS", "cpu,k=4,min_rows=2,trace=1"),
    "lens-margin": ("MOE_TURBO_ROUTER_LENS", "cpu,k=4,margin_milli=250,trace=1"),
    "lens-scalar": ("MOE_TURBO_ROUTER_LENS", "diag,k=4,isa=scalar,trace=1"),
    "cold-runahead": ("MOE_TURBO_COLD_RUNAHEAD", "1,trace=1"),
    "cold-next": ("MOE_TURBO_COLD_RUNAHEAD", "next,trace=1"),
    "cold-same": ("MOE_TURBO_COLD_RUNAHEAD", "same,trace=1"),
    "shared-fuse": ("STRATA_POLY_SHEXP_FUSED", "2"),
    "gr-mma": ("STRATA_POLY_CUDA_GR_PLANES_MMA", "1"),
    "wide-q8": ("STRATA_POLY_Q8P_WIDE_TC", "1"),
    "lm-head-planes": ("STRATA_POLY_LM_HEAD_SM120", "1"),
    "ple-ahead": ("STRATA_QWEN4_PLE_AHEAD", "1"),
    "host-expert-ahead": ("STRATA_POLY_COLD_EXPERT_PREFETCH", "1"),
    "sync-return": ("STRATA_POLY_CUDA_AGG_ASYNC_RETURN", "0"),
    "sync-rank": ("STRATA_POLY_ASYNC_SWAP", "0"),
    "loan-observe": ("MOE_TURBO_RESIDENCY_BOOTSTRAP", "observe"),
    "loan-recent": ("MOE_TURBO_RESIDENCY_BOOTSTRAP", "1"),
    "loan-recent-16": ("MOE_TURBO_RESIDENCY_BOOTSTRAP", "1,half_rows=16"),
    "loan-recent-64": ("MOE_TURBO_RESIDENCY_BOOTSTRAP", "1,half_rows=64"),
    "residency-epoch": ("MOE_TURBO_RESIDENCY_EPOCH", "1"),
    "residency-two-batches": ("MOE_TURBO_RESIDENCY_EPOCH", "1,loan_batches=2"),
    "residency-observe": ("MOE_TURBO_RESIDENCY_EPOCH", "observe,digest=2"),
    "residency-trace": ("MOE_TURBO_RESIDENCY_EPOCH", "1,digest=2"),
    "post-cache-budget": ("STRATA_POLY_POST_CACHE_BUDGET", "1"),
}


def scheduling_environment(plan: Plan) -> dict[str, str]:
    options = {
        "MOE_TURBO_Q4K_COMPUTE": {"upstream": "0", "all": "1", "single": "2", "multi": "3"}[
            plan.cold_kernel
        ],
        "MOE_TURBO_Q4K_PREFETCH": str(plan.cold_prefetch),
        "MOE_TURBO_Q4K_VNNI": str(int(plan.cold_vnni)),
        "MOE_TURBO_Q4K_PER": str(plan.cold_gate_rows),
        "MOE_TURBO_Q4K_DPER": str(plan.cold_down_rows),
    }
    options.update(
        MOE_TURBO_Q6K_COMPUTE=(
            options["MOE_TURBO_Q4K_COMPUTE"] if "cold-q6" in plan.experiments else "0"
        ),
        MOE_TURBO_Q6K_PREFETCH="2" if plan.cold_prefetch == 5 else str(plan.cold_prefetch),
        MOE_TURBO_Q6K_VNNI=str(int(plan.cold_vnni)),
    )
    if plan.aggregate_tokens:
        options.update(
            STRATA_POLY_CUDA_MOE_AGG="1",
            STRATA_POLY_CUDA_AGG_WIN_OUTER=str(plan.aggregate_tokens),
            STRATA_POLY_CUDA_AGG_EMBED_BCAST="1",
            STRATA_POLY_CUDA_AGG_ASYNC_RETURN="1",
        )
        if plan.aggregate_stages:
            options.update(
                STRATA_POLY_CUDA_AGG_RING_STAGE=str(plan.aggregate_stages),
                STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB="auto",
            )
    if plan.bulk_pin_mib:
        options.update(
            STRATA_POLY_BULK_PIN_MIRROR="1",
            STRATA_POLY_BULK_PIN_CAP_MIB=str(plan.bulk_pin_mib),
        )
    if plan.ple_prefetch:
        options.update(STRATA_PLE_GLOBAL_PREFETCH="1", STRATA_POLY_PLE_WIN_STRIDE="auto")
    if plan.ple_warm_mib:
        options["MOE_TURBO_PLE_WARM_MIB"] = str(plan.ple_warm_mib)
    if plan.chain_threshold is not None:
        options["STRATA_POLY_CHAIN_THRESH"] = str(plan.chain_threshold)
    if plan.read_ahead is not None:
        options["STRATA_READ_AHEAD"] = str(int(plan.read_ahead))
    flags = {
        "STRATA_POLY_STAGE_REST_COALESCE": plan.coalesce_staging,
        "STRATA_POLY_BELL_SPIN_BACKOFF": plan.spin_backoff,
        "STRATA_POLY_VMM_BIG_POOL": plan.big_pool,
        "STRATA_POLY_DEMOTE_RECLAIM": plan.demote_reclaim,
        "STRATA_POLY_BELL_THREAD": plan.bell_thread,
        "STRATA_POLY_BELL_PREARM": plan.bell_prearm,
        "STRATA_POLY_STAGE_LEND_DECODE": plan.lend_stage,
    }
    options.update({key: "1" for key, enabled in flags.items() if enabled})
    if plan.trace_steps:
        options["STRATA_TRACE_SLOW_STEP_MS"] = "0.001"
        options["STRATA_POLY_PHASE_PROF"] = "1"
    if plan.staged_tiles:
        options["STRATA_POLY_STAGED_TILES"] = ",".join(map(str, plan.staged_tiles))
    if plan.prefill_kick_ms is not None:
        options["STRATA_POLY_WDDM_PREFILL_KICK_MS"] = str(plan.prefill_kick_ms)
    if plan.full_graph is not None:
        options["STRATA_POLY_FULL_GRAPH"] = str(int(plan.full_graph))
    if plan.kv_ahead:
        options["MOE_TURBO_KV_AHEAD"] = str(plan.kv_ahead)
        if plan.kv_forecast:
            options["MOE_TURBO_KV_FORECAST"] = "1"
    if plan.read_window:
        options["MOE_TURBO_KV_READ_ROWS"] = str(plan.read_window)
    if plan.kv_warm_mib:
        options.update(
            MOE_TURBO_KV_WARM_MIB=str(plan.kv_warm_mib),
            MOE_TURBO_KV_PREFILL_MIB=str(plan.kv_prefill_mib),
            MOE_TURBO_KV_IO_HINTS=str(plan.kv_io_hints),
            MOE_TURBO_KV_IO_SPAN=str(plan.kv_io_span),
            MOE_TURBO_KV_REUSE_MIB=str(plan.kv_reuse_mib),
            MOE_TURBO_KV_SESSION=secrets.token_hex(16),
        )
    if plan.expert_half_life:
        options["MOE_TURBO_HALF"] = str(plan.expert_half_life)
    if plan.expert_placement != "per-byte":
        options["MOE_TURBO_EXPERT_PLACEMENT"] = plan.expert_placement
    if plan.worker_tail:
        options["MOE_TURBO_WORKER_TAIL"] = str(plan.worker_tail)
    if plan.worker_spin_us is not None:
        options["STRATA_POLY_CPU_SPIN_US"] = str(plan.worker_spin_us)
    if plan.trades_per_round:
        options["MOE_TURBO_TRADES"] = str(plan.trades_per_round)
    if plan.duplicate_discount:
        options["MOE_TURBO_DUPLICATE_DISCOUNT"] = str(plan.duplicate_discount)
    if plan.trace_experts:
        options["MOE_TURBO_TRACE_HOT"] = "1"
    if plan.q8_gemv_max != 3:
        options["MOE_TURBO_Q8_GEMV_MAX"] = str(plan.q8_gemv_max)
    if plan.window_policy != "upstream":
        policy = plan.window_policy
        if plan.window_slope is not None:
            policy += f",slope={plan.window_slope:.6f}"
        options["MOE_TURBO_SPEC_POLICY"] = policy
    if plan.draft_quant != "auto":
        options["STRATA_POLY_DF2_QUANT"] = plan.draft_quant
    if plan.ple_cache_rows is not None:
        options["STRATA_PLE_CACHE_ROWS"] = str(plan.ple_cache_rows)
    for feature in plan.experiments:
        if feature in ("stream-trace", "drain-trace", "reclaim-trace"):
            continue
        if feature in RECLAIM:
            trace = ",trace=1" if "reclaim-trace" in plan.experiments else ""
            options["MOE_TURBO_RESIDENCY_RECLAIM"] = RECLAIM[feature] + trace
        elif feature in DRAIN:
            trace = ",trace=1" if "drain-trace" in plan.experiments else ""
            options["MOE_TURBO_COLD_DRAIN"] = DRAIN[feature] + trace
        elif feature in STREAMING:
            trace = ",trace=1" if "stream-trace" in plan.experiments else ""
            options["MOE_TURBO_PREFILL_STREAMING"] = STREAMING[feature] + trace
        elif feature in KV_ANTICIPATION:
            if feature == "kv-overlap-recycle":
                options["MOE_TURBO_KV_ANTICIPATE_RECYCLE"] = "1"
            predict = feature in ("kv-anticipate", "kv-gaps")
            options.update(
                MOE_TURBO_KV_ANTICIPATE="1",
                MOE_TURBO_KV_ANTICIPATE_QKV=str(int(feature != "kv-exact")),
                MOE_TURBO_KV_ANTICIPATE_CLAIM=str(int(feature in ("kv-claim", "kv-claim-gaps"))),
                MOE_TURBO_KV_ANTICIPATE_TEMPORAL=str(int(predict)),
                MOE_TURBO_KV_ANTICIPATE_SPEC="64" if predict else "0",
                MOE_TURBO_KV_ANTICIPATE_RADIUS="1" if predict else "0",
                MOE_TURBO_KV_ANTICIPATE_GAP="2" if feature in ("kv-gaps", "kv-claim-gaps") else "0",
                MOE_TURBO_KV_ANTICIPATE_SPAN=str(plan.kv_io_span),
                MOE_TURBO_KV_ANTICIPATE_SLOTS=str(plan.kv_blocks),
                MOE_TURBO_KV_ANTICIPATE_EXACT="256",
                MOE_TURBO_KV_ANTICIPATE_RESERVE_IO={
                    "kv-overlap-56": "8",
                    "kv-overlap-60": "4",
                }.get(feature, "16"),
            )
        elif feature in VERIFY_Q8:
            options["MOE_TURBO_VERIFY_Q8"] = "1"
            options["MOE_TURBO_VERIFY_Q8_BUDGET_MIB"] = str(VERIFY_Q8[feature])
        elif feature in PROJECTION_GRIDS:
            options["MOE_TURBO_VERIFY_Q8_GRID"] = PROJECTION_GRIDS[feature]
        elif feature not in ("draft-head-q4", "cold-q6"):
            key, value = _EXPERIMENTS[feature]
            options[key] = value
    return options
