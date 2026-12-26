"""Named experiments that may be combined without exposing arbitrary backend flags."""

from __future__ import annotations

WINDOW_POLICIES = ("upstream", "calibrated", "calibrated_bucketed", "adaptive", "bucketed")
DRAFTERS = ("draft", "dblaze", "agent", "adapted", "tokspur")
GR_PREFILL = {"gr-norm": 1, "gr-quant": 2, "gr-up": 4, "gr-mean": 8, "gr-all": 15}
EPOCH_POLICIES = (
    "residency-epoch",
    "residency-two-batches",
    "residency-observe",
    "residency-trace",
)

PLE_READERS = {f"ple-readers-{n}": str(n) for n in (2, 4, 8)}

ALIGNMENT_MODES = (
    "align-previous",
    "align-no-prep",
    "align-no-qsa",
    "align-width",
    "align-rowdot",
    "align-scalar",
    "align-wide-mma",
    "align-wide-native",
    "align-gr-mma",
    "align-gr-dp4a",
    "align-uniform",
    "align-matrices",
    "align-trace",
)

LENS_MODES = (
    "lens-measure",
    "lens-prefetch",
    "lens-hybrid",
    "lens-two",
    "lens-margin",
    "lens-scalar",
)

VERIFY_Q8 = {"verify-q8": 24, "verify-q8-8": 8, "verify-q8-16": 16}
FRONT_WARM = {
    "front-" + mode.replace("_", "-"): mode
    for mode in ("sector32", "sector32_qkv", "bind128", "bind256", "full16", "prefetch")
}
FRONT_GRIDS = {f"front-grid-{n}": str(n) for n in (4, 8, 12, 16, 24, 32)}
FRONT_CONTROLS = (*FRONT_GRIDS, "front-budget-24", "front-trace")
PROJECTION_GRIDS = {f"projection-ctas-{n}": str(n) for n in (2, 4, 8, 16)}
PROJECTION_SPACING = {f"projection-step-{n}": str(n) for n in (32, 64)}

KV_ANTICIPATION = (
    "kv-exact",
    "kv-overlap",
    "kv-overlap-recycle",
    "kv-overlap-56",
    "kv-overlap-60",
    "kv-anticipate",
    "kv-gaps",
    "kv-claim",
    "kv-claim-gaps",
)

LOAN_ORDER = ("loan-observe", "loan-recent", "loan-recent-16", "loan-recent-64")

COMMIT_MODES = ("commit-trace", "commit-audit", "commit-all", "commit-fma", "commit-native")

BALANCE = {
    "balance-probe": "observe",
    "balance-pair": "1,down=0",
    "balance-all": "1",
    "balance-q4": "1,types=q4k",
    "balance-q5": "1,types=q5k",
}

DIVERGENCE = {
    "diverge-conv": "conv_fma_sym=1",
    "diverge-mma": "conv_fma_sym=1,q80_mma=mma",
    "diverge-native": "conv_fma_sym=1,q80_mma=native",
}

RECLAIM = {
    "reclaim-audit": "audit",
    "reclaim-workspace": "workspace",
    "reclaim-full": "full",
    "reclaim-score": "score=1",
    "reclaim-snap": "snap=1",
    "reclaim-stage": "stage=1",
    "reclaim-dense": "dense_tc=1",
    "reclaim-xq": "xq_q8=1",
    "reclaim-select": "qsa_select=1",
}

DRAIN = {
    "drain-observe": "observe",
    "cold-drain": "1",
    "drain-fine": "1,fine=4",
    "drain-coarse": "1,fine=16",
    "drain-uniform": "1,slow=1",
    "drain-static": "1,tail=0",
    "drain-gate": "1,down=0",
    "drain-down": "1,gu=0",
}

ACTIVE_ROWS = {
    "active-rows": "compact",
    "active-rows-static": "static",
    "active-rows-wide": "compact_wide",
}
EARLY_DISPATCH = {
    "early-bell": "bell",
    "early-bell-defer": "bell_defer_shgate",
    "early-return": "return",
    "early-all": "all",
    "early-all-defer": "all_defer_shgate",
}
GR_BELL_BRIDGE = {
    "bridge-short": "short",
    "bridge-wide": "fused",
    "bridge-side": "fused_async",
}
PAIRS = {
    "pairs-observe": "observe",
    "cold-pairs": "1",
    "pairs-gu": "1,down=0",
    "pairs-down": "1,gu=0",
}
PAGE_PREFETCH = {
    "pages-observe": "observe",
    "cold-pages": "1",
    "pages-gate": "1,down=0,wait=0",
    "pages-down": "1,gu=0",
    "pages-no-wait": "1,wait=0",
    "pages-two": "1,window=2",
}
STREAMING = {
    "stream-experts": "1,cap_stage=0",
    "stream-compact": "1",
    "stream-local": "1,cap_stage=0,cross_layer=0",
    "stream-no-kick": "1,cap_stage=0,wddm_kick=0",
}

EXPERIMENTS = (
    *DIVERGENCE,
    *RECLAIM,
    "reclaim-trace",
    *DRAIN,
    "drain-trace",
    *PAIRS,
    "pairs-trace",
    *PAGE_PREFETCH,
    "pages-trace",
    *BALANCE,
    "balance-trace",
    *EARLY_DISPATCH,
    "early-trace",
    *GR_BELL_BRIDGE,
    "bridge-trace",
    *STREAMING,
    "stream-trace",
    *COMMIT_MODES,
    *LOAN_ORDER,
    *KV_ANTICIPATION,
    "kv-retain-layer",
    "kv-decode-cache",
    *VERIFY_Q8,
    *FRONT_WARM,
    *FRONT_CONTROLS,
    *PROJECTION_GRIDS,
    *PROJECTION_SPACING,
    *LENS_MODES,
    *ALIGNMENT_MODES,
    *PLE_READERS,
    "cold-q6",
    "cold-q5k-opt",
    "q5k-observe",
    "q5k-trace",
    "cold-team",
    "cold-wave",
    "stripe-prefetch",
    "parallel-bell",
    "bell-profile",
    "bell-fan",
    "bell-staged",
    "fused-bell",
    "zero-placeholder",
    "strict-lookup",
    "history-agreement",
    "branch-verify",
    "branch-stress",
    "branch-probe",
    "branch-tuned",
    "gdn-prefill",
    "gdn-striped",
    *GR_PREFILL,
    "aggregate-ring",
    "residual-spill",
    "gather-cs",
    "gather-l2",
    "gather-order",
    "gather-reverse",
    "gather-narrow",
    "cold-runahead",
    "cold-next",
    "cold-same",
    "swap-samples",
    "q8-projection",
    *ACTIVE_ROWS,
    "active-rows-trace",
    "short-rows",
    "q4-tiles",
    "shared-fuse",
    "gr-mma",
    "wide-q8",
    "lm-head-planes",
    "draft-head-q4",
    "ple-ahead",
    "host-expert-ahead",
    "sync-return",
    "sync-rank",
    *EPOCH_POLICIES,
    "post-cache-budget",
)


def diagnostic_experiment(
    experiments: object, *, expert_half_life: object = None, trades_per_round: object = None
) -> str | None:
    """Keep profiling and execution paths with known parity failures out of speed gates."""
    if trades_per_round == 32 and expert_half_life in (32, 64, 96):
        return "expert-order"
    if not isinstance(experiments, (list, tuple)):
        return None
    if "stream-trace" in experiments:
        return "stream-trace"
    if "reclaim-trace" in experiments:
        return "reclaim-trace"
    if "active-rows-trace" in experiments:
        return "active-rows-trace"
    for name in experiments:
        if not isinstance(name, str):
            continue
        if name.startswith(("branch-", "align-", "commit-")) or name in (
            *DIVERGENCE,
            *LOAN_ORDER,
            *ACTIVE_ROWS,
            "bell-profile",
            "lens-measure",
            "lens-scalar",
            "balance-trace",
            "balance-probe",
            "drain-observe",
            "drain-trace",
            "pairs-observe",
            "pairs-trace",
            "pages-observe",
            "pages-trace",
            "cold-q5k-opt",
            "q5k-observe",
            "q5k-trace",
            "early-trace",
            *GR_BELL_BRIDGE,
            "bridge-trace",
            *FRONT_WARM,
            *FRONT_CONTROLS,
            *STREAMING,
            "reclaim-audit",
            "reclaim-select",
            "reclaim-workspace",
            "reclaim-full",
            "residency-observe",
            "residency-trace",
        ):
            return name
    return None


def checked_experiments(value: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or any(x not in EXPERIMENTS for x in value):
        raise ValueError("Unknown execution experiment")
    if len(set(value)) != len(value):
        raise ValueError("Duplicate experiment")
    if "cold-wave" in value and {"cold-team", "bell-profile"}.intersection(value):
        raise ValueError("Cold wave requires independent CPU stages without phase timing")
    if sum(option.startswith("gather-") for option in value) > 1:
        raise ValueError("Select one prefill gather policy")
    if len(DIVERGENCE.keys() & set(value)) > 1:
        raise ValueError("Select one branch arithmetic diagnostic")
    reclaim = RECLAIM.keys() & set(value)
    if len(reclaim) > 1:
        raise ValueError("Select one residency reclaim mode")
    if "reclaim-trace" in value and not reclaim:
        raise ValueError("Select a reclaim mode before enabling its trace")
    drain = DRAIN.keys() & set(value)
    if len(drain) > 1:
        raise ValueError("Select one CPU tail scheduling mode")
    if "drain-trace" in value and not drain:
        raise ValueError("Drain telemetry requires a CPU tail scheduling mode")
    if drain and (
        "cold-wave" not in value
        or {"cold-same", "cold-next", "cold-runahead", "stripe-prefetch"}.intersection(value)
    ):
        raise ValueError(
            "CPU tail scheduling requires cold-wave without same-layer prefetch or runahead"
        )
    if len(BALANCE.keys() & set(value)) > 1:
        raise ValueError("Select one cold expert balance mode")
    pairs = PAIRS.keys() & set(value)
    if len(pairs) > 1 or ("pairs-trace" in value and not pairs):
        raise ValueError("Select one two-row pair dispatch mode")
    pages = PAGE_PREFETCH.keys() & set(value)
    if len(pages) > 1 or ("pages-trace" in value and not pages):
        raise ValueError("Select one page prefetch mode")
    if pages and {"cold-same", "cold-runahead", "stripe-prefetch"}.intersection(value):
        raise ValueError("Only one policy can own same-layer page prefetch")
    early = EARLY_DISPATCH.keys() & set(value)
    bridge = GR_BELL_BRIDGE.keys() & set(value)
    if len(bridge) > 1 or ("bridge-trace" in value and not bridge):
        raise ValueError("Select one GR bridge mode")
    if bridge and (early or "fused-bell" in value):
        raise ValueError("The GR bridge must have exclusive ownership of the expert ring")
    if len(early) > 1:
        raise ValueError("Select one early dispatch mode")
    if early.intersection(("early-return", "early-all", "early-all-defer")) and (
        {"bell-profile", "bell-fan", "bell-staged"}.intersection(value)
        or VERIFY_Q8.keys() & set(value)
    ):
        raise ValueError("Select one GPU return implementation")
    if len(STREAMING.keys() & set(value)) > 1 or (
        "aggregate-ring" in value and STREAMING.keys() & set(value)
    ):
        raise ValueError("Select one prefill staging implementation")
    if len(set(COMMIT_MODES).intersection(value)) > 1:
        raise ValueError("Select one commit validation mode")
    if len(PLE_READERS.keys() & set(value)) > 1:
        raise ValueError("Select one direct PLE reader count")
    q5k = {"cold-q5k-opt", "q5k-observe"} & set(value)
    if len(q5k) > 1 or (q5k and {"align-uniform", "align-rowdot", "align-scalar"} & set(value)):
        raise ValueError("Select one Q5_K reduction strategy")
    if "q5k-trace" in value and "cold-q5k-opt" not in value:
        raise ValueError("Q5_K execution counts require cold-q5k-opt")
    if len(set(ALIGNMENT_MODES).intersection(value)) > 1:
        raise ValueError("Select one branch alignment mode")
    if len(set(KV_ANTICIPATION).intersection(value)) > 1:
        raise ValueError("Select one cold KV anticipation mode")
    q8 = VERIFY_Q8.keys() & set(value)
    warm = FRONT_WARM.keys() & set(value)
    if len(warm) > 1 or (not warm and set(FRONT_CONTROLS).intersection(value)):
        raise ValueError("Select one front projection prefetch mode")
    if len(FRONT_GRIDS.keys() & set(value)) > 1:
        raise ValueError("Select one front projection grid")
    if warm and (
        q8
        or {
            "bell-fan",
            "bell-staged",
            "bell-profile",
            "early-all",
            "early-return",
            "early-all-defer",
        }.intersection(value)
    ):
        raise ValueError("Only one Bell return path can perform front projection prefetch")
    if len(q8) > 1:
        raise ValueError("Select one Q8 prefetch budget")
    grids = PROJECTION_GRIDS.keys() & set(value)
    if len(grids) > 1:
        raise ValueError("Select one projection grid")
    spacing = PROJECTION_SPACING.keys() & set(value)
    if len(spacing) > 1:
        raise ValueError("Select one projection spacing")
    if (grids or spacing) and not q8:
        raise ValueError("Projection hints require a Q8 prefetch budget")
    if q8 and {"bell-fan", "bell-staged", "bell-profile"}.intersection(value):
        raise ValueError("Q8 prefetch requires the original Bell return path")
    if len(set(LENS_MODES).intersection(value)) > 1:
        raise ValueError("Select one router prediction mode")
    if sum(option.startswith("branch-") for option in value) > 1:
        raise ValueError("Select one branch verification policy")
    active_rows = ACTIVE_ROWS.keys() & set(value)
    if len(active_rows) > 1:
        raise ValueError("Select one active rows mode")
    if len(active_rows) + ("short-rows" in value) + ("q4-tiles" in value) > 1:
        raise ValueError("Select one GPU expert kernel")
    if "gdn-prefill" in value and "gdn-striped" in value:
        raise ValueError("Select one GDN prefill implementation")
    if len((GR_PREFILL.keys() | {"gr-mma"}).intersection(value)) > 1:
        raise ValueError("Select one GR prefill implementation")
    if len(set(LOAN_ORDER).intersection(value)) > 1:
        raise ValueError("Select one expert return order")
    if len(set(EPOCH_POLICIES).intersection(value)) > 1:
        raise ValueError("Select one expert residency schedule")
    if len({"bell-profile", "bell-fan", "bell-staged"}.intersection(value)) > 1:
        raise ValueError("Select one CPU expert return path")
    if len({"cold-runahead", "cold-next", "cold-same"}.intersection(value)) > 1:
        raise ValueError("Select one cold expert prefetch policy")
    return tuple(sorted(value))
