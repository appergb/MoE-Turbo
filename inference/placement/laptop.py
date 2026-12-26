"""Select the measured 8 GiB Ada operating point only with enough free memory."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .plan import Machine, Plan


def compatible_text_settings(settings: Mapping[str, object]) -> bool:
    """Keep a custom placement intact when a text benchmark requests the laptop preset."""
    measured = {
        "backend": "poly",
        "context": 32768,
        "concurrency": 1,
        "threads": 16,
        "kv": "fp16",
        "draft": "dflash2",
        "quantization": "ud-q4-k-xl",
    }
    return all(
        name in ("prefix_mib", "diagnostic") or (name in measured and measured[name] == value)
        for name, value in settings.items()
    )


def tune_laptop(plan: Plan, host: Machine, *, laptop_text: bool = False) -> Plan:
    if (
        host.architecture != "8.9"
        or not 7680 <= host.total_mib < 9216
        or host.free_mib < 7680
        or host.ram_mib < 30720
        or host.available_mib < 24576
        or plan.threads < 8
        or plan.concurrency != 1
        or not 16384 <= plan.context <= 32768
        or "avx2" not in host.isa
    ):
        return plan
    # Prefer the calibration over a bandwidth estimate from the DIMM labels.
    if host.bandwidth_gbs:
        if host.bandwidth_gbs < 40:
            return plan
    elif host.memory_modules < 2 or host.memory_mt_s < 4800:
        return plan

    tuned = replace(
        plan,
        prompt_batch=1024,
        reserve_mib=384,
        ple_direct=False,
        ple_warm_mib=11264,
        pin_mib=0,
        vram_pool=True,
        kv_whole=False,
        fixed_costs=False,
        draft_lookup=6,
        bell_prearm=True,
        lend_stage=True,
        aggregate_tokens=24576,
        aggregate_stages=3,
        bulk_pin_mib=4096,
        ple_prefetch=True,
        coalesce_staging=True,
        read_ahead=False,
        expert_placement="balanced",
        demote_reclaim=True,
        cold_kernel="all",
        cold_prefetch=3,
        experiments=("cold-q6", "parallel-bell"),
    )
    if (
        laptop_text
        and tuned.context == 32768
        and tuned.threads == 16
        and "windows" in host.name.casefold()
        and "rtx 4070 laptop" in host.gpu.casefold()
        and "vnni" in host.isa
        and host.bandwidth_gbs >= 40
    ):
        return replace(
            tuned,
            ple_direct=True,
            ple_warm_mib=0,
            aggregate_tokens=16384,
            fixed_costs=True,
            diagnostic=False,
            experiments=(
                "cold-q6",
                "cold-wave",
                "early-bell",
                "gather-reverse",
                "gdn-striped",
                "gr-all",
                "parallel-bell",
                "projection-ctas-8",
                "residency-epoch",
                "short-rows",
                "verify-q8",
            ),
        )
    return tuned
