"""Built-in low-cost screening matrices for Windows i9-13900HX + custom JSON loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..domain.models import CompareArm

VALID_PRESETS: tuple[str, ...] = (
    "threads",
    "chunking",
    "scheduling",
    "kernels",
    "screen_all",
    "offline_smoke",
)


def build_preset_arms(
    preset: str,
    *,
    base_threads: int = 16,
    pin_workers: str = "auto",
) -> tuple[CompareArm, ...]:
    """Construct an ordered tuple of isolated-process benchmark arms."""
    if base_threads < 1 or base_threads > 256:
        raise ValueError(f"base_threads must be in 1..256, got {base_threads}")

    if preset == "threads":
        counts = (4, 8, 12, 16, 20, 24)
        arms = [
            CompareArm(
                arm_id=f"thr_{t}_pin_{pin_workers}",
                label=f"{t} threads (pin={pin_workers})",
                threads=t,
                pin_workers=pin_workers,
            )
            for t in counts
        ]
        arms.append(
            CompareArm(
                arm_id=f"thr_{base_threads}_pin_none",
                label=f"{base_threads} threads (unpinned)",
                threads=base_threads,
                pin_workers="none",
            )
        )
        return tuple(arms)

    if preset == "chunking":
        return (
            CompareArm(
                arm_id="chunk_default",
                label="default engine heuristic",
                threads=base_threads,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="chunk_p8_d8",
                label="PER=8 DPER=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "8", "MOE_TURBO_Q4K_DPER": "8"},
            ),
            CompareArm(
                arm_id="chunk_p16_d8",
                label="PER=16 DPER=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "16", "MOE_TURBO_Q4K_DPER": "8"},
            ),
            CompareArm(
                arm_id="chunk_p16_d16",
                label="PER=16 DPER=16",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "16", "MOE_TURBO_Q4K_DPER": "16"},
            ),
            CompareArm(
                arm_id="chunk_p32_d16",
                label="PER=32 DPER=16",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "32", "MOE_TURBO_Q4K_DPER": "16"},
            ),
            CompareArm(
                arm_id="chunk_p32_d32",
                label="PER=32 DPER=32",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "32", "MOE_TURBO_Q4K_DPER": "32"},
            ),
        )

    if preset == "scheduling":
        return (
            CompareArm(
                arm_id="sched_baseline",
                label="baseline default",
                threads=base_threads,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="sched_cold_wave",
                label="MOE_TURBO_COLD_WAVE=1",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_WAVE": "1"},
            ),
            CompareArm(
                arm_id="sched_cold_team",
                label="MOE_TURBO_COLD_TEAM=1",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_TEAM": "1"},
            ),
            CompareArm(
                arm_id="sched_tail_8",
                label="MOE_TURBO_WORKER_TAIL=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_WORKER_TAIL": "8"},
            ),
            CompareArm(
                arm_id="sched_wave_tail_8",
                label="COLD_WAVE=1 + WORKER_TAIL=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_WAVE": "1", "MOE_TURBO_WORKER_TAIL": "8"},
            ),
            CompareArm(
                arm_id="sched_stripe_pf",
                label="warm_next=1 + STRIPE_PREFETCH=1",
                threads=base_threads,
                pin_workers=pin_workers,
                warm_next=True,
                env={"MOE_TURBO_STRIPE_PREFETCH": "1"},
            ),
            CompareArm(
                arm_id="sched_spin_0us",
                label="STRATA_POLY_CPU_SPIN_US=0 (legacy)",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"STRATA_POLY_CPU_SPIN_US": "0"},
            ),
        )

    if preset == "kernels":
        return (
            CompareArm(
                arm_id="kern_q4k_q6k_default",
                label="Q4K=1 Q6K=1 VNNI=1 PF=2",
                threads=base_threads,
                pin_workers=pin_workers,
                env={
                    "MOE_TURBO_Q4K_COMPUTE": "1",
                    "MOE_TURBO_Q6K_COMPUTE": "1",
                    "MOE_TURBO_Q4K_VNNI": "1",
                    "MOE_TURBO_Q6K_VNNI": "1",
                },
            ),
            CompareArm(
                arm_id="kern_upstream_off",
                label="Q4K=0 Q6K=0 (upstream baseline)",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_COMPUTE": "0", "MOE_TURBO_Q6K_COMPUTE": "0"},
            ),
            CompareArm(
                arm_id="kern_q4k_only",
                label="Q4K=1 Q6K=0",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_COMPUTE": "1", "MOE_TURBO_Q6K_COMPUTE": "0"},
            ),
            CompareArm(
                arm_id="kern_avx2_no_vnni",
                label="Q4K=1 Q6K=1 VNNI=0 (AVX2)",
                threads=base_threads,
                pin_workers=pin_workers,
                env={
                    "MOE_TURBO_Q4K_COMPUTE": "1",
                    "MOE_TURBO_Q6K_COMPUTE": "1",
                    "MOE_TURBO_Q4K_VNNI": "0",
                    "MOE_TURBO_Q6K_VNNI": "0",
                },
            ),
            CompareArm(
                arm_id="kern_pf0",
                label="Q4K_PF=0 Q6K_PF=0",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PREFETCH": "0", "MOE_TURBO_Q6K_PREFETCH": "0"},
            ),
            CompareArm(
                arm_id="kern_pf5_rolling",
                label="Q4K_PF=5 (rolling) Q6K_PF=2",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PREFETCH": "5", "MOE_TURBO_Q6K_PREFETCH": "2"},
            ),
        )

    if preset == "screen_all":
        return (
            CompareArm(
                arm_id="base_t16",
                label="t=16 default",
                threads=base_threads,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="thr_8",
                label="t=8 default",
                threads=8,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="thr_12",
                label="t=12 default",
                threads=12,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="thr_20",
                label="t=20 default",
                threads=20,
                pin_workers=pin_workers,
            ),
            CompareArm(
                arm_id="cold_wave",
                label="t=base COLD_WAVE=1",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_WAVE": "1"},
            ),
            CompareArm(
                arm_id="cold_team",
                label="t=base COLD_TEAM=1",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_TEAM": "1"},
            ),
            CompareArm(
                arm_id="tail_8",
                label="t=base WORKER_TAIL=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_WORKER_TAIL": "8"},
            ),
            CompareArm(
                arm_id="wave_tail_8",
                label="t=base COLD_WAVE=1 + TAIL=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_COLD_WAVE": "1", "MOE_TURBO_WORKER_TAIL": "8"},
            ),
            CompareArm(
                arm_id="chunk_p16_d8",
                label="t=base PER=16 DPER=8",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PER": "16", "MOE_TURBO_Q4K_DPER": "8"},
            ),
            CompareArm(
                arm_id="upstream_kernels",
                label="t=base Q4K=0 Q6K=0",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_COMPUTE": "0", "MOE_TURBO_Q6K_COMPUTE": "0"},
            ),
            CompareArm(
                arm_id="pf5_rolling",
                label="t=base Q4K_PF=5",
                threads=base_threads,
                pin_workers=pin_workers,
                env={"MOE_TURBO_Q4K_PREFETCH": "5", "MOE_TURBO_Q6K_PREFETCH": "2"},
            ),
        )

    if preset == "offline_smoke":
        return (
            CompareArm(arm_id="t1_ref", label="1 thread reference", threads=1, pin_workers="none"),
            CompareArm(arm_id="t2_base", label="2 threads default", threads=2, pin_workers="none"),
            CompareArm(
                arm_id="t4_wave",
                label="4 threads COLD_WAVE=1",
                threads=4,
                pin_workers="none",
                env={"MOE_TURBO_COLD_WAVE": "1"},
            ),
            CompareArm(
                arm_id="t4_team",
                label="4 threads COLD_TEAM=1",
                threads=4,
                pin_workers="none",
                env={"MOE_TURBO_COLD_TEAM": "1"},
            ),
        )

    raise ValueError(f"unknown preset {preset!r}; choose from {list(VALID_PRESETS)}")


def load_arms_from_json(path: Path) -> tuple[CompareArm, ...]:
    """Load custom comparison arms from a JSON file (`{"arms": [...]}` or `[...]`)."""
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    items = raw["arms"] if isinstance(raw, dict) and "arms" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty JSON list of arm specs")
    arms: list[CompareArm] = []
    seen: set[str] = set()
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise TypeError(f"{path}: arm #{idx} must be an object")
        arm_id = str(entry.get("arm_id", "")).strip()
        if not arm_id:
            raise ValueError(f"{path}: arm #{idx} missing arm_id")
        if arm_id in seen:
            raise ValueError(f"{path}: duplicate arm_id {arm_id!r}")
        seen.add(arm_id)
        raw_env = entry.get("env", {})
        if not isinstance(raw_env, dict):
            raise TypeError(f"{path}: arm {arm_id!r} env must be an object")
        arm = CompareArm(
            arm_id=arm_id,
            label=str(entry.get("label", arm_id)),
            threads=int(entry["threads"]),
            pin_workers=str(entry.get("pin_workers", "none")),
            warm_next=bool(entry.get("warm_next", False)),
            env={str(k): str(v) for k, v in raw_env.items()},
        )
        arm.validate()
        arms.append(arm)
    return tuple(arms)
