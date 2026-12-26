"""Isolated subprocess adapter for running ``real_weight_cpu_bench`` per arm.

Each arm runs in a brand-new OS process with all inherited ``MOE_TURBO_*`` and
``STRATA_*`` environment variables stripped before applying the arm's explicit
overrides. This is essential because ``cpu_experts.cpp`` caches environment
variables in ``static const`` locals once per process.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from ..domain.models import BenchProcessResult, CompareArm

_SCRUB_PREFIXES = ("MOE_TURBO_", "STRATA_")


class SubprocessBenchRunner:
    """Concrete ``BenchProcessPort`` executing ``real_weight_cpu_bench``."""

    def run_arm(
        self,
        arm: CompareArm,
        *,
        bench_bin: Path,
        model_path: Path,
        manifest_path: Path,
        extra_args: Sequence[str],
        jsonl_out: Path | None = None,
        timeout_seconds: float | None = None,
    ) -> BenchProcessResult:
        arm.validate()
        cmd: list[str] = [
            str(bench_bin),
            "--model",
            str(model_path),
            "--manifest",
            str(manifest_path),
            "--threads",
            str(arm.threads),
            "--pin-workers",
            arm.pin_workers,
            "--warm-next",
            "1" if arm.warm_next else "0",
            *extra_args,
        ]
        if jsonl_out is not None:
            jsonl_out.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--jsonl-out", str(jsonl_out)])

        clean_env = {
            k: v for k, v in os.environ.items() if not k.upper().startswith(_SCRUB_PREFIXES)
        }
        clean_env.update(arm.env)

        t0 = time.monotonic()
        completed = subprocess.run(
            cmd,
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        wall = time.monotonic() - t0
        stdout_text = (
            jsonl_out.read_text(encoding="utf-8")
            if (jsonl_out is not None and jsonl_out.is_file())
            else completed.stdout
        )
        return BenchProcessResult(
            arm_id=arm.arm_id,
            command=tuple(cmd),
            exit_code=completed.returncode,
            stdout_text=stdout_text,
            stderr_text=completed.stderr,
            wall_seconds=wall,
        )
