"""Application service orchestrating independent-process benchmark arms."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..domain.models import ArmRunOutput, CompareArm, CompareReport
from ..domain.ports import BenchProcessPort
from .verifier import parse_jsonl_output, verify_and_compare


class ArmExecutionError(RuntimeError):
    """Raised when a child real_weight_cpu_bench subprocess exits non-zero."""


class MatrixCompareService:
    """Runs each arm in an isolated OS process and enforces byte-for-byte parity."""

    def __init__(self, runner: BenchProcessPort) -> None:
        self._runner = runner

    def run_matrix(
        self,
        arms: Sequence[CompareArm],
        *,
        bench_bin: Path,
        model_path: Path,
        manifest_path: Path,
        extra_args: Sequence[str] = (),
        jsonl_dir: Path | None = None,
        reference_arm_id: str | None = None,
        timeout_seconds: float | None = 600.0,
    ) -> CompareReport:
        if not arms:
            raise ValueError("at least one CompareArm is required")

        outputs: list[ArmRunOutput] = []
        for arm in arms:
            arm.validate()
            jsonl_path = (jsonl_dir / f"{arm.arm_id}.jsonl") if jsonl_dir is not None else None
            proc = self._runner.run_arm(
                arm,
                bench_bin=bench_bin,
                model_path=model_path,
                manifest_path=manifest_path,
                extra_args=extra_args,
                jsonl_out=jsonl_path,
                timeout_seconds=timeout_seconds,
            )
            if proc.exit_code != 0:
                stderr_preview = proc.stderr_text.strip().splitlines()[-8:]
                raise ArmExecutionError(
                    f"arm {arm.arm_id!r} exited with code {proc.exit_code}: "
                    + " | ".join(stderr_preview)
                )
            outputs.append(
                parse_jsonl_output(
                    arm,
                    proc.stdout_text,
                    wall_seconds=proc.wall_seconds,
                )
            )

        return verify_and_compare(outputs, reference_arm_id=reference_arm_id)
