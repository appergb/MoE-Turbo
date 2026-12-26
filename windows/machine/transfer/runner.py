"""Concrete adapter executing the CUDA transfer microbenchmark and reading cache."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from windows.machine.cache import publish

from .analyze import matches_machine
from .models import TransferCalibration
from .parse import load_calibration_file, parse_calibration_json
from .ports import (
    CommandResult,
    CommandRunner,
    MachineIdentityLike,
    TransferError,
    TransferUnavailableError,
    TransferValidationError,
)

EXIT_CUDA_UNAVAILABLE = 3


class SubprocessRunner:
    """Default CommandRunner backed by subprocess.run with bounded timeout."""

    def run(self, args: Sequence[str], *, timeout_s: float) -> CommandResult:
        try:
            proc = subprocess.run(
                list(args),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise TransferUnavailableError(f"Failed to launch {args[0]}: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise TransferError(f"Transfer calibration timed out after {timeout_s}s") from exc
        return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def default_transfer_exe(root: Path) -> Path:
    """Default build output path mirroring windows/machine/measure.py conventions."""
    return root / "build" / "contracts" / "machine_transfer.exe"


def default_cache_path(root: Path) -> Path:
    """Runtime calibration cache path parallel to .runtime/calibration.json."""
    return root / ".runtime" / "transfer_calibration.json"


class ExecutableTransferCalibrator:
    """TransferCalibrator adapter invoking the compiled machine_transfer executable."""

    def __init__(
        self,
        exe: Path,
        *,
        runner: CommandRunner | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._exe = exe
        self._runner = runner if runner is not None else SubprocessRunner()
        self._timeout_s = float(timeout_s)

    def build_command(
        self,
        *,
        device: int = 0,
        warmup: int = 3,
        samples: int = 20,
        chunk_mib: int = 2,
        h2d_mib: int = 32,
        vram_budget_mib: int = 0,
        pinned_budget_mib: int = 32,
        skip_uva: bool = False,
    ) -> list[str]:
        args = [
            str(self._exe),
            "--device",
            str(device),
            "--warmup",
            str(warmup),
            "--samples",
            str(samples),
            "--chunk-mib",
            str(chunk_mib),
            "--h2d-mib",
            str(h2d_mib),
            "--vram-budget-mib",
            str(vram_budget_mib),
            "--pinned-budget-mib",
            str(pinned_budget_mib),
        ]
        if skip_uva:
            args.append("--skip-uva")
        return args

    def run_raw(
        self,
        *,
        device: int = 0,
        warmup: int = 3,
        samples: int = 20,
        chunk_mib: int = 2,
        h2d_mib: int = 32,
        vram_budget_mib: int = 0,
        pinned_budget_mib: int = 32,
        skip_uva: bool = False,
    ) -> tuple[str, TransferCalibration]:
        if not self._exe.is_file():
            raise TransferUnavailableError(
                f"Transfer calibration executable not built: {self._exe}"
            )
        cmd = self.build_command(
            device=device,
            warmup=warmup,
            samples=samples,
            chunk_mib=chunk_mib,
            h2d_mib=h2d_mib,
            vram_budget_mib=vram_budget_mib,
            pinned_budget_mib=pinned_budget_mib,
            skip_uva=skip_uva,
        )
        result = self._runner.run(cmd, timeout_s=self._timeout_s)
        if result.returncode == EXIT_CUDA_UNAVAILABLE:
            detail = result.stderr.strip() or "no CUDA device or driver available"
            raise TransferUnavailableError(detail)
        if result.returncode != 0:
            detail = result.stderr.strip() or f"exit code {result.returncode}"
            raise TransferError(f"machine_transfer failed: {detail}")
        calibration = parse_calibration_json(result.stdout, require_verified=True)
        return result.stdout, calibration

    def measure(
        self,
        *,
        device: int = 0,
        warmup: int = 3,
        samples: int = 20,
        chunk_mib: int = 2,
        h2d_mib: int = 32,
        vram_budget_mib: int = 0,
        pinned_budget_mib: int = 32,
        skip_uva: bool = False,
    ) -> TransferCalibration:
        _, calibration = self.run_raw(
            device=device,
            warmup=warmup,
            samples=samples,
            chunk_mib=chunk_mib,
            h2d_mib=h2d_mib,
            vram_budget_mib=vram_budget_mib,
            pinned_budget_mib=pinned_budget_mib,
            skip_uva=skip_uva,
        )
        return calibration


def load_cached_calibration(
    cache_path: Path, host: MachineIdentityLike | None = None
) -> TransferCalibration | None:
    """Load a verified cached calibration; return None on missing, invalid, or host mismatch."""
    if not cache_path.is_file():
        return None
    try:
        cal = load_calibration_file(cache_path, require_verified=True)
    except (OSError, ValueError, OverflowError):
        return None
    if cal.synthetic:
        return None
    if host is not None and not matches_machine(cal, host):
        return None
    return cal


def save_calibration_json(cache_path: Path, raw_json: str) -> TransferCalibration:
    """Validate raw JSON and atomically persist it to cache_path."""
    cal = parse_calibration_json(raw_json, require_verified=True)
    if cal.synthetic:
        raise TransferValidationError("Refusing to persist synthetic fixture as live cache")
    publish(cache_path, raw_json)
    return cal
