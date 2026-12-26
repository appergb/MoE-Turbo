"""Ports (abstract boundaries) and typed errors for transfer calibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .models import TransferCalibration


class TransferError(RuntimeError):
    """Base error for transfer calibration execution."""


class TransferUnavailableError(TransferError):
    """Raised when CUDA or the transfer calibration binary is unavailable."""


class TransferValidationError(ValueError):
    """Raised when a calibration report fails schema, physics, or verification checks."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class CommandRunner(Protocol):
    """Subprocess execution boundary injected into the calibration adapter."""

    def run(self, args: Sequence[str], *, timeout_s: float) -> CommandResult: ...


class TransferCalibrator(Protocol):
    """Application port for obtaining a validated hardware transfer calibration."""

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
    ) -> TransferCalibration: ...


class MachineIdentityLike(Protocol):
    """Structural contract satisfied by inference.placement.plan.Machine."""

    gpu: str
    architecture: str
    total_mib: int
