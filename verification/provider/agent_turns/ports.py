"""Ports and the loopback session context shared by the application and adapters."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from .domain.models import CaseOutcome


@dataclass(frozen=True)
class LiveContext:
    urls: Mapping[str, str]
    api_key: str = field(repr=False)
    model: str
    is_idle: Callable[[], bool]
    timeout_s: float = 240.0
    idle_timeout_s: float = 30.0
    poll_s: float = 0.02

    def __post_init__(self) -> None:
        if self.timeout_s <= 0 or self.idle_timeout_s <= 0 or not 0 < self.poll_s <= 1:
            raise ValueError("Timeouts must be positive and poll interval must be within (0, 1]")

    def wait_idle(self, timeout_s: float | None = None) -> tuple[bool, float]:
        limit = self.idle_timeout_s if timeout_s is None else timeout_s
        started = time.monotonic()
        deadline = started + limit
        while not self.is_idle():
            if time.monotonic() >= deadline:
                return False, (time.monotonic() - started) * 1000.0
            time.sleep(self.poll_s)
        return True, (time.monotonic() - started) * 1000.0

    def redact(self, text: str) -> str:
        value = text.replace(self.api_key, "[redacted]") if self.api_key else text
        value = " ".join(value.split())
        return value[:400] or "request failed"


class AgentTurnDriver(Protocol):
    protocol: str

    def tool_flow(self, context: LiveContext) -> CaseOutcome: ...

    def stream_close_recovery(self, context: LiveContext) -> CaseOutcome: ...

    def cancel_state(self, context: LiveContext) -> CaseOutcome: ...
