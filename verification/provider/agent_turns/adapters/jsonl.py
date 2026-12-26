"""Exclusive JSONL report adapter; one case row per line."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self


class ExclusiveJsonlReport:
    def __init__(self, path: Path, echo: Callable[[str], None] = print):
        self.path = Path(path)
        self._echo = echo
        self._handle = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("x", encoding="utf-8")
        return self

    def record(self, row: dict[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("Report is not open")
        line = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._handle.write(line + "\n")
        self._handle.flush()
        self._echo(line)

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
