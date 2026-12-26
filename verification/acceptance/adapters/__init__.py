"""Outbound and inbound I/O adapters for acceptance verification."""

from __future__ import annotations

from .jsonl_reader import JsonlReportReader
from .presenter import TextJsonPresenter

__all__ = ["JsonlReportReader", "TextJsonPresenter"]
