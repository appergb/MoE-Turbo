"""Shared fixtures for setup verification tests."""

from __future__ import annotations

import pytest

from windows.setup import assets


@pytest.fixture(autouse=True)
def _temp_assets_without_drive_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pytest temp directories live on the system drive; drive checks have their own tests."""
    monkeypatch.setattr(assets, "require_local_volume", lambda path: None)
