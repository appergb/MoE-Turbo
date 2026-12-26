"""Compose the default local Heretic-v3 runtime through the application root."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inference.placement.plan import Plan
from inference.placement.settings import checked, configure
from windows.launch.composition import Application

from .model import Model

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABEL = "native"


def select_plan(plan: Plan | Mapping[str, Any] | None = None) -> Plan:
    """Resolve an offline plan without probing hardware or reading installation files."""
    if plan is None:
        return Plan()
    if isinstance(plan, Plan):
        return plan
    if isinstance(plan, Mapping):
        return configure(Plan(), plan)
    raise TypeError("plan must be a Plan, a mapping of Plan overrides, or None")


def _checked_label(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not all(character.isalnum() or character in "_-" for character in value)
    ):
        raise ValueError("label must contain only letters, digits, '_' or '-'")
    return value


def load(
    *,
    plan: Plan | Mapping[str, Any] | None = None,
    context: int | None = None,
    concurrency: int | None = None,
    root: str | os.PathLike[str] | None = None,
    source: str | os.PathLike[str] | None = None,
    executable: str | os.PathLike[str] | None = None,
    label: str = DEFAULT_LABEL,
) -> Model:
    """Load the local Qwen4 Heretic-v3 model for direct Python calls.

    `context` and `concurrency` override the corresponding entries in a sparse
    `plan` and the installation settings before hardware selection. A complete
    `Plan` bypasses selection and must be passed without those two options.
    `root` locates the installation, `source` its PolyStrata tree, `executable`
    the engine binary and `label` the engine log.
    """
    _checked_label(label)
    if plan is not None and not isinstance(plan, (Plan, Mapping)):
        raise TypeError("plan must be a Plan, a mapping of Plan overrides, or None")
    if isinstance(plan, Plan) and (context is not None or concurrency is not None):
        raise TypeError("Use a mapping instead of a complete Plan with context or concurrency")
    overrides = dict(plan) if isinstance(plan, Mapping) else {}
    if context is not None:
        overrides["context"] = context
    if concurrency is not None:
        overrides["concurrency"] = concurrency
    overrides = checked(overrides)
    application = Application(
        Path(root).expanduser().resolve() if root is not None else DEFAULT_ROOT,
        Path(executable).expanduser().resolve() if executable is not None else None,
    )
    if source is not None:
        application.source = Path(source).expanduser().resolve()
    selected = plan if isinstance(plan, Plan) else application.installed_plan(overrides)
    runtime, formats = application.local(selected, label=label)
    try:
        return Model(runtime, formats, selected)
    except BaseException:
        runtime.close()
        raise
