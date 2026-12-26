"""Parameter-injected adapters over the single existing composition root (Application).

This module NEVER constructs PolyStrata, Llama, LocalModel, Formats, Reader, or Meters
directly. All real runtime wiring delegates strictly to `windows.launch.composition.Application`
and `moe_turbo.model.Model`.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from inference.placement.laptop import compatible_text_settings
from inference.placement.plan import Plan
from inference.placement.settings import checked, configure
from moe_turbo.loading import select_plan as select_plan_from_mapping
from moe_turbo.model import Model
from windows.launch.composition import Application


def resolve_plan(
    app: Application,
    *,
    plan_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    context: int | None = None,
    force_cold_prefix: bool = False,
    laptop_text: bool = False,
) -> Plan:
    """Resolve an immutable Plan using Application.recommended() or explicit plan overrides."""
    file_overrides: dict[str, Any] = {}
    installed = app.root / ".runtime/plan.json"
    if plan_path is None and installed.is_file():
        plan_path = installed
    if plan_path is not None:
        raw = json.loads(plan_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError(f"Plan file {plan_path} must contain a JSON object")
        file_overrides = checked(raw)
    explicit = {k: v for k, v in (overrides or {}).items() if v is not None}
    if context is not None:
        explicit["context"] = context
    merged_overrides = {**file_overrides, **checked(explicit)}

    try:
        base = app.recommended(
            context=merged_overrides.get("context", 32768),
            concurrency=merged_overrides.get("concurrency", 1),
            backend=merged_overrides.get("backend"),
            laptop_text=laptop_text and compatible_text_settings(merged_overrides),
        )
    except RuntimeError:
        if sys.platform == "win32":
            raise
        # Outside Windows x64, fall back to Plan() defaults via moe_turbo.loading.select_plan.
        base = select_plan_from_mapping(None)

    plan = configure(base, file_overrides, explicit)
    if force_cold_prefix and "prefix_mib" not in merged_overrides:
        plan = replace(plan, prefix_mib=0)
    return plan


@contextmanager
def open_local_model(
    app: Application,
    plan: Plan,
    *,
    label: str = "ability",
) -> Iterator[Model]:
    """Acquire (LocalModel, Formats) exclusively through Application.local()."""
    with app.measurement():
        runtime, formats = app.local(plan, label=label)
        with Model(runtime, formats, plan) as model:
            yield model


@contextmanager
def open_raw_executor(
    app: Application,
    plan: Plan,
    *,
    label: str = "ability-bench",
) -> Iterator[tuple[Any, Any, float]]:
    """Acquire verified executor and codec exclusively through Application."""
    codec = app.codec()
    app.verify(*plan.assets)
    with app.measurement():
        started = time.perf_counter()
        with closing(app.executor(plan, label)) as worker:
            ready_elapsed_s = time.perf_counter() - started
            yield worker, codec, ready_elapsed_s
