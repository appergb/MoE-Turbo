"""Resolve sparse user overrides on top of a hardware recommendation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, replace
from typing import Any

from .plan import Plan

NAMES = frozenset(field.name for field in fields(Plan))
_SHARED_OPTIONS = {
    "context",
    "concurrency",
    "kv",
    "quantization",
    "threads",
    "prompt_batch",
    "reserve_mib",
    "moe_cache_mib",
    "diagnostic",
    "trace_steps",
}
_LAYOUT_CONTROLS = {
    "context",
    "concurrency",
    "kv",
    "kv_blocks",
    "chunked_kv",
    "kv_stage_above",
    "kv_ahead",
    "kv_warm_mib",
    "expert_swaps",
}


def require_stock_compatible(plan: Plan) -> None:
    """Reject native storage and prefill controls on the pinned stock executable."""
    if plan.kv_warm_mib or plan.kv_read_rows or plan.kv_ahead:
        raise ValueError("KV staging and prefetch controls require a MoE-Turbo native build")
    if plan.ple_warm_mib or plan.aggregate_tokens > 20480:
        raise ValueError("Extended prefill controls require a MoE-Turbo native build")


def checked(settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise TypeError("Plan overrides must be a mapping")
    if any(not isinstance(name, str) for name in settings):
        raise ValueError("Plan option names must be strings")
    unknown = sorted(set(settings) - NAMES)
    if unknown:
        raise ValueError("Unknown plan option(s): " + ", ".join(unknown))
    for name in ("context", "concurrency"):
        if name in settings and type(settings[name]) is not int:
            raise TypeError(f"Plan option {name} must be an integer")
    return dict(settings)


def configure(
    base: Plan,
    settings: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> Plan:
    """Apply saved settings and call-specific overrides to the final recommendation."""
    changes = checked(settings)
    explicit = checked(overrides) if overrides is not None else {}
    if explicit:
        if explicit.get("backend", "poly") != "poly" and changes.get("backend", "poly") == "poly":
            # A llama.cpp runtime cannot inherit a PolyStrata draft or cache layout.
            changes = {name: value for name, value in changes.items() if name in _SHARED_OPTIONS}
        # A new mode supersedes incompatible saved controls. Do not construct a
        # transient Plan with the old controls and the new hardware layout.
        _complete(explicit, {**vars(base), **changes})
        changes.update(explicit)
    _complete(changes, vars(base))
    if _LAYOUT_CONTROLS.intersection(explicit):
        # Resolve dependencies only after merging both layers. Unchunked KV
        # prefetch, for example, is valid when the installed plan has multiple slots.
        _layout_defaults(explicit, {**vars(base), **changes})
        changes.update(explicit)
    _layout_defaults(changes, vars(base))
    if changes.get("backend", base.backend) != "poly" and changes.get("kv", base.kv) == "k8v4":
        raise ValueError('llama.cpp does not support k8v4 KV. Choose kv="fp16" or kv="q8_0".')
    return replace(base, **changes)


def _complete(changes: dict[str, Any], inherited: Mapping[str, Any]) -> None:
    """Preserve explicit values in this layer, including conflicts for Plan to reject."""
    if changes.get("aggregate_tokens") == 0:
        changes.setdefault("aggregate_stages", 0)
    if changes.get("kv_blocks"):
        changes.setdefault("kv_whole", False)
    if changes.get("kv_whole"):
        changes.setdefault("kv_blocks", 0)
    if changes.get("draft") in ("off", "mtp"):
        changes.setdefault("draft_screen", False)
        changes.setdefault("draft_quant", "auto")
        changes.setdefault("window_policy", "upstream")
        changes.setdefault("window_slope", None)
        if changes["draft"] == "off":
            changes.setdefault("window", 1)
            changes.setdefault("draft_vocabulary", "full")
    if changes.get("draft_screen") is False and inherited["draft_vocabulary"] == "dynamic":
        changes.setdefault("draft_vocabulary", "full")
    if changes.get("resident") is not None:
        changes.setdefault("expert_swaps", 0)
    if changes.get("expert_swaps"):
        changes.setdefault("resident", None)
    if changes.get("pin_mib"):
        changes.setdefault("bulk_pin_mib", 0)
    if changes.get("bulk_pin_mib") and inherited["pin_mib"]:
        changes.setdefault("pin_mib", 0)
    if changes.get("ple_warm_mib"):
        changes.setdefault("ple_direct", False)
    if changes.get("ple_direct"):
        changes.setdefault("ple_warm_mib", 0)


def _layout_defaults(changes: dict[str, Any], layout: Mapping[str, Any]) -> None:
    """Deactivate dependent controls when their backing cache or scheduler is disabled."""

    def current(name: str) -> Any:
        return changes.get(name, layout[name])

    no_blocks = current("kv_blocks") == 0
    if no_blocks:
        changes.setdefault("chunked_kv", False)
    chunked = current("chunked_kv")
    multi = current("concurrency") > 1
    k8v4 = current("kv") == "k8v4"
    if no_blocks or (chunked is False and not multi) or k8v4:
        changes.setdefault("kv_ahead", 0)
    if current("kv_ahead") == 0:
        changes.setdefault("kv_forecast", False)
    if chunked is False or multi or k8v4 or current("kv_stage_above") > 0:
        changes.setdefault("kv_warm_mib", 0)
    if current("kv_warm_mib") == 0:
        changes.setdefault("kv_prefill_mib", 0)
        changes.setdefault("kv_io_span", 1)
        changes.setdefault("kv_io_hints", 0)
        changes.setdefault("kv_reuse_mib", 0)
    if current("expert_swaps") == 0 or multi or chunked:
        changes.setdefault("expert_half_life", None)
        changes.setdefault("trades_per_round", None)
        changes.setdefault("duplicate_discount", 0)
        changes.setdefault("trace_experts", False)
