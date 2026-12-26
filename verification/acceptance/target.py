"""Reproducible single-request workload and its throughput-only verdict."""

from __future__ import annotations

from pathlib import Path

from .domain.models import AcceptanceOptions
from .domain.ports import ReportReader
from .evaluate import evaluate_cohort

INPUT = 16384
OUTPUT = 1024
WARMUPS = 3
REPEATS = 10
TARGET = AcceptanceOptions(
    min_output_tokens=OUTPUT,
    min_cold_input_tokens=INPUT,
    min_repeats=REPEATS,
    min_warmup=WARMUPS,
    require_warmup=True,
    require_token_ids=True,
    production_only=True,
    strict_cold_plan=True,
    target_input_length=INPUT,
    min_prefill_tps=3000,
    min_decode_tps=150,
)


def evaluate_speed(path: Path, reader: ReportReader) -> dict:
    """Keep local results useful on other GPUs without claiming target hardware coverage."""
    result = evaluate_cohort([path], reader, TARGET).report.to_dict()
    cohort = result.get("cohort") or {}
    host = cohort.get("hardware") or {}
    gpu = " ".join(str(host.get("gpu", "")).upper().split())
    is_target = (
        gpu.removeprefix("NVIDIA ").removeprefix("GEFORCE ") == "RTX 4070 LAPTOP GPU"
        and 7680 <= (host.get("total_mib") or 0) < 9216
        and "WINDOWS" in str(host.get("name", "")).upper()
    )
    excluded = {"synthetic_fixture_data", "missing_weights_digest", "missing_draft_digest"}
    reasons = {item["code"] for item in result["evidence_limitations"]}
    evidence = not excluded.intersection(reasons) and bool(cohort.get("binary"))
    result["speed_target"] = {
        "matches_gpu_platform": is_target,
        "identifiable_run": evidence,
        "passed_on_target": result["verdict"] == "pass" and is_target and evidence,
        "quality_checked": False,
    }
    return result
