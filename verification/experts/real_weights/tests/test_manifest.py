"""Offline tests for manifest generation, row assignment, privacy, and preset reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from verification.experts.real_weights.adapters import JsonManifestStore, ResidencyMthotAdapter
from verification.experts.real_weights.cli import run_cli
from verification.experts.real_weights.domain.models import DEFAULT_SEED, ModelContractSpec
from verification.experts.real_weights.manifest import (
    ManifestBuildService,
    SelectionConfig,
    assign_cold_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
CODE_TRACE = REPO_ROOT / "verification/evidence/rtx4070-laptop/routed-code-01.mthot.gz"
ZH_TRACE = REPO_ROOT / "verification/evidence/rtx4070-laptop/routed-zh-01.mthot.gz"
PRESET_MANIFEST = (
    REPO_ROOT / "verification/experts/real_weights/presets/rtx4070_code_zh_manifest.json"
)


def test_assign_cold_jobs_invariants_and_determinism() -> None:
    mults = [(3, 8), (17, 6), (42, 5), (99, 4), (120, 3), (200, 2), (255, 1)]
    e1, j1 = assign_cold_jobs(layer=12, rows=8, expert_multiplicities=mults, seed=77, case_tag="c0")
    e2, j2 = assign_cold_jobs(layer=12, rows=8, expert_multiplicities=mults, seed=77, case_tag="c0")
    assert e1 == e2
    assert j1 == j2
    assert len(j1) == sum(m for _, m in mults)

    # Non-decreasing row order and zero duplicate experts per row.
    prev_row = 0
    per_row: dict[int, set[int]] = {}
    per_exp: dict[int, int] = {}
    for job in j1:
        assert job.row >= prev_row
        prev_row = job.row
        seen = per_row.setdefault(job.row, set())
        assert job.idx not in seen
        seen.add(job.idx)
        assert len(seen) <= 8
        per_exp[job.expert] = per_exp.get(job.expert, 0) + 1
    assert per_exp == dict(mults)


def test_assign_cold_jobs_full_saturation_exact_top_k() -> None:
    # 4 rows x 8 top_k = 32 jobs, saturated with mixed multiplicities (4, 3, 2, 1).
    mults = [
        (0, 4),
        (1, 4),
        (2, 4),
        (3, 3),
        (4, 3),
        (5, 3),
        (6, 2),
        (7, 2),
        (8, 2),
        (9, 2),
        (10, 1),
        (11, 1),
        (12, 1),
    ]
    assert sum(m for _, m in mults) == 32
    _, jobs = assign_cold_jobs(layer=0, rows=4, expert_multiplicities=mults, seed=1, case_tag="sat")
    counts = [sum(1 for j in jobs if j.row == r) for r in range(4)]
    assert counts == [8, 8, 8, 8]


def test_assign_cold_jobs_rejects_infeasible_inputs() -> None:
    with pytest.raises(ValueError, match="multiplicity"):
        assign_cold_jobs(layer=0, rows=2, expert_multiplicities=[(1, 3)], seed=1, case_tag="bad")
    with pytest.raises(ValueError, match="exceeds rows \\* top_k"):
        assign_cold_jobs(
            layer=0,
            rows=1,
            expert_multiplicities=[(i, 1) for i in range(9)],
            seed=1,
            case_tag="over",
        )
    with pytest.raises(ValueError, match="duplicate expert"):
        assign_cold_jobs(
            layer=0,
            rows=2,
            expert_multiplicities=[(5, 1), (5, 1)],
            seed=1,
            case_tag="dup",
        )


def test_manifest_strips_all_non_mthot_text_and_secrets(tmp_path: Path) -> None:
    decoy_secret = "SUPER_SECRET_TOKEN_XYZ_9999"
    decoy_prompt = "PRIVATE_GENERATED_TEXT_MUST_NEVER_APPEAR"
    log_path = tmp_path / "synthetic-01.mthot"

    # Build 1 valid 40-layer round with rows=2 (16 occ per layer across 40 layers).
    tuples: list[str] = []
    for layer in range(40):
        base = layer * 256
        # 4 resident experts (occ=2 each = 8), 4 cold experts (occ=2 each = 8) -> total 16/layer
        for e in range(4):
            tuples.append(f"{base + e},2,1")
        for e in range(4, 8):
            tuples.append(f"{base + e},2,0")

    log_path.write_text(
        f"{decoy_secret}\n"
        f"{decoy_prompt} MTHOT " + " ".join(tuples) + "\n"
        "trailing stderr text should be ignored\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "manifest.json"
    rc = run_cli(
        [
            "manifest",
            str(log_path),
            "--out",
            str(out_path),
            "--rows",
            "2",
            "--max-per-row",
            "2",
        ]
    )
    assert rc == 0
    raw = out_path.read_text(encoding="utf-8")
    assert decoy_secret not in raw
    assert decoy_prompt not in raw
    assert "trailing stderr" not in raw
    parsed = json.loads(raw)
    assert parsed["is_model_tps_estimate"] is False
    assert len(parsed["cases"]) == 2
    for case in parsed["cases"]:
        assert set(case["experts"][0].keys()) == {"idx", "expert", "multiplicity"}
        assert set(case["jobs"][0].keys()) == {"row", "idx", "expert"}


def test_preset_manifest_matches_committed_evidence_reproducibly(tmp_path: Path) -> None:
    if not (CODE_TRACE.is_file() and ZH_TRACE.is_file()):
        pytest.skip("committed evidence traces absent")

    svc = ManifestBuildService(ResidencyMthotAdapter(), JsonManifestStore())
    cfg = SelectionConfig(
        target_rows=(1, 2, 4, 8),
        seed=DEFAULT_SEED,
        contract=ModelContractSpec(),
    )
    regen_path = tmp_path / "regen.json"
    manifest = svc.build_and_write([CODE_TRACE, ZH_TRACE], regen_path, cfg)

    assert PRESET_MANIFEST.is_file()
    assert regen_path.read_text(encoding="utf-8") == PRESET_MANIFEST.read_text(encoding="utf-8")

    # Verify coverage across rows 1/2/4/8, both traces, 32GB working-set budget, and assumptions.
    rows_seen = {c.rows for c in manifest.cases}
    assert rows_seen == {1, 2, 4, 8}
    sources_seen = {c.source_name for c in manifest.cases}
    assert sources_seen == {"routed-code-01.mthot.gz", "routed-zh-01.mthot.gz"}
    assert manifest.unique_layer_expert_count() <= 300
    assumption_ids = {a.id for a in manifest.assumptions}
    assert {
        "mthot_aggregate_only",
        "synthetic_row_assignment",
        "synthetic_activations_and_router_weights",
        "sampled_subset_32gb_budget",
        "microbench_not_model_tps",
    }.issubset(assumption_ids)
