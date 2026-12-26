"""Fixed deterministic case selection over validated MTHOT traces."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from verification.experts.residency.domain.models import TraceData

from ..domain.models import DEFAULT_SEED, ManifestCase, ModelContractSpec
from .row_assign import assign_cold_jobs

DEFAULT_TARGET_ROWS: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_PROFILES: tuple[str, ...] = ("heavy_jobs", "median_jobs", "high_reuse", "early_layer")


@dataclass(frozen=True)
class SelectionConfig:
    """Parameters governing deterministic fixed case sampling."""

    target_rows: tuple[int, ...] = DEFAULT_TARGET_ROWS
    profiles: tuple[str, ...] = DEFAULT_PROFILES
    seed: int = DEFAULT_SEED
    min_unique_cold: int = 2
    early_layer_max: int = 5
    max_cases_per_source_rows: int = 3
    contract: ModelContractSpec = field(default_factory=ModelContractSpec)

    def validate(self) -> None:
        self.contract.validate()
        if not self.target_rows:
            raise ValueError("target_rows must be non-empty")
        for r in self.target_rows:
            if not (1 <= r <= 16):
                raise ValueError(f"target row {r} outside supported 1..16")
        if self.min_unique_cold < 1:
            raise ValueError("min_unique_cold must be >= 1")
        if self.max_cases_per_source_rows < 1:
            raise ValueError("max_cases_per_source_rows must be >= 1")
        valid_profiles = set(DEFAULT_PROFILES)
        for p in self.profiles:
            if p not in valid_profiles:
                raise ValueError(f"unsupported profile {p!r}; valid: {sorted(valid_profiles)}")


@dataclass(frozen=True)
class _LayerCandidate:
    round_index: int
    layer: int
    rows: int
    cold_experts: tuple[tuple[int, int], ...]  # (local_expert, multiplicity)
    unique_cold: int
    total_jobs: int
    max_multiplicity: int

    @property
    def reuse_factor(self) -> float:
        return self.total_jobs / float(self.unique_cold)


def _source_slug(source_name: str) -> str:
    stem = source_name
    for suffix in (".mthot.gz", ".mthot", ".jsonl.gz", ".log.gz", ".gz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    stem = stem.removeprefix("routed-")
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_")
    return cleaned or "trace"


def _deterministic_seed63(master_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{master_seed}:{key}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _extract_candidates(
    trace: TraceData,
    cfg: SelectionConfig,
) -> dict[int, list[_LayerCandidate]]:
    num_layers = cfg.contract.num_layers
    experts_per_layer = cfg.contract.experts_per_layer
    top_k = cfg.contract.top_k
    if trace.num_layers != num_layers or trace.experts_per_layer != experts_per_layer:
        raise ValueError(
            f"trace geometry ({trace.num_layers}x{trace.experts_per_layer}) disagrees with "
            f"contract ({num_layers}x{experts_per_layer})"
        )

    wanted_rows = set(cfg.target_rows)
    by_rows: dict[int, list[_LayerCandidate]] = {r: [] for r in cfg.target_rows}
    offsets = trace.offsets
    indices = trace.indices
    occurrences = trace.occurrences
    residents = trace.residents

    for r_idx in range(trace.num_rounds):
        s = offsets[r_idx]
        e = offsets[r_idx + 1]
        layer_tot = [0] * num_layers
        layer_cold: list[list[tuple[int, int]]] = [[] for _ in range(num_layers)]
        for k in range(s, e):
            idx = indices[k]
            occ = occurrences[k]
            res = residents[k]
            layer, expert = divmod(idx, experts_per_layer)
            layer_tot[layer] += occ
            if res == 0:
                layer_cold[layer].append((expert, occ))

        first_tot = layer_tot[0]
        if first_tot <= 0 or first_tot % top_k != 0:
            continue
        rows = first_tot // top_k
        if rows not in wanted_rows:
            continue
        if not all(tot == first_tot for tot in layer_tot):
            continue

        for layer in range(num_layers):
            cold = layer_cold[layer]
            if len(cold) < cfg.min_unique_cold:
                continue
            jobs = sum(mult for _, mult in cold)
            max_m = max(mult for _, mult in cold)
            if max_m > rows or jobs > rows * top_k:
                continue
            by_rows[rows].append(
                _LayerCandidate(
                    round_index=r_idx,
                    layer=layer,
                    rows=rows,
                    cold_experts=tuple(cold),
                    unique_cold=len(cold),
                    total_jobs=jobs,
                    max_multiplicity=max_m,
                )
            )
    return by_rows


def _pick_profile(
    profile: str,
    pool: list[_LayerCandidate],
    used_keys: set[tuple[int, int]],
    *,
    rows: int,
    early_layer_max: int,
) -> _LayerCandidate | None:
    avail = [c for c in pool if (c.round_index, c.layer) not in used_keys]
    if not avail:
        return None
    if profile == "heavy_jobs":
        return max(
            avail,
            key=lambda c: (c.total_jobs, c.unique_cold, -c.round_index, -c.layer),
        )
    if profile == "median_jobs":
        ordered = sorted(
            avail,
            key=lambda c: (c.total_jobs, c.unique_cold, c.round_index, c.layer),
        )
        return ordered[len(ordered) // 2]
    if profile == "high_reuse":
        if rows <= 1:
            return None
        reused = [c for c in avail if c.unique_cold >= 4 and c.max_multiplicity >= 2]
        if not reused:
            reused = [c for c in avail if c.max_multiplicity >= 2]
        if not reused:
            return None
        return max(
            reused,
            key=lambda c: (
                c.reuse_factor,
                c.total_jobs,
                c.max_multiplicity,
                -c.round_index,
                -c.layer,
            ),
        )
    if profile == "early_layer":
        early = [c for c in avail if c.layer <= early_layer_max]
        if not early:
            return None
        return max(
            early,
            key=lambda c: (c.total_jobs, c.unique_cold, -c.layer, -c.round_index),
        )
    raise ValueError(f"unknown profile: {profile!r}")


def select_cases_from_trace(trace: TraceData, cfg: SelectionConfig) -> list[ManifestCase]:
    """Deterministically select fixed representative cold-expert cases from one trace."""
    cfg.validate()
    by_rows = _extract_candidates(trace, cfg)
    slug = _source_slug(trace.metadata.source_name)
    cases: list[ManifestCase] = []

    for rows in cfg.target_rows:
        pool = by_rows.get(rows, [])
        if not pool:
            continue
        used_keys: set[tuple[int, int]] = set()
        picked_count = 0
        for profile in cfg.profiles:
            if picked_count >= cfg.max_cases_per_source_rows:
                break
            cand = _pick_profile(
                profile,
                pool,
                used_keys,
                rows=rows,
                early_layer_max=cfg.early_layer_max,
            )
            if cand is None:
                continue
            used_keys.add((cand.round_index, cand.layer))
            picked_count += 1
            case_id = f"{slug}_r{rows}_p{cand.round_index}_l{cand.layer:02d}_{profile}"
            act_seed = _deterministic_seed63(cfg.seed, case_id)
            experts, jobs = assign_cold_jobs(
                layer=cand.layer,
                rows=rows,
                expert_multiplicities=cand.cold_experts,
                seed=cfg.seed,
                case_tag=case_id,
                experts_per_layer=cfg.contract.experts_per_layer,
                top_k=cfg.contract.top_k,
            )
            case = ManifestCase(
                case_id=case_id,
                source_name=trace.metadata.source_name,
                round_index=cand.round_index,
                layer=cand.layer,
                rows=rows,
                profile=profile,
                activation_seed=act_seed,
                unique_experts=cand.unique_cold,
                total_jobs=cand.total_jobs,
                max_multiplicity=cand.max_multiplicity,
                experts=experts,
                jobs=jobs,
            )
            case.validate(cfg.contract)
            cases.append(case)
    return cases
