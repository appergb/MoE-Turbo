"""Application service composing MTHOT trace reading, selection, and manifest persistence."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..domain.models import AssumptionItem, Manifest, ManifestCase, TraceSourceSummary
from ..domain.ports import ManifestStorePort, TraceReaderPort
from .selector import SelectionConfig, select_cases_from_trace


def build_default_assumptions() -> tuple[AssumptionItem, ...]:
    """Explicit assumptions and limitations embedded into every generated manifest."""
    return (
        AssumptionItem(
            id="mthot_aggregate_only",
            statement=(
                "MTHOT logs record only per-round per-expert total occurrence count (occ) and "
                "resident bit (res). They do NOT log per-row expert ownership, within-row ordering, "
                "router gating weights, or activation tensors; true per-row routing order cannot "
                "be reconstructed from MTHOT alone."
            ),
        ),
        AssumptionItem(
            id="synthetic_row_assignment",
            statement=(
                "Per-job row assignments are deterministically synthesized from exact MTHOT "
                "(idx, multiplicity) counts using least-loaded bin balancing with a fixed seed, "
                "guaranteeing zero duplicate experts within any row, exact per-expert multiplicity "
                "conservation, row load <= top_k, and non-decreasing row order for cpu_experts()."
            ),
        ),
        AssumptionItem(
            id="synthetic_activations_and_router_weights",
            statement=(
                "Input activations x[rows, n_embd] and positive router weights are deterministically "
                "synthesized via platform-independent SplitMix64 from case activation_seed. They "
                "validate real GGUF weight layouts and kernel arithmetic on trace-derived shapes, "
                "not live hidden-state distributions."
            ),
        ),
        AssumptionItem(
            id="sampled_subset_32gb_budget",
            statement=(
                "Only a bounded subset of fixed layers and rounds is sampled per manifest so "
                "page-warmed GGUF weight pages stay well under 32 GiB host RAM without NVMe paging."
            ),
        ),
        AssumptionItem(
            id="microbench_not_model_tps",
            statement=(
                "Timing results produced from this manifest measure isolated CPU cold-expert "
                "compute and worker scheduling only, and MUST NOT be reported or extrapolated as "
                "end-to-end model decode tok/s."
            ),
        ),
    )


class ManifestBuildService:
    """Builds a reproducible, privacy-safe manifest from one or more MTHOT logs."""

    def __init__(
        self,
        trace_reader: TraceReaderPort,
        store: ManifestStorePort | None = None,
    ) -> None:
        self._reader = trace_reader
        self._store = store

    def build(
        self,
        trace_paths: Sequence[Path],
        config: SelectionConfig,
        *,
        max_line_bytes: int = 16 * 1024 * 1024,
        max_unique_experts: int | None = 450,
    ) -> Manifest:
        if not trace_paths:
            raise ValueError("at least one MTHOT trace path is required")
        config.validate()

        sources: list[TraceSourceSummary] = []
        cases: list[ManifestCase] = []
        for path in trace_paths:
            trace = self._reader.read(path, max_line_bytes=max_line_bytes)
            sources.append(
                TraceSourceSummary(
                    source_name=trace.metadata.source_name,
                    trace_sha256=trace.metadata.trace_sha256,
                    mthot_rounds=trace.metadata.mthot_rounds,
                    total_entries=trace.metadata.total_entries,
                )
            )
            cases.extend(select_cases_from_trace(trace, config))

        if not cases:
            raise ValueError(
                f"no matching cold-expert cases found for target_rows={config.target_rows}"
            )

        policy_desc = (
            f"Fixed deterministic selection per (source, rows in {list(config.target_rows)}): "
            f"up to {config.max_cases_per_source_rows} distinct (round, layer) profiles in priority "
            f"order {list(config.profiles)} with min_unique_cold={config.min_unique_cold} and "
            f"early_layer<={config.early_layer_max}."
        )
        manifest = Manifest(
            model_contract=config.contract,
            seed=config.seed,
            target_rows=config.target_rows,
            selection_policy=policy_desc,
            sources=tuple(sources),
            assumptions=build_default_assumptions(),
            cases=tuple(cases),
        )
        manifest.validate()

        unique_cnt = manifest.unique_layer_expert_count()
        if max_unique_experts is not None and unique_cnt > max_unique_experts:
            raise ValueError(
                f"manifest references {unique_cnt} deduplicated unique experts, exceeding "
                f"max_unique_experts={max_unique_experts} (32 GiB RAM guard)"
            )
        return manifest

    def build_and_write(
        self,
        trace_paths: Sequence[Path],
        output_path: Path,
        config: SelectionConfig,
        *,
        max_line_bytes: int = 16 * 1024 * 1024,
        max_unique_experts: int | None = 450,
    ) -> Manifest:
        if self._store is None:
            raise RuntimeError("ManifestStorePort was not injected")
        manifest = self.build(
            trace_paths,
            config,
            max_line_bytes=max_line_bytes,
            max_unique_experts=max_unique_experts,
        )
        self._store.write_manifest(output_path, manifest)
        return manifest
