"""Provenance auditing and incomparability warning rules for continuation comparisons."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from verification.reference.streams import ComparisonSpec

from .models import (
    MAX_SCORED_POSITIONS,
    MIN_SCORED_POSITIONS,
    ComparabilityWarning,
    FrozenSuite,
    VariantProvenance,
)

_EXPECTED_REFERENCE_FLAGS = {
    "tail_skip": 0,
    "defer_rank": "off",
    "STRATA_FREEZE_EXPERTS": "1",
    "STRATA_POLY_MIRROR": "0",
    "STRATA_POLY_IDX_POOL_FP16": "0",
    "STRATA_POLY_CUDA_GDN_STATE_BF16": "0",
}


def _check_runtime_flags(
    role: str, provenance: VariantProvenance, warnings: list[ComparabilityWarning]
) -> None:
    flags = provenance.runtime_flags
    if not flags:
        return
    deviations: dict[str, Any] = {}
    for key, expected in _EXPECTED_REFERENCE_FLAGS.items():
        if key in flags and flags[key] != expected:
            deviations[key] = {"actual": flags[key], "expected": expected}
    if deviations:
        warnings.append(
            ComparabilityWarning(
                code="non_reference_runtime_flags",
                severity="warning",
                message=(
                    f"{role} variant {provenance.variant!r} ran with non-reference runtime flags: "
                    + ", ".join(sorted(deviations))
                ),
                details={"role": role, "variant": provenance.variant, "deviations": deviations},
            )
        )


def assess_comparability(
    spec: ComparisonSpec,
    ref: VariantProvenance | None,
    cand: VariantProvenance | None,
    *,
    expected_suite: FrozenSuite | None = None,
    observed_task_counts: Mapping[str, int] | None = None,
    observed_paired_positions: int = 0,
    observed_nll_positions: int = 0,
) -> list[ComparabilityWarning]:
    """Detect missing provenance, confounded attribution factors, and coverage limitations."""
    warnings: list[ComparabilityWarning] = []

    if ref is None or cand is None:
        missing_roles = [
            role for role, prov in (("reference", ref), ("candidate", cand)) if prov is None
        ]
        warnings.append(
            ComparabilityWarning(
                code="missing_provenance",
                severity="warning",
                message=(
                    f"{spec.kind}: missing provenance manifest for {', '.join(missing_roles)}; "
                    "model family, weight digests, precision, and backend cannot be verified"
                ),
                details={"missing_roles": missing_roles},
            )
        )

    for role, prov in (("reference", ref), ("candidate", cand)):
        if prov is None:
            continue
        if prov.synthetic:
            warnings.append(
                ComparabilityWarning(
                    code="synthetic_fixture_data",
                    severity="error",
                    message=(
                        f"{role} variant {prov.variant!r} is marked synthetic=true; "
                        "results verify tooling only and must not be treated as real model evidence"
                    ),
                    details={"role": role, "variant": prov.variant},
                )
            )
        if not prov.provenance_verified:
            warnings.append(
                ComparabilityWarning(
                    code="unverified_provenance",
                    severity="warning",
                    message=(
                        f"{role} variant {prov.variant!r} has provenance_verified=false; "
                        "weights/encoder digest verification was not attested during capture"
                    ),
                    details={"role": role, "variant": prov.variant},
                )
            )
        _check_runtime_flags(role, prov, warnings)
        if expected_suite is not None:
            if prov.suite_id is not None and prov.suite_id != expected_suite.suite_id:
                warnings.append(
                    ComparabilityWarning(
                        code="suite_id_mismatch",
                        severity="error",
                        message=(
                            f"{role} variant {prov.variant!r} suite_id {prov.suite_id!r} "
                            f"differs from expected {expected_suite.suite_id!r}"
                        ),
                        details={
                            "role": role,
                            "actual": prov.suite_id,
                            "expected": expected_suite.suite_id,
                        },
                    )
                )
            if prov.suite_sha256 is not None and prov.suite_sha256 != expected_suite.suite_sha256:
                warnings.append(
                    ComparabilityWarning(
                        code="suite_digest_mismatch",
                        severity="error",
                        message=(
                            f"{role} variant {prov.variant!r} suite_sha256 differs from frozen suite"
                        ),
                        details={
                            "role": role,
                            "actual": prov.suite_sha256,
                            "expected": expected_suite.suite_sha256,
                        },
                    )
                )

    if ref is not None and cand is not None:
        _assess_pair_provenance(spec, ref, cand, warnings)

    if observed_task_counts:
        max_per_task = max(observed_task_counts.values())
        if max_per_task <= 1:
            warnings.append(
                ComparabilityWarning(
                    code="single_position_only",
                    severity="warning",
                    message=(
                        "Only 1 position per task was compared; this does not cover multi-position "
                        f"teacher-forcing continuations ({MIN_SCORED_POSITIONS}..{MAX_SCORED_POSITIONS} "
                        "positions per task)"
                    ),
                    details={"task_position_counts": dict(sorted(observed_task_counts.items()))},
                )
            )
        else:
            out_of_range = {
                task: count
                for task, count in sorted(observed_task_counts.items())
                if not MIN_SCORED_POSITIONS <= count <= MAX_SCORED_POSITIONS
            }
            if out_of_range:
                warnings.append(
                    ComparabilityWarning(
                        code="position_count_outside_target_range",
                        severity="warning",
                        message=(
                            f"Tasks outside expected {MIN_SCORED_POSITIONS}..{MAX_SCORED_POSITIONS} "
                            f"scored positions range: {out_of_range}"
                        ),
                        details={"out_of_range": out_of_range},
                    )
                )

    if observed_paired_positions > 0 and observed_nll_positions < observed_paired_positions:
        warnings.append(
            ComparabilityWarning(
                code="missing_targets_no_nll",
                severity="warning",
                message=(
                    f"Only {observed_nll_positions}/{observed_paired_positions} paired positions "
                    "had ground-truth target next tokens; NLL delta could not be measured for all positions"
                ),
                details={
                    "paired_positions": observed_paired_positions,
                    "nll_positions": observed_nll_positions,
                },
            )
        )

    return warnings


def _assess_pair_provenance(
    spec: ComparisonSpec,
    ref: VariantProvenance,
    cand: VariantProvenance,
    warnings: list[ComparabilityWarning],
) -> None:
    if ref.suite_sha256 and cand.suite_sha256 and ref.suite_sha256 != cand.suite_sha256:
        warnings.append(
            ComparabilityWarning(
                code="pair_suite_mismatch",
                severity="error",
                message="Reference and candidate were captured on different suite_sha256 definitions",
                details={"reference": ref.suite_sha256, "candidate": cand.suite_sha256},
            )
        )

    for attr, label in (
        ("encoder_sha256", "encoder_sha256"),
        ("template_encoder_sha256", "template_encoder_sha256"),
        ("vocab_sha256", "vocab_sha256"),
        ("vocab_size", "vocab_size"),
        ("reasoning_effort", "reasoning_effort"),
    ):
        rv = getattr(ref, attr)
        cv = getattr(cand, attr)
        if rv is not None and cv is not None and rv != cv:
            warnings.append(
                ComparabilityWarning(
                    code="template_or_encoder_mismatch",
                    severity="error",
                    message=f"{label} differs between reference ({rv!r}) and candidate ({cv!r})",
                    details={"field": label, "reference": rv, "candidate": cv},
                )
            )

    if ref.capture_mode and cand.capture_mode and ref.capture_mode != cand.capture_mode:
        warnings.append(
            ComparabilityWarning(
                code="capture_mode_difference",
                severity="warning",
                message=(
                    f"Capture modes differ ({ref.capture_mode!r} vs {cand.capture_mode!r}); "
                    "batched prefill vs sequential single-token paths can differ in GEMM reduction order"
                ),
                details={"reference": ref.capture_mode, "candidate": cand.capture_mode},
            )
        )
    elif ref.backend == cand.backend == "poly_logits_dump" and ref.runtime_flags.get(
        "chunk_size"
    ) != cand.runtime_flags.get("chunk_size"):
        warnings.append(
            ComparabilityWarning(
                code="chunk_size_difference",
                severity="warning",
                message=(
                    f"poly_logits_dump chunk_size differs "
                    f"({ref.runtime_flags.get('chunk_size')} vs {cand.runtime_flags.get('chunk_size')})"
                ),
                details={
                    "reference": ref.runtime_flags.get("chunk_size"),
                    "candidate": cand.runtime_flags.get("chunk_size"),
                },
            )
        )

    if ref.backend == cand.backend == "poly_logits_dump":
        for key in ("resident", "threads"):
            left, right = ref.runtime_flags.get(key), cand.runtime_flags.get(key)
            if left != right:
                warnings.append(
                    ComparabilityWarning(
                        code=f"{key}_difference",
                        severity="warning",
                        message=f"poly_logits_dump {key} differs ({left} vs {right})",
                        details={"reference": left, "candidate": right},
                    )
                )

    same_family = (
        ref.model_family is not None
        and cand.model_family is not None
        and ref.model_family == cand.model_family
    )
    diff_family = (
        ref.model_family is not None
        and cand.model_family is not None
        and ref.model_family != cand.model_family
    )
    same_weights = (
        ref.weights_sha256 is not None
        and cand.weights_sha256 is not None
        and ref.weights_sha256 == cand.weights_sha256
    )
    diff_weights = (
        ref.weights_sha256 is not None
        and cand.weights_sha256 is not None
        and ref.weights_sha256 != cand.weights_sha256
    )
    diff_precision = (
        ref.precision is not None and cand.precision is not None and ref.precision != cand.precision
    )
    diff_compute_dtype = (
        ref.compute_dtype is not None
        and cand.compute_dtype is not None
        and ref.compute_dtype != cand.compute_dtype
    )
    diff_kv = (
        ref.kv_dtype is not None and cand.kv_dtype is not None and ref.kv_dtype != cand.kv_dtype
    )
    diff_backend = (
        ref.backend is not None and cand.backend is not None and ref.backend != cand.backend
    )

    if spec.kind == "model_difference":
        if same_weights:
            warnings.append(
                ComparabilityWarning(
                    code="same_weights_for_model_difference",
                    severity="warning",
                    message=(
                        "model_difference comparison has identical weights_sha256 on both sides"
                    ),
                    details={"weights_sha256": ref.weights_sha256},
                )
            )
        confounders = []
        if diff_precision or diff_compute_dtype:
            confounders.append(f"precision ({ref.precision} vs {cand.precision})")
        if diff_kv:
            confounders.append(f"kv_dtype ({ref.kv_dtype} vs {cand.kv_dtype})")
        if diff_backend:
            confounders.append(f"backend ({ref.backend} vs {cand.backend})")
        if confounders:
            warnings.append(
                ComparabilityWarning(
                    code="confounded_model_difference",
                    severity="error",
                    message=(
                        "model_difference is confounded by additional differing factors: "
                        + "; ".join(confounders)
                    ),
                    details={"confounders": confounders},
                )
            )

    elif spec.kind == "precision_conversion":
        if diff_family or diff_weights:
            warnings.append(
                ComparabilityWarning(
                    code="confounded_precision_conversion",
                    severity="error",
                    message=(
                        "precision_conversion must compare identical underlying model weights; "
                        f"got model_family {ref.model_family!r} vs {cand.model_family!r} and "
                        f"weights_sha256 {ref.weights_sha256} vs {cand.weights_sha256}"
                    ),
                    details={
                        "reference_family": ref.model_family,
                        "candidate_family": cand.model_family,
                        "reference_weights_sha256": ref.weights_sha256,
                        "candidate_weights_sha256": cand.weights_sha256,
                    },
                )
            )
        if diff_backend:
            warnings.append(
                ComparabilityWarning(
                    code="confounded_backend_in_precision_conversion",
                    severity="error",
                    message=(
                        f"precision_conversion compares different backends "
                        f"({ref.backend!r} vs {cand.backend!r})"
                    ),
                    details={"reference": ref.backend, "candidate": cand.backend},
                )
            )
        if not diff_precision and not diff_compute_dtype:
            warnings.append(
                ComparabilityWarning(
                    code="identical_precision_in_precision_conversion",
                    severity="warning",
                    message="precision_conversion variants declare the same precision and compute_dtype",
                    details={"precision": ref.precision, "compute_dtype": ref.compute_dtype},
                )
            )

    elif spec.kind == "quantization":
        if diff_family:
            warnings.append(
                ComparabilityWarning(
                    code="confounded_model_family_in_quantization",
                    severity="error",
                    message=(
                        "quantization comparison mixes different model families "
                        f"({ref.model_family!r} vs {cand.model_family!r}); isolate "
                        "official vs heretic under model_difference first"
                    ),
                    details={
                        "reference_family": ref.model_family,
                        "candidate_family": cand.model_family,
                    },
                )
            )
        if diff_backend:
            warnings.append(
                ComparabilityWarning(
                    code="cross_backend_quantization_attribution",
                    severity="warning",
                    message=(
                        f"quantization compares across backends ({ref.backend!r} vs {cand.backend!r}); "
                        "observed delta combines weight/KV quantization with backend kernel differences "
                        "(pair with an engine comparison on the same GGUF to isolate kernel drift)"
                    ),
                    details={"reference_backend": ref.backend, "candidate_backend": cand.backend},
                )
            )

    elif spec.kind == "engine":
        confounders = []
        if diff_family or diff_weights:
            confounders.append(
                f"weights ({ref.weights_group}/{ref.weights_sha256} vs "
                f"{cand.weights_group}/{cand.weights_sha256})"
            )
        if diff_precision:
            confounders.append(f"precision ({ref.precision} vs {cand.precision})")
        if diff_kv:
            confounders.append(f"kv_dtype ({ref.kv_dtype} vs {cand.kv_dtype})")
        if confounders:
            warnings.append(
                ComparabilityWarning(
                    code="confounded_engine_comparison",
                    severity="error",
                    message=(
                        "engine comparison must hold weights, precision, and kv_dtype identical; "
                        "differing: " + "; ".join(confounders)
                    ),
                    details={"confounders": confounders},
                )
            )

    elif spec.kind == "combined":
        factors = []
        if diff_family:
            factors.append(f"model_family({ref.model_family}->{cand.model_family})")
        elif same_family and diff_weights:
            factors.append(f"weights({ref.weights_group}->{cand.weights_group})")
        if diff_precision:
            factors.append(f"precision({ref.precision}->{cand.precision})")
        if diff_kv:
            factors.append(f"kv_dtype({ref.kv_dtype}->{cand.kv_dtype})")
        if diff_backend:
            factors.append(f"backend({ref.backend}->{cand.backend})")
        warnings.append(
            ComparabilityWarning(
                code="combined_end_to_end_attribution",
                severity="info",
                message=(
                    "combined comparison measures cumulative end-to-end drift across: "
                    + (", ".join(factors) if factors else "identical declared metadata")
                ),
                details={"differing_factors": factors},
            )
        )
