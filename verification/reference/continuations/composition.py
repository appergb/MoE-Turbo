"""Single composition root for the continuations slice, reusing Application and reference stores."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verification.reference.prepare import INDEX as REFERENCE_WEIGHT_INDEX
from verification.reference.prepare import ROOT as REFERENCE_ROOT
from verification.reference.prepare import verified as verified_reference_weights
from verification.reference.streams import DEFAULT_MAX_RECORD_BYTES

from .adapters.backends import (
    POLY_REFERENCE_ENV,
    LlamaSequentialBackend,
    PolyLogitsDumpBackend,
    TransformersCpuBackend,
)
from .adapters.codec_adapter import Qwen4SuiteCodecAdapter
from .adapters.jsonl_store import ReferenceJsonlSource
from .adapters.presenter import JsonAndTextPresenter
from .adapters.raw_store import RawContinuationSource
from .cases.service import (
    DEFAULT_SUITE_PATH,
    load_frozen_suite,
    verify_suite_against_codec,
)
from .domain.models import FrozenSuite, VariantProvenance
from .domain.ports import LogitBackendPort, LogitSourcePort, ReportPresenterPort, SuiteCodecPort

SUPPORTED_CAPTURE_VARIANTS = (
    "official_bf16",
    "official_fp16",
    "heretic_bf16",
    "heretic_fp16",
    "candidate",
    "llama-cpu",
    "llama-vulkan",
    "llama-cuda",
)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _canonical_asset_map_sha256(name_to_sha256: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(name_to_sha256, sort_keys=True).encode("utf-8")).hexdigest()


class ContinuationsCompositionRoot:
    """Wires Application (unique app root) and verification.reference stores into slice ports."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        reference_root: Path | None = None,
    ) -> None:
        self.root = (root or Path.cwd()).resolve()
        self.reference_root = (
            reference_root.resolve()
            if reference_root is not None
            else (self.root / REFERENCE_ROOT).resolve()
        )

    def application(self) -> Any:
        from windows.launch.composition import Application

        return Application(self.root)

    def codec(self) -> SuiteCodecPort:
        return Qwen4SuiteCodecAdapter(self.application().codec())

    def presenter(self) -> ReportPresenterPort:
        return JsonAndTextPresenter()

    def load_suite(
        self,
        suite_path: Path | None = None,
        *,
        verify_codec: bool = False,
    ) -> FrozenSuite:
        suite = load_frozen_suite(suite_path or DEFAULT_SUITE_PATH)
        if verify_codec:
            verify_suite_against_codec(suite, self.codec())
        return suite

    def open_source(
        self,
        variant_name: str,
        path: Path,
        *,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    ) -> LogitSourcePort:
        if path.is_dir() or path.name == "manifest.json":
            return RawContinuationSource(variant_name, path)
        return ReferenceJsonlSource(
            variant_name,
            path,
            max_record_bytes=max_record_bytes,
        )

    def build_backend(
        self,
        variant: str,
        suite: FrozenSuite,
        *,
        quantization: str = "ud-q4-k-xl",
        kv: str = "q8_0",
        exe: Path | None = None,
        chunk_size: int = 128,
        threads: int = 8,
        resident: int | None = None,
        cases_dir: Path | None = None,
    ) -> LogitBackendPort:
        if variant not in SUPPORTED_CAPTURE_VARIANTS:
            raise ValueError(f"Unsupported capture variant {variant!r}")
        if resident is not None and variant != "candidate":
            raise ValueError("Fixed GPU expert count applies only to candidate captures")
        now_utc = datetime.now(UTC).isoformat()
        app = self.application()
        # Always verify encoder assets via the unique Application composition root.
        app.verify("encoder")

        if variant in ("official_bf16", "official_fp16", "heretic_bf16", "heretic_fp16"):
            base_family = "heretic_bf16" if variant.startswith("heretic_") else "official_bf16"
            is_fp16 = variant.endswith("_fp16")
            files = verified_reference_weights(base_family, root=self.reference_root)
            index_entry = REFERENCE_WEIGHT_INDEX[base_family]
            weight_files = tuple(
                {
                    "name": item["rfilename"],
                    "size": int(item["size"]),
                    "sha256": str(item["sha256"]).lower(),
                }
                for item in index_entry["files"]
            )
            weights_sha = _canonical_asset_map_sha256(
                {item["name"]: item["sha256"] for item in weight_files}
            )
            provenance = VariantProvenance(
                variant=variant,
                model_family="heretic" if base_family.startswith("heretic") else "official",
                repo=str(index_entry["repo"]),
                revision=str(index_entry["revision"]),
                weights_group=base_family,
                weights_sha256=weights_sha,
                precision="fp16" if is_fp16 else "bf16",
                compute_dtype="float16" if is_fp16 else "bfloat16",
                kv_dtype="none",
                backend="transformers_cpu",
                capture_mode="single_forward_logits_to_keep",
                executable_sha256=None,
                suite_id=suite.suite_id,
                suite_sha256=suite.suite_sha256,
                encoder_sha256=suite.encoder_sha256,
                template_encoder_sha256=suite.template_encoder_sha256,
                vocab_size=suite.vocab_size,
                vocab_sha256=suite.vocab_sha256,
                reasoning_effort=suite.reasoning_effort,
                runtime_flags={"threads": threads, "use_cache": False, "eager": True},
                weight_files=weight_files,
                provenance_verified=True,
                synthetic=False,
                source_format="raw_f32",
                captured_at_utc=now_utc,
            )

            def _make_ref() -> Any:
                from verification.reference.transformers_cpu import FrozenReference

                return FrozenReference(
                    app.model / "encoder" / "config.json",
                    files,
                    is_fp16,
                    threads,
                )

            return TransformersCpuBackend(_make_ref, provenance)

        from models.qwen4_35b_a3b.assets import group_assets

        group = "calibration" if quantization == "q4-k-pure" else "weights"
        app.verify(group)
        assets = group_assets(group)
        model_path = assets[0].path(app.model)
        weight_files = tuple(
            {"name": asset.name, "size": asset.size, "sha256": asset.sha256.lower()}
            for asset in assets
        )
        weights_sha = _canonical_asset_map_sha256(
            {asset.name: asset.sha256.lower() for asset in assets}
        )

        if variant == "candidate":
            default_exe = self.root / "build/native/poly_logits_dump.exe"
            if exe is None and not default_exe.is_file():
                posix_exe = self.root / "build/native/poly_logits_dump"
                if posix_exe.is_file():
                    default_exe = posix_exe
            exe_path = (exe or default_exe).resolve()
            if not exe_path.is_file():
                raise FileNotFoundError(f"poly_logits_dump executable not found: {exe_path}")
            provenance = VariantProvenance(
                variant=variant,
                model_family="heretic",
                repo=assets[0].repo,
                revision=assets[0].revision,
                weights_group=group,
                weights_sha256=weights_sha,
                precision=quantization,
                compute_dtype="quantized_gguf",
                kv_dtype=kv,
                backend="poly_logits_dump",
                capture_mode="poly_eval_all_logits_raw",
                executable_sha256=_file_sha256(exe_path),
                suite_id=suite.suite_id,
                suite_sha256=suite.suite_sha256,
                encoder_sha256=suite.encoder_sha256,
                template_encoder_sha256=suite.template_encoder_sha256,
                vocab_size=suite.vocab_size,
                vocab_sha256=suite.vocab_sha256,
                reasoning_effort=suite.reasoning_effort,
                runtime_flags={
                    "chunk_size": chunk_size,
                    "tail_skip": 0,
                    "defer_rank": "off",
                    **POLY_REFERENCE_ENV,
                    **({"resident": resident, "threads": threads} if resident is not None else {}),
                },
                weight_files=weight_files,
                provenance_verified=True,
                synthetic=False,
                source_format="raw_f32",
                captured_at_utc=now_utc,
            )
            return PolyLogitsDumpBackend(
                exe=exe_path,
                model_path=model_path,
                kv=kv,
                provenance=provenance,
                chunk_size=chunk_size,
                cases_dir=cases_dir,
            )

        # llama-cpu / llama-vulkan / llama-cuda via Application.executor()
        from inference.placement.plan import Plan

        context = max(2048, max(len(case.input_ids) for case in suite.cases) + 16)
        plan = Plan(
            context=context,
            backend=variant,
            quantization=quantization,
            draft="off",
            window=1,
            kv=kv,
            prompt_batch=256,
            threads=threads,
            strategy="baseline",
            expert_swaps=0,
        )
        provenance = VariantProvenance(
            variant=variant,
            model_family="heretic",
            repo=assets[0].repo,
            revision=assets[0].revision,
            weights_group=group,
            weights_sha256=weights_sha,
            precision=quantization,
            compute_dtype="quantized_gguf",
            kv_dtype=kv,
            backend=variant,
            capture_mode="cold_prefix_incremental_decode",
            executable_sha256=app.executable_digest(plan),
            suite_id=suite.suite_id,
            suite_sha256=suite.suite_sha256,
            encoder_sha256=suite.encoder_sha256,
            template_encoder_sha256=suite.template_encoder_sha256,
            vocab_size=suite.vocab_size,
            vocab_sha256=suite.vocab_sha256,
            reasoning_effort=suite.reasoning_effort,
            runtime_flags={"threads": threads, "prompt_batch": 256, "context": context},
            weight_files=weight_files,
            provenance_verified=True,
            synthetic=False,
            source_format="raw_f32",
            captured_at_utc=now_utc,
        )
        return LlamaSequentialBackend(lambda: app.executor(plan, variant), provenance)
