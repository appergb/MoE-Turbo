"""Concrete capture backends: Transformers FrozenReference, PolyStrata poly_logits_dump, Llama."""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

from ..domain.models import ContinuationCase, VariantProvenance, token_ids_sha256
from .raw_store import write_raw_bytes_atomically

POLY_REFERENCE_ENV: dict[str, str] = {
    "STRATA_FREEZE_EXPERTS": "1",
    "STRATA_POLY_MIRROR": "0",
    "STRATA_POLY_IDX_POOL_FP16": "0",
    "STRATA_POLY_CUDA_GDN_STATE_BF16": "0",
}


def build_poly_logits_dump_command(
    *,
    exe: Path,
    model_path: Path,
    tokens_file: Path,
    out_file: Path,
    case: ContinuationCase,
    kv: str,
    chunk_size: int = 128,
    max_context: int | None = None,
    base_env: dict[str, str] | None = None,
    resident: int | None = None,
    threads: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build deterministic poly_logits_dump CLI args and sanitized environment.

    Always passes explicit --eval-from, --eval-count, --chunk-size, --vocab, and
    a file path ending in .f32 with --format raw so logits_dump.cpp never falls back
    into single-row legacy_raw mode.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not out_file.suffix:
        raise ValueError(f"out_file must include a file extension (e.g. .f32), got {out_file}")
    ctx = max(max_context or 4096, len(case.input_ids) + 16)
    args = [
        str(exe),
        str(model_path),
        "--tokens-file",
        str(tokens_file),
        "--format",
        "raw",
        "--out",
        str(out_file),
        "--vocab",
        str(case.vocab_size),
        "--max-context",
        str(ctx),
        "--chunk-size",
        str(chunk_size),
        "--kv",
        kv,
        "--eval-from",
        str(case.eval_from),
        "--eval-count",
        str(case.eval_count),
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
    ]
    if resident is not None:
        if type(resident) is not int or not 0 <= resident <= 10240:
            raise ValueError("Fixed expert count must be in 0..10240")
        if type(threads) is not int or not 1 <= threads <= 256:
            raise ValueError("Fixed expert placement requires 1..256 CPU threads")
        args.extend(["--freeze-experts", "--gpu-experts", str(resident), "--threads", str(threads)])
    elif threads is not None:
        raise ValueError("Set a fixed expert count before pinning the CPU thread count")
    source_env = os.environ if base_env is None else base_env
    env = {
        k: v for k, v in source_env.items() if not k.upper().startswith(("STRATA_", "MOE_TURBO_"))
    }
    env.update(POLY_REFERENCE_ENV)
    return args, env


class TransformersCpuBackend:
    """Single-forward multi-position backend using FrozenReference(logits_to_keep=K)."""

    def __init__(
        self,
        factory: Callable[[], Any],
        provenance: VariantProvenance,
    ) -> None:
        self._factory = factory
        self._provenance = provenance
        self._engine: Any = None

    def provenance(self) -> VariantProvenance:
        return self._provenance

    def __enter__(self) -> Self:
        self._engine = self._factory()
        self._engine.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._engine is not None:
            self._engine.__exit__(*exc)
            self._engine = None

    def capture_case_to_raw(self, case: ContinuationCase, destination_tmp: Path) -> None:
        if self._engine is None:
            raise RuntimeError("TransformersCpuBackend must be used as a context manager")
        blob = self._engine.run(list(case.input_ids), logits_to_keep=case.eval_count)
        expected = case.expected_raw_bytes()
        if len(blob) != expected:
            raise ValueError(
                f"FrozenReference returned {len(blob)} bytes for {case.sample_id}, "
                f"expected {expected} bytes ({case.eval_count} x {case.vocab_size} float32)"
            )
        write_raw_bytes_atomically(blob, destination_tmp)


def require_resident(log: bytes, requested: int) -> None:
    """A cap alone does not prove that every requested slot was allocated."""
    reports = []
    for line in log.splitlines():
        if not line.startswith(b"loaded: "):
            continue
        _, marker, rest = line.partition(b" MiB VRAM free, ")
        value, suffix, _ = rest.partition(b" of ")
        if not marker or not suffix or not value.isdigit():
            raise RuntimeError("Malformed resident expert count in native load report")
        reports.append(int(value))
    if reports != [requested]:
        raise RuntimeError(f"Expected {requested} resident experts, observed {reports}")


class PolyLogitsDumpBackend:
    """Native CUDA PolyStrata backend invoking poly_logits_dump --format raw."""

    def __init__(
        self,
        *,
        exe: Path,
        model_path: Path,
        kv: str,
        provenance: VariantProvenance,
        chunk_size: int = 128,
        cases_dir: Path | None = None,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self._exe = exe
        self._model_path = model_path
        self._kv = kv
        self._provenance = provenance
        self._chunk_size = chunk_size
        self._cases_dir = cases_dir
        self._runner = runner

    def provenance(self) -> VariantProvenance:
        return self._provenance

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def _tokens_file_for(self, case: ContinuationCase, scratch_dir: Path) -> Path:
        if self._cases_dir is not None:
            existing = self._cases_dir / f"{case.sample_id}.ids"
            if existing.is_file():
                ids = [int(tok) for tok in existing.read_text(encoding="ascii").split()]
                if token_ids_sha256(ids) != case.input_sha256:
                    raise ValueError(
                        f"Materialized token file {existing} digest does not match frozen suite"
                    )
                return existing
        temp_ids = scratch_dir / f"{case.sample_id}.ids"
        temp_ids.write_text(" ".join(str(tok) for tok in case.input_ids), encoding="ascii")
        return temp_ids

    def capture_case_to_raw(self, case: ContinuationCase, destination_tmp: Path) -> None:
        destination_tmp.parent.mkdir(parents=True, exist_ok=True)
        if destination_tmp.exists():
            destination_tmp.unlink()
        with tempfile.TemporaryDirectory(prefix="poly-cont-") as tmp_dir:
            tokens_file = self._tokens_file_for(case, Path(tmp_dir))
            args, env = build_poly_logits_dump_command(
                exe=self._exe,
                model_path=self._model_path,
                tokens_file=tokens_file,
                out_file=destination_tmp,
                case=case,
                kv=self._kv,
                chunk_size=self._chunk_size,
                resident=self._provenance.runtime_flags.get("resident"),
                threads=self._provenance.runtime_flags.get("threads"),
            )
            resident = self._provenance.runtime_flags.get("resident")
            if resident is None:
                self._runner(args, env=env, check=True)
            else:
                result = self._runner(args, env=env, check=True, stderr=subprocess.PIPE)
                require_resident(result.stderr, resident)
        if not destination_tmp.is_file():
            raise RuntimeError(
                f"poly_logits_dump did not create expected raw file {destination_tmp}"
            )


class LlamaSequentialBackend:
    """Incremental, teacher-forced decoding on an independent llama.cpp executor."""

    def __init__(
        self,
        factory: Callable[[], Any],
        provenance: VariantProvenance,
    ) -> None:
        self._factory = factory
        self._provenance = provenance
        self._engine: Any = None

    def provenance(self) -> VariantProvenance:
        return self._provenance

    def __enter__(self) -> Self:
        self._engine = self._factory()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def capture_case_to_raw(self, case: ContinuationCase, destination_tmp: Path) -> None:
        if self._engine is None:
            raise RuntimeError("LlamaSequentialBackend must be used as a context manager")
        destination_tmp.parent.mkdir(parents=True, exist_ok=True)
        row_bytes = case.vocab_size * 4
        with destination_tmp.open("wb") as handle:
            rows = self._engine.continuation_logits(case.input_ids, case.eval_from)
            for pos, row in zip(case.positions(), rows, strict=True):
                if len(row) != row_bytes:
                    raise ValueError(
                        f"Llama backend returned {len(row)} bytes at {case.sample_id}@{pos}, "
                        f"expected {row_bytes} bytes"
                    )
                handle.write(row)
