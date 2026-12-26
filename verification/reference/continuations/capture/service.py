"""Capture orchestration service depending only on domain models and backend ports."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..adapters.raw_store import RawContinuationWriter
from ..domain.models import ContinuationCase, FrozenSuite
from ..domain.ports import LogitBackendPort


class CaptureService:
    """Runs frozen continuation cases through a LogitBackendPort into a raw binary store."""

    def __init__(self, suite: FrozenSuite) -> None:
        suite.validate()
        self._suite = suite

    def select_cases(self, only: Sequence[str] | None = None) -> tuple[ContinuationCase, ...]:
        if not only:
            return self._suite.cases
        by_id = self._suite.by_id()
        unknown = sorted(set(only) - set(by_id))
        if unknown:
            raise ValueError(f"Unknown continuation case(s): {', '.join(unknown)}")
        selected = set(only)
        return tuple(case for case in self._suite.cases if case.sample_id in selected)

    def run(
        self,
        backend: LogitBackendPort,
        out_dir: Path,
        *,
        only: Sequence[str] | None = None,
        resume: bool = False,
        overwrite: bool = False,
        continue_on_error: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        cases = self.select_cases(only)
        provenance = backend.provenance()
        writer = RawContinuationWriter(out_dir, provenance)
        completed = writer.prepare_directory(resume=resume, overwrite=overwrite)
        results: list[dict[str, Any]] = []
        errors = 0

        with backend:
            for case in cases:
                if case.sample_id in completed:
                    msg = f"skip {provenance.variant} {case.sample_id} (already verified)"
                    if on_progress:
                        on_progress(msg)
                    results.append({"sample_id": case.sample_id, "status": "skipped_verified"})
                    continue
                tmp_path = writer.temp_path_for(case.sample_id)
                started = time.monotonic()
                try:
                    backend.capture_case_to_raw(case, tmp_path)
                    elapsed = time.monotonic() - started
                    entry = writer.finalize_sample(case, tmp_path, elapsed_s=elapsed)
                    results.append(
                        {
                            "sample_id": case.sample_id,
                            "status": "ok",
                            "eval_from": case.eval_from,
                            "eval_count": case.eval_count,
                            "byte_size": entry["byte_size"],
                            "raw_sha256": entry["raw_sha256"],
                            "elapsed_s": entry["elapsed_s"],
                        }
                    )
                    if on_progress:
                        on_progress(
                            f"captured {provenance.variant} {case.sample_id} "
                            f"pos=[{case.eval_from}..{case.eval_from + case.eval_count - 1}] "
                            f"({case.eval_count} rows, {entry['byte_size']:,} B) "
                            f"in {entry['elapsed_s']}s"
                        )
                except Exception as exc:
                    if tmp_path.exists():
                        tmp_path.unlink()
                    writer.record_error(case, str(exc))
                    errors += 1
                    results.append(
                        {"sample_id": case.sample_id, "status": "error", "error": str(exc)}
                    )
                    if not continue_on_error:
                        raise

        manifest_path = writer.flush_manifest()
        return {
            "variant": provenance.variant,
            "out_dir": str(out_dir),
            "manifest": str(manifest_path),
            "suite_id": self._suite.suite_id,
            "suite_sha256": self._suite.suite_sha256,
            "errors": errors,
            "samples": results,
        }
