"""CLI for validating, analyzing, and invoking CUDA transfer bandwidth calibration."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .analyze import summarize_prefetch_paths
from .models import DEFAULT_SAFETY_FACTOR, QWEN4_NOMINAL_EXPERT_BYTES
from .parse import load_calibration_file
from .ports import TransferError, TransferUnavailableError, TransferValidationError
from .runner import (
    EXIT_CUDA_UNAVAILABLE,
    ExecutableTransferCalibrator,
    default_transfer_exe,
    save_calibration_json,
)


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        cal = load_calibration_file(Path(args.json_path), require_verified=not args.allow_unverified)
    except (OSError, TransferValidationError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    payload = {
        "valid": True,
        "schema_version": cal.schema_version,
        "synthetic": cal.synthetic,
        "device": cal.device.name,
        "compute_capability": cal.device.compute_capability,
        "l2_bypass_verified": cal.sampling.vram_d2d_l2_bypass_verified,
        "all_verified": cal.all_verified,
        "paths": [
            {
                "name": p.name,
                "status": p.status,
                "timing_source": p.timing_source,
                "p50_us": p.latency_us.p50_us,
                "p95_us": p.latency_us.p95_us,
                "bandwidth_gb_s": p.bandwidth_gb_s,
            }
            for p in cal.paths
        ],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        cal = load_calibration_file(Path(args.json_path), require_verified=True)
        summary = summarize_prefetch_paths(
            cal,
            overlap_us=args.overlap_us,
            block_bytes=args.block_bytes,
            safety_factor=args.safety_factor,
            include_host_overhead=args.include_host_overhead,
        )
    except (OSError, ValueError, TransferValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary.as_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"Device: {cal.device.name} (SM {cal.device.compute_capability}, "
          f"L2={cal.device.l2_cache_bytes // (1024 * 1024)} MiB)")
    print(f"Window: overlap={summary.overlap_us:.1f} us, "
          f"safety={summary.safety_factor:.2f}, block={summary.block_bytes} B")
    for label, est in (
        ("pinned_h2d (p50)", summary.pinned_h2d_p50),
        ("pinned_h2d (p95)", summary.pinned_h2d_p95),
        ("pageable_h2d (p50)", summary.pageable_h2d_p50),
        ("pageable_h2d (p95)", summary.pageable_h2d_p95),
        ("mapped_uva_read (p50)", summary.mapped_uva_read_p50),
        ("mapped_uva_read (p95)", summary.mapped_uva_read_p95),
    ):
        if est is None:
            print(f"  {label:22s}: unavailable")
        else:
            print(
                f"  {label:22s}: {est.blocks} blocks "
                f"(coalesced {est.coalesced_blocks}), "
                f"{est.per_block_us:.1f} us/block, "
                f"marginal {est.marginal_gb_s:.2f} GB/s"
            )
    if summary.vram_d2d_physical_gb_s is not None:
        print(f"  vram_d2d (physical)   : {summary.vram_d2d_physical_gb_s:.2f} GB/s")
    else:
        print("  vram_d2d (physical)   : unverified or skipped")
    if summary.warnings:
        print(f"  warnings              : {', '.join(summary.warnings)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    exe = Path(args.exe) if args.exe else default_transfer_exe(Path(args.root).resolve())
    calibrator = ExecutableTransferCalibrator(exe, timeout_s=args.timeout_s)
    try:
        raw_json, _ = calibrator.run_raw(
            device=args.device,
            warmup=args.warmup,
            samples=args.samples,
            chunk_mib=args.chunk_mib,
            h2d_mib=args.h2d_mib,
            vram_budget_mib=args.vram_budget_mib,
            pinned_budget_mib=args.pinned_budget_mib,
            skip_uva=args.skip_uva,
        )
        if args.out:
            save_calibration_json(Path(args.out), raw_json)
    except TransferUnavailableError as exc:
        print(f"UNAVAILABLE: {exc}", file=sys.stderr)
        return EXIT_CUDA_UNAVAILABLE
    except (OSError, TransferError, TransferValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(raw_json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m windows.machine.transfer",
        description="Windows CUDA transfer bandwidth calibration tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a versioned calibration JSON report.")
    p_val.add_argument("json_path", help="Path to calibration JSON file.")
    p_val.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow inspection of reports where bytes_verified is false.",
    )
    p_val.set_defaults(func=_cmd_validate)

    p_ana = sub.add_parser("analyze", help="Compute prefetchable expert blocks from calibration.")
    p_ana.add_argument("json_path", help="Path to calibration JSON file.")
    p_ana.add_argument("--overlap-us", type=float, required=True, help="Overlap window in us.")
    p_ana.add_argument(
        "--block-bytes",
        type=int,
        default=QWEN4_NOMINAL_EXPERT_BYTES,
        help=f"Expert block size in bytes (default {QWEN4_NOMINAL_EXPERT_BYTES}).",
    )
    p_ana.add_argument(
        "--safety-factor",
        type=float,
        default=DEFAULT_SAFETY_FACTOR,
        help=f"Overlap safety factor in (0, 1] (default {DEFAULT_SAFETY_FACTOR}).",
    )
    p_ana.add_argument(
        "--include-host-overhead",
        action="store_true",
        help="Add measured p50 host submit/sync overhead to per-block CUDA event cost.",
    )
    p_ana.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_ana.set_defaults(func=_cmd_analyze)

    p_run = sub.add_parser("run", help="Run the native CUDA transfer microbenchmark.")
    p_run.add_argument("--root", default=".", help="Workspace root directory.")
    p_run.add_argument("--exe", default=None, help="Explicit path to machine_transfer executable.")
    p_run.add_argument("--out", default=None, help="Optional file path to persist validated JSON.")
    p_run.add_argument("--device", type=int, default=0)
    p_run.add_argument("--warmup", type=int, default=3)
    p_run.add_argument("--samples", type=int, default=20)
    p_run.add_argument("--chunk-mib", type=int, default=2)
    p_run.add_argument("--h2d-mib", type=int, default=32)
    p_run.add_argument("--vram-budget-mib", type=int, default=0)
    p_run.add_argument("--pinned-budget-mib", type=int, default=32)
    p_run.add_argument("--skip-uva", action="store_true")
    p_run.add_argument("--timeout-s", type=float, default=30.0)
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
