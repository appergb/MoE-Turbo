"""Compare an agent_e2e.py report against the recorded best-performance baseline.

Usage:
    python benchmarks/compare_baseline.py --run runtime/benchmarks/current.json
    python benchmarks/compare_baseline.py --run runtime/benchmarks/final.json --suite agent_4way
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "benchmarks" / "performance_baseline.json"


def _completed(result: dict) -> bool:
    return not result.get("error") and result.get("status") == "completed"


def _quality_ok(result: dict) -> bool:
    checks = result.get("quality_checks")
    return isinstance(checks, dict) and bool(checks) and all(value is True for value in checks.values())


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _wall_seconds(report: dict) -> float | None:
    summary = report.get("summary") or {}
    if _number(summary.get("wall_clock_seconds")) and summary["wall_clock_seconds"] > 0:
        return float(summary["wall_clock_seconds"])
    started, finished = report.get("started_at"), report.get("finished_at")
    if _number(started) and _number(finished) and finished > started:
        return float(finished - started)
    return None


def select_suite(report: dict, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    results = report.get("results") or []
    targets = [
        result.get("target_tokens")
        for result in results
        if result.get("task") == "long_context" and _number(result.get("target_tokens"))
    ]
    if targets:
        if max(targets) >= 1_000_000:
            return "capability_1m"
        if any(target == 262144 for target in targets):
            return "long_context_256k"
    if report.get("concurrency") == 4:
        return "agent_4way"
    raise ValueError("Report does not match a recorded baseline suite; pass --suite explicitly")


def evaluate(report: dict, baseline: dict, suite: str = "auto") -> dict:
    suite = select_suite(report, suite)
    results = report.get("results") or []
    checks: list[dict] = []

    def check(name: str, ok: bool, detail) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if suite == "agent_4way":
        spec = baseline["suites"]["agent_4way"]
        tolerance = float(spec.get("max_regression_ratio", 0.05))
        expected = spec["requests"]
        completed = [result for result in results if _completed(result)]
        tps = [float(result["decode_tps"]) for result in completed if _number(result.get("decode_tps"))]
        check("requests", len(results) >= expected, f"{len(results)} >= {expected}")
        check("success_rate", len(completed) == len(results) and len(results) >= expected,
              f"{len(completed)}/{len(results)} completed")
        check("quality_checks", bool(results) and all(_quality_ok(result) for result in results),
              "all tasks passed quality checks")
        check("decode_tps_present", len(tps) == len(completed) and bool(tps), len(tps))
        if tps:
            mean_tps = statistics.mean(tps)
            median_tps = statistics.median(tps)
            floor = 1.0 - tolerance
            check("mean_decode_tps", mean_tps >= spec["mean_decode_tps"] * floor,
                  f"{mean_tps:.2f} >= {spec['mean_decode_tps'] * floor:.2f} (baseline {spec['mean_decode_tps']})")
            check("median_decode_tps", median_tps >= spec["median_decode_tps"] * floor,
                  f"{median_tps:.2f} >= {spec['median_decode_tps'] * floor:.2f} (baseline {spec['median_decode_tps']})")
            wall = _wall_seconds(report)
            output_tokens = sum(
                result["output_tokens"] for result in completed if _number(result.get("output_tokens"))
            )
            if wall:
                ops = output_tokens / wall
                check("output_tokens_per_second", ops >= spec["output_tokens_per_second"] * floor,
                      f"{ops:.2f} >= {spec['output_tokens_per_second'] * floor:.2f} (baseline {spec['output_tokens_per_second']})")
            else:
                check("output_tokens_per_second", False, "missing wall clock")
            latencies = sorted(
                result["elapsed_seconds"] for result in completed if _number(result.get("elapsed_seconds"))
            )
            detail = None
            if latencies:
                p50 = statistics.median(latencies)
                detail = f"p50={p50:.2f}s (baseline {spec['p50_latency_seconds']}s, informational)"
            check("latency_informational", True, detail)
        else:
            check("mean_decode_tps", False, "no decode_tps samples")
            check("median_decode_tps", False, "no decode_tps samples")
            check("output_tokens_per_second", False, "no decode_tps samples")

    elif suite == "long_context_256k":
        spec = baseline["suites"]["long_context_256k"]
        tolerance = float(spec.get("max_regression_ratio", 0.05))
        result = results[0] if results else {}
        completed = bool(results) and len(results) >= spec["requests"] and all(_completed(r) for r in results)
        check("completed", completed, f"{len(results)} result(s)")
        check("needle_recalled", bool(result.get("quality_checks", {}).get("needle_recalled")),
              result.get("quality_checks"))
        floor = 1.0 - tolerance
        tps = result.get("decode_tps")
        check("decode_tps", _number(tps) and tps >= spec["decode_tps"] * floor,
              f"{tps} >= {spec['decode_tps'] * floor:.2f} (baseline {spec['decode_tps']})")
        ttft = result.get("ttft_seconds")
        check("ttft_seconds", _number(ttft) and ttft <= spec["ttft_seconds"] * (1.0 + tolerance),
              f"{ttft} <= {spec['ttft_seconds'] * (1.0 + tolerance):.2f} (baseline {spec['ttft_seconds']})")
        prefill = result.get("prefill_ms")
        check("prefill_ms", _number(prefill) and prefill <= spec["prefill_ms"] * (1.0 + tolerance),
              f"{prefill} <= {spec['prefill_ms'] * (1.0 + tolerance):.1f} (baseline {spec['prefill_ms']})")

    elif suite == "capability_1m":
        spec = baseline["capability_1m"]
        long_results = [result for result in results if result.get("task") == "long_context"]
        result = long_results[0] if long_results else {}
        target = result.get("target_tokens")
        check("target_tokens", _number(target) and target >= spec["target_tokens_min"],
              f"{target} >= {spec['target_tokens_min']}")
        check("completed", bool(long_results) and all(_completed(r) for r in long_results),
              f"{len(long_results)} long_context result(s)")
        check("needle_recalled", bool(result.get("quality_checks", {}).get("needle_recalled")),
              result.get("quality_checks"))
        check("decode_tps", _number(result.get("decode_tps")) and result["decode_tps"] > 0,
              result.get("decode_tps"))
    else:
        raise ValueError(f"Unknown suite: {suite}")

    return {"suite": suite, "passed": all(item["ok"] for item in checks), "checks": checks}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="agent_e2e.py JSON report")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--suite",
        choices=("auto", "agent_4way", "long_context_256k", "capability_1m"),
        default="auto",
    )
    args = parser.parse_args(argv)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    report = json.loads(args.run.read_text(encoding="utf-8"))
    result = evaluate(report, baseline, args.suite)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
