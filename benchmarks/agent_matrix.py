"""Run a reproducible Agent benchmark matrix.

Each cell is an independent invocation of agent_e2e.py. This keeps the
concurrency and context target explicit and makes partial failures resumable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agent benchmark matrix")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--contexts", default="64k,256k")
    parser.add_argument("--concurrencies", default="1,4")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output-dir", type=Path, default=Path("runtime/agent-matrix"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    contexts = parse_list(args.contexts)
    concurrencies = [int(item) for item in parse_list(args.concurrencies)]
    if any(value < 1 or value > 16 for value in concurrencies):
        parser.error("concurrencies must be between 1 and 16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"started_at": time.time(), "cells": []}
    for repeat in range(args.repeats):
        for concurrency in concurrencies:
            label = f"r{repeat + 1}-c{concurrency}"
            output = args.output_dir / f"{label}.json"
            command = [
                sys.executable, "benchmarks/agent_e2e.py",
                "--base-url", args.base_url, "--api-key", args.api_key,
                "--tasks", "coding,reasoning,tool_call,long_context",
                "--contexts", ",".join(contexts), "--concurrency", str(concurrency),
                "--timeout", str(args.timeout), "--output", str(output),
            ]
            started = time.time()
            completed = subprocess.run(command, check=False)
            cell = {"label": label, "command": command, "started_at": started,
                    "finished_at": time.time(), "returncode": completed.returncode,
                    "output": str(output)}
            if output.exists():
                try:
                    report = json.loads(output.read_text(encoding="utf-8"))
                    cell["summary"] = report.get("summary")
                    cell["task_summaries"] = report.get("task_summaries")
                except (OSError, json.JSONDecodeError) as exc:
                    cell["report_error"] = f"{type(exc).__name__}: {exc}"
            manifest["cells"].append(cell)
            (args.output_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if completed.returncode:
                print(f"cell {label} failed with exit code {completed.returncode}", file=sys.stderr)
    manifest["finished_at"] = time.time()
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(1 if any(cell["returncode"] for cell in manifest["cells"]) else 0)


if __name__ == "__main__":
    main()
