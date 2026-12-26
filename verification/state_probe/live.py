"""Repeat a recorded single request on the Windows diagnostic engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

from inference.execute.polystrata import arguments, environment
from inference.placement.plan import Plan
from inference.verification.driver import ProbeConfig, parse_token_csv, probe_environment
from verification.workloads.recall import structured
from verification.workloads.run import prompt, token_digest
from windows.launch.composition import Application

from .capture import capture_summary, load_capture
from .series import run_series


def reproduce(codec, config, sample, *, length=None, corpus_root=None):
    if config.get("workload", {}).get("suite") == "ability_code16k":
        from verification.ability.corpus.render import render_benchmark_input
        from verification.ability.corpus.whitelist import SafeRepoSourceReader
        from verification.ability.tasks.registry import get_task

        if length is not None or sample["phase"] != "measured":
            raise ValueError("Use a complete measured repository task without a length override")
        task = get_task(sample["case"])
        reader = SafeRepoSourceReader(corpus_root or Path.cwd())
        _, ids = render_benchmark_input(task, reader, codec, config["effort"])
    else:
        if corpus_root is not None:
            raise ValueError("A corpus root is only valid for a repository workload")
        ids = prompt(
            codec, sample["case"], length or sample["input"], sample["index"], config["effort"]
        )
    digest = token_digest(ids)
    if length is None and (len(ids) != sample["input"] or digest != sample["input_sha256"]):
        raise ValueError("Input could not be reproduced from the original workload")
    return ids, digest


def capture_input(app, codec, config, sample, *, length=None, corpus_root=None):
    """Recreate the exact model input and optional native decoding constraint."""
    if sample["case"] != "recall-object":
        if sample.get("grammar_id"):
            raise ValueError("Unsupported diagnostic grammar")
        ids, digest = reproduce(codec, config, sample, length=length, corpus_root=corpus_root)
        return ids, digest, None
    if corpus_root is not None or config.get("effort") != "off":
        raise ValueError("Structured recall requires the original non-thinking workload")
    ids, (spec, trigger, tool) = structured(
        codec, app.formats(codec), sample["input"] if length is None else length, sample["index"]
    )
    gid, kind, strict, schema = spec
    if (kind, strict, trigger, tool) != ("json_schema", True, None, None):
        raise ValueError("Structured recall requires a strict untriggered JSON schema")
    if not gid or gid != sample.get("grammar_id") or not isinstance(schema, str) or not schema:
        raise ValueError("Original grammar could not be reproduced")
    digest = token_digest(ids)
    if length is None and (len(ids) != sample["input"] or digest != sample["input_sha256"]):
        raise ValueError("Input could not be reproduced from the original workload")
    return ids, digest, schema


_CAPTURE_ROUNDS = range(1, 257)


def branch_capture(env: dict[str, str], label: str, length: int, rounds: int) -> None:
    if not label or not label.isascii() or not all(c.isalnum() or c in "-_" for c in label):
        raise ValueError("Invalid branch capture label")
    if rounds not in _CAPTURE_ROUNDS:
        raise ValueError("Select 1 to 256 branch rounds")
    key = "MOE_TURBO_BRANCH_DIVERGE"
    output = f".work/state-probe/{label}/branches.jsonl"
    limits = f"capture={output},pos_min={length},max_rounds={rounds}"
    env[key] = ",".join(value for value in (env.get(key), limits) if value)


def verify_branch_file(folder: Path) -> None:
    """A failed flush can leave a valid JSON prefix. Require complete windows."""
    with (folder / "engine.log").open("rb") as log:
        if any(b"branch-diverge: ERROR" in line for line in log):
            raise RuntimeError("Branch diagnostic write failed, see engine.log")
    trace = folder / "branches.jsonl"
    if not trace.is_file() or not trace.stat().st_size:
        raise RuntimeError("No layer diagnostics were recorded for this run")
    next_row = 0
    window = None
    with trace.open("rb") as rows:
        for line in rows:
            if not line.endswith(b"\n"):
                raise RuntimeError("Discarding a partial branch record")
            record = json.loads(line)
            width = record["win_n"]
            key = record["run"], record["round"], width
            if not next_row:
                window = key
            if (
                key != window
                or type(width) is not int
                or not 1 <= width <= 16
                or type(record["win_row"]) is not int
                or record["win_row"] != next_row
            ):
                raise RuntimeError("Discarding a partial or invalid branch window")
            next_row = (next_row + 1) % width
    if next_row:
        raise RuntimeError("Discarding a partial branch window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("name")
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--length", type=int)
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--branch-rounds", type=int, choices=_CAPTURE_ROUNDS, metavar="N")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--compare", help="Prior native capture name for strict repeated checks")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1 or (args.repeat > 1 and not args.compare):
        parser.error("Repeated checks need a positive count and a --compare capture")
    if args.limit is not None and args.limit < 1 or args.length is not None and args.length < 1:
        parser.error("Positive input and generation limits required")
    src = [json.loads(x) for x in args.report.read_text("utf-8").splitlines()]
    config = next(x for x in src if x["phase"] == "config")
    sample = next(
        x for x in src if x["phase"] in ("warmup", "measured") and x["index"] == args.index
    )
    plan = Plan(**config["plan"])
    if args.plan:
        plan = replace(plan, **json.loads(args.plan.read_text("utf-8-sig")))
    if plan.concurrency != 1 or plan.backend != "poly":
        parser.error("A single-sequence PolyStrata profile is required")
    root = Path.cwd()
    app = Application(root, root / "build/probe/strata-poly.exe")
    app.verify(*plan.assets)
    codec = app.codec()
    ids, digest, schema = capture_input(
        app, codec, config, sample, length=args.length, corpus_root=args.corpus_root
    )
    limit = args.limit or sample["limit"]
    if len(ids) + limit > plan.context:
        raise ValueError("Request would exceed the diagnostic context")

    def capture(index: int):
        label = args.name if args.repeat == 1 else f"{args.name}-{index:03d}"
        if args.branch_rounds and (
            not label.isascii() or not all(c.isalnum() or c in "-_" for c in label)
        ):
            parser.error("Use an ASCII run name with letters, digits, '-' or '_'")
        files = app.native_files(plan, label)
        folder = root / ".work" / "state-probe" / label
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "input.ids"
        path.write_text(",".join(map(str, ids)), encoding="ascii")
        env = probe_environment(
            ProbeConfig(folder, events=args.events), environment(plan, dict(os.environ), files)
        )
        if args.branch_rounds:
            branch_capture(env, label, len(ids), args.branch_rounds)
        cmd = [
            str(files.executable),
            *arguments(plan, files),
            "--tokens",
            "@" + str(path),
            "--temperature",
            "0",
            "--max-new",
            str(limit),
            "--seed",
            str(config["seed"]),
        ]
        if schema is not None:
            schema_path = folder / "response-schema.json"
            schema_path.write_text(schema, encoding="utf-8")
            cmd.extend(("--json-schema", "@" + str(schema_path)))
        with app.measurement(), (folder / "engine.log").open("xb") as log:
            result = subprocess.run(
                cmd, env=env, stdout=subprocess.PIPE, stderr=log, check=True, timeout=10800
            )
        if args.branch_rounds:
            verify_branch_file(folder)
        raw = result.stdout.decode("utf-8", errors="replace")
        (folder / "stdout.txt").write_text(raw, "utf-8")
        tokens = parse_token_csv(raw)
        if not tokens:
            raise ValueError("No generated tokens in the diagnostic stream")
        out = token_digest(list(tokens))
        row = {
            "input_sha256": digest,
            "model": config["model"],
            "binary": app.executable_digest(plan),
            "plan": asdict(plan),
            "output_sha256": out,
            "tokens": len(tokens),
            "limit": limit,
            "events": args.events,
            "seed": config["seed"],
            "temperature": 0,
            "input": len(ids),
            **app.asset_digests(plan),
        }
        if schema is not None:
            row["grammar_id"] = sample["grammar_id"]
        if args.length is None and limit == sample["limit"]:
            row["matches_run"] = out == sample["output_sha256"]
        (folder / "run.json").write_text(json.dumps(row, indent=2), "utf-8")
        print(
            "input",
            len(ids),
            "output",
            len(tokens),
            out[:16],
            "matches_run",
            row.get("matches_run"),
        )
        capture = load_capture(folder)
        (folder / "summary.json").write_text(
            json.dumps(capture_summary(capture), indent=2), "utf-8"
        )
        print("verified capture", label, flush=True)
        return folder

    if args.compare is None:
        capture(1)
        return 0
    # The same label validation applies to both input and output paths.
    app.native_files(plan, args.compare)
    app.native_files(plan, args.name)
    reference = root / ".work" / "state-probe" / args.compare
    load_capture(reference)
    app.reports.mkdir(parents=True, exist_ok=True)
    output = app.reports / f"state-series-{args.name}.json"
    if output.exists():
        raise FileExistsError(output)
    report = run_series(reference, args.repeat, capture, events=args.events)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print("verdict", report["verdict"], "matches", report["matches"], "/", args.repeat)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
