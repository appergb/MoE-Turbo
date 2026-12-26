"""Command-line interface for strict state-probe verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .capture import CaptureError, load_capture
from .compare import CATEGORY_ORDER, compare_captures, validate_capture_report
from .reference import reference_state_record, write_reference_state_record
from .session import SessionFormatError, compare_sessions, parse_session, session_summary


def _write_json(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _emit_report(report: dict[str, Any], *, print_json: bool, json_out: Path | None) -> int:
    _write_json(json_out, report)
    if print_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"command={report.get('command')} verdict={report.get('verdict')} exit={report.get('exit_code')}")
        for item in report.get("categories", []):
            print(f"  category={item.get('name')} status={item.get('status')}")
        if report.get("first_mismatch"):
            print(f"  first_mismatch={json.dumps(report['first_mismatch'], sort_keys=True)}")
        for failure in report.get("failures", []):
            print(f"  failure={failure}")
        for issue in report.get("issues", []):
            print(f"  issue={issue}")
    return int(report.get("exit_code", 2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.state_probe",
        description="Strict same-precision state verification for MoE-Turbo engine captures.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="validate a capture and print per-category digests")
    inspect.add_argument("capture", type=Path)
    inspect.add_argument("--emission", type=int, default=1)
    inspect.add_argument("--json-out", type=Path, default=None)
    inspect.add_argument("--print-json", action="store_true")

    compare = sub.add_parser("compare", help="compare two captures byte-for-byte and event-for-event")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--emission", type=int, default=1)
    compare.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="CATEGORY",
        help=f"required state category ({', '.join(CATEGORY_ORDER)}); gdn, conv, kv always required",
    )
    compare.add_argument("--issue-limit", type=int, default=20)
    compare.add_argument("--json-out", type=Path, default=None)
    compare.add_argument("--print-json", action="store_true")

    export = sub.add_parser(
        "export-states",
        help="append a capture as a verification.reference strict states JSONL record",
    )
    export.add_argument("capture", type=Path)
    export.add_argument("--emission", type=int, default=1)
    export.add_argument("--sample-id", required=True)
    export.add_argument("--input-sha256", required=True)
    export.add_argument("--out", type=Path, required=True)

    sess_compare = sub.add_parser(
        "session-compare",
        help="compare two upstream engine SAVE session files (existing protocol, no patch)",
    )
    sess_compare.add_argument("reference", type=Path)
    sess_compare.add_argument("candidate", type=Path)
    sess_compare.add_argument("--json-out", type=Path, default=None)
    sess_compare.add_argument("--print-json", action="store_true")

    sess_inspect = sub.add_parser("session-inspect", help="inspect an upstream engine SAVE session file")
    sess_inspect.add_argument("session", type=Path)
    sess_inspect.add_argument("--json-out", type=Path, default=None)
    sess_inspect.add_argument("--print-json", action="store_true")
    return parser


def _run(args: argparse.Namespace) -> int:
    if args.command == "inspect":
        try:
            capture = load_capture(args.capture, emission=args.emission)
        except CaptureError as exc:
            report = {
                "command": "inspect",
                "verdict": "incomplete",
                "exit_code": 2,
                "capture": {"path": str(args.capture)},
                "categories": {},
                "issues": [str(exc)],
            }
        else:
            report = validate_capture_report(capture)
        return _emit_report(report, print_json=args.print_json, json_out=args.json_out)
    if args.command == "compare":
        if args.issue_limit <= 0:
            raise SystemExit("--issue-limit must be positive")
        unknown = [name for name in args.require if name not in CATEGORY_ORDER]
        if unknown:
            raise SystemExit(f"unknown --require category: {', '.join(unknown)}")
        try:
            reference = load_capture(args.reference, emission=args.emission)
            candidate = load_capture(args.candidate, emission=args.emission)
        except CaptureError as exc:
            report = {
                "command": "compare",
                "verdict": "incomplete",
                "exit_code": 2,
                "reference": {"path": str(args.reference)},
                "candidate": {"path": str(args.candidate)},
                "compatibility": {"ok": False, "mismatches": []},
                "thresholds": {
                    "exact_bytes": True,
                    "exact_events": True,
                    "required": list(args.require),
                },
                "categories": [],
                "first_mismatch": None,
                "failures": [],
                "issues": [str(exc)],
                "issue_total": 1,
            }
        else:
            report = compare_captures(
                reference, candidate, required=tuple(args.require), issue_limit=args.issue_limit
            )
        return _emit_report(report, print_json=args.print_json, json_out=args.json_out)
    if args.command == "export-states":
        try:
            capture = load_capture(args.capture, emission=args.emission)
            record = reference_state_record(
                capture, sample_id=args.sample_id, input_sha256=args.input_sha256
            )
        except (CaptureError, ValueError) as exc:
            print(f"export-states: {exc}", file=sys.stderr)
            return 2
        write_reference_state_record(args.out, record)
        print(f"wrote {args.out} (sample_id={args.sample_id}, position={capture.position})")
        return 0
    if args.command == "session-compare":
        report = compare_sessions(args.reference, args.candidate)
        return _emit_report(report, print_json=args.print_json, json_out=args.json_out)
    if args.command == "session-inspect":
        try:
            session = parse_session(args.session)
        except SessionFormatError as exc:
            report = {
                "command": "session-inspect",
                "verdict": "incomplete",
                "exit_code": 2,
                "session": {"path": str(args.session)},
                "issues": [str(exc)],
            }
        else:
            verdict = "pass" if not session.problems else "incomplete"
            report = {
                "command": "session-inspect",
                "verdict": verdict,
                "exit_code": 0 if verdict == "pass" else 2,
                "session": session_summary(session),
                "issues": list(session.problems),
            }
        return _emit_report(report, print_json=args.print_json, json_out=args.json_out)
    raise AssertionError(args.command)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return _run(args)
