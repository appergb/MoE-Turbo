"""CLI driver for producing state-probe captures with the local engine executable."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .driver import (
    ProbeConfig,
    ProbeRunError,
    logits_dump_command,
    run_logits_dump,
    run_session_save,
    run_tokens,
)


def _ids(text: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(",") if part != ""]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("tokens must be comma-separated integers") from exc
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("tokens must be non-negative integers")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inference.verification",
        description="Run the local engine binary with the opt-in state probe enabled.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    logits = sub.add_parser("logits-dump", help="capture state with poly_logits_dump")
    logits.add_argument("--exe", type=Path, required=True)
    logits.add_argument("--model", type=Path, required=True)
    logits.add_argument("--tokens", type=_ids, required=True)
    logits.add_argument("--decode", type=_ids, default=[])
    logits.add_argument("--greedy", type=int, default=0)
    logits.add_argument("--kv", default="fp16")
    logits.add_argument("--max-context", type=int, default=None)
    logits.add_argument("--threads", type=int, default=None)
    logits.add_argument("--capture-dir", type=Path, required=True)
    logits.add_argument("--events", action="store_true")
    logits.add_argument("--max-events", type=int, default=None)
    logits.add_argument("--timeout", type=float, default=None)
    logits.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    logits.add_argument("--print-command", action="store_true")

    tokens = sub.add_parser("tokens", help="capture state with strata-poly --tokens")
    tokens.add_argument("--exe", type=Path, required=True)
    tokens.add_argument("--model", type=Path, required=True)
    tokens.add_argument("--tokens", type=_ids, required=True)
    tokens.add_argument("--max-new", type=int, required=True)
    tokens.add_argument("--kv", default="fp16")
    tokens.add_argument("--max-context", type=int, default=None)
    tokens.add_argument("--capture-dir", type=Path, required=True)
    tokens.add_argument("--events", action="store_true")
    tokens.add_argument("--max-events", type=int, default=None)
    tokens.add_argument("--timeout", type=float, default=None)
    tokens.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    tokens.add_argument("--print-command", action="store_true")

    session = sub.add_parser(
        "session-save", help="capture upstream SAVE session file via strata-poly --serve"
    )
    session.add_argument("--exe", type=Path, required=True)
    session.add_argument("--model", type=Path, required=True)
    session.add_argument("--tokens", type=_ids, required=True)
    session.add_argument("--max-new", type=int, required=True)
    session.add_argument("--kv", default="fp16")
    session.add_argument("--max-context", type=int, default=4096)
    session.add_argument("--prompt-batch", type=int, default=None)
    session.add_argument("--session-out", type=Path, required=True)
    session.add_argument("--timeout", type=float, default=600.0)
    session.add_argument("--print-command", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "logits-dump":
            config = ProbeConfig(args.capture_dir, args.events, args.max_events)
            if args.print_command:
                print(
                    json.dumps(
                        logits_dump_command(
                            args.exe,
                            args.model,
                            args.tokens,
                            out_dir=args.capture_dir / "logits_dump",
                            decode=args.decode,
                            greedy=args.greedy,
                            kv=args.kv,
                            max_context=args.max_context,
                            threads=args.threads,
                            events=args.events,
                            extra_args=args.extra,
                        )
                    )
                )
                return 0
            result = run_logits_dump(
                args.exe,
                args.model,
                args.tokens,
                config=config,
                decode=args.decode,
                greedy=args.greedy,
                kv=args.kv,
                max_context=args.max_context,
                threads=args.threads,
                extra_args=args.extra,
                timeout=args.timeout,
            )
            print(json.dumps({"capture_dir": str(result.capture_dir), "logits": str(result.logits_path)}))
            return 0
        if args.command == "tokens":
            config = ProbeConfig(args.capture_dir, args.events, args.max_events)
            result, generated = run_tokens(
                args.exe,
                args.model,
                args.tokens,
                max_new=args.max_new,
                config=config,
                kv=args.kv,
                max_context=args.max_context,
                extra_args=args.extra,
                timeout=args.timeout,
            )
            print(json.dumps({"capture_dir": str(result.capture_dir), "tokens": generated}))
            return 0
        if args.command == "session-save":
            result = run_session_save(
                args.exe,
                args.model,
                args.tokens,
                max_new=args.max_new,
                session_path=args.session_out,
                kv=args.kv,
                max_context=args.max_context,
                prompt_batch=args.prompt_batch,
                request_timeout=args.timeout,
            )
            print(
                json.dumps(
                    {
                        "session": str(result.session_path),
                        "tokens": list(result.tokens),
                    }
                )
            )
            return 0
    except (ProbeRunError, ValueError, OSError) as exc:
        print(f"inference.verification: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
