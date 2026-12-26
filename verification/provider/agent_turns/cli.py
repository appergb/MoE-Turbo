"""Command-line entry point for the cross-protocol agent-turn acceptance slice."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .composition import run_request


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m verification.provider.agent_turns",
        description=(
            "Run local loopback SDK acceptance cases for OpenAI Chat, OpenAI Responses, "
            "Anthropic Messages, Gemini GenerateContent, and Gemini Interactions."
        ),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="service plan override JSON (for example .work/service-candidate.json)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="report name written to reports/<name>.jsonl (refuses to overwrite)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project root directory")
    parser.add_argument("--exe", type=Path, default=None, help="explicit engine executable")
    parser.add_argument(
        "--timeout",
        type=float,
        default=240.0,
        help="per-request SDK timeout in seconds",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=30.0,
        help="seconds to wait for the same model instance to become idle after cancellation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_request(
            root=args.root,
            executable=args.exe,
            plan=args.plan,
            name=args.name,
            timeout_s=args.timeout,
            idle_timeout_s=args.idle_timeout,
        )
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports concise failure
        print(f"[agent_turns] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
