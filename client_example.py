"""Standard OpenAI Responses API production client example (OpenAI / DeepSeek style Bearer auth)."""

import argparse
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

DEFAULT_EFFORT = "high"
DEFAULT_MAX_OUTPUT_TOKENS = 16384


def build_parser():
    parser = argparse.ArgumentParser(description="Call the Qwen4 production Responses API")
    parser.add_argument(
        "--base-url",
        default=os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8051/v1"),
        help="Production API base URL (e.g. https://api.example.com/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("QWEN_API_KEY", ""),
        help="Bearer API key (or set QWEN_API_KEY)",
    )
    parser.add_argument("--file", type=Path, help="Optional screenshot, image, video, or document")
    parser.add_argument(
        "--effort",
        choices=("none", "low", "high", "xhigh"),
        default=DEFAULT_EFFORT,
        help=f"Reasoning effort (default: {DEFAULT_EFFORT}; xhigh needs a much larger output budget)",
    )
    parser.add_argument("--cache-key", help="Optional prompt_cache_key for multi-turn state")
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help=f"Output budget including reasoning (default: {DEFAULT_MAX_OUTPUT_TOKENS}; xhigh often needs 131072)",
    )
    parser.add_argument("--show-reasoning", action=argparse.BooleanOptionalAction, default=sys.stderr.isatty())
    parser.add_argument("--prompt", default="Briefly describe the input. If no attachment, reply: Service OK.")
    return parser


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def incomplete_message(result, has_text: bool) -> str:
    status = _field(result, "status", "incomplete")
    if status != "incomplete":
        return f"Response ended with status {status}."
    details = _field(result, "incomplete_details")
    reason = _field(details, "reason", "max_output_tokens") or "max_output_tokens"
    usage = _field(result, "usage")
    total = _field(usage, "output_tokens", 0) or 0
    reasoning = _field(_field(usage, "output_tokens_details"), "reasoning_tokens", 0) or 0
    effort = _field(_field(result, "reasoning"), "effort") or DEFAULT_EFFORT
    if has_text:
        return (
            f"Response truncated at the output limit ({reason}) after {total} tokens "
            f"({reasoning} reasoning). The text above is partial; this is not a server failure. "
            "Raise --max-output-tokens or lower --effort."
        )
    if reasoning:
        return (
            f"No final answer: the model spent the whole output budget on reasoning "
            f"({reasoning}/{total} tokens at effort '{effort}') and was truncated ({reason}). "
            "This is not a server failure; raise --max-output-tokens or lower --effort."
        )
    return (
        f"No final answer before the output limit ({reason}, {total} tokens). "
        "Raise --max-output-tokens or lower --effort."
    )


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.api_key:
        parser.error("Provide --api-key or set QWEN_API_KEY environment variable.")

    with OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=2, timeout=3600) as api:
        content = []
        tools = []
        uploaded = None
        try:
            if args.file:
                uploaded = api.files.create(file=args.file, purpose="user_data")
                ext = args.file.suffix[1:].lower()
                if ext in "png jpg jpeg webp gif bmp tif tiff".split():
                    content.append(dict(type="input_image", file_id=uploaded.id, detail="auto"))
                elif ext in "mp4 mov m4v mkv webm avi mpg mpeg".split():
                    tools.append(dict(type="video_read", execution="server"))
                    content.append(dict(type="input_video_reference", file_id=uploaded.id, execution="server"))
                else:
                    content.append(dict(type="input_file", file_id=uploaded.id))
            content.append(dict(type="input_text", text=args.prompt))
            start = time.perf_counter()
            first_text = None
            has_text = False
            with api.responses.stream(
                model="Qwen4-35B-A3B",
                input=[dict(role="user", content=content)],
                tools=tools,
                reasoning={"effort": args.effort},
                max_output_tokens=args.max_output_tokens,
                store=bool(args.cache_key),
                **({"prompt_cache_key": args.cache_key} if args.cache_key else {}),
            ) as stream:
                for event in stream:
                    if event.type == "response.reasoning_text.delta" and args.show_reasoning:
                        print(event.delta, end="", file=sys.stderr, flush=True)
                    elif event.type == "response.reasoning_text.done" and args.show_reasoning:
                        print(file=sys.stderr, flush=True)
                    elif event.type == "response.output_text.delta":
                        if event.delta:
                            has_text = True
                        if first_text is None and event.delta.strip():
                            first_text = time.perf_counter() - start
                        print(event.delta, end="", flush=True)
                    elif event.type == "response.failed":
                        raise SystemExit("\n" + event.response.error.message)
                result = stream.get_final_response()
            if has_text:
                print()
            if result.status != "completed":
                raise SystemExit(incomplete_message(result, has_text))
        finally:
            if uploaded is not None:
                api.files.delete(uploaded.id)


if __name__ == "__main__":
    main()
