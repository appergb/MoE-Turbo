"""Use the local Responses endpoint or a pinned LAN certificate. No credentials in this file."""

import argparse
import getpass
import ipaddress
import os
import ssl
import sys
import time
from pathlib import Path

import httpx2
from openai import OpenAI


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", help="Trusted LAN IPv4. Omit for loopback.")
    parser.add_argument("--cert", type=Path, help="Use a pinned certificate only for an HTTPS listener")
    parser.add_argument("--file", type=Path, help="Optional image, video or document")
    parser.add_argument("--effort", choices=("none", "low", "high", "xhigh"), default="xhigh")
    parser.add_argument("--cache-key", help="Opt in to in-memory storage with a stable per-task key")
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=131072,
        help="Maximum combined reasoning, answer and tool tokens",
    )
    parser.add_argument(
        "--show-reasoning",
        action=argparse.BooleanOptionalAction,
        default=sys.stderr.isatty(),
        help="Write Qwen reasoning to stderr, separate from the answer",
    )
    parser.add_argument("--prompt", default="Briefly describe the input. If there are no attachments, reply only: Service OK.")
    args = parser.parse_args()
    if args.address:
        ip = ipaddress.IPv4Address(args.address)
        if not any(
            ip in ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        ):
            parser.error("Expected the private LAN address of the server")
        url = f"{'https' if args.cert else 'http'}://{ip}:8051/v1"
        tls = ssl.create_default_context(cafile=str(args.cert)) if args.cert else True
        key = os.getenv("QWEN_LAN_KEY") or getpass.getpass("LAN API key: ").strip()
    else:
        url = "http://127.0.0.1:8051/v1"
        tls = True
        key = os.getenv("QWEN_LOCAL_KEY", "local")
    http = httpx2.Client(verify=tls, trust_env=False, timeout=3600)
    with OpenAI(base_url=url, api_key=key, http_client=http, max_retries=0, timeout=3600) as api:
        content = []
        tools = []
        file = None
        try:
            if args.file:
                file = api.files.create(file=args.file, purpose="user_data")
                ext = args.file.suffix[1:].lower()
                if ext in "png jpg jpeg webp gif bmp tif tiff".split():
                    content.append(dict(type="input_image", file_id=file.id, detail="auto"))
                elif ext in "mp4 mov m4v mkv webm avi mpg mpeg".split():
                    tools.append(dict(type="video_read", execution="server"))
                    content.append(dict(type="input_video_reference", file_id=file.id, execution="server"))
                else:
                    content.append(dict(type="input_file", file_id=file.id))
            content.append(dict(type="input_text", text=args.prompt))
            start = time.perf_counter()
            first = first_reasoning = first_tool = None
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
                    if event.type == "response.reasoning_text.delta":
                        if first_reasoning is None and event.delta.strip():
                            first_reasoning = time.perf_counter() - start
                        if args.show_reasoning:
                            print(event.delta, end="", file=sys.stderr, flush=True)
                    elif event.type == "response.reasoning_text.done" and args.show_reasoning:
                        print(file=sys.stderr, flush=True)
                    elif event.type == "response.output_item.added" and event.item.type == "function_call":
                        if first_tool is None:
                            first_tool = time.perf_counter() - start
                        print(f"Tool {event.item.name}", file=sys.stderr, flush=True)
                    elif event.type == "response.function_call_arguments.delta":
                        print(event.delta, end="", file=sys.stderr, flush=True)
                    elif event.type == "response.output_text.delta":
                        if first is None and event.delta.strip():
                            first = time.perf_counter() - start
                        print(event.delta, end="", flush=True)
                    elif event.type == "response.failed":
                        raise SystemExit("\n" + event.response.error.message)
                result = stream.get_final_response()
            print()
            metrics = getattr(result, "local_metrics", {}) or {}
            if first_reasoning is not None:
                print(f"First reasoning {first_reasoning:.2f} s", file=sys.stderr)
            if first_tool is not None:
                print(f"First tool {first_tool:.2f} s", file=sys.stderr)
            elapsed = time.perf_counter() - start
            ttft = f"{first:.2f} s" if first is not None else "no text"
            server_first = metrics.get("first_text_seconds")
            server_time = f"{server_first:.3f} s" if server_first is not None else "n/a"
            print(
                f"First text {ttft} | total {elapsed:.2f} s | "
                f"server first text {server_time} | "
                f"cached {metrics.get('prefix_reused', 0)}/{metrics.get('prompt_tokens', 0)} tokens",
                file=sys.stderr,
            )
            if result.status != "completed":
                raise SystemExit(f"Status {result.status}")
        finally:
            if file is not None:
                api.files.delete(file.id)


if __name__ == "__main__":
    main()
