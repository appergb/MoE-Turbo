"""Production service lifecycle manager and CLI client for Qwen4 Responses API."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from qwen_local.config import load_config, repo_path

from qwen_local.lowbit_engine import (
    CONTEXT_CONFIG_FILE,
    PACKAGE_PLE,
    QUANTIZATION,
    SERVING_PLE,
    executable,
    missing_runtime_files,
    missing_runtime_message,
    model_path,
    ple_table_path,
    production_files,
    resolve_context,
    setup_production,
    verify_package,
)
from setup_tools.fetch import ROOT as MODEL_DIR

ROOT = Path(__file__).resolve().parent
RUNTIME_CONFIG = load_config()
RUNTIME = repo_path(RUNTIME_CONFIG["paths"]["runtime_dir"])
PORT = int(os.getenv("QWEN_PORT", str(RUNTIME_CONFIG["server"]["port"])))
ENDPOINT = os.getenv("QWEN_LOCAL_ENDPOINT", f"http://127.0.0.1:{PORT}")
STATE = RUNTIME / "service.json"
LOG = RUNTIME / "server.log"
PYTHON = ROOT / "python/python.exe"
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _api_keys_file():
    raw = os.getenv("QWEN_API_KEYS_FILE", "").strip()
    return Path(raw) if raw else repo_path(RUNTIME_CONFIG["paths"]["api_keys_file"])


def _read_api_key_file(path):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        return []
    keys = []
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if clean:
            keys.append(clean)
    return keys


def _configured_api_keys():
    keys = []
    for name in ("QWEN_API_KEY", "QWEN_LOCAL_KEY"):
        if value := os.getenv(name, "").strip():
            keys.append(value)
    if raw := os.getenv("QWEN_API_KEYS", ""):
        keys.extend(part.strip() for part in raw.replace(",", " ").split() if part.strip())
    keys.extend(_read_api_key_file(_api_keys_file()))
    return list(dict.fromkeys(keys))


def _active_api_key() -> str:
    if k := os.getenv("QWEN_API_KEY") or os.getenv("QWEN_LOCAL_KEY"):
        return k.strip()
    if ks := os.getenv("QWEN_API_KEYS"):
        parts = ks.replace(",", " ").split()
        if parts:
            return parts[0].strip()
    if STATE.is_file():
        try:
            st = json.loads(STATE.read_bytes())
            if st.get("generated_api_key"):
                return st["generated_api_key"]
        except Exception:
            pass
    if keys := _read_api_key_file(_api_keys_file()):
        return keys[0]
    return ""


def incomplete_notice(response, *, printed_text, show_reasoning=False):
    """Explain an incomplete response: reasoning-only truncation is not a server crash."""
    response = response if isinstance(response, dict) else {}
    usage = response.get("usage") or {}
    output_tokens = usage.get("output_tokens") or 0
    reasoning_tokens = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
    effort = (response.get("reasoning") or {}).get("effort") or "high"
    details = response.get("incomplete_details") or {}
    reason = details.get("reason") or "max_output_tokens"
    if printed_text:
        return (
            f"Response truncated ({reason}) after {output_tokens} output tokens "
            f"({reasoning_tokens} reasoning). The text above is partial; this is not a server crash. "
            "Increase --max-new or lower --effort."
        )
    if reasoning_tokens:
        hint = " Re-run with --show-reasoning to inspect the reasoning trace." if not show_reasoning else ""
        return (
            f"No final answer: the model used the whole output budget on reasoning "
            f"({reasoning_tokens}/{output_tokens} tokens at effort '{effort}') and was truncated ({reason}). "
            "This is not a server crash. Increase --max-new or lower --effort." + hint
        )
    return (
        f"No final answer before the output budget ran out ({reason}, {output_tokens} tokens). "
        "This is not a server crash. Increase --max-new or lower --effort."
    )


def get(route="/v1/health", admin=None, *, timeout=3):
    headers = {}
    if admin:
        headers["X-Local-Admin"] = admin
        if route == "/v1/health":
            route = "/health"
    if route in ("/health", "/shutdown", "/warm"):
        headers.pop("Authorization", None)
    elif key := _active_api_key():
        headers["Authorization"] = "Bearer " + key
    method = "POST" if route in ("/shutdown", "/warm") else "GET"
    req = urllib.request.Request(
        ENDPOINT + route,
        data=b"" if method == "POST" else None,
        headers=headers,
        method=method,
    )
    try:
        with HTTP.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Endpoint returned HTTP {e.code}. Verify the API key "
            f"(QWEN_API_KEY, QWEN_API_KEYS_FILE or config/api_keys.txt) and port {PORT}."
        ) from None
    except (urllib.error.URLError, TimeoutError):
        return None


def management_state():
    if not STATE.is_file():
        raise RuntimeError("No managed service state found in runtime/service.json")
    return json.loads(STATE.read_bytes())


def show(status, *, details=False):
    if not status:
        print("Stopped")
        return
    print(
        f"{ENDPOINT}/v1  {status.get('model')}  {status.get('quantization')}  {status.get('state')}  PID {status.get('pid', 'n/a')}"
    )
    if details:
        print(json.dumps(status, indent=2, ensure_ascii=False))


def start(args):
    st = json.loads(STATE.read_bytes()) if STATE.is_file() else {}
    current = get("/health", st.get("admin")) if st.get("admin") else get()
    if current is not None:
        show(current)
        return
    missing = missing_runtime_files(args.backend, "df2")
    if missing:
        raise RuntimeError(missing_runtime_message(missing))
    resolve_context(args.context, path=getattr(args, "context_file", None))
    RUNTIME.mkdir(exist_ok=True)
    admin = secrets.token_urlsafe(32)
    generated_key = ""
    child_env = dict(os.environ, QWEN_LOCAL_ADMIN=admin)
    if not _configured_api_keys() and not getattr(args, "allow_anonymous", False):
        generated_key = "sk-qwen4-" + secrets.token_urlsafe(32)
        child_env["QWEN_API_KEY"] = generated_key
        print(f"Generated production API key: {generated_key}")

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    cmd = [
        str(PYTHON),
        "-B",
        "-E",
        "-s",
        "-X",
        "utf8",
        "-u",
        str(ROOT / "serve.py"),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--backend",
        args.backend,
        "--parallel",
        str(getattr(args, "parallel", None) or RUNTIME_CONFIG["server"]["parallel"]),
        "--max-queue",
        str(getattr(args, "max_queue", RUNTIME_CONFIG["server"]["max_queue"])),
        "--idle-seconds",
        str(args.idle_seconds),
    ]
    if getattr(args, "df2_screen_vocab", None) is not None:
        cmd.extend(["--df2-screen-vocab", str(args.df2_screen_vocab)])
    if args.context is not None:
        cmd.extend(["--context", str(args.context)])
    elif getattr(args, "context_file", None):
        cmd.extend(["--context-file", str(args.context_file)])
    if getattr(args, "allow_anonymous", False):
        cmd.append("--allow-anonymous")
    warm = not args.lazy and RUNTIME_CONFIG["server"]["warm"]
    if args.lazy:
        cmd.append("--no-warm")
    elif warm:
        cmd.append("--warm")
    if LOG.exists() and LOG.stat().st_size > 32 << 20:
        LOG.replace(LOG.with_suffix(".previous.log"))
    with LOG.open("ab") as dest:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=dest,
            stderr=subprocess.STDOUT,
            env=child_env,
            creationflags=flags,
        )

    info = dict(admin=admin, launcher=proc.pid, host=args.host, port=args.port)
    if generated_key:
        info["generated_api_key"] = generated_key
    STATE.write_text(json.dumps(info, indent=2), encoding="utf-8")

    until = time.monotonic() + RUNTIME_CONFIG["server"]["startup_timeout_seconds"]
    while time.monotonic() < until and proc.poll() is None:
        time.sleep(0.4)
        data = get("/health", admin, timeout=10)
        if data and data.get("version") == "qwen4-api/2":
            info["pid"] = data["pid"]
            STATE.write_text(json.dumps(info, indent=2), encoding="utf-8")
            if not warm or (data.get("loaded") and data.get("state") != "warming"):
                show(data)
                return
    if proc.poll() is not None:
        STATE.unlink(missing_ok=True)
        raise RuntimeError(f"Startup failed ({proc.returncode}). See {LOG}")
    raise RuntimeError(f"Worker is still warming up. Check {LOG} and `python local.py status`.")


def stop():
    if not STATE.is_file():
        show(None)
        return
    state = management_state()
    s = get("/health", state.get("admin"))
    if s is None:
        STATE.unlink(missing_ok=True)
        show(None)
        return
    if s.get("state") == "generating":
        raise RuntimeError("Generation in progress. Retry after completion.")
    get("/shutdown", state["admin"])
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        if get("/health", state["admin"]) is None:
            break
        time.sleep(0.3)
    STATE.unlink(missing_ok=True)
    show(None)


def check(args):
    from qwen_local.chat import TextTokenizer, chat_ids
    from setup_tools.gguf_info import GGUF

    print(sys.version, executable())
    missing = missing_runtime_files(args.backend, "df2")
    if missing:
        raise RuntimeError(missing_runtime_message(missing))
    if args.full:
        verify_package(full=True)
    for path, _ in production_files():
        print("verified" if args.full else "present", path.name, path.stat().st_size)
    weights = GGUF(model_path(args.backend))
    if any(
        weights.tensors[f"blk.{i}.ffn_{name}_exps.weight"].shape[-1] != 256
        for name in ("up", "gate", "down")
        for i in range(40)
    ):
        raise RuntimeError("Incomplete routed weights")
    second = GGUF(ple_table_path())
    ple = second.tensors.get("per_layer_token_embd.weight")
    if (
        len(weights.tensors) != 911
        or len(second.tensors) != 1
        or ple is None
        or ple.type not in (8, 20)
        or ple.shape != (128, 160003584)
    ):
        raise RuntimeError("Unexpected n-gram table")
    t = TextTokenizer()
    if chat_ids(t, [dict(role="user", content="hello")], "high")[-1] != 248068:
        raise RuntimeError("Unexpected thinking template")
    ctx, ctx_src = resolve_context(args.context, path=getattr(args, "context_file", None))
    print(f"Configured context: {ctx or '1048576 (auto 1M)'} (source: {ctx_src})")
    print(f"912 published tensors, 40 layers, 256 experts each, PLE type {ple.type} (serving {SERVING_PLE}, package {PACKAGE_PLE}), native effort passthrough OK")
    print("Tokenizer:", MODEL_DIR)


def ask(args):
    """Send a single Responses API prompt to the running service."""
    prompt = args.file.read_text(encoding="utf-8-sig") if args.file else args.prompt
    headers = {"Content-Type": "application/json"}
    if key := _active_api_key():
        headers["Authorization"] = "Bearer " + key
    body = dict(
        input=prompt,
        stream=True,
        store=False,
    )
    if args.effort is not None:
        body["reasoning"] = dict(effort=args.effort)
    if getattr(args, "seed", None) is not None:
        body["seed"] = args.seed
    if getattr(args, "greedy", False):
        body["temperature"] = 0
    if args.max_new is not None:
        body["max_output_tokens"] = args.max_new
    req = urllib.request.Request(
        ENDPOINT + "/v1/responses", data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers
    )
    printed_text = False
    try:
        with HTTP.open(req, timeout=RUNTIME_CONFIG["server"]["startup_timeout_seconds"]) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                frame = json.loads(line[6:])
                if "error" in frame:
                    raise RuntimeError(frame["error"]["message"])
                event = frame.get("type")
                if event == "response.reasoning_text.delta" and getattr(args, "show_reasoning", False):
                    print(frame["delta"], end="", file=sys.stderr, flush=True)
                elif event == "response.reasoning_text.done" and getattr(args, "show_reasoning", False):
                    print(file=sys.stderr, flush=True)
                elif event == "response.output_text.delta":
                    if frame.get("delta"):
                        printed_text = True
                    print(frame["delta"], end="", flush=True)
                elif event == "response.failed":
                    raise RuntimeError(frame["response"]["error"]["message"])
                elif event in ("response.completed", "response.incomplete"):
                    if printed_text:
                        print()
                    if event == "response.incomplete":
                        print(
                            incomplete_notice(
                                frame.get("response"),
                                printed_text=printed_text,
                                show_reasoning=getattr(args, "show_reasoning", False),
                            ),
                            file=sys.stderr,
                        )
                    return
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: " + json.load(e)["error"]["message"]) from None
    raise RuntimeError("Stream ended before completion")


def chat_turn(args, prompt, session, prior):
    body = dict(
        input=prompt,
        prompt_cache_key=session,
        stream=True,
    )
    if args.effort is not None:
        body["reasoning"] = dict(effort=args.effort)
    if prior:
        body["previous_response_id"] = prior
    if args.max_new is not None:
        body["max_output_tokens"] = args.max_new
    headers = {"Content-Type": "application/json"}
    if key := _active_api_key():
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        ENDPOINT + "/v1/responses", data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers
    )
    printed_text = False
    try:
        with HTTP.open(request, timeout=3600) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                frame = json.loads(line[6:])
                if "error" in frame:
                    raise RuntimeError(frame["error"]["message"])
                event = frame["type"]
                if event == "response.reasoning_text.delta" and getattr(args, "show_reasoning", False):
                    print(frame["delta"], end="", file=sys.stderr, flush=True)
                elif event == "response.reasoning_text.done" and getattr(args, "show_reasoning", False):
                    print(file=sys.stderr, flush=True)
                elif event == "response.failed":
                    raise RuntimeError(frame["response"]["error"]["message"])
                elif event == "response.output_text.delta":
                    if frame.get("delta"):
                        printed_text = True
                    print(frame["delta"], end="", flush=True)
                elif event in ("response.completed", "response.incomplete"):
                    if printed_text:
                        print()
                    if event == "response.incomplete":
                        print(
                            incomplete_notice(
                                frame.get("response"),
                                printed_text=printed_text,
                                show_reasoning=getattr(args, "show_reasoning", False),
                            ),
                            file=sys.stderr,
                        )
                        return prior
                    return frame["response"]["id"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print("Session expired. Starting fresh turn.", file=sys.stderr)
            return None
        raise RuntimeError(f"HTTP {exc.code}: " + json.load(exc)["error"]["message"]) from None
    raise RuntimeError("Connection interrupted before turn completed.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["start", "stop", "status", "check", "ask"])
    p.add_argument("prompt", nargs="?")
    p.add_argument("--file", type=Path)
    p.add_argument("--host", default=os.getenv("QWEN_HOST", RUNTIME_CONFIG["server"]["host"]))
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--allow-anonymous", action="store_true")
    p.add_argument("--max-queue", type=int, default=RUNTIME_CONFIG["server"]["max_queue"])
    p.add_argument("--max-new", type=int)
    p.add_argument("--show-reasoning", action=argparse.BooleanOptionalAction, default=sys.stderr.isatty())
    p.add_argument("--effort", default=None, choices=["none", "low", "high", "xhigh"])
    p.add_argument(
        "--backend",
        choices=[RUNTIME_CONFIG["model"]["backend"]],
        default=RUNTIME_CONFIG["model"]["backend"],
    )
    p.add_argument("--parallel", type=int, choices=range(1, 17))
    p.add_argument("--context", type=int, default=None, help="override config/context.txt (0 = 1M)")
    p.add_argument("--context-file", type=Path, default=CONTEXT_CONFIG_FILE)
    p.add_argument("--idle-seconds", type=int, default=RUNTIME_CONFIG["server"]["idle_seconds"])
    p.add_argument("--df2-screen-vocab", type=int, default=None, help="explicit DFlash2 screen vocabulary override for A/B experiments (0 = full vocabulary)")
    p.add_argument("--lazy", action="store_true")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.command in ("check", "start"):
        setup_production()
    if args.command == "ask":
        if bool(args.file) == bool(args.prompt):
            p.error("ask expects one prompt or --file")
        ask(args)
    elif args.command == "start":
        start(args)
    elif args.command == "stop":
        stop()
    elif args.command == "status":
        admin = json.loads(STATE.read_bytes()).get("admin") if STATE.is_file() else None
        show(get("/health", admin) if admin else get(), details=True)
    else:
        check(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
