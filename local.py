"""Manage the local worker and the optional subnet-scoped LAN listener."""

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

from qwen_local import lan
from qwen_local.lowbit_engine import (
    PACKAGE_PLE,
    QUANTIZATION,
    available,
    executable,
    model_path,
    production_files,
    setup_production,
    verify_package,
)
from setup_tools.fetch import ROOT as MODEL_DIR

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
ENDPOINT = "http://127.0.0.1:8051"
STATE = lan.PRIVATE / "service.json"
LOG = RUNTIME / "server.log"
PYTHON = ROOT / "python/python.exe"
if not PYTHON.is_file():
    PYTHON = ROOT / ".venv/Scripts/python.exe"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(route="/health", admin=None, *, timeout=3):
    headers = {}
    if admin:
        headers["X-Local-Admin"] = admin
    if key := os.getenv("QWEN_LOCAL_KEY"):
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(ENDPOINT + route, data=b"" if admin else None, headers=headers)
    try:
        with HTTP.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Local endpoint returned HTTP {e.code}. Verify the port and QWEN_LOCAL_KEY."
        ) from None
    except (urllib.error.URLError, TimeoutError):
        return None


def show(status, *, details=False):
    if not status:
        print("Stopped")
        return
    if status.get("version") != "qwen4-local/1":
        raise RuntimeError("Port 8051 belongs to a different application")
    print(
        f"{ENDPOINT}/v1  {status['model']}  {status['quantization']}  {status['state']}  PID {status['pid']}"
    )
    info = status.get("lan") or {}
    if info.get("url"):
        print(f"LAN   {info['url']}   {info['subnet']}")
    elif info.get("error"):
        print("LAN endpoint offline; run Enable-LAN.cmd to check network adapters.")
    if details:
        print(json.dumps(status, indent=2, ensure_ascii=False))


def management_state(status):
    if not STATE.is_file() or status.get("version") != "qwen4-local/1":
        raise RuntimeError("The listener was not started by local.py")
    state = json.loads(STATE.read_bytes())
    if state.get("pid") != status["pid"]:
        raise RuntimeError("A different worker owns this port")
    return state


def start(args):
    current = get()
    if current is not None:
        if current.get("version") != "qwen4-local/1" or current.get("quantization") != QUANTIZATION:
            raise RuntimeError("A different service build is running. Stop it before changing editions.")
        if current.get("ple") != PACKAGE_PLE or current["backend"] != args.backend:
            raise RuntimeError("Another model is loaded. Stop it before changing the backend.")
        if getattr(args, "parallel", None) and current.get("parallel") != args.parallel:
            raise RuntimeError("Stop the service before changing parallelism")
        if args.context and current.get("minimum_context") != args.context:
            raise RuntimeError("Different capacity already configured. Stop the worker before changing it.")
        if not args.lazy and (not current.get("loaded") or current["state"] == "warming"):
            if current["state"] in ("idle", "failed"):
                if not get("/warm", management_state(current)["admin"], timeout=300):
                    raise RuntimeError("Warm-up timed out. Check local.py status.")
            until = time.monotonic() + 300
            while time.monotonic() < until:
                current = get()
                if current and current.get("loaded") and current["state"] != "warming":
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("Worker did not become ready")
        show(current)
        return
    if not available(args.backend, "df2"):
        raise RuntimeError("Model or native runtime missing. Run local.py check.")
    RUNTIME.mkdir(exist_ok=True)
    STATE.parent.mkdir(exist_ok=True, parents=True)
    admin = secrets.token_urlsafe(32)
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    cmd = [
        PYTHON,
        "-B",
        "-E",
        "-s",
        "-X",
        "utf8",
        "-u",
        ROOT / "serve.py",
        "--backend",
        args.backend,
        "--context",
        str(args.context),
        "--parallel",
        str(getattr(args, "parallel", None) or 1),
        "--idle-seconds",
        str(args.idle_seconds),
    ]
    if not args.lazy:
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
            env=dict(os.environ, QWEN_LOCAL_ADMIN=admin),
            creationflags=flags,
        )
    import psutil

    info = dict(admin=admin, launcher=proc.pid)
    until = time.monotonic() + 300
    while time.monotonic() < until and proc.poll() is None:
        time.sleep(0.4)
        # The socket can be bound while Windows is still resolving the pinned LAN.
        data = get(timeout=35)
        if data and data.get("version") == "qwen4-local/1":
            if "pid" not in info:
                if data["pid"] != proc.pid and psutil.Process(data["pid"]).ppid() != proc.pid:
                    raise RuntimeError("Another instance acquired port 8051")
                info["pid"] = data["pid"]
                tmp = STATE.with_suffix(f".{proc.pid}.tmp")
                tmp.write_text(json.dumps(info), encoding="utf8")
                tmp.replace(STATE)
            if args.lazy or (data["loaded"] and data["state"] != "warming"):
                show(data)
                return
    if proc.poll() is not None:
        if STATE.exists() and json.loads(STATE.read_bytes()).get("launcher") == proc.pid:
            STATE.unlink(missing_ok=True)
        raise RuntimeError(f"Startup failed ({proc.returncode}). See {LOG}")
    raise RuntimeError(f"Worker is still starting. Check {LOG} and local.py status.")


def stop():
    s = get()
    if s is None:
        show(s)
        return
    state = management_state(s)
    import psutil

    server = psutil.Process(s["pid"])
    if s["state"] == "generating":
        raise RuntimeError("Generation in progress. Try again after it completes.")
    get("/shutdown", state["admin"])
    server.wait(timeout=40)
    if get() is not None:
        raise RuntimeError("Endpoint still reachable")
    STATE.unlink(missing_ok=True)
    show(None)


def check(args):
    from qwen_local.chat import TextTokenizer, chat_ids
    from setup_tools.gguf_info import GGUF

    print(sys.version, executable())
    if not available(args.backend, "df2"):
        raise RuntimeError("Missing native runtime or draft files")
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
    second = GGUF(model_path("q4-ple"))
    ple = second.tensors["per_layer_token_embd.weight"]
    if (
        len(weights.tensors) != 911
        or len(second.tensors) != 1
        or ple.type != 20
        or ple.shape != (128, 160003584)
    ):
        raise RuntimeError("Unexpected n-gram table")
    t = TextTokenizer()
    if chat_ids(t, [dict(role="user", content="hello")], "high")[-1] != 248068:
        raise RuntimeError("Unexpected thinking template")
    print("912 published tensors, 40 layers, 256 experts each, IQ4_NL PLE, high template OK")
    print("Tokenizer:", MODEL_DIR)


def ask(args):
    """Send a single prompt to the resident worker, streaming the public answer."""
    current = get()
    if not current:
        args.lazy = False
        start(args)
    elif current.get("quantization") != QUANTIZATION or current.get("ple") != PACKAGE_PLE:
        raise RuntimeError("The active listener is not the configured edition.")
    prompt = args.file.read_text(encoding="utf-8-sig") if args.file else args.prompt
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("QWEN_LOCAL_KEY"):
        headers["Authorization"] = "Bearer " + key
    body = dict(
        messages=[dict(role="user", content=prompt)],
        stream=True,
        reasoning_effort=args.effort,
        stream_options=dict(include_usage=True),
    )
    if getattr(args, "seed", None) is not None:
        body["seed"] = args.seed
    if getattr(args, "greedy", False):
        body["temperature"] = 0
    if args.max_new is not None:
        body["max_completion_tokens"] = args.max_new
    req = urllib.request.Request(
        ENDPOINT + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers=headers
    )
    thinking = False
    try:
        with HTTP.open(req, timeout=180) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    print()
                    return
                frame = json.loads(line[6:])
                if "error" in frame:
                    raise RuntimeError(frame["error"]["message"])
                if frame.get("choices"):
                    first = frame["choices"][0]
                    thought = first["delta"].get("reasoning_content")
                    if thought and getattr(args, "show_reasoning", False):
                        print(thought, end="", file=sys.stderr, flush=True)
                        thinking = True
                    elif thinking:
                        print(file=sys.stderr, flush=True)
                        thinking = False
                    print(first["delta"].get("content") or "", end="", flush=True)
                    if first.get("finish_reason") in ("length", "limit"):
                        print("Generation budget reached. Increase --max-new.", file=sys.stderr)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: " + json.load(e)["error"]["message"]) from None
    raise RuntimeError("The local stream ended before completion")


def chat_turn(args, prompt, session, prior):
    body = dict(
        input=prompt,
        prompt_cache_key=session,
        reasoning=dict(effort=args.effort),
        stream=True,
    )
    if prior:
        body["previous_response_id"] = prior
    if args.max_new is not None:
        body["max_output_tokens"] = args.max_new
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("QWEN_LOCAL_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        ENDPOINT + "/v1/responses", data=json.dumps(body, ensure_ascii=False).encode(), headers=headers
    )
    waiting = sys.stderr.isatty()
    printed = False

    def progress(message):
        if waiting:
            print(f"\r{message:<58}", end="\r", file=sys.stderr, flush=True)

    progress("Processing...")
    try:
        with HTTP.open(request, timeout=3600) as response:
            for line in response:
                if line.startswith(b":") and waiting and not printed:
                    active = (get(timeout=1) or {}).get("inference", {}).get("active", [])
                    info = active[0] if len(active) == 1 else {}
                    if info.get("phase") == "prefill":
                        progress(f"Prefilling context {info['prefilled']:,} / {info['input_tokens']:,}")
                    elif info.get("phase") == "thinking":
                        progress(f"Thinking  {info['generated']:,} tokens")
                if not line.startswith(b"data: "):
                    continue
                frame = json.loads(line[6:])
                if "error" in frame:
                    raise RuntimeError(frame["error"]["message"])
                event = frame["type"]
                if event == "response.reasoning_text.delta" and getattr(args, "show_reasoning", False):
                    if not printed:
                        progress("")
                        printed = True
                    print(frame["delta"], end="", file=sys.stderr, flush=True)
                if event == "response.reasoning_text.done" and getattr(args, "show_reasoning", False):
                    print(file=sys.stderr, flush=True)
                if event == "response.failed":
                    raise RuntimeError(frame["response"]["error"]["message"])
                if frame.get("response", {}).get("status") == "cancelled":
                    print("Request cancelled.", file=sys.stderr)
                    return prior
                if event == "response.output_text.delta":
                    if not printed:
                        progress("")
                        printed = True
                    print(frame["delta"], end="", flush=True)
                elif event in ("response.completed", "response.incomplete"):
                    if not printed:
                        progress("")
                    print()
                    if event == "response.incomplete":
                        print("Reached turn output limit; keeping previous completed turn.", file=sys.stderr)
                        return prior
                    return frame["response"]["id"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print("Session expired. Please start a new prompt.", file=sys.stderr)
            return None
        raise RuntimeError(f"HTTP {exc.code}  " + json.load(exc)["error"]["message"]) from None
    finally:
        if not printed:
            progress("")
    raise RuntimeError("Connection interrupted before turn completed.")


def chat(args):
    args.lazy = False
    print("Starting Qwen4; verifying model files on first run...", flush=True)
    start(args)
    print(f"Effort {args.effort}   /new reset   /file path   /quit exit chat   /stop stop server")
    session, prior = secrets.token_hex(16), None
    while True:
        try:
            prompt = input("\nYou > ").strip()
        except EOFError:
            return
        if not prompt:
            continue
        if prompt == "/quit":
            print("Server remains running in background. Run Qwen4.cmd stop to shut down.")
            return
        if prompt == "/stop":
            stop()
            return
        if prompt == "/new":
            session, prior = secrets.token_hex(16), None
            print("Started a new conversation.")
            continue
        try:
            if prompt.startswith("/file "):
                prompt = Path(prompt[6:].strip().strip('"')).read_text(encoding="utf-8-sig")
            prior = chat_turn(args, prompt, session, prior)
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except (OSError, RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)


def manage_lan(args):
    action = args.prompt or "status"
    if action not in ("on", "off", "status", "rotate"):
        raise ValueError("Qwen4.cmd lan on | off | status | rotate")
    current = get()
    old = lan.read_config()
    if action == "status":
        info = (current or {}).get("lan", {})
        print("LAN URL", info.get("url") or "not listening")
        if old:
            print("Allowed subnet", old["network"])
            print("Model ID  Qwen4-35B-A3B")
            print("Firewall", lan.firewall(old))
            print("API key file", lan.KEY)
            if old.get("transport") != "http":
                print("HTTPS client trust cert", lan.CERT)
            else:
                print("HTTP plaintext, trusted LAN only")
        return
    if current:
        state = management_state(current)
        if current["state"] in ("generating", "loading", "saving", "restoring"):
            raise RuntimeError("Model is busy; wait for current request before changing LAN settings.")
    if action == "off":
        if old:
            lan.write_private(lan.CONFIG, json.dumps(dict(old, disabled=True)))
        if current:
            info = get("/lan/reload", state["admin"], timeout=45)
            if info is None or info.get("url"):
                raise RuntimeError("Check service status.")
        print("LAN listener stopped.")
        if old:
            print("Firewall", lan.firewall(old, "Remove"))
            lan.CONFIG.unlink(missing_ok=True)
        return
    if action == "rotate":
        if not old or old.get("disabled"):
            raise RuntimeError("Run Qwen4.cmd lan on first.")
        lan.rotate_key()
        nic = old
    else:
        nic = lan.enable(address=args.address, transport=args.transport)
    if current:
        info = get("/lan/reload", state["admin"], timeout=45)
    else:
        setup_production()
        start(args)
        info = (get() or {}).get("lan")
    if not info or not info.get("url"):
        raise RuntimeError("Failed to start LAN listener; check runtime/server.log")
    print("LAN URL", info["url"])
    print("Allowed subnet", info["subnet"])
    print("Model ID  Qwen4-35B-A3B")
    print("API key file", lan.KEY)
    if nic.get("transport") != "http":
        print("HTTPS client trust cert", lan.CERT)
    result = lan.firewall(nic, "Allow")
    if result != "allowed":
        raise RuntimeError("Check Windows inbound firewall rules.")
    print("Windows Firewall rule allowed.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["start", "stop", "status", "check", "ask", "chat", "lan"])
    p.add_argument("prompt", nargs="?")
    p.add_argument("--file", type=Path)
    p.add_argument("--address", help="Physical LAN IPv4 address for lan on")
    p.add_argument("--transport", choices=("http", "https"), help="Transport for the selected LAN only")
    p.add_argument("--max-new", type=int)
    p.add_argument("--show-reasoning", action=argparse.BooleanOptionalAction, default=sys.stderr.isatty())
    p.add_argument("--effort", default="xhigh", choices=["none", "low", "high", "xhigh"])
    p.add_argument("--backend", choices=["q4"], default="q4")
    p.add_argument("--parallel", type=int, choices=range(1, 17))
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--idle-seconds", type=int, default=0)
    p.add_argument("--lazy", action="store_true")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.command in ("check", "ask", "start", "chat"):
        setup_production()
    if args.command == "lan":
        manage_lan(args)
    elif args.command == "ask":
        if bool(args.file) == bool(args.prompt):
            p.error("ask expects one prompt or --file")
        ask(args)
    elif args.command == "chat":
        chat(args)
    elif args.command == "start":
        start(args)
    elif args.command == "stop":
        stop()
    elif args.command == "status":
        show(get(), details=True)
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
