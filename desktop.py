"""One-shot commands for the two Windows desktop shortcuts. No background supervisor."""

import ctypes
import datetime
import msvcrt
import sys
import time
from types import SimpleNamespace

import local
from qwen_local import lan


def report(message, error=False):
    with (local.RUNTIME / "desktop.log").open("a", encoding="utf8") as stream:
        print(
            datetime.datetime.now().isoformat(timespec="seconds"),
            sys.argv[1],
            message.replace("\n", " "),
            file=stream,
        )
    ctypes.windll.user32.MessageBoxTimeoutW(
        None, message, "Qwen4 Inference Service", 0x10 if error else 0x40, 0, 12000 if error else 3200
    )


def main(action):
    local.RUNTIME.mkdir(exist_ok=True)
    with (local.RUNTIME / "desktop.lock").open("a+b") as lock:
        lock.seek(0)
        # Serialize double-clicks, including an exit request during a cold load.
        until = time.monotonic() + 330
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() > until:
                    raise RuntimeError("Previous operation is still in progress.")
                time.sleep(0.3)
        if action == "start":
            local.setup_production()
            local.start(SimpleNamespace(backend="q4", context=0, parallel=1, idle_seconds=0, lazy=False))
            s = local.get()
            local.management_state(s)
            if not s.get("loaded"):
                raise RuntimeError("Model is not ready.")
            url = s["lan"]["url"]
            if lan.read_config() and not url and not lan.read_config().get("disabled"):
                raise RuntimeError("Localhost is up, but LAN is offline. Check network adapter and LAN config.")
            summary = (
                f"{s.get('model')} ({s.get('edition')} / {s.get('quantization')}, "
                f"effort={s.get('effort')}, context={s.get('max_context')})"
            )
            endpoints = f"Local: {local.ENDPOINT}/v1" + (f"\nLAN:   {url}" if url else "")
            report(f"Model loaded and service is running.\n{summary}\n{endpoints}")
        elif action == "stop":
            initial = local.get(timeout=8)
            if initial:
                local.management_state(initial)
                deadline = time.monotonic() + 3600
                while True:
                    now = local.get(timeout=8)
                    if not now:
                        break
                    if now["pid"] != initial["pid"]:
                        raise RuntimeError("Service state changed; retry operation.")
                    try:
                        local.stop()
                        break
                    except RuntimeError as exc:
                        if time.monotonic() > deadline or (
                            "in progress" not in str(exc) and "409" not in str(exc)
                        ):
                            raise
                        time.sleep(1)
            report("Service stopped and model unloaded.")
        else:
            raise ValueError("Invalid command")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:
        report(f"Operation failed: {exc}\nCheck runtime/server.log.", True)
        sys.exit(1)
