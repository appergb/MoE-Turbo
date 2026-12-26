"""A local mailbox for the Windows operator. Commands carry no paths, scripts or arguments."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ACTIONS = ("start", "status", "stop", "drain", "resume", "reload", "clear", "benchmark")


def _write(path: Path, value: dict):
    temp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def status(root):
    try:
        state = json.loads((root / ".runtime/operator/state.json").read_text(encoding="utf-8"))
        if time.time() - state["heartbeat"] < 12 and state["phase"] != "stopped":
            return state
    except (OSError, ValueError, KeyError):
        pass
    return {"phase": "stopped"}


def command(root: Path, action: str):
    if action not in ACTIONS:
        raise ValueError("Unknown maintenance action")
    state = status(root)
    if action == "status":
        return state
    if action == "start":
        if state["phase"] != "stopped":
            return state
        logs = root / ".work/logs"
        logs.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-u", "-m", "windows.launch", "serve"]
        if (root / ".runtime/plan.json").is_file():
            argv.extend(["--plan", ".runtime/plan.json"])
        with (logs / "provider.log").open("ab") as out:
            process = subprocess.Popen(
                argv,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        limit = time.monotonic() + 300
        while time.monotonic() < limit:
            state = status(root)
            # The setup CLI may re-exec into the project venv. In that case the
            # operator records the inner serve process PID, while this launcher
            # still owns the outer process. Readiness is therefore tied to the
            # live launch process and the operator's ready phase, not PID equality.
            poll = getattr(process, "poll", None)
            alive = poll is None or poll() is None
            if state["phase"] == "ready" and alive:
                return state
            if process.poll() is not None:
                raise RuntimeError("Service exited. See .work/logs/provider.log")
            time.sleep(0.2)
        raise TimeoutError("Service has not signalled readiness. Check its local log.")
    if state["phase"] == "stopped":
        if action == "stop":
            return state
        raise RuntimeError("Start the local service first")
    folder = root / ".runtime/operator" / state["session"]
    name = secrets.token_hex(12)
    job = folder / (name + ".job")
    receipt = folder / (name + ".reply")
    _write(job, {"action": action})
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if receipt.exists():
            result = json.loads(receipt.read_text("utf-8"))
            receipt.unlink(missing_ok=True)
            if result.get("error"):
                raise RuntimeError(result["error"])
            if action == "stop":
                while (
                    status(root).get("session") == state["session"] and time.monotonic() < deadline
                ):
                    time.sleep(0.1)
                return status(root)
            return result
        time.sleep(0.1)
    job.unlink(missing_ok=True)
    raise TimeoutError("Maintenance action timed out")


class Operator:
    def __init__(self, root, local, reload_worker, measure):
        self.root = root / ".runtime/operator"
        self.session = secrets.token_hex(16)
        self.folder = self.root / self.session
        self.folder.mkdir(parents=True)
        self.local = local
        self.restart = reload_worker
        self.measure = measure
        self.phase = "starting"
        self._recover_to = "ready"
        self.endpoints = {}

    def ready(self, addresses):
        self.endpoints = addresses
        self.phase = "ready"
        self.publish()

    def publish(self):
        snap = {
            "phase": self.phase,
            "heartbeat": time.time(),
            "pid": os.getpid(),
            "session": self.session,
            "active": self.local.pending,
            "endpoints": self.endpoints,
        }
        _write(self.root / "state.json", snap)
        return snap

    async def watch(self, stop):
        previous = 0
        work = None
        try:
            while not stop.is_set():
                if time.monotonic() - previous >= 2:
                    self.publish()
                    previous = time.monotonic()
                if work and work.done():
                    await work
                    work = None
                if self.phase != "starting" and work is None:
                    job = next(self.folder.glob("*.job"), None)
                    if job:
                        work = asyncio.create_task(self._apply(job, stop))
                await asyncio.sleep(0.2)
        finally:
            if work:
                await work
            self.local.drain(cancel=True)

    async def _apply(self, job, stop):
        reply = job.with_suffix(".reply")
        original = self.phase
        try:
            request = json.loads(job.read_text(encoding="utf-8"))
            action = request["action"]
            job.unlink(missing_ok=True)
            if action == "stop":
                self.phase = "stopping"
                self.local.drain(cancel=True)
                _write(reply, self.publish())
                stop.set()
                return
            if action == "resume":
                if original == "failed":
                    _write(reply, {"error": "Run reload or clear before resuming a failed engine"})
                    return
                self.local.resume()
                self.phase = "ready"
            elif action == "drain":
                self.local.drain()
                if original == "failed":
                    self._recover_to = "draining"
                else:
                    self.phase = "draining"
            elif action in ("clear", "reload", "benchmark"):
                if original != "failed":
                    self._recover_to = original
                self.local.drain()
                self.phase = action
                while self.local.pending:
                    if stop.is_set():
                        return
                    await asyncio.sleep(0.1)
                await asyncio.to_thread(self.local.media.close)
                await asyncio.to_thread(self.restart)
                result = await asyncio.to_thread(self.measure) if action == "benchmark" else None
                self.phase = self._recover_to
                if self.phase == "ready":
                    self.local.resume()
                if action == "benchmark":
                    _write(reply, {**self.publish(), "result": result})
                    return
            else:
                raise ValueError("Unsupported maintenance command")
            _write(reply, self.publish())
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            job.unlink(missing_ok=True)
            if self.phase in ("clear", "reload", "benchmark"):
                self.phase = "failed"
                self.publish()
            _write(reply, {"error": f"Maintenance failed ({type(exc).__name__})"})

    def stopped(self):
        self.phase = "stopped"
        self.publish()


@contextmanager
def service_lock(root: Path):
    import msvcrt

    with (root / ".runtime/service.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A local provider already owns this installation") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
