from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import signal
import socket
from dataclasses import dataclass
from pathlib import Path

import uvicorn


def credentials(path: Path) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"owner": secrets.token_urlsafe(36)}, handle)
        print(f"Generated local credentials in {path}.", flush=True)
    data = json.loads(path.read_text("utf-8-sig"))
    if (
        not isinstance(data, dict)
        or not data
        or any(
            not isinstance(k, str) or not isinstance(v, str) or len(v) < 24 for k, v in data.items()
        )
    ):
        raise ValueError(
            "Use an account-to-key JSON mapping with unique keys of at least 24 characters"
        )
    return data


class Listener(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        yield


@dataclass(frozen=True)
class Address:
    family: str
    host: str
    port: int


async def listen(apps, addresses, stop=None, *, ready=None):
    servers = []
    tasks = []
    if stop is None:
        stop = asyncio.Event()
    with contextlib.ExitStack() as cleanup:
        for addr in addresses:
            sock = cleanup.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((addr.host, addr.port))
            sock.setblocking(False)
            config = uvicorn.Config(
                apps[addr.family],
                log_level="warning",
                access_log=False,
                proxy_headers=False,
                lifespan="off",
                server_header=False,
                timeout_graceful_shutdown=20,
            )
            servers.append((Listener(config), sock, addr.family))
        for srv, sock, _ in servers:
            tasks.append(asyncio.create_task(srv.serve(sockets=[sock])))
        try:
            while not all(srv.started for srv, _, _ in servers):
                for task in tasks:
                    if task.done():
                        await task
                        raise RuntimeError("A provider failed during startup")
                await asyncio.sleep(0.02)
            endpoints = {
                family: f"http://{sock.getsockname()[0]}:{sock.getsockname()[1]}"
                for _, sock, family in servers
            }
            if ready:
                ready(endpoints)
            else:
                print(json.dumps({"endpoints": endpoints}), flush=True)
            wait = asyncio.create_task(stop.wait())
            ended, _ = await asyncio.wait([*tasks, wait], return_when=asyncio.FIRST_COMPLETED)
            if wait not in ended:
                wait.cancel()
                raise RuntimeError("A provider stopped unexpectedly")
        finally:
            for srv, _, _ in servers:
                srv.should_exit = True
            await asyncio.gather(*tasks, return_exceptions=True)


async def until_signal(apps, addresses, operator):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    handlers = {}

    def interrupt(signum, frame):
        loop.call_soon_threadsafe(stop.set)

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, interrupt)
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(operator.watch(stop))
            try:
                await listen(apps, addresses, stop, ready=operator.ready)
            finally:
                stop.set()
    finally:
        operator.stopped()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
