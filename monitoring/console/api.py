"""This listener has read capabilities only. It receives no management handles."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response


class Snapshot(Protocol):
    def snapshot(self) -> dict: ...


class PrivateNetwork:
    def __init__(self, app, networks):
        self.app = app
        self.allowed = tuple(ipaddress.ip_network(v, strict=False) for v in networks)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            try:
                remote = ipaddress.ip_address((scope.get("client") or ("",))[0])
            except ValueError:
                remote = None
            if remote is None or not any(remote in subnet for subnet in self.allowed):
                await Response(status_code=403)(scope, receive, send)
                return
            if scope["method"] not in ("GET", "HEAD"):
                await Response(status_code=405, headers={"Allow": "GET, HEAD"})(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)


def mount(model: str, plan: dict, metrics: Snapshot, sensors: Snapshot, charts: Path, *, networks):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.add_middleware(PrivateNetwork, networks=networks)
    root = Path(__file__).parent
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    }
    static = {
        "index.html": root / "index.html",
        "screen.css": root / "screen.css",
        "screen.js": root / "screen.js",
        "chart.js": charts,
    }

    @app.api_route("/status", methods=["GET", "HEAD"])
    async def status():
        return JSONResponse(
            {
                "model": model,
                "plan": plan,
                "traffic": metrics.snapshot(),
                "hardware": sensors.snapshot(),
            },
            headers={**headers, "Cache-Control": "no-store"},
        )

    def index():
        return FileResponse(static["index.html"], headers={**headers, "Cache-Control": "no-cache"})

    @app.api_route("/dashboard", methods=["GET", "HEAD"])
    async def dashboard():
        return index()

    @app.api_route("/", methods=["GET", "HEAD"])
    async def root():
        return index()

    @app.api_route("/{item}", methods=["GET", "HEAD"])
    async def document(request: Request, item: str):
        if item not in static:
            return Response(status_code=404)
        return FileResponse(static[item], headers={**headers, "Cache-Control": "no-cache"})

    return app
