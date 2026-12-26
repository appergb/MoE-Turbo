"""Single composition root: reuses Application, loopback listeners, SDK drivers, and JSONL."""

from __future__ import annotations

import asyncio
import json
import secrets
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from inference.placement.plan import Plan
from inference.placement.settings import checked, configure

from .adapters.anthropic_driver import AnthropicMessagesDriver
from .adapters.gemini_driver import GeminiGenerateContentDriver, GeminiInteractionsDriver
from .adapters.jsonl import ExclusiveJsonlReport
from .adapters.openai_driver import OpenAIChatDriver, OpenAIResponsesDriver
from .ports import AgentTurnDriver, LiveContext
from .service import AgentTurnsService, exit_code, summarize


def build_drivers() -> list[AgentTurnDriver]:
    return [
        OpenAIChatDriver(),
        OpenAIResponsesDriver(),
        AnthropicMessagesDriver(),
        GeminiGenerateContentDriver(),
        GeminiInteractionsDriver(),
    ]


def validate_name(name: str) -> None:
    if not name or not all(character.isalnum() or character in "_-" for character in name):
        raise ValueError("Invalid run name")


def resolve_plan(app: Any, plan_path: Path | None) -> Plan:
    if plan_path is None:
        return app.installed_plan({})
    path = plan_path if plan_path.is_absolute() else app.root / plan_path
    options = checked(json.loads(path.read_text("utf-8-sig")))
    context = options.get("context", 32768)
    concurrency = options.get("concurrency", 1)
    plan = app.recommended(context, concurrency, options.get("backend"))
    return configure(plan, options)


async def _serve_and_run(
    apps: dict[str, Any],
    local: Any,
    api_key: str,
    report: ExclusiveJsonlReport,
    timeout_s: float,
    idle_timeout_s: float,
) -> list[dict[str, Any]]:
    from windows.launch.serve import Address, listen

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    ready: asyncio.Future[dict[str, str]] = loop.create_future()
    task = asyncio.create_task(
        listen(
            apps,
            [Address(family, "127.0.0.1", 0) for family in apps],
            stop,
            ready=ready.set_result,
        )
    )
    try:
        finished, _ = await asyncio.wait([task, ready], return_when=asyncio.FIRST_COMPLETED)
        if task in finished:
            await task
        urls = await ready
        context = LiveContext(
            urls=urls,
            api_key=api_key,
            model=local.id,
            is_idle=lambda: local.pending == 0,
            timeout_s=timeout_s,
            idle_timeout_s=idle_timeout_s,
        )
        service = AgentTurnsService(context, build_drivers())
        return await asyncio.to_thread(service.run, report.record)
    finally:
        stop.set()
        await asyncio.gather(task, return_exceptions=True)


def run_live(
    app: Any,
    plan: Plan,
    label: str,
    *,
    timeout_s: float = 240.0,
    idle_timeout_s: float = 30.0,
) -> int:
    report_path = app.reports / f"{label}.jsonl"
    api_key = secrets.token_urlsafe(32)
    with (
        ExclusiveJsonlReport(report_path) as report,
        closing(app.executor(plan, label)) as engine,
    ):
        local, apps = app.bind(engine, {"acceptance": api_key}, plan=plan)
        try:
            rows = asyncio.run(
                _serve_and_run(apps, local, api_key, report, timeout_s, idle_timeout_s)
            )
        finally:
            local.media.close()
    summary = summarize(rows)
    print(
        json.dumps(
            {"name": label, "report": str(report_path), **summary},
            ensure_ascii=False,
        ),
        file=sys.stderr,
        flush=True,
    )
    return exit_code(rows)


def run_request(
    *,
    root: Path,
    executable: Path | None,
    plan: Path | None,
    name: str | None,
    timeout_s: float = 240.0,
    idle_timeout_s: float = 30.0,
) -> int:
    from windows.launch.composition import Application

    if timeout_s <= 0 or idle_timeout_s <= 0:
        raise ValueError("Timeouts must be positive")
    app = Application(root, executable)
    label = name or time.strftime("agent-turns-%Y%m%d-%H%M%S")
    validate_name(label)
    resolved = resolve_plan(app, plan)
    return run_live(
        app,
        resolved,
        label,
        timeout_s=timeout_s,
        idle_timeout_s=idle_timeout_s,
    )
