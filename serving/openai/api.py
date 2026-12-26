from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from contextlib import aclosing

from fastapi import Request, WebSocket, WebSocketDisconnect

from serving.resources.store import Missing
from serving.transport.http import body, bridge, error
from serving.transport.operation import Context

from .responses import items, page


def mount(endpoint, chat, responses):
    app = endpoint.app
    resources = responses.resources
    model = {"id": chat.model.id, "object": "model", "created": 0, "owned_by": "OS-Software"}

    @app.get("/v1/models")
    async def models(request: Request):
        endpoint.context(request)
        return {"object": "list", "data": [model]}

    @app.get("/v1/models/{name}")
    async def model_by_name(request: Request, name: str):
        endpoint.context(request)
        chat.check_model(name)
        return model

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        return await endpoint.execute(request, chat.create)

    @app.post("/v1/responses")
    async def create(request: Request):
        return await endpoint.execute(request, responses.create, background=True)

    @app.post("/v1/responses/input_tokens")
    async def count(request: Request):
        return await endpoint.execute(
            request, lambda ctx, req: responses.create(ctx, req, count=True)
        )

    @app.get("/v1/responses/{rid}")
    async def retrieve(
        request: Request,
        rid: str,
        stream: bool = False,
        starting_after: int | None = None,
        include_obfuscation: bool | None = None,
    ):
        ctx = endpoint.context(request)
        include = request.query_params.getlist("include[]") + request.query_params.getlist(
            "include"
        )
        if "message.output_text.logprobs" in include:
            raise ValueError("This execution backend does not expose sampled log probabilities")
        if starting_after is not None and not stream:
            raise ValueError("starting_after can only be used when stream is true")
        if not stream:
            return resources.get(ctx.account, "responses", rid)["response"]
        sub = responses.subscribe(ctx.account, rid, starting_after=starting_after)
        return endpoint.replay(request, sub)

    @app.get("/v1/responses/{rid}/input_items")
    async def inputs(
        request: Request,
        rid: str,
        limit: int = 20,
        order: str = "desc",
        after: str | None = None,
        before: str | None = None,
    ):
        ctx = endpoint.context(request)
        return page(
            resources.get(ctx.account, "responses", rid)["input"],
            limit=limit,
            order=order,
            after=after,
            before=before,
        )

    @app.post("/v1/responses/{rid}/cancel")
    async def cancel(request: Request, rid: str):
        ctx = endpoint.context(request)
        state = resources.cancel(ctx.account, "responses", rid)
        return {**state["response"], "status": "cancelled"}

    @app.delete("/v1/responses/{rid}")
    async def remove(request: Request, rid: str):
        ctx = endpoint.context(request)
        resources.remove(ctx.account, "responses", rid)
        return {"object": "response.deleted", "id": rid, "deleted": True}

    @app.post("/v1/conversations")
    async def conversation(request: Request):
        ctx = endpoint.context(request)
        return responses.conversation(ctx.account, await body(request))

    @app.get("/v1/conversations/{cid}")
    async def get_conversation(request: Request, cid: str):
        ctx = endpoint.context(request)
        current = resources.get(ctx.account, "conversations", cid)
        return {k: v for k, v in current.items() if k != "items"}

    @app.post("/v1/conversations/{cid}")
    async def update_conversation(request: Request, cid: str):
        ctx = endpoint.context(request)
        metadata = (await body(request))["metadata"]
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be an object")
        result = resources.update(
            ctx.account, "conversations", cid, lambda state: {**state, "metadata": metadata}
        )
        return {k: v for k, v in result.items() if k != "items"}

    @app.delete("/v1/conversations/{cid}")
    async def remove_conversation(request: Request, cid: str):
        ctx = endpoint.context(request)
        resources.remove(ctx.account, "conversations", cid)
        return {"object": "conversation.deleted", "id": cid, "deleted": True}

    @app.get("/v1/conversations/{cid}/items")
    async def list_items(
        request: Request,
        cid: str,
        limit: int = 20,
        order: str = "desc",
        after: str | None = None,
        before: str | None = None,
    ):
        ctx = endpoint.context(request)
        data = resources.get(ctx.account, "conversations", cid)["items"]
        return page(data, limit=limit, order=order, after=after, before=before)

    @app.post("/v1/conversations/{cid}/items")
    async def add_items(request: Request, cid: str):
        ctx = endpoint.context(request)
        raw = (await body(request)).get("items")
        if not isinstance(raw, list):
            raise TypeError("items must be an array")
        values = items(raw)
        responses.change_items(ctx.account, cid, added=values)
        return page(values, order="asc", limit=100)

    @app.get("/v1/conversations/{cid}/items/{iid}")
    async def get_item(request: Request, cid: str, iid: str):
        ctx = endpoint.context(request)
        for item in resources.get(ctx.account, "conversations", cid)["items"]:
            if item["id"] == iid:
                return item
        raise Missing()

    @app.delete("/v1/conversations/{cid}/items/{iid}")
    async def remove_item(request: Request, cid: str, iid: str):
        ctx = endpoint.context(request)
        state = responses.change_items(ctx.account, cid, delete=iid)
        return {k: v for k, v in state.items() if k != "items"}

    @app.websocket("/v1/responses")
    async def socket(ws: WebSocket):
        try:
            account = endpoint.context(ws).account
        except PermissionError:
            await ws.close(code=1008)
            return
        await ws.accept()
        history: OrderedDict[str, dict] = OrderedDict()
        active = None
        task = None
        busy = False
        terminal_types = frozenset(
            {"response.completed", "response.incomplete", "response.failed", "response.cancelled"}
        )

        async def report(exc):
            status, result = error("openai", exc)
            await ws.send_json({"type": "error", "status": status, **result})

        async def respond(ctx, value):
            nonlocal busy
            try:
                op = await asyncio.to_thread(
                    responses.create, ctx, {**value, "stream": True}, connection=history
                )
                async with aclosing(bridge(op, ctx)) as chunks:
                    async for event in chunks:
                        if event:
                            if event.get("type") in terminal_types:
                                busy = False
                            await ws.send_json(event)
            except (WebSocketDisconnect, asyncio.CancelledError):
                ctx.cancel.set()
            except (ValueError, RuntimeError, TypeError, LookupError) as exc:
                busy = False
                await report(exc)
            finally:
                busy = False

        try:
            while True:
                raw_text = await ws.receive_text()
                try:
                    value = json.loads(raw_text)
                except (json.JSONDecodeError, ValueError):
                    await report(ValueError("Invalid JSON message"))
                    continue
                if not isinstance(value, dict):
                    await report(ValueError("Expected a JSON object"))
                    continue
                cmd = value.pop("type", None)
                if cmd == "response.cancel":
                    if active and task and not task.done():
                        active.cancel.set()
                elif cmd != "response.create":
                    await report(ValueError("Expected response.create"))
                elif busy:
                    await report(ValueError("A response is already active on this connection"))
                else:
                    if task and not task.done():
                        await asyncio.gather(task, return_exceptions=True)
                    busy = True
                    active = Context(account)
                    task = asyncio.create_task(respond(active, value))
        except WebSocketDisconnect:
            pass
        finally:
            if active:
                active.cancel.set()
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return app
