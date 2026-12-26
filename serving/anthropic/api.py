from __future__ import annotations

from fastapi import Request


def mount(endpoint, messages):
    app = endpoint.app
    model = {
        "type": "model",
        "id": messages.model.id,
        "display_name": "Qwen4 35B A3B · Heretic-v3",
        "lifecycle": "active",
        "created_at": "2026-12-25T00:00:00Z",
        "max_input_tokens": messages.model.capacity,
        "max_tokens": messages.model.capacity - 1,
    }

    @app.get("/v1/models")
    async def models(request: Request):
        endpoint.context(request)
        return {"data": [model], "has_more": False, "first_id": model["id"], "last_id": model["id"]}

    @app.get("/v1/models/{name}")
    async def detail(request: Request, name: str):
        endpoint.context(request)
        messages.check_model(name)
        return model

    @app.post("/v1/messages")
    async def create(request: Request):
        return await endpoint.execute(request, messages.create)

    @app.post("/v1/messages/count_tokens")
    async def count(request: Request):
        return await endpoint.execute(
            request, lambda ctx, data: messages.create(ctx, data, count=True)
        )

    return app
