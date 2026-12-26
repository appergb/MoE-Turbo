from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import re
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse

from serving.resources.store import Missing
from serving.transport.http import Denied, Large, body, read

from .interactions import now


def lifetime(data, default=3600):
    if data.get("expireTime"):
        raw = data["expireTime"]
        if not isinstance(raw, str):
            raise TypeError("expireTime must be an ISO-8601 timestamp")
        end = dt.datetime.fromisoformat(raw)
        if end.tzinfo is None:
            raise ValueError("expireTime must include a timezone offset")
        end = end.astimezone(dt.UTC)
        seconds = (end - dt.datetime.now(dt.UTC)).total_seconds()
    else:
        literal = data.get("ttl") or str(default) + "s"
        if not isinstance(literal, str) or not literal.endswith("s"):
            raise ValueError("TTL must be a duration in seconds")
        seconds = float(literal[:-1])
        end = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=seconds)
    if not 0 < seconds <= 7 * 86400:
        raise ValueError("Invalid resource lifetime")
    return seconds, end.isoformat().replace("+00:00", "Z")


def mount(endpoint, content, interactions):
    app = endpoint.app
    resources = content.resources
    detail = {
        "name": "models/" + content.model.id,
        "displayName": "Qwen4 35B A3B · Heretic-v3",
        "version": "3",
        "inputTokenLimit": content.model.capacity,
        "outputTokenLimit": content.model.capacity - 1,
        "supportedGenerationMethods": [
            "generateContent",
            "streamGenerateContent",
            "countTokens",
            "createCachedContent",
        ],
        "thinking": True,
    }

    def account(req, v):
        if v not in ("v1", "v1beta"):
            raise Missing()
        return endpoint.context(req).account

    @app.get("/{v}/models")
    async def models(request: Request, v: str):
        account(request, v)
        return {"models": [detail]}

    @app.get("/{v}/models/{name}")
    async def model(request: Request, v: str, name: str):
        account(request, v)
        content.check_model(name)
        return detail

    @app.post("/{v}/models/{name}:{method}")
    async def generate(request: Request, v: str, name: str, method: str, alt: str = "json"):
        account(request, v)
        if method not in ("generateContent", "streamGenerateContent", "countTokens"):
            raise Missing()
        return await endpoint.execute(
            request,
            lambda ctx, data: content.create(
                ctx,
                name,
                data,
                count=method == "countTokens",
                stream=method == "streamGenerateContent",
                alt=alt,
            ),
        )

    @app.post("/{v}/interactions")
    async def interact(request: Request, v: str):
        account(request, v)
        return await endpoint.execute(request, interactions.create, background=True)

    @app.get("/{v}/interactions/{identifier}")
    async def get_interaction(
        request: Request,
        v: str,
        identifier: str,
        include_input: bool = False,
        stream: bool = False,
        last_event_id: str | None = None,
    ):
        owner = account(request, v)
        if last_event_id is not None and not stream:
            raise ValueError("last_event_id can only be used when stream is true")
        if stream:
            cursor = last_event_id
            if cursor is None:
                cursor = request.headers.get("last-event-id")
            sub = interactions.subscribe(owner, identifier, last_event_id=cursor)
            return endpoint.replay(request, sub)
        state = resources.get(owner, "interactions", identifier)
        interaction = state["interaction"]
        if include_input and "input" in state:
            return {**interaction, "input": state["input"]}
        return interaction

    @app.post("/{v}/interactions/{identifier}/cancel")
    async def cancel(request: Request, v: str, identifier: str):
        record = resources.cancel(account(request, v), "interactions", identifier)
        return {**record["interaction"], "status": "cancelled"}

    @app.delete("/{v}/interactions/{identifier}")
    async def delete_interaction(request: Request, v: str, identifier: str):
        resources.remove(account(request, v), "interactions", identifier)
        return {}

    @app.post("/{v}/cachedContents")
    async def create_cache(request: Request, v: str):
        ctx = endpoint.context(request)
        owner = account(request, v)
        data = await body(request)
        content.check_model(data.get("model"))
        ttl, end = lifetime(data)
        key = "cachedContents/" + secrets.token_hex(12)
        prepared, _ = await asyncio.to_thread(content.prepare_input, ctx, data)
        count = await asyncio.to_thread(content.model.count, prepared.request, ctx.cancel)
        current = now()
        info = {
            "name": key,
            "model": detail["name"],
            "displayName": data.get("displayName", ""),
            "createTime": current,
            "updateTime": current,
            "expireTime": end,
            "usageMetadata": {"totalTokenCount": count},
        }
        resources.put(owner, "cachedContents", key, {"request": data, "info": info}, ttl=ttl)
        return info

    @app.patch("/{v}/cachedContents/{identifier}")
    async def patch_cache(request: Request, v: str, identifier: str):
        owner = account(request, v)
        data = await body(request)
        if set(data) - {"ttl", "expireTime"}:
            raise ValueError("Only the cache lifetime may be changed")
        ttl, end = lifetime(data)

        def update(entry):
            entry["info"].update(updateTime=now(), expireTime=end)
            return entry

        return resources.update(
            owner, "cachedContents", "cachedContents/" + identifier, update, ttl=ttl
        )["info"]

    @app.post("/upload/{v}/files")
    async def upload(request: Request, v: str):
        owner = account(request, v)
        data = (await body(request, optional=True)).get("file") or {}
        try:
            expected = int(request.headers.get("x-goog-upload-header-content-length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid upload content length") from exc
        mime = request.headers.get("x-goog-upload-header-content-type", "")
        if expected <= 0 or expected > 80 << 20:
            raise Large()
        if not mime.startswith(("image/", "video/")):
            raise ValueError("Unsupported file type")
        key = secrets.token_urlsafe(32)
        resources.put(
            "upload",
            "session",
            key,
            {"account": owner, "length": expected, "mime": mime, "data": "", "info": data},
            ttl=900,
        )
        url = str(request.url.replace(path=f"/upload/{v}/files/{key}", query=""))
        return JSONResponse(
            {}, headers={"X-Goog-Upload-URL": url, "X-Goog-Upload-Status": "active"}
        )

    @app.post("/upload/{v}/files/{key}")
    async def transfer(request: Request, v: str, key: str):
        if v not in ("v1", "v1beta"):
            raise Missing()
        has_creds = bool(
            request.headers.get("x-goog-api-key")
            or request.query_params.get("key")
            or request.headers.get("authorization")
        )
        supplied_account = endpoint.context(request).account if has_creds else None
        command = request.headers.get("x-goog-upload-command", "")
        try:
            offset = int(request.headers.get("x-goog-upload-offset", "0"))
        except ValueError as exc:
            raise ValueError("Invalid upload offset") from exc
        chunk = await read(request, 80 << 20)

        def append(session):
            if supplied_account is not None and supplied_account != session["account"]:
                raise Denied("Upload session belongs to another account")
            raw = base64.b64decode(session["data"])
            if offset != len(raw) or len(raw) + len(chunk) > session["length"]:
                raise ValueError("Unexpected upload offset or size")
            session["data"] = base64.b64encode(raw + chunk).decode("ascii")
            return session

        data = resources.update("upload", "session", key, append)
        if "finalize" not in command:
            return JSONResponse({}, headers={"X-Goog-Upload-Status": "active"})
        raw = base64.b64decode(data["data"])
        if len(raw) != data["length"]:
            raise ValueError("Incomplete media upload")
        requested_name = data["info"].get("name")
        if requested_name is not None:
            if (
                not isinstance(requested_name, str)
                or re.fullmatch(r"files/[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?", requested_name)
                is None
            ):
                raise ValueError(
                    "Invalid file resource name. Use files/<1-40 lowercase letters, digits or dashes>"
                )
            name = requested_name
        else:
            name = "files/" + secrets.token_hex(12)
        info = {
            "name": name,
            "uri": name,
            "mimeType": data["mime"],
            "sizeBytes": str(len(raw)),
            "displayName": data["info"].get("displayName") or data["info"].get("display_name") or "",
            "state": "ACTIVE",
            "createTime": now(),
            "updateTime": now(),
            "expirationTime": lifetime({}, 86400)[1],
            "sha256Hash": base64.b64encode(hashlib.sha256(raw).digest()).decode("ascii"),
        }
        resources.remove("upload", "session", key)
        resources.put(data["account"], "files", name, {"info": info, "data": data["data"]})
        return JSONResponse({"file": info}, headers={"X-Goog-Upload-Status": "final"})

    @app.get("/{v}/{kind}")
    async def listing(
        request: Request, v: str, kind: str, pageSize: int = 20, pageToken: str = "0"
    ):
        if kind not in ("files", "cachedContents"):
            raise Missing()
        owner = account(request, v)
        entries = resources.list(owner, kind)
        start = int(pageToken or "0")
        if start < 0 or not 1 <= pageSize <= 1000:
            raise ValueError("Bad page size or cursor")
        end = start + pageSize
        data = {kind: [e["info"] for e in entries[start:end]]}
        if end < len(entries):
            data["nextPageToken"] = str(end)
        return data

    @app.get("/{v}/{kind}/{identifier}")
    async def resource(request: Request, v: str, kind: str, identifier: str):
        if kind not in ("files", "cachedContents"):
            raise Missing()
        return resources.get(account(request, v), kind, kind + "/" + identifier)["info"]

    @app.delete("/{v}/{kind}/{identifier}")
    async def remove(request: Request, v: str, kind: str, identifier: str):
        if kind not in ("files", "cachedContents"):
            raise Missing()
        resources.remove(account(request, v), kind, kind + "/" + identifier)
        return {}

    return app
