"""Local-only protocol transport. Backpressure and disconnects reach the generating worker."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import secrets
from collections import deque
from contextlib import aclosing
from threading import Event

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from serving.generation.turn import Busy, Cancelled, CapacityError, InvalidAnswer
from serving.resources.store import Conflict, Missing
from serving.resources.streams import Subscription

from .operation import Context, Operation


class Denied(PermissionError):
    pass


class Large(ValueError):
    pass


class Accounts:
    def __init__(self, keys: dict[str, str]):
        if (
            not keys
            or len(set(keys.values())) != len(keys)
            or any(not k or not v for k, v in keys.items())
        ):
            raise ValueError("Supply distinct nonempty local API keys")
        self._keys = {name: key.encode() for name, key in keys.items()}

    def require(self, conn, family: str):
        header = conn.headers.get("authorization", "")
        kind, _, bearer = header.partition(" ")
        supplied = bearer if kind.lower() == "bearer" else ""
        if family == "anthropic":
            supplied = conn.headers.get("x-api-key") or supplied
        elif family == "gemini":
            supplied = (
                conn.headers.get("x-goog-api-key") or conn.query_params.get("key") or supplied
            )
        for name, key in self._keys.items():
            if supplied and secrets.compare_digest(supplied.encode(), key):
                return name
        raise Denied("A valid local API key is required")


def error(family, exc):
    if isinstance(exc, Denied):
        code, kind, msg = 401, "authentication_error", "Invalid local API key"
    elif isinstance(exc, Missing) or isinstance(exc, HTTPException) and exc.status_code == 404:
        code, kind, msg = 404, "not_found_error", "Resource not found"
    elif isinstance(exc, HTTPException):
        code, kind, msg = exc.status_code, "invalid_request_error", "Unsupported method or path"
    elif isinstance(exc, Conflict):
        code, kind, msg = 409, "invalid_request_error", str(exc)
    elif isinstance(exc, Large):
        code, kind, msg = 413, "request_too_large", "Request too large"
    elif isinstance(exc, Busy):
        code, kind, msg = 429, "rate_limit_error", "Execution queue or resource pool is full"
    elif isinstance(exc, CapacityError):
        code, kind, msg = 400, "invalid_request_error", str(exc)
    elif isinstance(
        exc, (KeyError, TypeError, AttributeError, ValidationError, RequestValidationError)
    ):
        code, kind, msg = 400, "invalid_request_error", "Malformed request"
    elif isinstance(exc, ValueError):
        code, kind, msg = 400, "invalid_request_error", str(exc)[:320]
    elif isinstance(exc, (Cancelled, ClientDisconnect)):
        code, kind, msg = 499, "cancelled", "Generation cancelled"
    elif isinstance(exc, InvalidAnswer):
        code, kind, msg = 502, "api_error", str(exc)
    else:
        logging.getLogger("moe-turbo").error("Provider operation failed (%s)", type(exc).__name__)
        code, kind, msg = 500, "api_error", "Local execution failed"
    if family == "gemini":
        status = {
            400: "INVALID_ARGUMENT",
            401: "UNAUTHENTICATED",
            404: "NOT_FOUND",
            409: "ABORTED",
            413: "RESOURCE_EXHAUSTED",
            429: "RESOURCE_EXHAUSTED",
            499: "CANCELLED",
        }.get(code, "INTERNAL")
        return code, {"error": {"code": code, "status": status, "message": msg}}
    detail = {"type": kind, "message": msg}
    if family == "anthropic":
        return code, {"type": "error", "error": detail}
    return code, {
        "error": {
            **detail,
            "param": None,
            "code": "context_length_exceeded" if isinstance(exc, CapacityError) else None,
        }
    }


def stream_error(family, framing, exc, *, seq: int = 0):
    _, result = error(family, exc)
    if framing == "events" and family == "openai":
        return {**result["error"], "type": "error", "sequence_number": seq}
    if framing == "events" and family == "gemini":
        err = result["error"]
        return {
            "event_type": "error",
            "event_id": str(seq),
            "error": {"code": str(err["status"]), "message": err["message"]},
        }
    return result


def _unique(keys):
    data = {}
    for k, v in keys:
        if k in data:
            raise ValueError("Duplicate JSON field")
        data[k] = v
    return data


def _nonfinite(value):
    raise ValueError("JSON numbers must be finite")


async def read(request: Request, limit: int = 128 << 20) -> bytes:
    header = request.headers.get("content-length")
    if header is not None:
        try:
            length = int(header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length")
        if length > limit:
            raise Large()
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise Large()
        data.extend(chunk)
    return bytes(data)


async def body(request, *, optional: bool = False):
    raw = await read(request)
    if optional and not raw.strip():
        return {}
    try:
        data = json.loads(raw, object_pairs_hook=_unique, parse_constant=_nonfinite)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid JSON body") from exc
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    return data


def _bytes(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def frame(payload, framing):
    label = payload.get("event_type") or payload.get("type")
    head = b""
    if framing == "events":
        eid = payload.get("event_id")
        if isinstance(eid, str) and eid and "\n" not in eid and "\r" not in eid:
            head += b"id: " + eid.encode() + b"\n"
        if label:
            head += b"event: " + str(label).encode() + b"\n"
    return head + b"data: " + _bytes(payload) + b"\n\n"


def _discard_task_error(task):
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logging.getLogger("moe-turbo").error(
                "Worker cleanup failed (%s)", type(exc).__name__
            )


async def bridge(op: Operation, ctx: Context, disconnect=None, *, cancel_on_close: bool = True):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(maxsize=16)
    abandoned = Event()
    sentinel = object()

    def send(value):
        if abandoned.is_set():
            return False
        future = asyncio.run_coroutine_threadsafe(queue.put(value), loop)
        while not abandoned.is_set():
            try:
                future.result(0.25)
                return True
            except concurrent.futures.TimeoutError:
                continue
            except concurrent.futures.CancelledError:
                return False
        future.cancel()
        return False

    def run():
        gen = op.packets()
        try:
            for piece in gen:
                if not send(piece):
                    break
        except Exception as exc:  # noqa: BLE001 - normalize ASGI failures without exposing model input
            send(exc)
        finally:
            try:
                gen.close()
            finally:
                send(sentinel)

    task = loop.run_in_executor(None, run)
    task.add_done_callback(_discard_task_error)
    completed = False
    heartbeat = loop.time()
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.2)
            except TimeoutError:
                if disconnect is not None and await disconnect():
                    raise ClientDisconnect()
                if op.stream and loop.time() - heartbeat >= 10:
                    heartbeat = loop.time()
                    yield None
                continue
            if item is sentinel:
                completed = True
                break
            if isinstance(item, Exception):
                raise item
            heartbeat = loop.time()
            yield item
    finally:
        if not completed and cancel_on_close:
            ctx.cancel.set()
        abandoned.set()
        if task.done():
            task.result()


def _next_seq(event, current: int) -> int:
    if isinstance(event, dict):
        if isinstance(event.get("sequence_number"), int):
            return event["sequence_number"] + 1
        eid = event.get("event_id")
        if isinstance(eid, str) and eid.isdigit():
            return int(eid) + 1
    return current


class Endpoint:
    def __init__(self, family, accounts):
        self.family = family
        self.accounts = accounts
        self.app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        self._background = set()
        for cls in (
            HTTPException,
            RequestValidationError,
            ClientDisconnect,
            Denied,
            Missing,
            Busy,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            InvalidAnswer,
            Cancelled,
            Exception,
        ):
            self.app.add_exception_handler(cls, self.failure)

    def context(self, conn):
        account = self.accounts.require(conn, self.family)
        if self.family == "anthropic" and not conn.headers.get("anthropic-version"):
            raise ValueError("anthropic-version is required")
        return Context(account)

    async def failure(self, request, exc):
        status, result = error(self.family, exc)
        return JSONResponse(result, status_code=status, headers={"Cache-Control": "no-store"})

    def _drain_background(self, events):
        async def drain():
            async with aclosing(events):
                try:
                    async for _ in events:
                        pass
                except Exception as exc:  # noqa: BLE001 - normalize ASGI failures without exposing model input
                    logging.getLogger("moe-turbo").error(
                        "Background request failed (%s)", type(exc).__name__
                    )

        task = asyncio.create_task(drain())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _spawn_background_stream(self, ctx, op):
        """Drive a background streaming operation in its own task, decoupled from HTTP cancellation."""
        events = bridge(op, ctx, disconnect=None, cancel_on_close=False)
        buffered: deque = deque()
        wake = asyncio.Event()
        max_buffered = 1024
        state = {"detached": False, "dropped": False, "done": False, "error": None}

        async def pump():
            async with aclosing(events):
                try:
                    async for item in events:
                        if state["detached"]:
                            continue
                        if len(buffered) >= max_buffered:
                            state["detached"] = True
                            state["dropped"] = True
                            buffered.clear()
                            wake.set()
                            continue
                        buffered.append(item)
                        wake.set()
                except Exception as exc:  # noqa: BLE001 - propagate or log safely
                    if state["detached"]:
                        logging.getLogger("moe-turbo").error(
                            "Background request failed (%s)", type(exc).__name__
                        )
                    else:
                        state["error"] = exc
                finally:
                    state["done"] = True
                    wake.set()

        task = asyncio.create_task(pump())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

        async def subscriber():
            try:
                while True:
                    if buffered:
                        yield buffered.popleft()
                        continue
                    if state["dropped"]:
                        return
                    if state["done"]:
                        if state["error"] is not None:
                            raise state["error"]
                        return
                    wake.clear()
                    await wake.wait()
            finally:
                state["detached"] = True
                buffered.clear()

        return subscriber()

    def replay(self, request: Request, subscription: Subscription) -> StreamingResponse:
        """Stream retained and live SSE frames from a Subscription without blocking the producer."""

        async def stream():
            loop = asyncio.get_running_loop()
            wake = asyncio.Event()
            heartbeat = loop.time()

            def notify():
                try:
                    loop.call_soon_threadsafe(wake.set)
                except RuntimeError:
                    pass

            subscription.listen(notify)
            try:
                while True:
                    wake.clear()
                    batch, finished = subscription.pull()
                    if batch:
                        heartbeat = loop.time()
                        for chunk in batch:
                            yield chunk
                        if finished:
                            return
                        continue
                    if finished:
                        return
                    try:
                        await asyncio.wait_for(wake.wait(), timeout=0.25)
                    except TimeoutError:
                        if await request.is_disconnected():
                            return
                        if loop.time() - heartbeat >= 10:
                            heartbeat = loop.time()
                            yield b": keep-alive\n\n"
            except (ClientDisconnect, GeneratorExit, asyncio.CancelledError):
                return
            finally:
                subscription.unlisten(notify)
                subscription.close()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def execute(self, request, make, *, background=False):
        ctx = self.context(request)
        data = await body(request)
        op = await asyncio.to_thread(make, ctx, data)
        is_bg = bool(background and data.get("background"))
        if is_bg and not op.stream:
            return await self.start_background(ctx, op)
        if not op.stream:
            result = None
            async with aclosing(bridge(op, ctx, request.is_disconnected)) as rows:
                async for row in rows:
                    result = row
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        if is_bg:
            events = self._spawn_background_stream(ctx, op)
        else:
            events = bridge(op, ctx, request.is_disconnected, cancel_on_close=True)
        try:
            first = await anext(events)
        except StopAsyncIteration:
            await events.aclose()
            raise InvalidAnswer("Empty stream from provider") from None
        except BaseException:
            await events.aclose()
            raise

        async def stream():
            array = op.framing == "array"
            emitted = False
            errored = False
            seq = 0
            async with aclosing(events):
                try:
                    if array:
                        yield b"["
                    event = first
                    while True:
                        if event is None:
                            if not array:
                                yield (
                                    frame({"type": "ping"}, "events")
                                    if self.family == "anthropic"
                                    else b": keep-alive\n\n"
                                )
                        elif array:
                            yield (b"," if emitted else b"") + _bytes(event)
                            emitted = True
                        else:
                            seq = _next_seq(event, seq)
                            yield frame(event, op.framing)
                        try:
                            event = await anext(events)
                        except StopAsyncIteration:
                            break
                except (ClientDisconnect, GeneratorExit, asyncio.CancelledError):
                    return
                except Exception as exc:  # noqa: BLE001 - normalize ASGI failures without exposing model input
                    errored = True
                    result = stream_error(self.family, op.framing, exc, seq=seq)
                    if array:
                        yield (b"," if emitted else b"") + _bytes(result)
                    else:
                        yield frame(result, op.framing)
                if array:
                    yield b"]"
                elif op.framing == "chat" and not errored:
                    yield b"data: [DONE]\n\n"

        return StreamingResponse(
            stream(),
            media_type="application/json" if op.framing == "array" else "text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def start_background(self, ctx, op):
        events = bridge(Operation(op.run, op.collect, True, op.framing), ctx, cancel_on_close=False)
        try:
            first = None
            while first is None:
                first = await anext(events)
        except BaseException:
            await events.aclose()
            raise
        self._drain_background(events)
        return JSONResponse(
            first.get("response") or first["interaction"], headers={"Cache-Control": "no-store"}
        )
