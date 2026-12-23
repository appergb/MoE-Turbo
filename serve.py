"""Single-GPU multimodal service with local management and an authenticated subnet listener."""

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import select
import socket
import ssl
import subprocess
import threading
import time
import traceback
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from qwen_local import lan
from qwen_local.api_protocol import Chat, Responses, to_chat, video_request
from qwen_local.dispatch import Cancelled, Dispatch, EngineError
from qwen_local.inputs import CAPABILITIES, Inputs, Uploads, multipart
from qwen_local.lowbit_engine import (
    EDITION,
    MAX_CONTEXT,
    PACKAGE_PLE,
    QUANTIZATION,
    setup_production,
    verify_package,
)
from qwen_local.response_store import Record, ResponseStore
from qwen_local.session import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_OUTPUT_TOKENS,
    MODEL,
    BudgetError,
    LocalSession,
    ModelOutputError,
    json_text,
)

VERSION = "qwen4-local/1"
MAX_BODY = 32 << 20
KEEPALIVE = 8.0


class LanListener(ThreadingHTTPServer):
    """Accept a single RFC1918 address. Both listeners share a resident engine."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = False
    remote = True

    def __init__(self, owner, address, prefix, key, *, tls=None):
        if not key or len(key) < 32:
            raise ValueError("LAN access requires a key")
        self.network = lan.subnet(address, prefix)
        self.key = key
        self.revoked = threading.Event()
        self.gate = owner.gate
        self.warm_lock = owner.warm_lock
        self.dispatch = owner.dispatch
        self.shutdown_event = owner.shutdown_event
        self.worker = owner.worker
        self.saved = owner.saved
        self.uploads = owner.uploads
        self.tls = tls
        self.admin = None
        self.slots = threading.BoundedSemaphore(64)
        super().__init__((address, owner.server_port), Handler)
        self.allowed_hosts = {f"{address}:{self.server_port}"}
        self.url = ("https://" if tls else "http://") + address + f":{self.server_port}/v1"
        self.thread = threading.Thread(target=self.serve_forever, name="lan-api", daemon=True)

    def verify_request(self, request, client_address):
        return ipaddress.ip_address(client_address[0]) in self.network

    def process_request(self, request, client_address):
        # Bound pending LAN clients independently of the local control socket.
        while not self.slots.acquire(timeout=0.25):
            if self.revoked.is_set():
                self.shutdown_request(request)
                return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            if self.tls:
                request.settimeout(10)
                try:
                    request = self.tls.wrap_socket(request, server_side=True)
                except OSError:
                    request.close()
                    return
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def close_listener(self):
        self.revoked.set()
        self.shutdown()
        self.thread.join()
        self.server_close()


def load_api_key_digests(*, keys_env="", single_env="", keys_file=None):
    raw_keys = []
    for token in keys_env.replace(",", " ").split():
        if token.strip():
            raw_keys.append(token.strip())
    if single_env.strip():
        raw_keys.append(single_env.strip())
    if keys_file and keys_file.is_file():
        for line in keys_file.read_text(encoding="utf-8-sig").splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                raw_keys.append(clean)
    seen = set()
    digests = []
    for key in raw_keys:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        if digest not in seen:
            seen.add(digest)
            digests.append(digest)
    return digests


class Service(ThreadingHTTPServer):
    remote = False
    allow_reuse_address = False
    request_queue_size = 128
    daemon_threads = True

    def __init__(
        self,
        port,
        worker,
        *,
        idle=0,
        admin=None,
        host=None,
        api_key_digests=None,
        allow_anonymous=False,
        allowed_hosts=None,
        cors_origins="",
        max_queue=None,
    ):
        production = host is not None or api_key_digests is not None
        if production and not api_key_digests and not allow_anonymous:
            raise ValueError(
                "Production API requires at least one API key (set QWEN_API_KEYS, QWEN_API_KEY, "
                "or --api-keys-file), or pass --allow-anonymous for trusted internal networks."
            )
        bind_host = host or "127.0.0.1"
        if production:
            # A restart during TIME_WAIT must be able to rebind the production port.
            self.allow_reuse_address = True
            self.request_queue_size = 256
        super().__init__((bind_host, port), Handler)
        self.worker = worker
        self.lan = None
        self.lan_error = None
        self.idle = idle
        self.gate = threading.Lock()
        self.dispatch = Dispatch(self.gate, getattr(worker, "slots", 4))
        self.shutdown_event = threading.Event()
        self.saved = ResponseStore()
        self.uploads = Uploads()
        self.warm_lock = threading.Lock()
        self.next_recovery = 0
        self.recovery_attempts = 0
        self.recovered_successes = 0
        self.admin = admin
        self.production = production
        self.api_key_digests = list(api_key_digests or [])
        self.allow_anonymous = bool(allow_anonymous)
        self.key = None if production else os.getenv("QWEN_LOCAL_KEY")
        self.cors_origins = cors_origins if production else ""
        self.max_queue = max(1, max_queue) if max_queue else None
        self.queue_sem = (
            threading.BoundedSemaphore(self.dispatch.slots + self.max_queue) if self.max_queue else None
        )
        if production:
            self.allowed_hosts = set(allowed_hosts) if allowed_hosts else None
        else:
            self.allowed_hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}

    def configure_lan(self):
        if self.lan:
            self.lan.close_listener()
            self.lan = None
            self.uploads.prune(lan=True)
            self.saved.prune(revoke_lan=True)
            if hasattr(self.worker, "history"):
                self.worker.history.clear()
        self.lan_error = None
        try:
            options = lan.settings()
            if options:
                nic, key = options
                tls = None if nic.get("transport") == "http" else lan.tls_context(nic["address"])
                self.lan = LanListener(self, nic["address"], nic["prefix"], key, tls=tls)
                self.lan.thread.start()
                print("LAN listening", self.lan.url, self.lan.network, flush=True)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            self.lan_error = type(exc).__name__
            print("LAN unavailable", self.lan_error, flush=True)
        return self.lan_status()

    def lan_status(self):
        listener = self.lan
        return dict(
            url=listener.url if listener else None,
            subnet=str(listener.network) if listener else None,
            error=self.lan_error,
        )

    def service_actions(self):
        self.uploads.prune()
        self.saved.prune()
        # Reset the circuit only on sustained useful work, never on load
        # alone. A broken binary cannot enter a restart loop.
        if self.recovery_attempts:
            successes = self.worker.status().get("counters", {}).get("success", 0)
            if successes >= self.recovered_successes + 5:
                self.recovery_attempts = 0
                self.next_recovery = 0
        if (
            self.recovery_attempts < 2
            and getattr(self.worker, "generation", 0)
            and not self.shutdown_event.is_set()
            and time.monotonic() >= self.next_recovery
            and self.worker.status().get("state") == "failed"
            and self.dispatch.maintenance()
        ):
            self.next_recovery = time.monotonic() + 30
            self.recovery_attempts += 1
            self.recovered_successes = self.worker.status().get("counters", {}).get("success", 0)
            print("Recovering failed native worker", self.recovery_attempts, flush=True)

            def recover():
                try:
                    if not self.worker.status().get("loaded"):
                        self.worker.warm()
                except Exception:
                    traceback.print_exc()
                finally:
                    self.gate.release()

            threading.Thread(target=recover, daemon=True).start()
        if self.idle and time.monotonic() - self.worker.last_used > self.idle and self.dispatch.maintenance():
            try:
                if self.worker.proc and time.monotonic() - self.worker.last_used > self.idle:
                    self.worker.close()
                    self.saved.clear()
            finally:
                self.gate.release()

    def request_shutdown(self):
        self.shutdown_event.set()
        threading.Thread(target=self.shutdown, daemon=True).start()

    def server_close(self):
        super().server_close()
        if getattr(self, "lan", None):
            self.lan.close_listener()
        if not hasattr(self, "gate"):
            return
        with self.gate:
            self.worker.close()


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"
    server_version = VERSION
    sys_version = ""
    timeout = 90

    def log_message(self, format, *args):
        return

    def setup(self):
        if self.server.remote:
            self.timeout = 15
        super().setup()

    def _write_cors_headers(self):
        origins = getattr(self.server, "cors_origins", "")
        if not origins:
            return
        origin = self.headers.get("Origin")
        if origins == "*":
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin and origin in {item.strip() for item in origins.split(",") if item.strip()}:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, OpenAI-Beta, OpenAI-Organization, OpenAI-Project, "
            "X-Request-Id, X-Session-ID, X-Api-Key, Anthropic-Version, Anthropic-Beta, X-Goog-Api-Key",
        )
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Expose-Headers", "X-Request-Id, Retry-After")

    def do_OPTIONS(self):
        self.close_connection = True
        self.send_response(204)
        self._write_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def common(self):
        self.arrived = time.monotonic()
        self.job = None
        self.channel = self.record = None
        self.background = False
        self.next_check = 0
        self.streaming = False
        self.writer_lock = threading.Lock()
        self.disconnected = False
        self.close_connection = True
        self.route = self.path.partition("?")[0].rstrip("/")
        hosts = self.headers.get_all("Host", [])
        if self.server.allowed_hosts is None:
            if len(hosts) != 1:
                self.failure(403, "Invalid host or origin")
                return False
        elif len(hosts) != 1 or hosts[0].lower() not in self.server.allowed_hosts or "Origin" in self.headers:
            self.failure(403, "Invalid host or origin")
            return False
        public_probe = (
            getattr(self.server, "production", False)
            and self.command == "GET"
            and self.route in ("/health", "/v1/health", "/v1/ready")
        )
        if not public_probe:
            auth = self.headers.get_all("Authorization", [])
            if self.server.api_key_digests:
                ok = len(auth) == 1 and auth[0].startswith("Bearer ")
                if ok:
                    candidate = auth[0][7:].strip().encode("utf-8")
                    digest = hashlib.sha256(candidate).digest()
                    ok = any(hmac.compare_digest(digest, expected) for expected in self.server.api_key_digests)
                if not ok:
                    self.failure(401, "Invalid API key")
                    return False
            elif self.server.key and (
                len(auth) != 1
                or not hmac.compare_digest(auth[0].encode(), ("Bearer " + self.server.key).encode())
            ):
                self.failure(401, "Invalid API key")
                return False
        if self.server.remote:
            self.connection.settimeout(90)
        self.scope = ("lan", self.client_address[0]) if self.server.remote else ("local", "")
        if self.server.remote and self.route in ("/shutdown", "/warm", "/lan/reload"):
            self.failure(403, "Local management only")
            return False
        self.session = self.headers.get("X-Session-ID", "") or self.headers.get("Session_id", "")
        return True

    def response(self, code, body):
        buf = json_text(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._write_cors_headers()
        self.send_header("Content-Length", str(len(buf)))
        if code in (429, 503):
            self.send_header("Retry-After", "1")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(buf)

    def failure(self, code, message, *, param=None, error_code=None):
        body = {
            "error": {
                "message": message,
                "type": "invalid_request_error" if code < 500 else "server_error",
                "param": param,
                "code": error_code or str(code),
            }
        }
        if self.streaming and isinstance(self.channel, Responses):
            self.channel.event(
                "response.failed",
                response=dict(
                    self.channel.base, status="failed", error=dict(code="server_error", message=message)
                ),
            )
        elif self.streaming:
            self.sse(body, "error")
            self.sse("[DONE]")
        else:
            self.response(code, body)

    def do_GET(self):
        if not self.common():
            return
        if self.route.startswith("/v1/responses/"):
            self.resource("get")
        elif self.route == "/v1/capabilities":
            slots = self.server.dispatch.slots
            self.response(
                200,
                dict(
                    model=MODEL,
                    max_parallel_generations=slots,
                    edition=EDITION,
                    quantization=QUANTIZATION,
                    inference_request_slots=slots,
                    max_context=getattr(self.server.worker, "capacity", MAX_CONTEXT),
                    default_reasoning_effort=DEFAULT_EFFORT,
                    default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                    background=True,
                    **CAPABILITIES,
                ),
            )
        elif self.route == "/v1/ready":
            status = self.server.worker.status()
            ready = (
                status.get("loaded")
                and status.get("state") in ("ready", "generating")
                and not self.server.shutdown_event.is_set()
            )
            self.response(200 if ready else 503, dict(ready=bool(ready), state=status.get("state")))
        elif self.route.startswith("/v1/files/"):
            self.file_metadata()
        elif self.route in ("/health", "/v1/health"):
            status = self.server.worker.status()
            if self.server.remote:
                self.response(
                    200, {k: status[k] for k in ("model", "loaded", "state", "max_context") if k in status}
                )
            else:
                self.response(
                    200,
                    dict(
                        status,
                        version=VERSION,
                        pid=os.getpid(),
                        lan=self.server.lan_status(),
                        idle_seconds=self.server.idle,
                        inference=self.server.dispatch.status(),
                    ),
                )
        elif self.route in ("/v1/models", "/models"):
            self.response(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            id=MODEL,
                            object="model",
                            created=0,
                            owned_by="local",
                            context_window=getattr(self.server.worker, "capacity", MAX_CONTEXT),
                            edition=EDITION,
                            quantization=QUANTIZATION,
                            ple=PACKAGE_PLE,
                            default_reasoning_effort=DEFAULT_EFFORT,
                            default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                        )
                    ],
                ),
            )
        else:
            self.failure(404, "Unknown route")

    def file_metadata(self, delete=False):
        key = self.route.removeprefix("/v1/files/")
        try:
            info, _ = self.server.uploads.get(self.scope, key, delete=delete)
            self.response(200, dict(id=key, deleted=True, object="file") if delete else info)
        except LookupError as exc:
            self.failure(404, str(exc))

    def do_DELETE(self):
        if self.common():
            if self.route.startswith("/v1/responses/"):
                self.resource("delete")
            elif self.route.startswith("/v1/files/"):
                self.file_metadata(delete=True)
            else:
                self.failure(404, "Unknown route")

    def sse(self, data, event=None):
        if not self.streaming:
            self.send_response(200)
            # Native stdout is drained independently of this socket.
            self.connection.settimeout(10)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self._write_cors_headers()
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.streaming = True
            self.last_heartbeat = time.monotonic()
        if data is None:
            return
        line = data if isinstance(data, str) else json_text(data)
        header = "event: " + event + "\n" if event else ""
        with self.writer_lock:
            self.wfile.write((header + "data: " + line + "\n\n").encode())
            self.last_heartbeat = time.monotonic()

    def heartbeat(self):
        if self.job:
            self.job.check()
        if self.background:
            return
        if self.disconnected:
            raise BrokenPipeError
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 0.25
            if select.select([self.connection], [], [], 0)[0]:
                if isinstance(self.connection, ssl.SSLSocket):
                    # The request body is complete. Pipelining isn't supported.
                    raise BrokenPipeError
                if not self.connection.recv(1, socket.MSG_PEEK):
                    raise BrokenPipeError

    @contextmanager
    def keepalive(self):
        if not self.streaming:
            yield
            return
        done = threading.Event()

        def ping():
            while not done.wait(KEEPALIVE):
                with self.writer_lock:
                    if time.monotonic() - self.last_heartbeat >= KEEPALIVE:
                        try:
                            self.wfile.write(b": processing\n\n")
                            self.last_heartbeat = time.monotonic()
                        except OSError:
                            self.disconnected = True
                            return

        thread = threading.Thread(target=ping, name="stream-keepalive", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def do_POST(self):
        if not self.common():
            return
        if self.route in ("/shutdown", "/warm", "/lan/reload"):
            if not self.server.admin or not hmac.compare_digest(
                self.headers.get("X-Local-Admin", "").encode(), self.server.admin.encode()
            ):
                self.failure(403, "Management token required")
                return
            if not self.server.dispatch.maintenance():
                self.failure(409, "A request is in progress")
                return
            try:
                if self.route == "/lan/reload":
                    self.response(200, self.server.configure_lan())
                elif self.route == "/warm":
                    if self.server.shutdown_event.is_set():
                        self.failure(503, "Server is stopping")
                        return
                    worker = self.server.worker
                    if not worker.status().get("loaded"):
                        try:
                            worker.warm()
                        except Exception as exc:
                            print("warmup error", type(exc).__name__, flush=True)
                            self.failure(503, "Could not warm up the model")
                            return
                    worker.last_used = time.monotonic()
                    self.response(200, {"status": "ready"})
                else:
                    self.server.request_shutdown()
                    self.response(200, {"status": "stopping"})
            finally:
                self.server.gate.release()
            return
        if self.route.startswith("/v1/responses/") and self.route.endswith("/cancel"):
            self.resource("cancel")
            return
        responses = self.route in ("/responses", "/v1/responses", "/v1/responses/input_tokens")
        upload = self.route == "/v1/files"
        if not responses and not upload and self.route not in ("/chat/completions", "/v1/chat/completions"):
            self.failure(404, "Unknown route")
            return
        try:
            if len(self.headers.get_all("Content-Length", [])) != 1:
                raise ValueError("Expected one Content-Length")
            n = int(self.headers.get("Content-Length", 0))
            if n < 2 or n > MAX_BODY or self.headers.get("Transfer-Encoding"):
                self.failure(413, "Invalid request length")
                return
            dispatch = self.server.dispatch
            deadline = time.monotonic() + 45
            data = bytearray()
            while len(data) < n:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.failure(408, "Request body timed out")
                    return
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(min(n - len(data), 65536))
                if not chunk:
                    raise ValueError("Incomplete body")
                data.extend(chunk)
            self.connection.settimeout(90)
            if self.server.remote and self.server.revoked.is_set():
                self.failure(503, "Listener closed")
                return
            if upload:
                with dispatch.upload_slots:
                    fields = multipart(self.headers.get("Content-Type", ""), bytes(data))
                    self.response(200, self.server.uploads.add(self.scope, *fields))
                return
            body = json.loads(data)
            del data
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            sem_acquired = False
            if self.server.queue_sem is not None:
                if not self.server.queue_sem.acquire(blocking=False):
                    self.failure(429, "Server queue is full. Retry after backoff.", error_code="rate_limit_exceeded")
                    return
                sem_acquired = True
            try:
                if self.server.worker.status().get("state") == "idle":
                    with self.server.warm_lock:
                        if self.server.worker.status().get("state") == "idle":
                            self.server.worker.warm()
                if self.server.worker.status().get("state") in ("warming", "loading"):
                    with self.server.gate:
                        if not self.server.worker.status().get("loaded"):
                            raise EngineError("Worker failed to start")
                self.job = dispatch.reserve()
                self.job.started = self.arrived
                self.job.scope = self.scope
                self.detached = False
                try:
                    self.generate(body, responses)
                    if self.detached:
                        sem_acquired = False
                finally:
                    if not self.detached:
                        dispatch.release(self.job)
            finally:
                if sem_acquired:
                    self.server.queue_sem.release()
        except (ConnectionError, TimeoutError):
            if self.job and not self.background:
                self.record_interrupted("disconnected")
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError) as exc:
            self.failure(400, str(exc)[:300])
        except LookupError as exc:
            self.failure(404, str(exc))
        except EngineError as exc:
            print("engine unavailable", str(exc), flush=True)
            self.failure(503, "Engine unavailable")
        except Exception:
            traceback.print_exc()
            self.failure(500, "Local inference failed. See runtime/server.log.")

    def resource(self, action):
        try:
            ident, _, suffix = self.route.removeprefix("/v1/responses/").partition("/")
            saved = self.server.saved
            rec = saved.lookup(ident, self.scope, self.session)
            query = self.path.partition("?")[2]
            params = parse_qs(query)
            if action == "cancel" and suffix == "cancel":
                n = int(self.headers.get("Content-Length", 0))
                if not 0 <= n <= 1024 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid cancellation request")
                if n:
                    self.rfile.read(n)
                self.response(200, rec.cancel())
            elif action == "delete" and not suffix:
                if not rec.done:
                    self.failure(409, "Cancel the active request first")
                    return
                saved.remove(rec)
                self.response(200, dict(id=ident, object="response.deleted", deleted=True))
            elif action == "get" and suffix == "input_items":
                self.response(200, rec.input_page(query))
            elif action == "get" and not suffix:
                if params.get("stream", ["false"])[0] == "true":
                    if not rec.background or not rec.stream:
                        raise ValueError("Stream retrieval needs a streaming background response")
                    rec.follow(self.sse, self.keepalive, int(params.get("starting_after", [-1])[0]))
                else:
                    self.response(200, rec.result)
            else:
                self.failure(404, "Unknown route")
        except LookupError as exc:
            self.failure(404, str(exc))
        except ValueError as exc:
            self.failure(400, str(exc))
        except RuntimeError as exc:
            self.failure(503, str(exc))

    def record_interrupted(self, reason, **details):
        job = self.job
        self.record_metrics(
            finish=reason,
            **details,
            slot=job.slot,
            input=job.prompt,
            effort=job.effort,
            output=job.generated,
            thinking=job.thinking,
            first_text_s=round(job.first_text, 3) if job.first_text is not None else None,
            seconds=round(time.monotonic() - self.arrived, 3),
        )

    def record_metrics(self, **summary):
        token = self.job.first_token
        summary.update(
            request=self.job.number,
            at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            first_token_s=round(token, 3) if token is not None else None,
            first_reasoning_s=round(self.job.first_reasoning, 3)
            if self.job.first_reasoning is not None
            else None,
            first_tool_s=round(self.job.first_tool, 3) if self.job.first_tool is not None else None,
        )
        self.server.dispatch.record(summary)
        print("request", summary, flush=True)

    def generate(self, body, responses):
        if self.server.shutdown_event.is_set() or (self.server.remote and self.server.revoked.is_set()):
            self.failure(503, "Server is stopping")
            return
        session = self.session or body.get("prompt_cache_key") or ""
        if not isinstance(session, str) or len(session) > 512:
            raise ValueError("Invalid session identifier")
        stream = body.get("stream", False)
        media = Inputs(self.server.uploads, self.scope, defer_projection=True)
        pending = None
        if type(stream) is not bool:
            raise ValueError("stream must be boolean")
        self.background = body.get("background", False)
        if type(self.background) is not bool or (
            self.background and (not responses or not body.get("store", True))
        ):
            raise ValueError("Background execution requires Responses and store=true")
        saved = None
        if responses:
            saved = self.server.saved.previous(body.get("previous_response_id"), self.scope, session)
            if saved and not session:
                session = saved["session"]
            pending = video_request(body, saved)
            req, visible = to_chat(body, saved, media.parts)
            media.resolve(prior_messages=saved["messages"] if saved else None)
            if self.route == "/v1/responses/input_tokens":
                key = session or (saved["auto_session"] if saved else "")
                if key and self.server.remote:
                    key = (*self.scope, key)
                size = self.server.worker.count_input(req, key)
                self.response(200, dict(object="response.input_tokens", input_tokens=size))
                return
            channel = Responses(body, self.sse if stream else None)
            auto_session = session or (saved["auto_session"] if saved else channel.base["id"])
            self.job.response_id = channel.base["id"]
            self.record = Record(self.job, channel, body, session, auto_session)
            if self.background and stream:
                channel.send = self.record.emit
            self.record.messages = visible
            channel.before_terminal = lambda result: self.record.complete(
                result, self.record.messages, pending
            )
            session = auto_session
        else:
            req = body
            for m in req.get("messages", []):
                if m.get("role") in ("user", "tool"):
                    m["content"] = media.parts(m.get("content"))
            media.resolve()
            channel = Chat(body, self.sse if stream else None)
        if self.server.remote and session:
            session = (*self.scope, session)
        self.channel = channel
        if pending:
            if body.get("model", MODEL).lower() not in (
                MODEL.lower(),
                "qwen/" + MODEL.lower(),
                "qwen4-local",
            ):
                raise ValueError("Unknown model")
            if type(body.get("store", True)) is not bool:
                raise ValueError("store must be boolean")
            if body.get("store", True):
                self.server.saved.add(self.record)
            result = channel.video_call(pending)
            if stream and self.background:
                self.record.follow(self.sse, self.keepalive)
            if not stream:
                self.response(200, result)
            return
        if self.record and body.get("store", True):
            self.server.saved.add(self.record)
        if self.background:
            thread = threading.Thread(
                target=self.run_generation, args=(body, req, session, channel, media), daemon=True
            )
            initial = self.record.result
            self.detached = True
            try:
                thread.start()
            except BaseException:
                self.detached = False
                self.server.saved.remove(self.record)
                raise
            if stream:
                self.record.follow(self.sse, self.keepalive)
            else:
                self.response(200, initial)
        else:
            self.run_generation(body, req, session, channel, media)

    def run_generation(self, body, req, session, channel, media):
        try:
            self.infer(body, req, session, channel, media)
        except Cancelled:
            self.record_interrupted("cancelled")
            result = dict(channel.base, status="cancelled")
            if self.record:
                self.record.complete(result)
                # The SDK has a cancelled Response status but no typed
                # response.cancelled SSE event. Finish the partial stream
                # without misreporting a length limit or a server failure.
                channel.event("response.incomplete", response=result)
            if not self.streaming and not self.background:
                self.response(200, result)
        except (ConnectionError, TimeoutError):
            if self.record and not self.record.done:
                self.record.complete(dict(channel.base, status="cancelled"))
                if self.background:
                    channel.event("response.incomplete", response=self.record.result)
                else:
                    self.server.saved.remove(self.record)
            self.record_interrupted("disconnected")
        except Exception as exc:
            details = {}
            if isinstance(exc, BudgetError):
                code, message = 400, str(exc)
                self.job.prompt = exc.input_tokens
                if exc.code == "context_length_exceeded":
                    param = "input" if self.record else "messages"
                elif self.record:
                    param = "max_output_tokens"
                else:
                    param = (
                        "max_completion_tokens"
                        if req.get("max_completion_tokens") is not None
                        else "max_tokens"
                    )
                details = dict(param=param, error_code=exc.code)
            elif isinstance(exc, ModelOutputError):
                code, message = 502, "Model output failed validation"
                print("output validation", self.job.number, str(exc)[:150], flush=True)
            elif isinstance(exc, EngineError):
                code, message = 503, "Native inference failed"
                traceback.print_exc()
            elif isinstance(exc, (ValueError, TypeError, KeyError, IndexError, AttributeError)):
                code, message = 400, str(exc)[:300]
            else:
                code, message = 500, "Local inference failed. See runtime/server.log."
                traceback.print_exc()
            self.record_interrupted("error_" + str(code), **details)
            if self.record and not self.record.done:
                result = dict(channel.base, status="failed", error=dict(code="server_error", message=message))
                self.record.complete(result)
                if self.background:
                    channel.event("response.failed", response=result)
                elif not self.streaming:
                    self.server.saved.remove(self.record)
            if not self.background:
                self.failure(code, message, **details)
        finally:
            self.job.sink = None
            if self.background:
                self.server.dispatch.release(self.job)
                if self.server.queue_sem is not None:
                    self.server.queue_sem.release()

    def infer(self, body, req, session, channel, media):
        worker = self.server.worker
        stream = body.get("stream", False)

        def send_text(text):
            self.job.check()
            channel.text(text)
            if self.job.first_text is None and text.strip():
                self.job.first_text = time.monotonic() - self.arrived

        with ExitStack() as stack:

            def begin():
                if self.server.shutdown_event.is_set() or (
                    self.server.remote and self.server.revoked.is_set()
                ):
                    raise ConnectionAbortedError
                self.job.check()
                if self.record:
                    self.record.result = channel.base
                if stream:
                    self.job.sink = channel
                    channel.on_tool_start = lambda: setattr(
                        self.job, "first_tool", time.monotonic() - self.arrived
                    )
                    channel.on_reasoning_start = lambda: setattr(
                        self.job, "first_reasoning", time.monotonic() - self.arrived
                    )
                    channel.start()
                    if not self.background:
                        stack.enter_context(self.keepalive())
                return self.job

            reply, finish, usage, stats = worker.chat(
                req,
                session,
                send_text if stream else None,
                self.heartbeat,
                on_validated=begin,
            )
        self.job.check()
        elapsed = time.monotonic() - self.arrived
        if not stream and (reply.get("content") or "").strip():
            self.job.first_text = elapsed
        first_text = self.job.first_text
        stats = dict(
            stats,
            media_sources=media.count,
            video_sources=media.videos,
            video_mode="sampled_frames_without_audio" if media.videos else None,
            request_seconds=elapsed,
            queue_seconds=self.job.wait,
            request_first_token_seconds=self.job.first_token,
            first_text_seconds=first_text,
            first_reasoning_seconds=self.job.first_reasoning,
            first_tool_seconds=self.job.first_tool,
        )
        if self.record:
            self.record.messages = self.record.messages + [reply]
        result = channel.finish(reply, finish, usage, stats)
        if not stream and not self.background:
            self.response(200, result)
        self.record_metrics(
            input=stats["prompt_tokens"],
            requested_max=stats.get("requested_max_output_tokens"),
            effective_max=stats.get("effective_max_output_tokens"),
            cached=stats["prefix_reused"],
            output=stats["generated_tokens"],
            effort=stats["effort"],
            finish=finish,
            images=stats.get("images", 0),
            stream=stream,
            store=body.get("store", True),
            thinking=stats.get("thinking_tokens"),
            prefill_ms=stats.get("engine_prefill_ms"),
            yielded=stats.get("prefill_yields",0),
            drafts=stats.get("draft_offered",0),
            accepted=stats.get("draft_accepted",0),
            load_s=round(stats.get("load_seconds") or 0, 3),
            slot=self.job.slot,
            queue_s=round(self.job.wait, 3),
            first_text_s=round(first_text, 3) if first_text is not None else None,
            seconds=round(stats["request_seconds"], 3),
            tps=round(stats["decode_tps"] or 0, 2),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=None, help="Bind address (production mode when set; default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8051)
    p.add_argument("--api-keys-file", type=Path, default=None)
    p.add_argument("--allow-anonymous", action="store_true")
    p.add_argument("--max-queue", type=int, default=64)
    p.add_argument("--cors-origins", default="*")
    p.add_argument("--allowed-hosts", default=os.getenv("QWEN_ALLOWED_HOSTS", ""))
    p.add_argument("--backend", choices=["q4"], default="q4")
    p.add_argument("--context", type=int, default=0, help="fixed context per native sequence")
    p.add_argument("--parallel", type=int, default=1, choices=range(1, 17))
    p.add_argument("--idle-seconds", type=int, default=0)
    p.add_argument("--threads", type=int, default=24, help="CPU expert worker threads (default 24 on 8P+16E)")
    p.add_argument("--warm", action="store_true")
    args = p.parse_args()
    if not 0 <= args.threads <= 32 or args.idle_seconds < 0:
        p.error("invalid threads or idle time")
    setup_production()
    verify_package()
    worker = LocalSession(args.backend, args.threads, args.context, slots=args.parallel)
    admin = os.environ.pop("QWEN_LOCAL_ADMIN", None)
    production = args.host is not None or args.api_keys_file is not None or args.allow_anonymous
    if production:
        digests = load_api_key_digests(
            keys_env=os.getenv("QWEN_API_KEYS", ""),
            single_env=os.getenv("QWEN_API_KEY", os.getenv("QWEN_LOCAL_KEY", "")),
            keys_file=args.api_keys_file,
        )
        allowed_hosts = {h.strip() for h in args.allowed_hosts.split(",") if h.strip()} or None
        bind_host = args.host or "127.0.0.1"
        http = Service(
            args.port,
            worker,
            idle=args.idle_seconds,
            admin=admin,
            host=bind_host,
            api_key_digests=digests,
            allow_anonymous=args.allow_anonymous,
            allowed_hosts=allowed_hosts,
            cors_origins=args.cors_origins,
            max_queue=args.max_queue,
        )
    else:
        bind_host = "127.0.0.1"
        http = Service(args.port, worker, idle=args.idle_seconds, admin=admin)
    with http:
        print("listening", http.server_address, flush=True)
        if args.warm:

            def warmup():
                with http.gate:
                    try:
                        worker.warm()
                        worker.last_used = time.monotonic()
                    except Exception:
                        worker.state = "failed"
                        traceback.print_exc()
                        http.request_shutdown()

            threading.Thread(target=warmup, name="load-model", daemon=True).start()
        if args.port == 8051 and (not production or bind_host in ("127.0.0.1", "localhost")):
            http.configure_lan()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
