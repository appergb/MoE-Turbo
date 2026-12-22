"""Production OpenAI Responses API inference server for Qwen4-35B-A3B."""

import argparse
import hashlib
import hmac
import json
import os
import secrets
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

from qwen_local import compat
from qwen_local.api_protocol import Responses, to_chat, uid, video_request
from qwen_local.config import CONFIG_FILE, load_config, repo_path
from qwen_local.conversations import ConversationStore
from qwen_local.dashboard import (
    MonitorHistory,
    build_dashboard_payload,
    dashboard_html as render_dashboard_html,
)
from qwen_local.dispatch import Cancelled, Dispatch, EngineError
from qwen_local.inputs import CAPABILITIES, Inputs, Uploads, multipart
from qwen_local.lowbit_engine import (
    CONTEXT_CONFIG_FILE,
    EDITION,
    MAX_CONTEXT,
    QUANTIZATION,
    SERVING_PLE,
    resolve_context,
    setup_production,
    verify_package,
)
from qwen_local.response_store import Record, ResponseStore, inputs as normalize_record_inputs
from qwen_local.session import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_OUTPUT_TOKENS,
    MODEL,
    MODEL_IDS,
    BudgetError,
    LocalSession,
    ModelOutputError,
    json_text,
)

VERSION = "qwen4-api/2"
RUNTIME_CONFIG = load_config()
MONITORING_CONFIG = RUNTIME_CONFIG["monitoring"]
DASHBOARD_PATH = MONITORING_CONFIG["dashboard_path"].rstrip("/") or "/"
DASHBOARD_DATA_PATH = DASHBOARD_PATH.rstrip("/") + "/data" if DASHBOARD_PATH != "/" else "/data"
METRICS_PATH = MONITORING_CONFIG["metrics_path"].rstrip("/") or "/"
MAX_BODY = RUNTIME_CONFIG["server"]["max_body_mib"] << 20
KEEPALIVE = float(RUNTIME_CONFIG["server"]["keepalive_seconds"])
REQ_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


def dashboard_html():
    """Return a self-contained read-only dashboard with no third-party assets."""
    return render_dashboard_html(DASHBOARD_DATA_PATH, int(MONITORING_CONFIG["poll_interval_ms"]))


def load_api_key_digests(*, keys_env: str = "", single_env: str = "", keys_file: Path | None = None) -> list[bytes]:
    raw_keys: list[str] = []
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
    seen: set[bytes] = set()
    digests: list[bytes] = []
    for k in raw_keys:
        d = hashlib.sha256(k.encode("utf-8")).digest()
        if d not in seen:
            seen.add(d)
            digests.append(d)
    return digests


class Service(ThreadingHTTPServer):
    # A restart during TIME_WAIT must be able to rebind the production port.
    allow_reuse_address = True
    request_queue_size = 256
    daemon_threads = True

    def __init__(
        self,
        host_or_port: str | int,
        port_or_worker=None,
        worker=None,
        *,
        api_key_digests: list[bytes] | None = None,
        allow_anonymous: bool = False,
        allowed_hosts: set[str] | None = None,
        cors_origins: str = "*",
        max_queue: int = 64,
        idle: int = 0,
        admin: str | None = None,
    ):
        if isinstance(host_or_port, int) and worker is None:
            # Backward-compatible 2-arg test constructor: Service(port, worker, ...)
            host = "127.0.0.1"
            port = host_or_port
            worker = port_or_worker
            if not api_key_digests:
                allow_anonymous = True
        else:
            host = str(host_or_port)
            port = int(port_or_worker)
        if not api_key_digests and not allow_anonymous:
            raise ValueError(
                "Production API requires at least one API key (set QWEN_API_KEYS, QWEN_API_KEY, "
                "or --api-keys-file), or pass --allow-anonymous for trusted internal networks."
            )
        super().__init__((host, port), Handler)
        self.worker = worker
        self.idle = idle
        self.gate = threading.Lock()
        self.dispatch = Dispatch(self.gate, getattr(worker, "slots", 1))
        self.max_queue = max(1, max_queue)
        self.queue_sem = threading.BoundedSemaphore(self.dispatch.slots + self.max_queue)
        self.shutdown_event = threading.Event()
        self.saved = ResponseStore()
        self.conversations = ConversationStore()
        self.uploads = Uploads()
        self.warm_lock = threading.Lock()
        self.next_recovery = 0.0
        self.recovery_attempts = 0
        self.recovered_successes = 0
        self.admin = admin
        self.key_digests = list(api_key_digests or ())
        self.allow_anonymous = allow_anonymous
        self.allowed_hosts = {h.lower() for h in allowed_hosts} if allowed_hosts else None
        self.cors_origins = cors_origins.strip()
        self.started_at = time.time()
        self.started_monotonic = time.monotonic()
        self.monitor_lock = threading.Lock()
        self.monitor_snapshot = {}
        self.monitor_history = MonitorHistory(maxlen=900)
        self.monitor_stop = threading.Event()
        self.monitor_thread = None

    def ensure_monitor(self):
        """Start hardware and throughput time-series sampling."""
        if not MONITORING_CONFIG["enabled"] or self.monitor_thread is not None:
            return
        with self.monitor_lock:
            if self.monitor_thread is None:
                self.monitor_thread = threading.Thread(
                    target=self._monitor_loop, name="qwen-hardware-monitor", daemon=True
                )
                self.monitor_thread.start()

    @staticmethod
    def _opt_float(raw: str):
        text = raw.strip()
        if not text or text.startswith("[") or text.lower() in ("n/a", "nan"):
            return None
        try:
            return float(text)
        except ValueError:
            return None

    @classmethod
    def _query_nvidia_smi(cls):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,"
                    "temperature.gpu,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,pstate",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            line = next((x.strip() for x in proc.stdout.splitlines() if x.strip()), "")
            values = [x.strip() for x in line.split(",")]
            if proc.returncode == 0 and len(values) == 11:
                used = cls._opt_float(values[3])
                total = cls._opt_float(values[4])
                mem_pct = round(100.0 * used / total, 1) if used is not None and total and total > 0 else None
                pstate = values[10] if values[10] and not values[10].startswith("[") else None
                return dict(
                    name=values[0] or None,
                    utilization_percent=cls._opt_float(values[1]),
                    memory_utilization_percent=cls._opt_float(values[2]),
                    memory_used_mib=used,
                    memory_total_mib=total,
                    memory_percent=mem_pct,
                    temperature_c=cls._opt_float(values[5]),
                    power_draw_w=cls._opt_float(values[6]),
                    power_limit_w=cls._opt_float(values[7]),
                    clock_graphics_mhz=cls._opt_float(values[8]),
                    clock_memory_mhz=cls._opt_float(values[9]),
                    pstate=pstate,
                )
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            line = next((x.strip() for x in proc.stdout.splitlines() if x.strip()), "")
            values = [x.strip() for x in line.split(",")]
            if proc.returncode == 0 and len(values) == 4:
                used = cls._opt_float(values[1])
                total = cls._opt_float(values[2])
                mem_pct = round(100.0 * used / total, 1) if used is not None and total and total > 0 else None
                return dict(
                    utilization_percent=cls._opt_float(values[0]),
                    memory_used_mib=used,
                    memory_total_mib=total,
                    memory_percent=mem_pct,
                    temperature_c=cls._opt_float(values[3]),
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return None

    @classmethod
    def _hardware_snapshot(cls, prev_io=None, prev_time=None):
        snapshot = {}
        io_now = None
        now = time.monotonic()
        try:
            import psutil

            snapshot["cpu_percent"] = round(psutil.cpu_percent(interval=None), 1)
            snapshot["cpu_count_logical"] = psutil.cpu_count(logical=True)
            snapshot["cpu_count_physical"] = psutil.cpu_count(logical=False)
            if hasattr(os, "getloadavg"):
                try:
                    snapshot["load_avg"] = [round(x, 2) for x in os.getloadavg()]
                except OSError:
                    pass
            vm = psutil.virtual_memory()
            snapshot["ram_percent"] = round(vm.percent, 1)
            snapshot["ram_used_gib"] = round((vm.total - vm.available) / 1024**3, 2)
            snapshot["ram_total_gib"] = round(vm.total / 1024**3, 2)
            mount = "C:\\" if os.name == "nt" else "/"
            disk = psutil.disk_usage(mount)
            nvme = dict(
                mount=mount,
                percent=round(disk.percent, 1),
                used_gib=round(disk.used / 1024**3, 1),
                total_gib=round(disk.total / 1024**3, 1),
            )
            io_now = psutil.disk_io_counters()
            if io_now is not None and prev_io is not None and prev_time is not None and now > prev_time:
                dt = now - prev_time
                nvme["read_mib_s"] = round((io_now.read_bytes - prev_io.read_bytes) / dt / 1024**2, 1)
                nvme["write_mib_s"] = round((io_now.write_bytes - prev_io.write_bytes) / dt / 1024**2, 1)
            else:
                nvme["read_mib_s"] = None
                nvme["write_mib_s"] = None
            snapshot["nvme"] = nvme
        except Exception:
            snapshot.setdefault("cpu_percent", None)
            snapshot.setdefault("ram_percent", None)
        gpu = cls._query_nvidia_smi()
        if gpu is not None:
            snapshot["gpu"] = gpu
        return snapshot, io_now, now

    def _monitor_loop(self):
        interval = max(0.1, MONITORING_CONFIG["poll_interval_ms"] / 1000)
        prev_io = None
        prev_time = None
        while not self.monitor_stop.is_set():
            sample, io_now, now = self._hardware_snapshot(prev_io, prev_time)
            prev_io, prev_time = io_now, now
            with self.monitor_lock:
                self.monitor_snapshot = sample
            try:
                status = self.worker.status()
                inference = self.dispatch.status()
                self.monitor_history.record(hardware=sample, status=status, inference=inference, now_mono=now)
            except Exception:
                pass
            self.monitor_stop.wait(interval)

    def authenticate(self, auth_headers: list[str]) -> str | None:
        if not self.key_digests:
            if not auth_headers:
                return "anon"
            if len(auth_headers) == 1 and auth_headers[0].startswith("Bearer "):
                tok = auth_headers[0][7:].strip()
                if tok:
                    return hashlib.sha256(tok.encode("utf-8")).hexdigest()[:24]
            return "anon"
        if len(auth_headers) != 1 or not auth_headers[0].startswith("Bearer "):
            return None
        candidate = auth_headers[0][7:].strip()
        if not candidate:
            return None
        cand_digest = hashlib.sha256(candidate.encode("utf-8")).digest()
        matched = False
        for expected in self.key_digests:
            if hmac.compare_digest(cand_digest, expected):
                matched = True
        return cand_digest.hex()[:24] if matched else None

    def service_actions(self):
        self.uploads.prune()
        self.saved.prune()
        self.conversations.prune()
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
        if not hasattr(self, "gate"):
            return
        self.monitor_stop.set()
        if getattr(self, "monitor_thread", None) is not None and self.monitor_thread is not threading.current_thread():
            self.monitor_thread.join(timeout=2)
        with self.gate:
            self.worker.close()


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"
    server_version = VERSION
    sys_version = ""
    timeout = RUNTIME_CONFIG["server"]["request_timeout_seconds"]

    def log_message(self, format, *args):
        return

    def _canonical_route(self) -> str:
        raw = self.path.partition("?")[0].rstrip("/") or "/"
        if raw.startswith("/anthropic/v1/"):
            raw = raw.removeprefix("/anthropic")
        while raw.startswith(("/openai/v1/", "/v1/openai/", "/v1/v1/")):
            if raw.startswith("/openai/v1/"):
                raw = "/v1/" + raw.removeprefix("/openai/v1/")
            elif raw.startswith("/v1/openai/"):
                raw = "/v1/" + raw.removeprefix("/v1/openai/")
            elif raw.startswith("/v1/v1/"):
                raw = "/v1/" + raw.removeprefix("/v1/v1/")
        if raw in ("/v1/responses/responses", "/v1/responses/v1/responses", "/responses/responses"):
            return "/v1/responses"
        return raw

    def _resolve_request_id(self) -> str:
        incoming = (self.headers.get("X-Request-Id") or "").strip()
        if 1 <= len(incoming) <= 64 and all(ch in REQ_ID_CHARS for ch in incoming):
            return incoming
        return "req_" + secrets.token_hex(12)

    def _write_cors_headers(self):
        origins = self.server.cors_origins
        if not origins:
            return
        origin = self.headers.get("Origin")
        if origins == "*":
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin and origin in {o.strip() for o in origins.split(",") if o.strip()}:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, OpenAI-Beta, OpenAI-Organization, OpenAI-Project, X-Request-Id, X-Session-ID, "
            "X-Api-Key, Anthropic-Version, Anthropic-Beta, X-Goog-Api-Key, X-Qwen-Stream-Mode",
        )
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Expose-Headers", "X-Request-Id, Retry-After")

    def do_OPTIONS(self):
        self.request_id = self._resolve_request_id()
        self.close_connection = True
        self.send_response(204)
        self.send_header("X-Request-Id", self.request_id)
        self._write_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def common(self, *, public_probe: bool = False):
        self.arrived = time.monotonic()
        self.request_id = self._resolve_request_id()
        self.job = None
        self.route = self._canonical_route()
        self.protocol = compat.protocol(self.route)
        self.adapter = None
        self.channel = self.record = None
        self.conversation_obj = None
        self.background = False
        self.next_check = 0.0
        self.streaming = False
        self.writer_lock = threading.Lock()
        self.disconnected = False
        self.close_connection = True

        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or (
            self.server.allowed_hosts is not None and hosts[0].lower() not in self.server.allowed_hosts
        ):
            self.failure(403, "Invalid Host header", error_type="permission_error", error_code="invalid_host")
            return False

        if public_probe:
            self.scope = ("probe", "")
            self.session = ""
            return True

        if self.route in ("/shutdown", "/warm"):
            if self.client_address[0] != "127.0.0.1":
                self.failure(403, "Local management only", error_type="permission_error")
                return False
            self.scope = ("admin", "local")
            self.session = ""
            return True

        auth = self.headers.get_all("Authorization", [])
        if self.protocol == "anthropic":
            auth.extend("Bearer " + key for key in self.headers.get_all("X-Api-Key", []))
        elif self.protocol == "gemini":
            auth.extend("Bearer " + key for key in self.headers.get_all("X-Goog-Api-Key", []))
        tenant = self.server.authenticate(auth)
        if tenant is None:
            self.failure(
                401,
                "Incorrect or missing API key provided. Pass Authorization: Bearer <API_KEY>.",
                error_type="authentication_error",
                error_code="invalid_api_key",
            )
            return False

        self.scope = ("tenant", tenant)
        self.session = self.headers.get("X-Session-ID", "") or self.headers.get("Session_id", "")
        return True

    def _read_json_body(self, *, allow_empty: bool = False) -> dict:
        if len(self.headers.get_all("Content-Length", [])) != 1:
            if allow_empty and "Content-Length" not in self.headers:
                return {}
            raise ValueError("Expected one Content-Length")
        n = int(self.headers.get("Content-Length", 0))
        if n == 0 and allow_empty:
            return {}
        if n < 2 or n > MAX_BODY or self.headers.get("Transfer-Encoding"):
            raise OverflowError("Invalid request length")
        deadline = time.monotonic() + RUNTIME_CONFIG["server"]["body_read_timeout_seconds"]
        data = bytearray()
        while len(data) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Request body timed out")
            self.connection.settimeout(remaining)
            chunk = self.rfile.read1(min(n - len(data), 65536))
            if not chunk:
                raise ValueError("Incomplete body")
            data.extend(chunk)
        self.connection.settimeout(RUNTIME_CONFIG["server"]["request_timeout_seconds"])
        parsed = json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object")
        return parsed

    def response(self, code, body):
        buf = json_text(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Request-Id", getattr(self, "request_id", "req_unknown"))
        self._write_cors_headers()
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if code == 502:
            # Do not let SDK retries multiply a malformed generation into a long retry storm.
            self.send_header("x-should-retry", "false")
        if code in (429, 503):
            self.send_header("Retry-After", "1")
        self.send_header("Content-Length", str(len(buf)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(buf)

    def failure(self, code, message, *, param=None, error_code=None, error_type=None):
        if error_type is None:
            if code == 401:
                error_type = "authentication_error"
            elif code == 403:
                error_type = "permission_error"
            elif code == 404:
                error_type = "not_found_error"
            elif code == 429:
                error_type = "rate_limit_error"
            elif code < 500:
                error_type = "invalid_request_error"
            else:
                error_type = "server_error"
        body = {
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": error_code or str(code),
            }
        }
        if self.protocol != "responses":
            body = compat.error_body(self.protocol, code, body["error"])
            if self.streaming:
                self.sse(body, "error" if self.protocol == "anthropic" else None)
            else:
                self.response(code, body)
        elif self.streaming and isinstance(self.channel, Responses):
            self.channel.event(
                "response.failed",
                response=self.channel.failed(message, error_code),
            )
        elif self.streaming:
            self.sse(body, "error")
        else:
            self.response(code, body)

    def do_GET(self):
        route_preview = self._canonical_route()
        if MONITORING_CONFIG["enabled"] and route_preview in (DASHBOARD_PATH, DASHBOARD_DATA_PATH):
            if not self.common(public_probe=True):
                return
            self.server.ensure_monitor()
            if route_preview == DASHBOARD_PATH:
                body = dashboard_html().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.response(200, self.dashboard_data())
            return
        if route_preview in ("/health", "/v1/ready"):
            if not self.common(public_probe=True):
                return
            status = self.server.worker.status()
            if route_preview == "/v1/ready":
                ready = (
                    status.get("loaded")
                    and status.get("state") in ("ready", "generating")
                    and not self.server.shutdown_event.is_set()
                )
                self.response(200 if ready else 503, dict(ready=bool(ready), state=status.get("state")))
            else:
                is_loopback_ops = self.client_address[0] == "127.0.0.1" and (
                    not self.server.key_digests
                    or (
                        self.server.admin
                        and hmac.compare_digest(
                            self.headers.get("X-Local-Admin", "").encode(), self.server.admin.encode()
                        )
                    )
                )
                if is_loopback_ops:
                    self.response(
                        200,
                        dict(
                            status,
                            version=VERSION,
                            pid=os.getpid(),
                            idle_seconds=self.server.idle,
                            inference=self.server.dispatch.status(),
                        ),
                    )
                else:
                    self.response(
                        200,
                        dict(
                            status="ok" if status.get("state") != "failed" else "degraded",
                            model=MODEL,
                            ready=bool(status.get("loaded") and status.get("state") in ("ready", "generating")),
                        ),
                    )
            return

        if not self.common():
            return
        if self.route.startswith("/v1/responses/"):
            self.resource("get")
        elif self.route.startswith("/v1/conversations/"):
            self.conversation_resource("get")
        elif self.route in ("/v1/health", METRICS_PATH):
            status = self.server.worker.status()
            public_status = {k: v for k, v in status.items() if k not in ("worker_pid",)}
            self.response(
                200,
                dict(
                    public_status,
                    version=VERSION,
                    max_queue=self.server.max_queue,
                    inference=self.server.dispatch.status(),
                ),
            )
        elif self.route == "/v1/capabilities":
            slots = self.server.dispatch.slots
            self.response(
                200,
                dict(
                    model=MODEL,
                    max_parallel_generations=slots,
                    max_queue=self.server.max_queue,
                    edition=EDITION,
                    quantization=QUANTIZATION,
                    inference_request_slots=slots,
                    max_context=getattr(self.server.worker, "capacity", MAX_CONTEXT),
                    default_reasoning_effort=DEFAULT_EFFORT,
                    default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                    conversations=True,
                    compaction=True,
                    encrypted_reasoning=False,
                    **CAPABILITIES,
                ),
            )
        elif self.route.startswith("/v1/files/"):
            self.file_metadata()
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
                            owned_by="qwen4",
                            context_window=getattr(self.server.worker, "capacity", MAX_CONTEXT),
                            edition=EDITION,
                            quantization=QUANTIZATION,
                            ple=SERVING_PLE,
                            default_reasoning_effort=DEFAULT_EFFORT,
                            default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                            supported_endpoints=compat.ENDPOINTS,
                            supported_endpoint_types=compat.ENDPOINT_TYPES,
                        )
                    ],
                ),
            )
        elif self.route.startswith("/v1/models/"):
            mid = self.route.removeprefix("/v1/models/")
            if mid.lower() in MODEL_IDS:
                self.response(
                    200,
                    dict(
                        id=MODEL,
                        object="model",
                        created=0,
                        owned_by="qwen4",
                        context_window=getattr(self.server.worker, "capacity", MAX_CONTEXT),
                        supported_endpoints=compat.ENDPOINTS,
                        supported_endpoint_types=compat.ENDPOINT_TYPES,
                    ),
                )
            else:
                self.failure(404, f"Model '{mid}' not found")
        else:
            self.failure(404, "Unknown route", error_code="unknown_url")

    def dashboard_data(self):
        status = self.server.worker.status()
        inference = self.server.dispatch.status()
        with self.server.monitor_lock:
            hardware = dict(self.server.monitor_snapshot)
            for key in ("gpu", "nvme"):
                if isinstance(hardware.get(key), dict):
                    hardware[key] = dict(hardware[key])
        return build_dashboard_payload(
            model=MODEL,
            status=status,
            inference=inference,
            hardware=hardware,
            history=self.server.monitor_history,
            uptime_seconds=time.monotonic() - self.server.started_monotonic,
            poll_interval_ms=int(MONITORING_CONFIG["poll_interval_ms"]),
            max_queue=self.server.max_queue,
        )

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
            elif self.route.startswith("/v1/conversations/"):
                self.conversation_resource("delete")
            elif self.route.startswith("/v1/files/"):
                self.file_metadata(delete=True)
            else:
                self.failure(404, "Unknown route", error_code="unknown_url")

    def conversation_resource(self, method: str):
        try:
            rest = self.route.removeprefix("/v1/conversations")
            query = self.path.partition("?")[2]
            if method == "post" and rest == "":
                body = self._read_json_body(allow_empty=True)
                self.response(200, self.server.conversations.create(self.scope, body))
                return
            parts = [p for p in rest.split("/") if p]
            if len(parts) == 1:
                cid = parts[0]
                if method == "get":
                    self.response(200, self.server.conversations.lookup(self.scope, cid).to_dict())
                elif method == "post":
                    body = self._read_json_body()
                    self.response(200, self.server.conversations.update(self.scope, cid, body))
                elif method == "delete":
                    self.response(200, self.server.conversations.delete(self.scope, cid))
                else:
                    self.failure(404, "Unknown route")
            elif len(parts) == 2 and parts[1] == "items":
                cid = parts[0]
                if method == "get":
                    self.response(200, self.server.conversations.list_items(self.scope, cid, query))
                elif method == "post":
                    body = self._read_json_body()
                    self.response(200, self.server.conversations.add_items(self.scope, cid, body))
                else:
                    self.failure(404, "Unknown route")
            elif len(parts) == 3 and parts[1] == "items":
                cid, item_id = parts[0], parts[2]
                if method == "get":
                    self.response(200, self.server.conversations.get_item(self.scope, cid, item_id))
                elif method == "delete":
                    self.response(200, self.server.conversations.delete_item(self.scope, cid, item_id))
                else:
                    self.failure(404, "Unknown route")
            else:
                self.failure(404, "Unknown conversation route")
        except OverflowError:
            self.failure(413, "Invalid request length")
        except TimeoutError:
            self.failure(408, "Request body timed out")
        except LookupError as exc:
            self.failure(404, str(exc))
        except (ValueError, TypeError) as exc:
            self.failure(400, str(exc)[:300])

    def compact_response(self, body: dict):
        """POST /v1/responses/compact: prune settled historical reasoning items while keeping turns & recent chain."""
        session = self.session or body.get("prompt_cache_key") or ""
        saved = self.server.saved.previous(body.get("previous_response_id"), self.scope, session)
        raw_items = []
        if saved and saved.get("record_ref"):
            rec_ref = saved["record_ref"]
            raw_items.extend(rec_ref.inputs)
            raw_items.extend(rec_ref.result.get("output") or [])
        inp = body.get("input")
        if isinstance(inp, str):
            raw_items.append(dict(id=uid("msg"), type="message", role="user", content=[dict(type="input_text", text=inp)]))
        elif isinstance(inp, list):
            raw_items.extend(normalize_record_inputs({"input": inp}))
        # Drop reasoning traces older than the last assistant turn so active tool loop stays lossless
        last_reasoning_idx = max(
            (i for i, it in enumerate(raw_items) if isinstance(it, dict) and it.get("type") == "reasoning"),
            default=-1,
        )
        compacted = [
            it
            for i, it in enumerate(raw_items)
            if not (isinstance(it, dict) and it.get("type") == "reasoning" and i != last_reasoning_idx)
        ]
        self.response(
            200,
            dict(
                id=uid("resp"),
                object="response.compaction",
                created_at=int(time.time()),
                model=body.get("model") or MODEL,
                output=compacted,
                usage=dict(input_tokens=0, output_tokens=0, total_tokens=0),
            ),
        )

    def sse(self, data, event=None):
        if not self.streaming:
            self.send_response(200)
            self.connection.settimeout(RUNTIME_CONFIG["server"]["request_timeout_seconds"])
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Request-Id", getattr(self, "request_id", "req_unknown"))
            self._write_cors_headers()
            self.send_header("Connection", "close")
            self.end_headers()
            self.streaming = True
            self.last_heartbeat = time.monotonic()
        if data is None:
            return
        line = data if isinstance(data, str) else json_text(data)
        header = "event: " + event + "\n" if event else ""
        with self.writer_lock:
            self.wfile.write((header + "data: " + line + "\n\n").encode("utf-8"))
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
        if self.route in ("/shutdown", "/warm"):
            if not self.server.admin or not hmac.compare_digest(
                self.headers.get("X-Local-Admin", "").encode(), self.server.admin.encode()
            ):
                self.failure(403, "Management token required")
                return
            if not self.server.dispatch.maintenance():
                self.failure(409, "A request is in progress")
                return
            try:
                if self.route == "/warm":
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

        if self.route == "/v1/conversations" or self.route.startswith("/v1/conversations/"):
            self.conversation_resource("post")
            return
        if self.route.startswith("/v1/responses/") and self.route.endswith("/cancel"):
            self.resource("cancel")
            return

        is_compact = self.route == "/v1/responses/compact"
        responses = self.route in ("/responses", "/v1/responses", "/v1/responses/input_tokens") or is_compact
        upload = self.route == "/v1/files"
        if not responses and not upload and self.protocol == "responses":
            self.failure(404, "Unknown route. See GET /v1/capabilities.", error_code="unknown_url")
            return
        try:
            if upload:
                if len(self.headers.get_all("Content-Length", [])) != 1:
                    raise ValueError("Expected one Content-Length")
                n = int(self.headers.get("Content-Length", 0))
                if n < 2 or n > MAX_BODY or self.headers.get("Transfer-Encoding"):
                    self.failure(413, "Invalid request length")
                    return
                data = bytearray()
                deadline = time.monotonic() + RUNTIME_CONFIG["server"]["body_read_timeout_seconds"]
                while len(data) < n:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self.failure(408, "Request body timed out")
                        return
                    self.connection.settimeout(rem)
                    chunk = self.rfile.read1(min(n - len(data), 65536))
                    if not chunk:
                        raise ValueError("Incomplete body")
                    data.extend(chunk)
                with self.server.dispatch.upload_slots:
                    fields = multipart(self.headers.get("Content-Type", ""), bytes(data))
                    self.response(200, self.server.uploads.add(self.scope, *fields))
                return

            body = self._read_json_body()
            if is_compact:
                self.compact_response(body)
                return

            dispatch = self.server.dispatch
            if not self.server.queue_sem.acquire(blocking=False):
                self.failure(
                    429,
                    "Server queue is full. Retry after backoff.",
                    error_type="rate_limit_error",
                    error_code="rate_limit_exceeded",
                )
                return
            sem_released = False
            try:
                if self.protocol != "responses":
                    self.adapter = compat.adapter(self.protocol, self.sse, body)
                    body = compat.normalize(self.protocol, self.route, body)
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
                    self.generate(body)
                    if self.detached:
                        sem_released = True
                finally:
                    if not self.detached:
                        dispatch.release(self.job)
            finally:
                if not sem_released:
                    self.server.queue_sem.release()
        except OverflowError:
            self.failure(413, "Invalid request length")
        except (ConnectionError, TimeoutError):
            if self.job and not self.background:
                self.record_interrupted("disconnected")
            elif not self.job:
                self.failure(408, "Request body timed out")
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError) as exc:
            self.failure(400, str(exc)[:300])
        except LookupError as exc:
            self.failure(404, str(exc))
        except EngineError as exc:
            print("engine unavailable", str(exc), flush=True)
            self.failure(503, "Engine unavailable")
        except Exception:
            traceback.print_exc()
            self.failure(500, "Inference service internal error.")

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
                self.failure(404, "Unknown route", error_code="unknown_url")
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
            protocol=self.protocol,
            stream_started=self.streaming,
            request_id=self.request_id,
            tenant=self.scope[1][:8] if len(self.scope) > 1 and self.scope[1] else "local",
            at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            first_token_s=round(token, 3) if token is not None else None,
            first_reasoning_s=round(self.job.first_reasoning, 3)
            if self.job.first_reasoning is not None
            else None,
            first_tool_s=round(self.job.first_tool, 3) if self.job.first_tool is not None else None,
        )
        self.server.dispatch.record(summary)
        print("request", summary, flush=True)

    def generate(self, body):
        if self.server.shutdown_event.is_set():
            self.failure(503, "Server is stopping")
            return
        session = self.session or body.get("prompt_cache_key") or ""
        if not isinstance(session, str) or len(session) > 512:
            raise ValueError("Invalid session identifier")
        stream = body.get("stream", False)
        media = Inputs(self.server.uploads, self.scope, defer_projection=True)
        if type(stream) is not bool:
            raise ValueError("stream must be boolean")
        self.background = body.get("background", False)
        if type(self.background) is not bool or (self.background and not body.get("store", True)):
            raise ValueError("Background execution requires Responses and store=true")

        conv_param = body.get("conversation")
        conv_id = None
        if conv_param is not None:
            if body.get("previous_response_id"):
                raise ValueError("Pass either 'previous_response_id' or 'conversation', not both.")
            conv_id = conv_param.get("id") if isinstance(conv_param, dict) else conv_param
            if not isinstance(conv_id, str) or not conv_id:
                raise ValueError("Invalid conversation identifier")
            self.conversation_obj = self.server.conversations.lookup(self.scope, conv_id)

        rec_prev = None
        if self.conversation_obj is not None:
            conv = self.conversation_obj
            with self.server.conversations.lock:
                # Seed messages from any pre-populated conversation items if messages is still empty
                if conv.items and not conv.messages:
                    _, seeded_msgs = to_chat({"input": conv.items}, None, media.parts, scope=self.scope)
                    conv.messages = seeded_msgs
                saved = dict(
                    id=conv.id,
                    messages=list(conv.messages),
                    video=None,
                    auto_session=conv.auto_session,
                    session=session,
                    is_conversation=True,
                )
        else:
            if body.get("previous_response_id"):
                rec_prev = self.server.saved.lookup(body["previous_response_id"], self.scope, session)
            saved = self.server.saved.previous(body.get("previous_response_id"), self.scope, session)
            if saved is not None and rec_prev is not None:
                saved["record_ref"] = rec_prev

        if saved and not session:
            session = saved["session"]

        def _lookup_item(ref_id: str) -> dict:
            if self.conversation_obj is not None:
                return self.server.conversations.get_item(self.scope, self.conversation_obj.id, ref_id)
            if rec_prev is not None:
                for it in [*rec_prev.inputs, *(rec_prev.result.get("output") or [])]:
                    if isinstance(it, dict) and it.get("id") == ref_id:
                        return it
            raise LookupError(f"Referenced item '{ref_id}' not found")

        pending = video_request(body, saved)
        req, visible = to_chat(body, saved, media.parts, scope=self.scope, item_lookup=_lookup_item)
        prior_count = len(saved["messages"]) if saved else 0
        media.resolve(prior_messages=visible[:prior_count] if prior_count else None)
        if self.route in ("/v1/responses/input_tokens", "/v1/messages/count_tokens"):
            key = session or (saved["auto_session"] if saved else "")
            scoped_key = (*self.scope, key) if key else ""
            size = self.server.worker.count_input(req, scoped_key)
            self.response(200, dict(input_tokens=size) if self.adapter else dict(object="response.input_tokens", input_tokens=size))
            return

        send = self.adapter.event if self.adapter else self.sse
        channel = Responses(body, send if stream else None, scope=self.scope, conv_id=conv_id)
        auto_session = session or (saved["auto_session"] if saved else channel.base["id"])
        self.job.response_id = channel.base["id"]
        if self.adapter or (body.get("store") is False and self.conversation_obj is None and not pending):
            self.channel = channel
            self.run_generation(body, req, (*self.scope, auto_session), channel, media)
            return
        self.record = Record(self.job, channel, body, session, auto_session)
        if self.background and stream:
            channel.send = self.record.emit
            channel.emit_queued()
        self.record.messages = visible

        def _on_terminal(result):
            self.record.complete(result, self.record.messages, pending)
            if self.conversation_obj is not None and result.get("status") in ("completed", "incomplete"):
                with self.server.conversations.lock:
                    self.conversation_obj.messages = list(self.record.messages)
                    if body.get("input") is not None:
                        self.conversation_obj.append_public_items(normalize_record_inputs(body))
                    if result.get("output"):
                        self.conversation_obj.items.extend(result["output"])

        channel.before_terminal = _on_terminal
        scoped_session = (*self.scope, auto_session) if auto_session else ""
        self.channel = channel
        if pending:
            if body.get("model", MODEL).lower() not in MODEL_IDS:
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
                target=self.run_generation, args=(body, req, scoped_session, channel, media), daemon=True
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
            self.run_generation(body, req, scoped_session, channel, media)

    def run_generation(self, body, req, session, channel, media):
        try:
            self.infer(body, req, session, channel, media)
        except Cancelled:
            self.record_interrupted("cancelled")
            if self.adapter or (not self.streaming and not self.background):
                if self.record:
                    self.record.complete(dict(channel.base, status="cancelled"))
                self.failure(409, "Generation cancelled", error_code="cancelled")
                return
            result = dict(channel.base, status="cancelled")
            if self.record:
                self.record.complete(result)
            channel.event("response.incomplete", response=result)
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
                param = "input" if exc.code == "context_length_exceeded" else "max_output_tokens"
                details = dict(param=param, error_code=exc.code)
            elif isinstance(exc, ModelOutputError):
                code, message = 502, "Model output failed validation"
                details = dict(error_code=exc.code)
            elif isinstance(exc, EngineError):
                code, message = 503, "Native inference failed"
                traceback.print_exc()
            elif isinstance(exc, (ValueError, TypeError, KeyError, IndexError, AttributeError)):
                code, message = 400, str(exc)[:300]
            else:
                code, message = 500, "Inference service internal error."
                traceback.print_exc()
            self.record_interrupted("error_" + str(code), **details)
            if self.record and not self.record.done:
                result = channel.failed(message, details.get("error_code"))
                self.record.complete(result)
                if self.background:
                    channel.event("response.failed", response=result)
                elif not self.streaming and body.get("store", True):
                    self.server.saved.remove(self.record)
            if not self.background:
                self.failure(code, message, **details)
        finally:
            self.job.sink = None
            if self.background:
                self.server.dispatch.release(self.job)
                self.server.queue_sem.release()

    def infer(self, body, req, session, channel, media):
        worker = self.server.worker
        stream = body.get("stream", False)

        mode = self.headers.get("X-Qwen-Stream-Mode", "auto")
        if mode not in ("live", "validated", "auto"):
            raise ValueError("Invalid X-Qwen-Stream-Mode")
        structured = req["response_format"]["type"] != "text"
        defer = not self.background and (mode == "validated" or (mode == "auto" and structured))
        # For tool-enabled requests, hold the first few deltas only. Short invalid turns can
        # still fail before HTTP headers, while a long answer streams during generation.
        pending = []
        send = channel.send
        hold = stream and mode == "auto" and req.get("tools") and not defer and not self.background

        def flush():
            channel.send = send
            for packet, kind in pending:
                send(packet, kind)
            pending.clear()

        def buffered(packet, kind):
            pending.append((packet, kind))
            if len(pending) >= 24:
                flush()
                stack.enter_context(self.keepalive())

        def send_text(text):
            self.job.check()
            channel.text(text)
            if self.job.first_text is None and text.strip():
                self.job.first_text = time.monotonic() - self.arrived

        with ExitStack() as stack:

            def begin():
                if self.server.shutdown_event.is_set():
                    raise EngineError("Server is stopping")
                self.job.check()
                if self.record:
                    self.record.result = channel.base
                if stream:
                    if isinstance(self.adapter, compat.PolyStream):
                        self.adapter.job = self.job
                    self.job.sink = None if defer else channel
                    channel.on_tool_start = lambda: setattr(
                        self.job, "first_tool", time.monotonic() - self.arrived
                    )
                    channel.on_reasoning_start = lambda: setattr(
                        self.job, "first_reasoning", time.monotonic() - self.arrived
                    )
                    if self.background:
                        channel.start()
                    elif hold:
                        channel.send = buffered
                    elif not defer:
                        channel.on_start = lambda: stack.enter_context(self.keepalive())
                return self.job

            reply, finish, usage, stats = worker.chat(
                req,
                session,
                send_text if stream and not defer else None,
                self.heartbeat,
                on_validated=begin,
            )
        self.job.check()
        elapsed = time.monotonic() - self.arrived
        if (not stream or defer) and (reply.get("content") or "").strip():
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
        clean_reply = {k: v for k, v in reply.items() if not k.startswith("_")}
        if self.record:
            self.record.messages = self.record.messages + [clean_reply]
        channel.on_start = None
        if isinstance(self.adapter, compat.PolyStream):
            self.adapter.prompt = usage["prompt_tokens"]
        if hold:
            flush()
        if stream:
            channel.start()
        result = channel.finish(reply, finish, usage, stats)
        if not stream and not self.background:
            self.response(200, self.adapter.render(result) if self.adapter else result)
        self.record_metrics(
            input=stats.get("prompt_tokens", usage["prompt_tokens"]),
            requested_max=stats.get("requested_max_output_tokens"),
            effective_max=stats.get("effective_max_output_tokens"),
            cached=stats.get("prefix_reused", 0),
            output=stats.get("generated_tokens", usage["completion_tokens"]),
            effort=stats.get("effort"),
            finish=finish,
            images=stats.get("images", 0),
            stream=stream,
            store=body.get("store", True),
            thinking=stats.get("thinking_tokens"),
            prefill_ms=stats.get("engine_prefill_ms"),
            yielded=stats.get("prefill_yields", 0),
            drafts=stats.get("draft_offered", 0),
            accepted=stats.get("draft_accepted", 0),
            load_s=round(stats.get("load_seconds") or 0, 3),
            slot=self.job.slot,
            queue_s=round(self.job.wait, 3),
            first_text_s=round(first_text, 3) if first_text is not None else None,
            seconds=round(stats["request_seconds"], 3),
            tps=round(stats.get("decode_tps") or 0, 2),
        )


def main():
    p = argparse.ArgumentParser(description="Qwen4 OpenAI Responses API Production Server")
    p.add_argument("--host", default=os.getenv("QWEN_HOST", RUNTIME_CONFIG["server"]["host"]))
    p.add_argument("--port", type=int, default=int(os.getenv("QWEN_PORT", str(RUNTIME_CONFIG["server"]["port"]))))
    p.add_argument(
        "--api-keys-file",
        type=Path,
        default=Path(os.environ["QWEN_API_KEYS_FILE"]) if os.getenv("QWEN_API_KEYS_FILE")
        else repo_path(RUNTIME_CONFIG["paths"]["api_keys_file"]),
    )
    p.add_argument("--allow-anonymous", action="store_true", default=os.getenv("QWEN_ALLOW_ANONYMOUS") == "1")
    p.add_argument("--max-queue", type=int, default=int(os.getenv("QWEN_MAX_QUEUE", str(RUNTIME_CONFIG["server"]["max_queue"]))))
    p.add_argument("--cors-origins", default=os.getenv("QWEN_CORS_ORIGINS", RUNTIME_CONFIG["server"]["cors_origins"]))
    p.add_argument("--backend", choices=[RUNTIME_CONFIG["model"]["backend"]], default=RUNTIME_CONFIG["model"]["backend"])
    p.add_argument(
        "--context",
        type=int,
        default=None,
        help="fixed context per native sequence (0 = 1M; default: read from config/context.txt)",
    )
    p.add_argument(
        "--context-file",
        type=Path,
        default=CONTEXT_CONFIG_FILE,
        help="path to context length config file (default: config/context.txt)",
    )
    p.add_argument("--parallel", type=int, default=int(os.getenv("QWEN_PARALLEL", str(RUNTIME_CONFIG["server"]["parallel"]))), choices=range(1, 17))
    p.add_argument("--idle-seconds", type=int, default=RUNTIME_CONFIG["server"]["idle_seconds"])
    p.add_argument("--threads", type=int, default=int(os.getenv("QWEN_THREADS", str(RUNTIME_CONFIG["server"]["threads"]))))
    p.add_argument("--df2-screen-vocab", type=int, default=None, help="explicit DFlash2 screen vocabulary override for A/B experiments (0 = full vocabulary)")
    p.add_argument("--warm", action=argparse.BooleanOptionalAction, default=RUNTIME_CONFIG["server"]["warm"])
    args = p.parse_args()
    if not 0 <= args.threads <= 64 or args.idle_seconds < 0:
        p.error("invalid threads or idle time")
    if args.df2_screen_vocab is not None and args.df2_screen_vocab < 0:
        p.error("--df2-screen-vocab must be non-negative")
    if args.df2_screen_vocab is not None:
        os.environ["QWEN_DF2_SCREEN_VOCAB"] = str(args.df2_screen_vocab)
    context, context_source = resolve_context(args.context, path=args.context_file)

    digests = load_api_key_digests(
        keys_env=os.getenv("QWEN_API_KEYS", ""),
        single_env=os.getenv("QWEN_API_KEY", os.getenv("QWEN_LOCAL_KEY", "")),
        keys_file=args.api_keys_file,
    )
    allowed_hosts_env = os.getenv("QWEN_ALLOWED_HOSTS", "").strip()
    allowed_hosts = {h.strip() for h in allowed_hosts_env.split(",") if h.strip()} or None

    setup_production()
    verify_package()
    worker = LocalSession(args.backend, args.threads, context, slots=args.parallel)
    admin = os.environ.pop("QWEN_LOCAL_ADMIN", None)
    with Service(
        args.host,
        args.port,
        worker,
        api_key_digests=digests,
        allow_anonymous=args.allow_anonymous,
        allowed_hosts=allowed_hosts,
        cors_origins=args.cors_origins,
        max_queue=args.max_queue,
        idle=args.idle_seconds,
        admin=admin,
    ) as http:
        print(
            "listening",
            dict(
                host=args.host,
                port=http.server_port,
                config=str(CONFIG_FILE),
                context=worker.capacity,
                context_source=context_source,
                api_keys=len(digests),
                parallel=args.parallel,
                threads=args.threads,
                max_queue=args.max_queue,
                warm=args.warm,
            ),
            flush=True,
        )
        if MONITORING_CONFIG["enabled"]:
            http.ensure_monitor()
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
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
