"""HTTP request ownership and the PolyStrata continuous-batch wire protocol."""

import array
import hashlib
import json
import queue
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from qwen_local.config import load_config
from qwen_local.lowbit_engine import BASE, MAX_CONTEXT, sample_args

RESUME_PREFILL = object()
RUNTIME_CONFIG = load_config()


class Cancelled(Exception):
    pass


class EngineError(RuntimeError):
    pass


@dataclass(eq=False)
class Turn:
    number: int = 0
    started: float = field(default_factory=time.monotonic)
    cancelled: threading.Event = field(default_factory=threading.Event)
    phase: str = "validating"
    slot: int | None = None
    wait: float = 0.0
    first_token: float | None = None
    first_text: float | None = None
    first_reasoning: float | None = None
    first_tool: float | None = None
    sink: object = None
    generated: int = 0
    thinking: int = 0
    prompt: int = 0
    prefilled: int = 0
    prefill_reused: int = 0
    effort: str = ""
    response_id: str = ""
    affinity: object = None
    scope: tuple = ()
    accounted: bool = False

    activity: Callable[["Turn", bool], None] | None = field(default=None, repr=False)

    def processing(self, running):
        if self.activity is not None:
            self.activity(self, running)

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled

    def status(self):
        return dict(
            request=self.number,
            slot=self.slot,
            phase=self.phase,
            input_tokens=self.prompt,
            prefilled=self.prefilled,
            prefill_reused=self.prefill_reused,
            prefill_computed=max(0, self.prefilled - self.prefill_reused),
            generated=self.generated,
            first_reasoning_s=self.first_reasoning,
            first_text_s=self.first_text,
            first_tool_s=self.first_tool,
            effort=self.effort,
            accounted=self.accounted,
            elapsed_seconds=round(time.monotonic() - self.started, 3),
        )


class Dispatch:
    def __init__(self, gate, slots=4):
        self.gate = gate
        self.slots = slots
        self.lock = threading.RLock()
        self.jobs = {}
        self.running = set()
        self.busy_since = None
        self.busy_seconds = 0.0
        self.sequence = 0
        self.last = None
        self.aborted_generated = 0
        self.aborted_prefilled = 0
        self.upload_slots = threading.BoundedSemaphore(2)

    def _activity(self, job, running):
        # Measure the union of native execution intervals across concurrent slots.
        with self.lock:
            if running:
                if not self.running:
                    self.busy_since = time.monotonic()
                self.running.add(job)
            elif job in self.running:
                self.running.remove(job)
                if not self.running:
                    self.busy_seconds += time.monotonic() - self.busy_since
                    self.busy_since = None

    def reserve(self):
        with self.lock:
            if self.gate.locked():
                raise EngineError("Model maintenance in progress")
            self.sequence += 1
            job = Turn(self.sequence, activity=self._activity)
            self.jobs[job.number] = job
            return job

    def release(self, job):
        with self.lock:
            job.processing(False)
            removed = self.jobs.pop(job.number, None)
            if removed is not None and not removed.accounted:
                self.aborted_generated += max(0, int(removed.generated or 0))
                self.aborted_prefilled += max(
                    0, int(removed.prefilled or 0) - int(removed.prefill_reused or 0)
                )

    def maintenance(self):
        with self.lock:
            return not self.jobs and self.gate.acquire(False)

    def record(self, summary):
        with self.lock:
            self.last = summary

    def status(self):
        with self.lock:
            jobs = [j.status() for j in self.jobs.values()]
            return dict(
                policy="native_batch_fifo",
                processing=len(self.running),
                active_seconds=self.busy_seconds + (
                    time.monotonic() - self.busy_since if self.running else 0.0
                ),
                slots=self.slots,
                in_use=len(jobs),
                queued=sum(j["phase"] == "queued" for j in jobs),
                active=jobs,
                last=self.last,
                aborted_generated=self.aborted_generated,
                aborted_prefilled=self.aborted_prefilled,
            )


@dataclass(eq=False)
class Frame:
    job: Turn
    limit: int
    events: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    drained: threading.Event = field(default_factory=threading.Event)
    prefill: list | None = None
    prefixes: tuple = ()
    can_suspend: bool = False
    suspended: bool = False
    yield_sent: bool = False
    cuts: int = 0
    original_reused: int | None = None
    prior_ms: float = 0
    resumed: bool = False
    stopping: bool = False
    sent_stop: bool = False
    count: int = 0

    @property
    def admission_cost(self):
        """Reserve a bounded output budget while retaining the real limit."""
        reserve = RUNTIME_CONFIG["native"]["admission_output_reserve_tokens"]
        return min(self.limit, reserve)


class NativeBatch:
    def __init__(self, proc, slots):
        self.proc = proc
        self.solo = slots == 1
        self.cv = threading.Condition()
        self.free = deque(range(slots))
        self.affinity = {}
        self.prefixes = {}
        self.waiting = deque()
        self.live = {}
        self.admission = None
        self.fault = None
        self.peak = 0
        self.closing = False
        self.last_progress = time.monotonic()
        self.consecutive_capacity_errors = 0
        self.active_budget = MAX_CONTEXT + 98304
        self.native_stats = {}
        self.native_prefill = {}
        self.reader = threading.Thread(target=self._read, name="poly-batch-reader", daemon=True)
        self.reader.start()

    def status(self):
        with self.cv:
            stalled = time.monotonic() - self.last_progress if self.live else 0
            timeout = RUNTIME_CONFIG["native"]["progress_timeout_seconds"]
            if self.live and stalled > timeout and not self.fault:
                self._fail(f"No native progress for {timeout} seconds")
            return dict(
                native_active=len(self.live),
                native_queue=len(self.waiting),
                native_peak_decode=self.peak,
                native_fault=self.fault is not None,
                native_stalled_s=round(stalled, 2),
                native_failure=self.fault,
                active_token_budget=self.active_budget,
                native_last_decode=self.native_stats,
                native_last_prefill=self.native_prefill,
            )

    def _write(self, header, payload=None):
        try:
            self.proc.stdin.write(header.encode("ascii"))
            if payload is not None:
                self.proc.stdin.write(payload)
            self.proc.stdin.flush()
        except OSError as exc:
            self._fail("Native input pipe closed")
            raise EngineError(self.fault) from exc

    def _finish(self, frame, result):
        frame.job.processing(False)
        self.live.pop(frame.job.slot)
        if frame is self.admission:
            self.admission = None
        slot = frame.job.slot
        self.affinity.pop(slot, None)
        self.prefixes.pop(slot, None)
        if isinstance(result, dict) and result["finish"] != "cancel" and not frame.stopping:
            self.affinity[slot] = frame.job.affinity
            self.prefixes[slot] = frame.prefixes
            self.free.append(slot)
        else:
            self.free.appendleft(slot)
        frame.events.put(result)
        frame.drained.set()
        self.cv.notify_all()

    def _fail(self, reason):
        with self.cv:
            if not self.fault:
                self.fault = reason
                if not self.closing:
                    print("native failure", reason, flush=True)
            for frame in list(self.live.values()):
                self._finish(frame, EngineError(reason))
            self.cv.notify_all()

    def _stop(self, frame):
        with self.cv:
            if frame.drained.is_set() or frame.sent_stop:
                return
            frame.stopping = True
            if self.solo:
                frame.sent_stop = True
                self._write("STOP\n")
                return
            if frame.suspended:
                self._write(f"BDROP {frame.job.slot}\n")
                self._finish(frame, Cancelled())
                return
            if frame is self.admission and not frame.resumed:
                return
            frame.sent_stop = True
            prefill_stop = "STOP\n" if frame is self.admission and not frame.prefill else ""
            self._write(prefill_stop + f"BSTOP {frame.job.slot}\n")

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.last_progress = time.monotonic()
                if line.startswith(b"TTRACE "):
                    ev = json.loads(line[7:])
                    kind = ev.get("kind", "")
                    # Solo and batch requests both emit TTRACE events. Keep the latest
                    # decode window (or finished request summary) for monitoring; the
                    # gateway never blocks the inference path to collect these counters.
                    if kind == "decode_window":
                        if ev.get("batch"):
                            self.peak = max(self.peak, ev.get("active_slots", 0))
                        self.native_stats = {
                            k: ev[k]
                            for k in (
                                "tokens",
                                "total_generated",
                                "steps",
                                "active_slots",
                                "solo_df2",
                                "dur_ms",
                                "drafts_offered",
                                "drafts_accepted",
                                "gpu_experts",
                                "cpu_experts",
                                "tmac_cpu_experts",
                                "expert_cache_hits",
                                "expert_cache_misses",
                                "htod_bytes",
                                "htod_count",
                                "cpu_ms",
                                "route_wait_ms",
                                "stage_wait_ms",
                                "wide_cap",
                                "wide_backoffs",
                            )
                            if k in ev
                        }
                    elif kind == "prefill_chunk":
                        self.native_prefill = {
                            k: ev[k]
                            for k in (
                                "tokens_done",
                                "chunk_tokens",
                                "dur_ms",
                                "gpu_experts",
                                "cpu_experts",
                                "tmac_cpu_experts",
                                "htod_bytes",
                                "htod_count",
                                "cpu_ms",
                                "route_wait_ms",
                                "stage_wait_ms",
                                "reused",
                                "slice_chunk",
                                "slice_ewma_ms",
                            )
                            if k in ev
                        }
                        self.native_prefill["kind"] = "prefill_chunk"
                    elif kind == "request_done":
                        self.native_stats = {
                            k: ev[k]
                            for k in (
                                "gpu_experts",
                                "cpu_experts",
                                "tmac_cpu_experts",
                                "batch_cached",
                                "batch_staged",
                                "swapped_experts",
                                "ahead_sent",
                                "ahead_used",
                                "htod_bytes",
                                "htod_count",
                                "cpu_ms",
                                "route_wait_ms",
                                "stage_wait_ms",
                                "prompt_tokens",
                                "reused",
                                "prompt_read",
                                "prompt_ms",
                                "generated",
                                "decode_ms",
                                "drafts_offered",
                                "drafts_accepted",
                                "finish",
                            )
                            if k in ev
                        }
                        if ev.get("batch"):
                            self.peak = max(self.peak, ev.get("active_slots", 0))
                        self.native_stats["kind"] = "request_done"
                    continue
                with self.cv:
                    self._route(line.split())
        except Exception as exc:
            self._fail(f"Native protocol error ({type(exc).__name__}: {exc})")
        finally:
            self._fail(f"Native output closed (exit={self.proc.poll()})")

    def _route(self, fields):
        if not fields:
            return
        op = fields[0]
        if op in (b"CSTAT", b"INFO"):
            return
        f = self.live[int(fields[1])] if op in (b"BT", b"BDONE") else self.admission
        if op == b"ERR":
            reason = b" ".join(fields[1:]).decode("utf8", "replace")[:250]
            print("native error", reason, flush=True)
            if "vram" in reason.lower() or "host kv" in reason.lower():
                self.consecutive_capacity_errors += 1
            if f is None or any(
                token in reason.lower()
                for token in (
                    "fatal gpu",
                    "cudaerrormemoryallocation",
                    "out of memory",
                    "cudamemgetinfo:",
                    "illegal memory access",
                    "context is destroyed",
                    "device-side assert",
                )
            ):
                raise EngineError(reason)
            self._finish(f, EngineError(reason))
            if self.consecutive_capacity_errors >= 2:
                self.fault = "Repeated native capacity failure"
                self.cv.notify_all()
        elif op == b"YIELDED":
            if not f or f.job.slot != int(fields[1]) or f.count:
                raise EngineError("Invalid prefill checkpoint")
            f.job.prefilled = int(fields[2])
            f.prior_ms += float(fields[3])
            if f.original_reused is None:
                f.original_reused = int(fields[4])
            f.cuts += 1
            f.resumed = False
            f.job.processing(False)
            f.suspended = True
            f.yield_sent = False
            self.admission = None
            if f.stopping:
                self._write(f"BDROP {f.job.slot}\n")
                self._finish(f, Cancelled())
            else:
                f.events.put(RESUME_PREFILL)
            self.cv.notify_all()
        elif op == b"RESUME":
            f.resumed = True
            f.job.prefill_reused = int(fields[1])
            f.job.prefilled = int(fields[1])
            if f.stopping:
                self._stop(f)
        elif op == b"PP":
            f.job.prefilled = int(fields[1])
        elif op in (b"T", b"BT"):
            f.count += 1
            if not f.stopping:
                f.events.put(int(fields[-1]))
        elif op == b"DONE":
            f.prefill = fields
            if self.solo:
                self.consecutive_capacity_errors = 0
                drafts = (int(fields[7]), int(fields[6])) if len(fields) > 7 else (0, 0)
                self._complete(f, fields[5], int(fields[1]), float(fields[4]), drafts)
        elif op == b"BADM":
            self.consecutive_capacity_errors = 0
            if f.job.slot != int(fields[1]) or not f.prefill or int(f.prefill[2]) != f.job.prompt:
                raise EngineError("Invalid admission summary")
            self.admission = None
            if int(fields[2]):
                self.cv.notify_all()
            else:
                self._complete(f, f.prefill[5], int(f.prefill[1]), float(f.prefill[4]))
        elif op == b"BDONE":
            drafts = (0, 0)
            if len(fields) > 5 and fields[5].startswith(b"drafts="):
                drafts = tuple(map(int, fields[5][7:].split(b":")))
            self._complete(f, fields[3], int(fields[2]), float(fields[4]), drafts)
        else:
            raise EngineError(f"Unexpected native opcode {op[:32]!r}")

    def _complete(self, f, finish, count, ms, drafts=(0, 0)):
        if count != f.count or (finish == b"length" and count < f.limit and not f.stopping):
            self._finish(f, EngineError(f"Native generation ended early ({count}/{f.limit})"))
            return
        self._finish(
            f,
            dict(
                finish=finish.decode(),
                prefix_reused=int(f.prefill[8]) if f.original_reused is None else f.original_reused,
                prefill_yields=f.cuts,
                engine_prefill_ms=float(f.prefill[3]) + f.prior_ms,
                engine_decode_ms=ms,
                draft_offered=drafts[0],
                draft_accepted=drafts[1],
                slot=f.job.slot,
            ),
        )

    def _enter(self, f, header, payload, tick):
        job = f.job
        queued = time.monotonic()
        job.phase = "queued"
        with self.cv:
            self.waiting.append(f)
        try:
            while True:
                job.check()
                if tick:
                    tick()
                with self.cv:
                    if self.fault or self.closing:
                        raise EngineError(self.fault or "Engine is stopping")
                    front = self.waiting[0]
                    used = sum(other.job.prompt + other.admission_cost for other in self.live.values())
                    if not front.suspended and (
                        not self.free or used + front.job.prompt + front.admission_cost > self.active_budget
                    ):
                        front = next((w for w in self.waiting if w.suspended), None)
                    current = self.admission
                    if (
                        front is f
                        and current
                        and current.can_suspend
                        and current.resumed
                        and not current.yield_sent
                        and not current.stopping
                    ):
                        remaining = current.job.prompt - current.job.prefilled
                        if remaining > 16384 and job.prompt - job.prefilled < remaining // 2:
                            current.yield_sent = True
                            self._write(f"BYIELD {current.job.slot}\n")
                    if front is f and current is None:
                        self.waiting.remove(f)
                        if f.suspended:
                            if self.live.get(job.slot) is not f:
                                raise EngineError("Suspended request lost its slot")
                            f.suspended = False
                        else:

                            def affinity(slot):
                                previous = self.prefixes.get(slot, ())
                                matched = 0
                                for a, b in zip(previous, f.prefixes):
                                    if a != b:
                                        break
                                    matched += 1
                                return (
                                    bool(job.affinity and job.affinity == self.affinity.get(slot)),
                                    matched,
                                )

                            job.slot = max(self.free, key=affinity)
                            self.free.remove(job.slot)
                        if not self.live:
                            self.last_progress = time.monotonic()
                        self.live[job.slot] = self.admission = f
                        job.wait += time.monotonic() - queued
                        job.phase = "prefill"
                        job.processing(True)
                        self._write(header.format(slot=job.slot), payload)
                        return
                    self.cv.wait(0.1)
        finally:
            with self.cv:
                if f in self.waiting:
                    self.waiting.remove(f)
                    self.cv.notify_all()

    def generate(self, job, ids, args, output, turn_at, tick):
        job.prompt, job.effort = len(ids), args.effort
        f = Frame(job, args.max_new, can_suspend=not args.pictures and not self.solo)
        payload = ids if isinstance(ids, array.array) and ids.typecode == "i" else array.array("i", ids)
        if not args.pictures:
            h = hashlib.blake2s(digest_size=12)
            h.update(repr(job.scope).encode())
            pieces = []
            at = 0
            for end in (256, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072):
                if end > len(payload):
                    break
                h.update(memoryview(payload)[at:end])
                pieces.append(h.digest())
                at = end
            f.prefixes = tuple(pieces)
        fields = " ".join(f"{k}={v}" for k, v in sample_args(args).items())
        if args.serial_tools:
            if self.proc.engine_info.get("serial_tools") != "1":
                raise EngineError("The installed engine lacks serial-tool boundaries")
            fields += " one_tool=1"
        if turn_at and 0 < turn_at < len(ids):
            fields += f" turn_at={turn_at}"
        left = 0
        try:
            while (
                left < min(32768, len(payload) - 3)
                and payload[left] == 248045
                and payload[left + 1] == 8678
            ):
                left = payload.index(248046, left) + 2
                if left >= 512:
                    break
        except ValueError:
            left = 0
        if 512 <= left < min(len(payload), 32768) and (not args.pictures or 248056 not in payload[:left]):
            fields += f" prefix_at={left}"
        with (
            tempfile.TemporaryDirectory(dir=BASE, prefix="img-") if args.pictures else nullcontext() as folder
        ):
            if args.pictures:
                path = Path(folder) / "input.sve"
                with path.open("wb") as dest:
                    for picture in args.pictures:
                        dest.write(picture.record)
                fields += " image_pad=248056 " + path.relative_to(BASE.parent).as_posix()
            if self.solo:
                mode = "GENI" if args.pictures else "GEN"
                header = f"{mode} {args.max_new} {fields} bin={len(ids)}\n"
            else:
                mode = "BGENI" if args.pictures else "BGEN"
                header = f"{mode} {{slot}} {args.max_new} {fields} bin={len(ids)}\n"
            self._enter(f, header, payload, tick)
            start = time.perf_counter()
            try:
                while True:
                    job.check()
                    if tick:
                        tick()
                    try:
                        item = f.events.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is RESUME_PREFILL:
                        self._enter(f, header, payload, tick)
                        continue
                    if isinstance(item, Exception):
                        raise item
                    if isinstance(item, dict):
                        if item["finish"] == "cancel":
                            raise Cancelled
                        return dict(output.result(start), **item)
                    output.token(item)
            finally:
                if not f.drained.is_set():
                    self._stop(f)
                    if not f.drained.wait(RUNTIME_CONFIG["native"]["cancel_ack_timeout_seconds"]):
                        raise EngineError(f"No cancellation acknowledgement for slot {job.slot}")
