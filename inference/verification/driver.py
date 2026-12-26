"""Runtime drivers for capturing same-precision state snapshots from the engine.

This is the runtime-side half of the state verification slice.  It only builds
deterministic command lines/environments and drives the local engine executable
(``poly_logits_dump`` or ``strata-poly``); all offline parsing and comparison
lives in ``verification.state_probe``.

Two capture paths are supported:

* patched engine probe: ``MOE_TURBO_STATE_PROBE_DIR`` (+ optional
  ``MOE_TURBO_STATE_PROBE_EVENTS=1``), emitting ``meta.json`` / ``state.bin`` /
  ``rows.bin`` and optional ``events.jsonl``;
* existing upstream protocol: ``strata-poly --serve`` with ``GEN`` followed by
  ``SAVE <path>`` (works without the patch, see ``session-compare``).
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

PROBE_DIR_ENV = "MOE_TURBO_STATE_PROBE_DIR"
PROBE_EVENTS_ENV = "MOE_TURBO_STATE_PROBE_EVENTS"
PROBE_MAX_EVENTS_ENV = "MOE_TURBO_STATE_PROBE_MAX_EVENTS"


class ProbeRunError(RuntimeError):
    """The engine failed or did not produce the expected capture artifacts."""


@dataclass(frozen=True)
class ProbeConfig:
    capture_dir: Path
    events: bool = False
    max_events: int | None = None


@dataclass(frozen=True)
class ProbeRun:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    capture_dir: Path
    logits_path: Path | None = None

    @property
    def meta_path(self) -> Path:
        return self.capture_dir / "meta.json"


def probe_environment(
    config: ProbeConfig, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.startswith("MOE_TURBO_STATE_PROBE_"):
            del env[key]
    env[PROBE_DIR_ENV] = str(config.capture_dir)
    env[PROBE_EVENTS_ENV] = "1" if config.events else "0"
    if config.max_events is not None:
        if config.max_events <= 0:
            raise ValueError("max_events must be positive")
        env[PROBE_MAX_EVENTS_ENV] = str(config.max_events)
    return env


def _id_list(tokens: Sequence[int]) -> str:
    if not tokens:
        raise ValueError("at least one token id is required")
    if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in tokens):
        raise ValueError("token ids must be non-negative integers")
    return ",".join(str(t) for t in tokens)


def logits_dump_command(
    executable: str | Path,
    model: str | Path,
    tokens: Sequence[int],
    *,
    out_dir: str | Path,
    decode: Sequence[int] = (),
    greedy: int = 0,
    kv: str = "fp16",
    max_context: int | None = None,
    prompt_batch: int = 1024,
    threads: int | None = None,
    events: bool = False,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a deterministic ``poly_logits_dump`` invocation.

    With neither ``decode`` nor ``greedy`` the whole prompt is fed (positions
    0..len-1) so the final state is at ``position == len(tokens)``.
    """
    if greedy < 0:
        raise ValueError("greedy must be >= 0")
    tokens = list(tokens)
    decode = list(decode)
    _id_list(tokens)
    if decode:
        _id_list(decode)
    needed = len(tokens) + len(decode) + greedy + 16
    ctx = max_context if max_context is not None else max(4096, needed)
    if len(tokens) + len(decode) + greedy > ctx:
        raise ValueError("prompt + decode + greedy exceed max_context")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(executable),
        str(model),
        "--tokens",
        _id_list(tokens),
        "--format",
        "raw",
        "--out",
        str(out / "logits.f32"),
        "--kv",
        kv,
        "--max-context",
        str(ctx),
        "--prompt-batch",
        str(prompt_batch),
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
    ]
    if decode:
        cmd.extend(["--decode", _id_list(decode)])
    if greedy:
        cmd.extend(["--greedy", str(greedy)])
    if not decode and not greedy:
        cmd.extend(["--eval-from", "0", "--eval-count", str(len(tokens))])
    if threads is not None:
        if threads < 0:
            raise ValueError("threads must be non-negative")
        cmd.extend(["--threads", str(threads)])
    if events:
        cmd.append("--no-graphs")
    cmd.extend(extra_args)
    return cmd


def run_logits_dump(
    executable: str | Path,
    model: str | Path,
    tokens: Sequence[int],
    *,
    config: ProbeConfig,
    out_dir: str | Path | None = None,
    decode: Sequence[int] = (),
    greedy: int = 0,
    kv: str = "fp16",
    max_context: int | None = None,
    prompt_batch: int = 1024,
    threads: int | None = None,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float | None = None,
) -> ProbeRun:
    config.capture_dir.mkdir(parents=True, exist_ok=True)
    logits_dir = Path(out_dir) if out_dir is not None else config.capture_dir / "logits_dump"
    cmd = logits_dump_command(
        executable,
        model,
        tokens,
        out_dir=logits_dir,
        decode=decode,
        greedy=greedy,
        kv=kv,
        max_context=max_context,
        prompt_batch=prompt_batch,
        threads=threads,
        events=config.events,
        extra_args=extra_args,
    )
    proc = subprocess.run(
        cmd,
        env=probe_environment(config, env),
        cwd=None if cwd is None else str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise ProbeRunError(
            f"poly_logits_dump exited {proc.returncode}: {_tail(proc.stderr)}"
        )
    if not (config.capture_dir / "meta.json").is_file():
        raise ProbeRunError(
            "poly_logits_dump finished without writing meta.json; "
            "is the engine built with upstream/patches/state-probe.patch?"
        )
    return ProbeRun(
        tuple(cmd),
        proc.returncode,
        proc.stdout,
        proc.stderr,
        config.capture_dir,
        logits_dir / "logits.f32",
    )


def tokens_command(
    executable: str | Path,
    model: str | Path,
    tokens: Sequence[int],
    *,
    max_new: int,
    kv: str = "fp16",
    max_context: int | None = None,
    events: bool = False,
    extra_args: Sequence[str] = (),
) -> list[str]:
    if max_new < 1:
        raise ValueError("max_new must be >= 1")
    tokens = list(tokens)
    _id_list(tokens)
    ctx = max_context if max_context is not None else max(4096, len(tokens) + max_new + 16)
    if len(tokens) + max_new > ctx:
        raise ValueError("prompt + max_new exceed max_context")
    cmd = [
        str(executable),
        "--model",
        str(model),
        "--tokens",
        _id_list(tokens),
        "--max-new",
        str(max_new),
        "--kv",
        kv,
        "--max-context",
        str(ctx),
        "--checkpoint-dtype",
        "f32",
        "--snap-dtype",
        "f32",
        "--no-draft",
        "--window",
        "1",
        "--lookup",
        "0",
    ]
    if events:
        cmd.append("--no-graphs")
    cmd.extend(extra_args)
    return cmd


def parse_token_csv(stdout: str) -> tuple[int, ...] | None:
    candidates: list[tuple[int, ...]] = []
    for line in stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        parts = text.split(",")
        try:
            values = tuple(int(part) for part in parts)
        except ValueError:
            continue
        if all(0 <= value < (1 << 31) for value in values):
            candidates.append(values)
    return candidates[-1] if candidates else None


def run_tokens(
    executable: str | Path,
    model: str | Path,
    tokens: Sequence[int],
    *,
    max_new: int,
    config: ProbeConfig,
    kv: str = "fp16",
    max_context: int | None = None,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float | None = None,
) -> tuple[ProbeRun, tuple[int, ...] | None]:
    config.capture_dir.mkdir(parents=True, exist_ok=True)
    cmd = tokens_command(
        executable,
        model,
        tokens,
        max_new=max_new,
        kv=kv,
        max_context=max_context,
        events=config.events,
        extra_args=extra_args,
    )
    proc = subprocess.run(
        cmd,
        env=probe_environment(config, env),
        cwd=None if cwd is None else str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise ProbeRunError(f"strata-poly exited {proc.returncode}: {_tail(proc.stderr)}")
    if not (config.capture_dir / "meta.json").is_file():
        raise ProbeRunError(
            "strata-poly finished without writing meta.json; "
            "is the engine built with upstream/patches/state-probe.patch?"
        )
    return (
        ProbeRun(tuple(cmd), proc.returncode, proc.stdout, proc.stderr, config.capture_dir),
        parse_token_csv(proc.stdout),
    )


def _tail(text: str, limit: int = 2000) -> str:
    return text if len(text) <= limit else "..." + text[-limit:]


class _LinePump:
    def __init__(self, stream: object) -> None:
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.thread = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self.thread.start()

    def _run(self, stream: object) -> None:
        try:
            for line in stream:  # type: ignore[union-attr]
                self.queue.put(line.rstrip("\r\n"))
        finally:
            self.queue.put(None)

    def read_until(self, prefixes: Sequence[str], timeout: float) -> list[str]:
        lines: list[str] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProbeRunError(f"timed out waiting for {prefixes}; got {lines[-8:]}")
            try:
                line = self.queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise ProbeRunError(
                    f"timed out waiting for {prefixes}; got {lines[-8:]}"
                ) from exc
            if line is None:
                raise ProbeRunError(
                    f"engine closed stdout before {prefixes}; got {lines[-8:]}"
                )
            lines.append(line)
            if any(line.startswith(prefix) for prefix in prefixes):
                return lines


@dataclass(frozen=True)
class SessionSaveRun:
    command: tuple[str, ...]
    tokens: tuple[int, ...]
    session_path: Path
    stdout_lines: tuple[str, ...]
    stderr: str
    returncode: int


def serve_command(
    executable: str | Path,
    model: str | Path,
    *,
    kv: str = "fp16",
    max_context: int = 4096,
    prompt_batch: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    cmd = [
        str(executable),
        "--model",
        str(model),
        "--serve",
        "--kv",
        kv,
        "--max-context",
        str(max_context),
        "--checkpoint-dtype",
        "f32",
        "--snap-dtype",
        "f32",
        "--no-draft",
        "--window",
        "1",
        "--lookup",
        "0",
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
    ]
    if prompt_batch is not None:
        cmd.extend(["--prompt-batch", str(prompt_batch)])
    cmd.extend(extra_args)
    return cmd


def run_session_save(
    executable: str | Path,
    model: str | Path,
    tokens: Sequence[int],
    *,
    max_new: int,
    session_path: str | Path,
    kv: str = "fp16",
    max_context: int = 4096,
    prompt_batch: int | None = None,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    ready_timeout: float = 120.0,
    request_timeout: float = 600.0,
    save_timeout: float = 120.0,
) -> SessionSaveRun:
    """Capture a state snapshot using the upstream ``SAVE`` session protocol.

    Requires no source patch: sends ``GEN`` greedily and then ``SAVE <path>``
    once the request has completed, using the exact conversation state held by
    the engine.
    """
    if max_new < 1:
        raise ValueError("max_new must be >= 1")
    tokens = list(tokens)
    _id_list(tokens)
    if len(tokens) + max_new > max_context:
        raise ValueError("prompt + max_new exceed max_context")
    session_path = Path(session_path)
    session_path.parent.mkdir(parents=True, exist_ok=True)
    if session_path.exists():
        session_path.unlink()
    cmd = serve_command(
        executable,
        model,
        kv=kv,
        max_context=max_context,
        prompt_batch=prompt_batch,
        extra_args=extra_args,
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=dict(os.environ if env is None else env),
        cwd=None if cwd is None else str(cwd),
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    pump = _LinePump(proc.stdout)
    stderr_chunks: deque[str] = deque()

    def pump_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)

    err_thread = threading.Thread(target=pump_stderr, daemon=True)
    err_thread.start()
    stdout_lines: list[str] = []
    try:
        ready = pump.read_until(("READY ",), ready_timeout)
        stdout_lines.extend(ready)
        proc.stdin.write(f"GEN {max_new} {_id_list(tokens)}\n")
        proc.stdin.flush()
        produced: list[int] = []
        while True:
            line = pump.queue.get(timeout=request_timeout)
            if line is None:
                raise ProbeRunError("engine closed stdout during GEN")
            stdout_lines.append(line)
            if line.startswith("T "):
                try:
                    produced.append(int(line.split()[1]))
                except (IndexError, ValueError) as exc:
                    raise ProbeRunError(f"invalid token line {line!r}") from exc
            elif line.startswith("DONE "):
                break
            elif line.startswith("ERR "):
                raise ProbeRunError(f"GEN failed: {line}")
        proc.stdin.write(f"SAVE {session_path}\n")
        proc.stdin.flush()
        save_lines: list[str] = []
        while True:
            line = pump.queue.get(timeout=save_timeout)
            if line is None:
                raise ProbeRunError("engine closed stdout during SAVE")
            stdout_lines.append(line)
            if line.startswith("SESSION "):
                continue
            save_lines.append(line)
            if line.startswith("SAVED "):
                break
            if line.startswith("SERR "):
                raise ProbeRunError(f"SAVE failed: {line}")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        err_thread.join(timeout=5)
    if not session_path.is_file():
        raise ProbeRunError(f"SAVE reported success but {session_path} is missing")
    return SessionSaveRun(
        tuple(cmd),
        tuple(produced),
        session_path,
        tuple(stdout_lines),
        "".join(stderr_chunks),
        proc.returncode if proc.returncode is not None else -1,
    )
