"""Atomic hot-swap deployer for the live Windows RTX 4070 production directory with automatic rollback."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from local import get
from qwen_local.lowbit_engine import (
    COMMUNITY,
    CONTEXT_CONFIG_FILE,
    EDITION,
    MAX_CONTEXT,
    executable,
    model_path,
    resolve_context,
    verify_package,
)

ROOT = Path(__file__).resolve().parents[1]
NAME = "Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64" if COMMUNITY else "Qwen4-35B-A3B-UD-Q4_K_M-Win64"
LIVE = Path(os.getenv("QWEN_LIVE_DIR", str(ROOT / "release" / NAME)))
CONTROL = LIVE / "Qwen4.cmd"
REPORT = ROOT / "results" / "deployment.json"
STATIC_FILES = (
    "lowbit/poly/profiles/heretic-v3-q4k-pure.prof",
    "lowbit/poly/ple-cache-q8.bin",
    "native/build-info.json",
    "native/qwen4-sm89.patch",
    "native/PolyStrata-LICENSE",
    "Qwen4.cmd",
    "local.py",
    "serve.py",
    "client_example.py",
    "DEPLOYMENT.md",
    "config.md",
    "benchmarks/agent_e2e.py",
    "deploy/Watchdog-Server.ps1",
    "deploy/Install-WindowsProduction.ps1",
    "deploy/Verify-Production.py",
    "qwen_local/__init__.py",
    "qwen_local/config.py",
    "qwen_local/edition.json",
    "qwen_local/package.json",
    "qwen_local/api_protocol.py",
    "qwen_local/compat.py",
    "qwen_local/polystrata.py",
    "qwen_local/conversations.py",
    "qwen_local/dashboard.py",
    "qwen_local/dispatch.py",
    "qwen_local/streaming.py",
    "qwen_local/lowbit_engine.py",
    "qwen_local/response_store.py",
    "qwen_local/inputs.py",
    "qwen_local/vision.py",
    "qwen_local/extract.py",
    "qwen_local/session.py",
    "qwen_local/chat.py",
    "setup_tools/fetch_lowbit.py",
)


def selected_engine() -> Path:
    """Select one architecture-specific native binary for this deployment host."""
    candidate = executable()
    if candidate.is_file():
        return candidate
    binaries = sorted((ROOT / "lowbit" / "poly").glob("qwen4-sm*.exe"))
    if len(binaries) == 1:
        return binaries[0]
    if not binaries:
        raise FileNotFoundError("No lowbit/poly/qwen4-sm*.exe native engine found")
    raise RuntimeError(
        "Multiple native engines found. Set QWEN_CUDA_ARCH or QWEN_POLY_EXE before deployment."
    )


def deployment_files(engine: Path) -> tuple[str, ...]:
    try:
        engine_name = str(engine.relative_to(ROOT))
    except ValueError:
        raise RuntimeError("Selected native engine must be inside the repository") from None
    return (engine_name, *STATIC_FILES)


def replace(src: Path, dst: Path):
    tmp = dst.with_suffix(dst.suffix + ".incoming")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, tmp)
    with tmp.open("rb") as copied, src.open("rb") as original:
        if hashlib.file_digest(copied, "sha256").digest() != hashlib.file_digest(original, "sha256").digest():
            raise RuntimeError("Incomplete copy of " + src.name)
    tmp.replace(dst)


def start():
    subprocess.run(
        [str(CONTROL), "start"], cwd=LIVE, check=True, timeout=420
    )
    state = get("/health")
    if not state or not state.get("loaded") or state.get("native_fault"):
        raise RuntimeError("Production Responses API service failed to start")
    return state


def stop():
    status = get("/health")
    if not status:
        return
    if (status.get("inference") or {}).get("in_use") or status.get("native_active") or status.get("native_queue"):
        raise RuntimeError("Busy, keep live traffic uninterrupted and defer deployment")
    subprocess.run([str(CONTROL), "stop"], cwd=LIVE, check=True, timeout=60)


def deploy():
    engine = selected_engine()
    files = deployment_files(engine)
    with engine.open("rb") as stream:
        engine_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for file in files:
        src = ROOT / file
        if not src.is_file():
            raise FileNotFoundError(src)
        if src.suffix == ".py":
            compile(src.read_bytes(), file, "exec")
    verify_package()
    for key in ("q4", "q4-ple"):
        src = model_path(key)
        path = LIVE / src.relative_to(ROOT)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, path)
        elif not path.samefile(src) and path.stat().st_size != src.stat().st_size:
            raise RuntimeError("Conflicting weight in live folder")
    archive = LIVE.with_name(LIVE.name + ".previous") / time.strftime("engine-%Y%m%d-%H%M%S")
    archive.mkdir(parents=True, exist_ok=True)
    for file in files:
        if (LIVE / file).is_file():
            replace(LIVE / file, archive / file)
    stop()
    try:
        for file in files:
            replace(ROOT / file, LIVE / file)
        live_ctx_cfg = LIVE / "config" / "context.txt"
        if not live_ctx_cfg.is_file() and CONTEXT_CONFIG_FILE.is_file():
            replace(CONTEXT_CONFIG_FILE, live_ctx_cfg)
        state = start()
        expected_ctx = resolve_context(path=live_ctx_cfg)[0] or MAX_CONTEXT
        if (
            state["edition"] != EDITION
            or state["engine_sha256"] != engine_digest
            or state["context"] != expected_ctx
            or state["parallel"] != 1
        ):
            raise RuntimeError("Unexpected worker identity or capacity")
    except Exception:
        stop()
        for file in files:
            if (archive / file).exists():
                replace(archive / file, LIVE / file)
        start()
        raise
    report = {
        k: state.get(k)
        for k in (
            "pid",
            "worker_pid",
            "edition",
            "context",
            "quantization",
            "ple",
            "kv_format",
            "kv_index",
            "engine_sha256",
            "engine_revision",
            "parallel",
            "load_seconds",
            "warm_seconds",
            "generation",
        )
    }
    report.update(previous=archive.name, activated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    replace(ROOT / "DEPLOYMENT.md", LIVE / "DEPLOYMENT.md")
    if COMMUNITY:
        for name in ("LICENSE", "NOTICE.txt", "README.md"):
            cand = model_path("q4").parent / name
            if cand.is_file():
                replace(cand, LIVE / "licenses/Heretic-v3" / name)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    replace(REPORT, REPORT.with_name("deployment-" + EDITION + ".json"))
    print(report, flush=True)


if __name__ == "__main__":
    deploy()
