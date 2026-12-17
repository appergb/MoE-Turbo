"""Stage and activate checked files in the existing Windows installation at an idle boundary."""

import hashlib
import json
import os
import shutil
import subprocess
import time

from local import get
from qwen_local.lowbit_engine import (
    COMMUNITY,
    EDITION,
    MAX_CONTEXT,
    model_path,
    verify_package,
)
from setup_tools.portable import NAME, ROOT

LIVE = ROOT / "release" / NAME
CONTROL = LIVE / "Qwen4.cmd"
REPORT = ROOT / "results" / "deployment.json"
FILES = (
    "lowbit/poly/qwen4-sm89.exe",
    "lowbit/poly/profiles/heretic-v3-q4k-pure.prof",
    "lowbit/poly/ple-cache-q4k.bin",
    "native/build-info.json",
    "native/qwen4-sm89.patch",
    "local.py",
    "serve.py",
    "desktop.py",
    "client_example.py",
    "DEPLOYMENT.md",
    "qwen_local/edition.json",
    "qwen_local/package.json",
    "qwen_local/api_protocol.py",
    "qwen_local/dispatch.py",
    "qwen_local/streaming.py",
    "qwen_local/lowbit_engine.py",
    "qwen_local/response_store.py",
    "qwen_local/inputs.py",
    "qwen_local/session.py",
    "qwen_local/chat.py",
    "qwen_local/subagent.py",
    "setup_tools/fetch_lowbit.py",
)


def replace(src, dst):
    tmp = dst.with_suffix(dst.suffix + ".incoming")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, tmp)
    with tmp.open("rb") as copied, src.open("rb") as original:
        if hashlib.file_digest(copied, "sha256").digest() != hashlib.file_digest(original, "sha256").digest():
            raise RuntimeError("Incomplete copy of " + src.name)
    tmp.replace(dst)


def start():
    subprocess.run(
        [str(CONTROL), "start", "--parallel", "1", "--idle-seconds", "0"], cwd=LIVE, check=True, timeout=420
    )
    state = get()
    if (
        not state
        or not state["loaded"]
        or state["native_fault"]
        or not state["lan"]["url"].startswith("http://")
    ):
        raise RuntimeError("LAN service failed to start")
    return state


def stop():
    status = get()
    if not status:
        return
    if status["inference"]["in_use"] or status["native_active"] or status["native_queue"]:
        raise RuntimeError("Busy, keep live traffic uninterrupted and defer deployment")
    subprocess.run([str(CONTROL), "stop"], cwd=LIVE, check=True, timeout=60)


def deploy():
    for file in FILES:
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
    archive.mkdir()
    for file in FILES:
        if (LIVE / file).is_file():
            replace(LIVE / file, archive / file)
    stop()
    try:
        for file in FILES:
            replace(ROOT / file, LIVE / file)
        state = start()
        digest = json.loads((ROOT / "native/build-info.json").read_bytes())["installed_sha256"]
        if (
            state["edition"] != EDITION
            or state["engine_sha256"] != digest
            or state["context"] != MAX_CONTEXT
            or state["parallel"] != 1
            or state.get("effort") != "xhigh"
        ):
            raise RuntimeError("Unexpected worker identity or capacity")
    except Exception:
        stop()
        for file in FILES:
            if (archive / file).exists():
                replace(archive / file, LIVE / file)
        if not (archive / "qwen_local/edition.json").exists() and EDITION != "original":
            raise RuntimeError("Legacy deployment expected the original edition")
        start()
        raise
    report = {
        k: state[k]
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
            "lan",
        )
    }
    report.update(previous=archive.name, activated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    replace(ROOT / "setup_tools/portable.md", LIVE / "README.md")
    if COMMUNITY:
        for name in ("LICENSE", "NOTICE.txt", "README.md"):
            replace(model_path("q4").parent / name, LIVE / "licenses/Heretic-v3" / name)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf8")
    replace(REPORT, REPORT.with_name("deployment-" + EDITION + ".json"))
    print(report, flush=True)


if __name__ == "__main__":
    deploy()
