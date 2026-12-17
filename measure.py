"""Run the local CLI and sample Windows process and whole-device resource use."""

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


class VideoMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("free", ctypes.c_uint64), ("used", ctypes.c_uint64)]


def check(result):
    if result != 0:
        raise RuntimeError(f"NVML return code {result}")


def main():
    name = sys.argv[1]
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    base = folder / name
    nvml = ctypes.WinDLL("nvml.dll")
    check(nvml.nvmlInit_v2())
    device = ctypes.c_void_p()
    check(nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)))
    memory = VideoMemory()
    check(nvml.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory)))
    stats = {
        "card_before_mib": memory.used >> 20,
        "peak_card_mib": 0,
        "min_available_mib": 10**6,
        "peak_rss_mib": 0,
        "read_bytes": 0,
        "write_bytes": 0,
        "command": sys.argv[2:],
        "overrides": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("QWEN_KV_", "QWEN_CPU_", "QWEN_OVERLAY_", "QWEN_HOT_", "STRATA_POLY_"))
            or k in ("QWEN_POLY_EXE", "QWEN_HOT_RAM", "STRATA_PLE_CACHE_ROWS", "STRATA_READ_AHEAD")
        },
    }
    drives = psutil.disk_io_counters(perdisk=True)
    timeline = base.with_suffix(".samples.jsonl")
    timeline.write_text("", encoding="utf8")
    sample_at = 0
    start = time.perf_counter()
    with base.with_suffix(".log").open("wb") as out:
        program = sys.argv[3] if sys.argv[2] == "--program" else "run.py"
        args = sys.argv[4:] if sys.argv[2] == "--program" else sys.argv[2:]
        entry = (
            ["-m", "evals." + program[:-3]]
            if program in ("bench_agent.py", "bench_context.py", "live_agent.py", "long_code.py")
            else [program]
        )
        cmd = [sys.executable, "-X", "utf8", "-u", *entry, *args, "--result", str(base.with_suffix(".json"))]
        server = None
        if program == "live_agent.py":
            from local import get

            state = get()
            if (
                not state
                or state.get("version") != "qwen4-local/1"
                or state.get("state") not in ("idle", "ready")
            ):
                raise RuntimeError("Expected an idle or ready local service")
            server = psutil.Process(state["pid"])
            stats["api_initial_context"] = state["context"]
            stats["api_version"] = state["version"]
            stats["engine"] = json.loads((folder.parent / "native/build-info.json").read_bytes())[
                "installed_sha256"
            ]
            stats["overrides"] = {}
        child = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=folder.parent)
        process = psutil.Process(child.pid)
        report = base.with_suffix(".resources.json")
        while child.poll() is None:
            try:
                # Windows' venv redirector keeps a tiny parent process alive.
                if process.pid == child.pid:
                    workers = process.children()
                    if workers:
                        process = workers[0]
                tree = [process] + process.children(recursive=True)
                if server:
                    tree.extend([server, *server.children(recursive=True)])
                memories = [worker.memory_info() for worker in tree]
                rss = sum(mem.rss for mem in memories)
                faults = sum(mem.num_page_faults for mem in memories)
                ios = [worker.io_counters() for worker in tree]
            except psutil.NoSuchProcess:
                continue
            check(nvml.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory)))
            stats.update(
                peak_card_mib=max(stats["peak_card_mib"], memory.used >> 20),
                min_available_mib=min(stats["min_available_mib"], psutil.virtual_memory().available >> 20),
                peak_rss_mib=max(stats["peak_rss_mib"], rss >> 20),
                read_bytes=max(stats["read_bytes"], sum(io.read_bytes for io in ios)),
                write_bytes=max(stats["write_bytes"], sum(io.write_bytes for io in ios)),
                seconds=round(time.perf_counter() - start, 2),
                page_faults=max(stats.get("page_faults", 0), faults),
            )
            if stats["seconds"] >= sample_at:
                sample_at = stats["seconds"] + 2
                stats["system_disk_read_mib"] = {
                    k: (v.read_bytes - drives[k].read_bytes) >> 20
                    for k, v in psutil.disk_io_counters(perdisk=True).items()
                    if k in drives
                }
                point = dict(
                    t=stats["seconds"],
                    gpu=memory.used >> 20,
                    rss=rss >> 20,
                    free=psutil.virtual_memory().available >> 20,
                    faults=faults,
                    read=stats["system_disk_read_mib"],
                )
                if server:
                    current = get()
                    if current:
                        point.update(
                            state=current["state"],
                            generation=current["generation"],
                            progress=current["progress"],
                            success=current["counters"]["success"],
                        )
                with timeline.open("a", encoding="utf8") as file:
                    file.write(json.dumps(point) + "\n")
            report.write_text(json.dumps(stats, indent=2), encoding="utf8")
            time.sleep(0.25)
        stats["exit_code"] = child.wait()
        stats["seconds"] = time.perf_counter() - start
        report.write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats))
    raise SystemExit(stats["exit_code"])


if __name__ == "__main__":
    main()
