"""Project identical temporal fixtures on the native and standalone CPU readers."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from contextlib import closing
from pathlib import Path
from threading import Event

from PIL import Image

from inference.placement.plan import Plan
from verification.provider.video_fixture import color_changes
from windows.launch.composition import Application
from windows.setup.vision.paths import cpu_vision_exe
from windows.setup.vision.selection import select_reader


def fixtures():
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (230, 15, 26)).save(buf, "PNG")
    yield "red", "image/png", buf.getvalue()
    yield "red-repeat", "image/png", buf.getvalue()
    yield "red-blue", "video/mp4", color_changes("red", "blue")
    yield "blue-red", "video/mp4", color_changes("blue", "red")


def compare(app: Application) -> dict:
    native = select_reader(app.root, "poly", app.exe)
    portable = select_reader(app.root, "llama-cpu", None)
    if not native or native == portable or portable != cpu_vision_exe(app.root):
        raise RuntimeError("Two independent readers with temporal video support are required")
    app.verify("encoder", "weights", "vision")
    samples = tuple(fixtures())
    runs = {}
    for backend, executable in (("poly", native), ("llama-cpu", portable)):
        plan = Plan(backend=backend, draft="off", window=1, threads=6, strategy="baseline")
        results = {}
        runs[backend] = {
            "binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "samples": results,
        }
        with closing(app.vision(plan)) as reader:
            for name, mime, data in samples:
                kind = mime.split("/")[0]
                source = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
                msg = {"role": "user", "content": [{"type": kind, "source": source}]}
                with reader.project([msg], Event()) as projection:
                    if not projection.file or not projection.counts or min(projection.counts) < 1:
                        raise RuntimeError("No visual tokens")
                    path = Path(projection.file)
                    with path.open("rb") as handle:
                        results[name] = {
                            "embedding_sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
                            "counts": list(projection.counts),
                        }
                if path.exists():
                    raise RuntimeError("Temporary projection survived the request")
    first = runs["poly"]["samples"]
    same = first == runs["llama-cpu"]["samples"]
    replay = first["red"] == first["red-repeat"]
    temporal = (
        first["red-blue"]["counts"] == first["blue-red"]["counts"]
        and len(first["red-blue"]["counts"]) == 2
        and first["red-blue"]["embedding_sha256"] != first["blue-red"]["embedding_sha256"]
    )
    return {
        "passed": same and replay and temporal,
        "identical": same,
        "replay": replay,
        "temporal": temporal,
        "runs": runs,
    }


if __name__ == "__main__":
    report = compare(Application(Path.cwd()))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
