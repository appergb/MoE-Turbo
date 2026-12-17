"""Build a self-contained offline ZIP64 for the local Windows SM89 host."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from packaging.requirements import Requirement

from qwen_local.lowbit_engine import (
    COMMUNITY,
    EDITION,
    MAX_CONTEXT,
    QUANTIZATION,
    REVISION,
    model_path,
    production_files,
)

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.base_prefix)
CUDA = Path(os.environ.get("CUDA_PATH_V12_8") or os.environ["CUDA_PATH"])
ENGINE = ROOT / "native/PolyStrata-main"
NAME = "Qwen4-35B-A3B-Q4_K_M-Win64"
BUNDLE = "Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64" if COMMUNITY else NAME
DIST = ROOT / "release"
URL = "http://127.0.0.1:8051/v1"


def dependencies():
    done = set()
    needed = [
        "psutil",
        "tiktoken",
        "openai",
        "pillow",
        "av",
        "pypdfium2",
        "defusedxml",
        "python-multipart",
        "cryptography",
        "xlrd",
        "striprtf",
        "olefile",
        "jsonschema",
    ]
    while needed:
        item = distribution(needed.pop())
        if item.name in done:
            continue
        done.add(item.name)
        yield item
        for constraint in item.requires or ():
            req = Requirement(constraint)
            if not req.marker or req.marker.evaluate({"extra": ""}):
                needed.append(req.name)


def interpreter(temp):
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise RuntimeError("Build in the local Windows Python 3.12 environment")
    for filename in (
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        "python312.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ):
        yield "python/" + filename, PYTHON / filename
    for f in (PYTHON / "DLLs").iterdir():
        if f.suffix not in (".dll", ".pyd") or f.name.startswith(("tcl", "tk", "_tkinter")):
            continue
        yield "python/DLLs/" + f.name, f
    pth = temp / "python312._pth"
    pth.write_text("python312.zip\nDLLs\nLib/site-packages\n.\n..\n", encoding="ascii")
    yield "python/" + pth.name, pth
    lib = PYTHON / "Lib"
    skip = {"site-packages", "test", "tests", "idlelib", "ensurepip", "tkinter", "turtledemo", "venv"}
    library = temp / "python312.zip"
    with ZipFile(library, mode="w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for root, dirs, files in os.walk(lib):
            dirs[:] = sorted(d for d in dirs if d not in skip and d != "__pycache__")
            for name in sorted(files):
                if name.endswith(".py"):
                    path = Path(root) / name
                    z.write(path, path.relative_to(lib).as_posix())
    yield "python/" + library.name, library
    for dist in dependencies():
        for f in dist.files or []:
            if f.is_absolute() or ".." in f.parts or "__pycache__" in f.parts:
                continue
            if f.name in ("direct_url.json", "RECORD", "REQUESTED") or f.suffix in (".pyc", ".pyo"):
                continue
            yield "python/Lib/site-packages/" + f.as_posix(), Path(dist.locate_file(f))


def files(temp):
    for file in (
        "Run-Qwen4.cmd",
        "Enable-LAN.cmd",
        "Test-LAN.ps1",
        "Install-Shortcuts.ps1",
        "desktop.py",
        "DEPLOYMENT.md",
        "client_example.py",
        "Qwen4.cmd",
        "local.py",
        "serve.py",
        "qwen_local/__init__.py",
        "qwen_local/edition.json",
        "qwen_local/api_protocol.py",
        "qwen_local/dispatch.py",
        "qwen_local/response_store.py",
        "qwen_local/streaming.py",
        "qwen_local/lan.py",
        "qwen_local/vision.py",
        "qwen_local/inputs.py",
        "qwen_local/extract.py",
        "qwen_local/chat.py",
        "qwen_local/lowbit_engine.py",
        "qwen_local/session.py",
        "qwen_local/resume.py",
        "qwen_local/subagent.py",
        "qwen_local/package.json",
        "setup_tools/__init__.py",
        "setup_tools/fetch.py",
        "setup_tools/fetch_lowbit.py",
        "setup_tools/gguf_info.py",
        "setup_tools/lan_firewall.ps1",
        "native/build-info.json",
        "native/qwen4-sm89.patch",
        "Qwen4-35B-A3B/LICENSE",
    ):
        yield file, ROOT / file
    if COMMUNITY:
        for legal in ("LICENSE", "NOTICE.txt", "README.md"):
            yield "licenses/Heretic-v3/" + legal, model_path("q4").parent / legal
    else:
        yield "results/ud-q4km-manifest.json", ROOT / "results/ud-q4km-manifest.json"
    yield "README.md", ROOT / "setup_tools/portable.md"
    yield "example.py", ROOT / "setup_tools/portable_example.py"
    yield "licenses/PolyStrata.txt", ENGINE / "LICENSE"
    lib = ENGINE / "engine/third_party"
    for file in lib.rglob("LICENSE*"):
        if file.is_file() and file.suffix != ".cmake":
            yield "licenses/native/" + file.relative_to(lib).as_posix(), file
    yield "licenses/CUDA.txt", CUDA / "LICENSE"
    for dll in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
        yield "lowbit/poly/" + dll, CUDA / "bin" / dll
    yield from interpreter(temp)
    if (ROOT / "lowbit/poly/ple-cache-q4k.bin").is_file():
        yield "lowbit/poly/ple-cache-q4k.bin", ROOT / "lowbit/poly/ple-cache-q4k.bin"
    for path, _ in production_files():
        yield path.relative_to(ROOT).as_posix(), path


def build(*, smoke=False):
    DIST.mkdir(exist_ok=True)
    name = BUNDLE + ("-test" if smoke else "")
    out = DIST / (name + ".zip")
    part = out.with_suffix(".zip.part")
    pinned = dict(production_files())
    index = {}
    with tempfile.TemporaryDirectory(dir=DIST) as directory, ZipFile(part, "w", allowZip64=True) as bundle:
        for filename, path in files(Path(directory)):
            if smoke and (path.suffix in (".gguf", ".safetensors") or path.parent == CUDA / "bin"):
                continue
            if filename in index:
                raise RuntimeError("Duplicate filename " + filename)
            digest = hashlib.sha256()
            info = ZipInfo.from_file(path, BUNDLE + "/" + filename)
            # Store weights unchanged. ZIP64 extraction works with Windows tar.
            info.compress_type = (
                ZIP_STORED if path.suffix in (".gguf", ".safetensors", ".zip", ".dll") else ZIP_DEFLATED
            )
            if info.file_size > 32 << 20:
                print("Packing", filename, info.file_size, flush=True)
            with path.open("rb") as source, bundle.open(info, "w") as entry:
                while block := source.read(4 << 20):
                    digest.update(block)
                    entry.write(block)
            if path in pinned and digest.hexdigest() != pinned[path]:
                raise RuntimeError("Invalid pinned file " + filename)
            index[filename] = {"bytes": info.file_size, "sha256": digest.hexdigest()}
        manifest = dict(
            package=name,
            endpoint=URL,
            lan=dict(
                opt_in=True,
                port=8051,
                transport="http",
                supported_transports=["http", "https"],
                authorization="bearer",
                scope="selected physical IPv4 subnet",
            ),
            vision="mmproj-BF16.gguf",
            edition=EDITION,
            quantization=QUANTIZATION,
            revision=REVISION,
            ple="iq4_nl",
            effort="xhigh",
            default_max_output_tokens=131072,
            resident_context=MAX_CONTEXT,
            inference_policy="native_batch_fifo",
            request_slots=1,
            max_context=MAX_CONTEXT,
            python=sys.version.split()[0],
            dependencies={d.name: d.version for d in dependencies()},
            files=index,
        )
        bundle.writestr(BUNDLE + "/manifest.json", json.dumps(manifest, indent=2), compress_type=ZIP_DEFLATED)
    with part.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256")
    part.replace(out)
    out.with_suffix(".zip.sha256").write_text(f"{sha.hexdigest()}  {out.name}\n", encoding="ascii")
    print(out, len(index), out.stat().st_size, sha.hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="Runtime-only build to test the embedded interpreter")
    build(smoke=p.parse_args().smoke)
