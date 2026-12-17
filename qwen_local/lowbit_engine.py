"""Native Qwen4 launch configuration and offline measurement helpers."""

import array
import codecs
import contextlib
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

from setup_tools.fetch import ROOT as TOKENIZER_DIR
from setup_tools.fetch_lowbit import BASE, FILES, HERETIC_DIR, HERETIC_REVISION

POLY = BASE / "poly"
TN = BASE / "tn" / "llama.cpp" / "build" / "bin"
GGUF_BACKENDS = ("iq3", "iq2", "iq4", "q4", "q5", "q6")
LOCAL_ENGINE = POLY / "qwen4-sm89.exe"
MAX_CONTEXT = 1048576
EDITION = json.loads(Path(__file__).with_name("edition.json").read_bytes())["edition"]
if EDITION not in ("original", "heretic-v3"):
    raise ValueError("Unknown model edition")
COMMUNITY = EDITION == "heretic-v3"
DEFAULT_PROFILE = POLY / "profiles" / ("heretic-v3-q4k-pure.prof" if COMMUNITY else "qwen4exp-40x256.prof")
DEFAULT_PLE_CACHE = POLY / "ple-cache-q4k.bin"
QUANTIZATION = "Q4_K_Pure" if COMMUNITY else "UD-Q4_K_M"
REVISION = HERETIC_REVISION if COMMUNITY else "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
WEIGHT_SOURCE = "heretic" if COMMUNITY else "q4"
PACKAGE_PLE = "iq4_nl"


def kv_format(context, backend="q4"):
    # Exact dual-tier CUDA VMM (32K GPU GDDR6 tier + up to 1M host pinned tier) keeps Q8_0 KV at 1M context.
    return "q8_0"


def setup_production():
    """Fence off one-shot experimental overrides from the deployed service."""
    for key in list(os.environ):
        if key.startswith(("QWEN_", "STRATA_")) and key not in ("QWEN_LOCAL_ADMIN", "QWEN_LOCAL_KEY"):
            del os.environ[key]
    if not LOCAL_ENGINE.is_file():
        raise RuntimeError("Missing deployed SM89 engine")
    if not available("q4", "df2"):
        raise RuntimeError(f"Incomplete {EDITION} package. Run Qwen4.cmd check --full")
    if not second_shard(model_path("q4")).samefile(model_path("q4-ple")):
        raise RuntimeError("Mismatched n-gram companion file")
    os.environ["QWEN_POLY_EXE"] = str(LOCAL_ENGINE)
    os.environ["QWEN_KV_INDEX_BF16"] = "1"


def production_files():
    yield BASE / "mmproj-BF16.gguf", FILES["vision"][2]
    yield POLY / "strata-vision.exe", "7e32d7816b834981498c4a998d1794182295470f9d1ef404da76d17da0281d4b"
    yield TN / "cublas64_13.dll", "5add17ca3a604bc2ab87dae529bfeee92d03ff02d080356a8a063c8cda59d935"
    yield TN / "cublasLt64_13.dll", "b956f770feb0005a087a7c8f7becf0c2f51496997dc4bbc3080f4a4feee16a03"
    for key in ("q4", "q4-ple"):
        yield model_path(key), FILES[key.replace("q4", WEIGHT_SOURCE)][2]
    for key in ("df2", "df2-cfg"):
        yield BASE / "df2" / FILES[key][1], FILES[key][2]
    local = json.loads(Path(__file__).with_name("package.json").read_bytes())["files"]
    for path in (
        DEFAULT_PROFILE,
        POLY / "draft_vocab.bin",
        *(
            TOKENIZER_DIR / name
            for name in (
                "encoding_qwen4.py",
                "tokenization_qwen4.py",
                "tiktoken.model",
                "tokenizer_config.json",
            )
        ),
    ):
        yield path, local[path.name]
    info = json.loads((BASE.parent / "native/build-info.json").read_bytes())
    yield LOCAL_ENGINE, info["installed_sha256"]


def verify_package(*, full=False):
    """Hash changed files before loading. Cache by NTFS file identity and time."""
    stamp = BASE.parent / "runtime" / "verified.json"
    try:
        known = json.loads(stamp.read_bytes()) if not full else {}
    except (OSError, ValueError):
        known = {}
    if not isinstance(known, dict):
        known = {}

    def identity(path, digest):
        st = path.stat()
        return [digest, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    verified = {}
    if not second_shard(model_path("q4")).samefile(model_path("q4-ple")):
        raise RuntimeError("Unexpected Q4_K_M companion file")
    for path, digest in production_files():
        current = identity(path, digest)
        if current != known.get(path.name):
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                    raise RuntimeError("Unexpected SHA-256 for " + path.name)
            if current != identity(path, digest):
                raise RuntimeError("File changed during verification: " + path.name)
        verified[path.name] = current
    if verified != known:
        stamp.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=stamp.parent, delete=False) as f:
            f.write(json.dumps(verified, indent=2).encode())
        Path(f.name).replace(stamp)


def executable():
    default = LOCAL_ENGINE if LOCAL_ENGINE.is_file() else POLY / "strata-poly.exe"
    return Path(os.environ.get("QWEN_POLY_EXE", str(default)))


def engine_metadata():
    path = executable()
    with path.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    options = {
        k: v
        for k, v in env().items()
        if k.startswith(("QWEN_KV_", "QWEN_CPU_", "QWEN_OVERLAY_", "QWEN_HOT_", "STRATA_POLY_"))
        or k
        in (
            "QWEN_TOP20",
            "QWEN_VERIFY_DEPTH",
            "QWEN_HOT_RAM",
            "STRATA_PLE_CACHE_ROWS",
            "QWEN_BF16_TOKENS",
            "STRATA_QWEN4_PLE_AHEAD",
            "STRATA_COLD_POOL",
        )
    }
    return dict(exe=str(path), sha256=sha, options=options)


def model_path(key):
    if key in ("q4", "q4-ple"):
        if COMMUNITY:
            return BASE / HERETIC_DIR / FILES[key.replace("q4", WEIGHT_SOURCE)][1]
        return BASE / FILES[key][1]
    return BASE / Path(FILES[key][1]).name


def available(key, draft):
    paths = [executable(), DEFAULT_PROFILE, model_path(key), model_path("q4-ple" if key == "q4" else "ple")]
    if executable().name == "strata-poly.exe":
        paths.extend(TN / dll for dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"))
    if draft != "none":
        paths.append(POLY / "draft_vocab.bin")
    if draft == "df2":
        paths += [BASE / "df2" / name for name in ("model.safetensors", "config.json")]
    return all(p.is_file() for p in paths)


def second_shard(model):
    companion = model.with_name(model.name.replace("00001-of", "00002-of"))
    if model.parent.name in ("UD-Q4_K_M", HERETIC_DIR):
        if not companion.is_file():
            raise FileNotFoundError("Missing published n-gram shard 2")
        return companion
    if not companion.exists():
        try:
            os.link(model_path("ple"), companion)
        except FileExistsError:
            pass
    return companion


def env():
    variables = os.environ.copy()
    variables.pop("QWEN_LOCAL_KEY", None)
    variables.pop("QWEN_LOCAL_ADMIN", None)
    cuda = Path(variables.get("CUDA_PATH_V12_8", variables.get("CUDA_PATH", ""))) / "bin"
    variables["PATH"] = os.pathsep.join([str(cuda), str(TN), variables["PATH"]])
    # Compute dynamic RAM-safe cold-expert DDR5 mirror cap + GPU-pinning cap.
    # Keep 100% of cold experts (12.5 GiB) in contiguous DDR5 RAM for full-speed CPU MoE
    # and zero SSD page faults. On 32 GiB Windows WDDM hosts (shared GPU pinned RAM cap
    # ~50% of RAM = ~15.8 GiB), pin only the hottest ~3.0 GiB via cudaHostRegister so
    # >10.5 GiB of WDDM pinned headroom remains free for full 1M-context lossless Q8_0 KV.
    try:
        import psutil
        vm = psutil.virtual_memory()
        total_gib = vm.total / (1024 ** 3)
        avail_gib = vm.available / (1024 ** 3)
        mirror_gib = max(6, min(14, int(max(avail_gib - 6.0, 14.0 if total_gib >= 30.0 else 6.0))))
        if os.name == "nt" and total_gib <= 36.0:
            # Reserve ~10.5 GiB for 1M Q8_0 host KV + ~2.2 GiB fixed UVA/DWM/staging overhead
            pin_gib = round(max(2.5, min(14.0, total_gib * 0.48 - 12.2)), 1)
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", str(pin_gib))
    except Exception:
        mirror_gib = 14
        if os.name == "nt":
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", "3.0")
    variables.setdefault("STRATA_POLY_MIRROR_MAX_GIB", str(mirror_gib))
    variables.setdefault("STRATA_POLY_DF2_CB_UVA", "1")
    variables.setdefault("STRATA_POLY_OUTPUT_UVA", "1")
    variables.setdefault("STRATA_POLY_MOE_SKIP_NULL", "1")
    variables.setdefault("STRATA_POLY_SKIP_COUNT_PICKS", "1")
    variables.setdefault("STRATA_POLY_PROFILE_RO", "1")
    variables.setdefault("STRATA_POLY_HYBRID_COLD_PCT", "0")
    variables.setdefault("STRATA_POLY_TARGET_SCREEN", "1")
    variables.setdefault("STRATA_POLY_DF2_SCREEN_VOCAB", "98304")
    variables.setdefault("STRATA_POLY_DF2_GEMM_TC", "1")
    variables.setdefault("STRATA_POLY_OMNI_TREE", "0")
    variables.setdefault("STRATA_POLY_LOOKUP_AIMD", "0")
    variables.setdefault("STRATA_POLY_STACK_LIMIT", "256")
    variables.setdefault("STRATA_PLE_CACHE_FILE", str(DEFAULT_PLE_CACHE))
    variables.setdefault("STRATA_PLE_CACHE_ROWS", "8388608")
    variables.setdefault("STRATA_QWEN4_PLE_AHEAD", "0")
    variables.setdefault("STRATA_DCUT", "0")
    variables.setdefault("STRATA_POLY_HYBRID_MEGA", "0")
    variables.setdefault("STRATA_POLY_GR_FUSED", "1")
    variables.setdefault("STRATA_POLY_PASS_GRAPHS", "16")
    variables.setdefault("STRATA_POLY_WIDE_MMA", "1")
    variables.setdefault("STRATA_POLY_STOCHASTIC_MTP", "1")
    variables.setdefault("QWEN_KV_DEVICE_ROWS", "16384")
    variables.setdefault("QWEN_KV_INDEX_BF16", "1")
    variables.setdefault("QWEN_QSA_STAGE_MIB", "64")
    variables.setdefault("STRATA_POLY_READ_MIB", "256")
    variables.setdefault("STRATA_QSA_V3", "1")
    variables.setdefault("STRATA_POLY_PREFILL_FAST", "1")
    variables.setdefault("STRATA_POLY_HC_UP_FUSED", "1")
    return variables


def cache_options(context, backend):
    # On Windows an explicit hot set makes the engine trim cold mmap pages
    # during a long prefill. Keep room for host KV, FP32 checkpoints and WDDM.
    if context <= 32768 and backend not in ("q5", "q6"):
        return ["--ram-experts-mib", "-1"]
    import psutil

    free = psutil.virtual_memory().available >> 20
    row = 576 if context > 524288 else 1088
    pinned = ((context * row * 10 + (1 << 20) - 1) >> 20) if context >= 65536 else 0
    large = context > 524288 and backend == "q4"
    # Keep room for Windows and active applications while the expert
    # pool and the long prompt's transient prefill buffers coexist.
    reserve = 5120 if large else 5376
    # Keep room for FP32 marks and the running desktop. A full million
    # tokens reserves 5760 MiB of host KV on top of the expert budget.
    cap = (13824 if context >= 983040 else 14592) if large else 16384
    budget = max(1024, min(cap, (free - pinned - reserve) // 256 * 256))
    flags = ["--ram-experts-mib", str(budget)]
    if context > 524288:
        flags += ["--conversation-cache-min-free-mib", "1152" if large else "2048"]
    if context >= 65536:
        flags += [
            "--kv-block-cache",
            "8192" if large else "4096",
            "--kv-block-stage-above",
            "0",
            "--prompt-batch",
            "2048",
            "--stage-ahead",
            "512",
            "--stage-ring",
            "1",
        ]
    return flags


def poly_command(key, draft, context, threads, profile, greedy, ple=None, *, slots=0):
    if ple is None:
        ple = PACKAGE_PLE if key == "q4" else "q8"
    if key == "q4" and ple != PACKAGE_PLE:
        raise ValueError(f"{QUANTIZATION} must use its original second shard")
    if key != "q4" and ple == PACKAGE_PLE:
        raise ValueError("This PLE belongs to UD-Q4_K_M")
    model = model_path(key)
    second_shard(model)
    large = context > 524288
    # The resident batch engine maps an address range, not a fully materialized
    # context. Keep Q8 KV and FP32 index semantics from short through long turns.
    kv = "q8_0" if slots else kv_format(context, key)
    engine = str(executable())
    prefix_dir = BASE.parent / "runtime" / "prefix-cache"
    conv_dir = BASE.parent / "runtime" / "conv-cache"
    prefix_dir.mkdir(parents=True, exist_ok=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    multi_batch = slots > 1
    cmd = [
        engine,
        "--model",
        str(model),
        "--serve",
        "--max-context",
        str(context),
        "--kv",
        kv,
        "--vram-physical",
        "--vram-pool",
        "--vram-reserve-mib",
        "512" if multi_batch else "208",
        "--dense-requant",
        "q6_k",
        "--hc-fp8",
        "--snap-dtype",
        "bf16",
        "--expert-profile",
        str(profile),
        "--threads",
        str(threads),
        "--eos-ids",
        "248044,248046",
        "--ple-direct" if large or ple in ("bf16", PACKAGE_PLE) else "--ple-mmap",
        "--expert-swaps",
        "0",
        "--window",
        "6",
        "--prompt-batch",
        "1536" if multi_batch else "2048",
        "--stage-ahead",
        "512",
        "--stage-ring",
        "1",
        "--stage-next",
        "0",
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
        "--radix-prefix",
        "--radix-fork-min",
        "64",
        "--checkpoint-dtype",
        "q8_0",
        "--shared-prefix-mib",
        "512",
        "--conversation-cache-mib",
        "1024",
        "--conversation-cache-slots",
        str(max(8, slots * 2)),
        "--conversation-cache-min-tokens",
        "256",
        "--conversation-cache-min-free-mib",
        "2048",
        "--conversation-cache-disk-dir",
        str(conv_dir),
        "--conversation-cache-disk-mib",
        "24576",
        "--conversation-cache-disk-min-tokens",
        "512",
    ]
    if multi_batch:
        cmd += [
            "--batch",
            str(slots),
            "--batch-mtp",
            "on",
            "--prompt-cache",
            "4",
            "--prompt-cache-every",
            "0",
            "--trace-events",
        ]
    if ple == "bf16":
        cmd += ["--ple-gguf", str(model_path("ple-bf16"))]
    if draft == "none":
        cmd.append("--no-draft")
    else:
        if draft == "df2":
            cmd += ["--dflash2", str(BASE / "df2"), "--draft-screen"]
        else:
            cmd += ["--draft-vocab-file", str(POLY / "draft_vocab.bin"), "--draft-head-q4"]
        if not greedy:
            cmd += ["--leviathan", "--draw-temp", "0.7"]
    return cmd


@contextlib.contextmanager
def native_log(verbose):
    if verbose:
        yield None
        return
    with tempfile.TemporaryFile() as log:
        try:
            yield log
        except Exception:
            log.seek(max(0, log.tell() - 4096))
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise


@contextlib.contextmanager
def child_process(cmd, stderr, *, environment=None, **kwargs):
    proc = subprocess.Popen(
        cmd,
        env=environment if environment is not None else env(),
        stdin=subprocess.PIPE,
        stderr=stderr,
        creationflags=subprocess.CREATE_NO_WINDOW,
        **kwargs,
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                if "--serve" in cmd:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                else:
                    proc.terminate()
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.terminate()
                proc.wait()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()


class Decode:
    def __init__(self, tok, effort, stream=True):
        self.tok = tok
        self.stream = stream
        self.ids = []
        self.times = []
        self.effort = effort
        self.answer = 0 if effort == "off" else None
        self.decoder = codecs.getincrementaldecoder("utf8")(errors="replace")

    def token(self, token):
        if token in (248044, 248046):
            return
        self.ids.append(token)
        self.times.append(perf_counter())
        if token == 248069 and self.answer is None:
            self.answer = len(self.ids)
        elif not self.stream:
            return
        elif self.answer is not None:
            print(self.decoder.decode(self.tok.model.decode_single_token_bytes(token)), end="", flush=True)
        elif len(self.ids) % 512 == 0:
            print(f"thinking: {len(self.ids)} tokens", file=sys.stderr, flush=True)

    def rate(self, first, end):
        if end - first <= 1:
            return None
        duration = self.times[end - 1] - self.times[first]
        return (end - first - 1) / duration if duration else None

    def result(self, begin):
        if not self.ids:
            raise RuntimeError("Engine returned no generated tokens")
        if self.stream:
            print(self.decoder.decode(b"", final=True))
        n = len(self.ids)
        start = n if self.answer is None else self.answer
        thoughts = max(0, start - int(self.answer is not None and self.answer > 0))
        return {
            "generated_tokens": n,
            "decode_steps": n - 1,
            "ttft_seconds": self.times[0] - begin,
            "decode_seconds": self.times[-1] - self.times[0],
            "decode_tps": self.rate(0, n),
            "thinking_tokens": thoughts,
            "thinking_tps": self.rate(0, thoughts),
            "answer_tokens": n - start,
            "answer_tps": self.rate(start, n),
            "first_answer_seconds": self.times[start] - begin if start < n else None,
            "answer": self.tok.model.decode(self.ids[start:]),
            "text": self.tok.model.decode(self.ids),
            "ids": self.ids,
        }


def sample_args(args):
    thinking = args.effort != "off"
    return {
        "temperature": 0.0 if args.greedy else (1.0 if thinking else 0.7),
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "seed": args.seed,
        "penalty_present": 0.0 if thinking else 1.5,
        **getattr(args, "sampling", {}),
    }


def poly_request(proc, ids, args, output, *, turn_at=None, progress=None):
    pictures = getattr(args, "pictures", ())
    with contextlib.ExitStack() as stack:
        mode = "GEN"
        image_args = ""
        if pictures:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="frames-", dir=BASE)))
            path = directory / "input.sve"
            with path.open("wb") as f:
                for picture in pictures:
                    f.write(picture.record)
            mode = "GENI"
            image_args = " image_pad=248056 " + path.relative_to(BASE.parent).as_posix()
        return _generate_frame(proc, ids, args, output, mode, image_args, turn_at, progress)


def _generate_frame(proc, ids, args, output, mode, image_args, turn_at, progress):
    events = []
    fields = " ".join(f"{key}={val}" for key, val in sample_args(args).items())
    if getattr(args, "serial_tools", False):
        fields += " one_tool=1"
    if turn_at is not None and 0 < turn_at < len(ids):
        fields += f" turn_at={turn_at}"
    begin = perf_counter()
    # Poly.14 accepts a length-delimited little-endian int32 frame. A fresh
    # frame still contains every id, so the engine can verify prefix identity.
    if isinstance(ids, array.array) and ids.typecode == "i" and sys.byteorder == "little":
        payload = ids
    else:
        payload = array.array("i", ids)
        if sys.byteorder == "big":
            payload.byteswap()
    proc.stdin.write(f"{mode} {args.max_new} {fields}{image_args} bin={len(payload)}\n".encode("ascii"))
    proc.stdin.write(payload)
    proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith(b"T "):
            output.token(int(line[2:]))
        elif line.startswith(b"TTRACE "):
            events.append(json.loads(line[7:]))
        elif line.startswith(b"PP "):
            pos = int(line.split()[1])
            if progress:
                progress(pos, len(ids))
            if pos % 32768 == 0 or (pos == len(ids) and (output.stream or pos > 16384)):
                print(line.decode().strip(), file=sys.stderr, flush=True)
        elif line.startswith(b"ERR"):
            raise RuntimeError(line.decode(errors="replace"))
        elif line.startswith(b"DONE "):
            f = line.decode().split()
            if int(f[2]) != len(ids) or int(f[1]) - len(output.ids) not in (0, 1):
                raise RuntimeError(f"inconsistent generation summary: {f}")
            metrics = {}
            for e in events:
                if e.get("kind") == "verify_cost":
                    metrics.setdefault("verify_cost", []).append(e)
                if e.get("kind") == "draft_history":
                    metrics["draft_history_reused"] = e["reused"]
                    metrics["draft_history_processed"] = e["processed"]
                if e.get("kind") == "kv_decode":
                    ring, hits, miss = (e[k] for k in ("ring_cells", "cache_cells", "miss_cells"))
                    metrics["kv_decode"] = {
                        **e,
                        "resident_fraction": (ring + hits) / (ring + hits + miss)
                        if ring + hits + miss
                        else None,
                        "historical_hit_fraction": hits / (hits + miss) if hits + miss else None,
                    }
            windows = [event for event in events if event.get("kind") == "decode_window"]
            if windows:
                metrics["timing"] = {
                    k: round(sum(event.get(k, 0) for event in windows), 3)
                    for k in (
                        "tokens",
                        "dur_ms",
                        "cpu_ms",
                        "htod_bytes",
                        "gpu_experts",
                        "cpu_experts",
                        "swapped_experts",
                    )
                }
            return {
                **output.result(begin),
                **metrics,
                "finish": f[5],
                "engine_prefill_ms": float(f[3]),
                "engine_decode_ms": float(f[4]),
                "draft_accepted": int(f[6]),
                "draft_offered": int(f[7]),
                "prefix_reused": int(f[8]),
                "expert_gpu_hits": int(f[9]),
                "expert_total": int(f[10]),
                **({"events": events} if events else {}),
            }
    raise RuntimeError(f"PolyStrata exited mid-generation ({proc.wait()})")


def transfer_session(proc, path, *, save, packed=False):
    """Exchange a native, checksummed session between compatible workers."""
    command, reply = ("SAVE", b"SAVED") if save else ("RESTORE", b"RESTORED")
    if packed:
        command += "2"
    name = str(Path(path).absolute())
    if any(ch in name for ch in "\n\r\0"):
        raise ValueError("Invalid session path")
    proc.stdin.write(f"{command} {name}\n".encode("utf8"))
    proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith(b"SESSION "):
            continue
        if line.startswith(b"SERR "):
            return dict(ok=False, error=line.split()[1].decode("ascii", "replace"))
        if line.startswith(reply + b" "):
            _, tokens, size, ms = line.split()
            return dict(ok=True, tokens=int(tokens), size=int(size), seconds=float(ms) / 1000, packed=packed)
        raise RuntimeError("Unexpected native session transfer result")
    raise RuntimeError(f"Native session transfer failed ({proc.wait()})")


def production_env(context, threads):
    values = env()
    if context > 524288:
        values.update(
            QWEN_KV_DUAL_MMA="3",
            QWEN_HOT_PRESSURE="1",
            QWEN_HOT_TRADES="12",
            QWEN_CPU_BELL_POLL="16",
            QWEN_CPU_DOWN_TILE="64",
        )
        if os.cpu_count() == 32 and "Intel" in values.get("PROCESSOR_IDENTIFIER", "") and threads == 8:
            values["QWEN_CPU_MAIN"] = "0"
    return values


@contextlib.contextmanager
def poly_session(args, context, folder, extra=()):
    profile = Path(folder) / "expert.prof"
    persist = False
    local = DEFAULT_PROFILE
    shutil.copyfile(DEFAULT_PROFILE, profile)
    slots = getattr(args, "slots", 0)
    cmd = poly_command(
        args.backend, args.draft, context, args.threads, profile, args.greedy, args.ple, slots=slots
    ) + list(extra)
    load = perf_counter()
    if getattr(args, "production", False) and (
        args.backend != "q4"
        or args.ple != PACKAGE_PLE
        or "--ple-gguf" in cmd
        or executable() != LOCAL_ENGINE
        or any(k.startswith("QWEN_OVERLAY_") or k == "QWEN_BF16_TOKENS" for k in os.environ)
        or cmd.count("--model") != 1
        or cmd[cmd.index("--model") + 1] != str(model_path("q4"))
    ):
        raise RuntimeError("Production inference requires the pinned model for the active edition")
    variables = None
    if getattr(args, "production", False):
        verify_package()
        variables = env()
        if slots > 1:
            variables.update(
                STRATA_POLY_HYBRID_DF2="1",
                STRATA_POLY_MULTI_SEG_ATTN="1",
                QWEN_KV_DEVICE_ROWS=str(min(16384, 49152 // slots)),
                QWEN_MIXED_PREFILL_ROWS="8192",
                QWEN_SLOT_CHECKPOINTS="1",
                QWEN_COOPERATIVE_PREFILL="1",
            )
        # Keep the executable absolute (CreateProcessW) and its inputs relative to the worker dir.
        for flag in ("--model", "--draft-vocab-file", "--draft-model", "--dflash2", "--expert-profile", "--shared-prefix-dir", "--conversation-cache-disk-dir"):
            if flag in cmd:
                i = cmd.index(flag) + 1
                cmd[i] = str(Path(cmd[i]).relative_to(BASE.parent))
    with (
        native_log(args.result) as log,
        child_process(cmd, log, stdout=subprocess.PIPE, environment=variables, cwd=BASE.parent) as proc,
    ):
        info = {}
        for line in proc.stdout:
            if line.startswith(b"INFO "):
                info = dict(f.split("=", 1) for f in line.decode().split()[1:] if "=" in f)
            if line.startswith(b"READY "):
                expected_batch = slots if slots > 1 else 0
                if slots and (int(info.get("batch_slots", 0)) != expected_batch or int(line.split()[1]) != context):
                    raise RuntimeError("Native batch configuration mismatch")
                proc.engine_info = info
                yield proc, perf_counter() - load
                break
            if line.startswith(b"ERR "):
                raise RuntimeError(line.decode(errors="replace"))
        else:
            raise RuntimeError(f"PolyStrata failed to load ({proc.wait()})")
    if persist and proc.returncode == 0 and profile.stat().st_size:
        profile.replace(local)


def ternary_run(args, ids, output, context):
    if args.draft == "df2":
        raise ValueError("This TernaryNet build accepts its own MTP head. Use --draft mtp or none.")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    model = model_path("t3")
    companion = model_path("t3-ple")
    cpu_layers = int(os.getenv("QWEN_T3_HOST_LAYERS", "19"))
    cmd = [
        str(TN / "llama-server.exe"),
        "-m",
        str(model),
        "--ple",
        str(companion),
        "-ot",
        "per_layer_token_embd=CPU",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(context),
        "-np",
        "1",
        "--fit",
        "off",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-t",
        str(args.threads),
        "--cache-ram",
        "0",
        "--n-cpu-moe",
        str(cpu_layers),
        "--host",
        "127.0.0.1",
        "--port",
        port,
    ]
    if args.draft == "mtp":
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]
    url = "http://127.0.0.1:" + port
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    load = perf_counter()
    with native_log(args.result) as log, child_process(cmd, log, stdout=subprocess.DEVNULL) as proc:
        while proc.poll() is None:
            try:
                with opener.open(url + "/health", timeout=2) as response:
                    if json.load(response).get("status") == "ok":
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(0.25)
        if proc.poll() is not None:
            raise RuntimeError(f"TernaryNet failed to start: {proc.returncode}")
        sampling = sample_args(args)
        sampling["presence_penalty"] = sampling.pop("penalty_present")
        body = dict(
            prompt=ids,
            n_predict=args.max_new,
            stream=True,
            return_tokens=True,
            cache_prompt=False,
            **sampling,
        )
        request = urllib.request.Request(
            url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        begin = perf_counter()
        with opener.open(request, timeout=3600) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                part = json.loads(line[6:])
                if "error" in part:
                    raise RuntimeError(part["error"])
                for token in part.get("tokens", []):
                    output.token(token)
                if part.get("stop"):
                    return {
                        **output.result(begin),
                        "finish": part["stop_type"],
                        "timings": part["timings"],
                        "load_seconds": begin - load,
                        "cpu_moe_layers": cpu_layers,
                    }
        raise RuntimeError("TernaryNet closed without a final token frame")


def launch(args, tok, encode, needle):
    probe = None
    tools = None
    if args.needle is not None:
        ids, probe = needle(tok, args.needle, args.seed, args.effort)
    else:
        if args.messages:
            doc = json.loads(args.messages.read_text(encoding="utf-8-sig"))
            if isinstance(doc, list):
                messages = doc
            else:
                messages = doc["messages"]
                tools = doc.get("tools")
        else:
            text = args.file.read_text(encoding="utf-8-sig") if args.file else args.prompt
            messages = [{"role": "user", "content": text}]
        ids = encode(tok, messages, args.effort, tools)
    need = len(ids) + args.max_new
    if need > MAX_CONTEXT:
        raise ValueError(f"prompt + generation = {need}, limit 1048576")
    context = max(8192, (need + 1023) // 1024 * 1024)
    args.threads = args.threads or (8 if args.backend == "q4" and context > 524288 else 7)
    args.draft = args.draft or ("mtp" if args.backend == "ternary" else "df2")
    if args.backend == "q4":
        if args.ple not in (None, PACKAGE_PLE):
            raise ValueError("UD-Q4_K_M uses the publisher's PLE")
        args.ple = PACKAGE_PLE
    elif not args.ple:
        args.ple = "bf16" if args.backend != "ternary" and model_path("ple-bf16").is_file() else "q8"
    output = Decode(tok, args.effort)
    print(
        f"{args.backend} {args.draft} ple={args.ple} effort={args.effort}, {len(ids)} input tokens",
        file=sys.stderr,
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=BASE) as folder:
        if args.backend == "ternary":
            result = ternary_run(args, ids, output, context)
        else:
            if args.backend == "q4" and context > 524288:
                args.fresh_profile = True
            flags = ["--trace-events"] if args.result else []
            with poly_session(args, context, folder, flags) as (proc, startup):
                result = poly_request(proc, ids, args, output)
                result["load_seconds"] = startup
                if args.result:
                    result["engine"] = engine_metadata()
    result.update(
        backend=args.backend,
        draft=args.draft,
        effort=args.effort,
        ple=args.ple,
        kv=kv_format(context, args.backend) if args.backend != "ternary" else "q8_0",
        context=context,
        max_new=args.max_new,
        sampling=sample_args(args),
        greedy=args.greedy,
        seed=args.seed,
        threads=args.threads,
        prompt_tokens=len(ids),
        prompt_ids_sha256=hashlib.sha256(array.array("i", ids)).hexdigest(),
    )
    if probe:
        probe["found"] = [v in result["answer"] for v in probe["expected"]]
        probe["exact"] = result["answer"].strip() == " ".join(probe["expected"])
        result["retrieval"] = probe
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
        print(
            json.dumps({k: v for k, v in result.items() if k not in ("ids", "text", "answer", "events")}),
            file=sys.stderr,
            flush=True,
        )
    else:
        rate = result["decode_tps"]
        print(
            f"{result['generated_tokens']} tokens ({result['thinking_tokens']} thinking), "
            f"{rate or 0:.2f} tok/s, {result['finish']}",
            file=sys.stderr,
        )
    if result["finish"] in ("length", "limit"):
        print("Generation budget reached. Increase --max-new for a longer answer.", file=sys.stderr)
    return result
