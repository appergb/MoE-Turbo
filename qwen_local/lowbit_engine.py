"""Native Qwen4 SM89 production engine configuration and package verification."""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from setup_tools.fetch import ROOT as TOKENIZER_DIR
from setup_tools.fetch_lowbit import BASE, FILES, HERETIC_DIR, HERETIC_REVISION
from qwen_local.config import load_config, repo_path

POLY = BASE / "poly"
TN = BASE / "tn" / "llama.cpp" / "build" / "bin"
IS_WINDOWS = os.name == "nt"
EXE = ".exe" if IS_WINDOWS else ""
LOCAL_ENGINE = POLY / f"qwen4-sm89{EXE}"
VISION_ENGINE = POLY / f"strata-vision{EXE}"
RUNTIME_CONFIG = load_config()
MAX_CONTEXT = RUNTIME_CONFIG["model"]["max_context"]
DEFAULT_CONTEXT = RUNTIME_CONFIG["model"]["context_default"]
CONTEXT_CONFIG_FILE = repo_path(RUNTIME_CONFIG["paths"]["context_file"])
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
# The published IQ4_NL second shard stays the package identity. Serving reads the
# same n-gram table at Q8_0: 7.58% -> 0.53% row error vs BF16, and each 136 B row
# is still one 4 KiB direct read, so the SSD request rate is unchanged.
SERVING_PLE = "q8_0"
PLE_CACHE = {
    PACKAGE_PLE: DEFAULT_PLE_CACHE,
    SERVING_PLE: POLY / "ple-cache-q8.bin",
    "q8": POLY / "ple-cache-q8.bin",
    "bf16": POLY / "ple-cache-bf16.bin",
}
TOKENIZER_FILES = (
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "tiktoken.model",
    "tokenizer_config.json",
)


def load_context_config(path: Path | None = None, *, default: int = DEFAULT_CONTEXT) -> int:
    """Read the configured context length from config/context.txt (re-read on every restart)."""
    target = Path(path) if path is not None else CONTEXT_CONFIG_FILE
    if not target.is_file():
        return default
    values: list[str] = []
    for line in target.read_text(encoding="utf-8-sig").splitlines():
        clean = line.split("#", 1)[0].strip()
        if clean:
            values.append(clean)
    if not values:
        return default
    if len(values) != 1:
        raise ValueError(f"Expected a single context length value in {target}, got {len(values)} lines.")
    return parse_context_value(values[0], source=str(target))


def parse_context_value(raw_value: str, *, source: str = "configuration") -> int:
    """Parse and validate a context length token string (integer, 0=1M, or K/M shorthand)."""
    raw = str(raw_value).replace(",", "").replace("_", "").strip().lower()
    if raw.endswith("m") and raw[:-1].isdigit():
        value = int(raw[:-1]) * 1024 * 1024
    elif raw.endswith("k") and raw[:-1].isdigit():
        value = int(raw[:-1]) * 1024
    else:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid context length {raw_value!r} in {source}. "
                f"Use an integer between 8192 and {MAX_CONTEXT}, 0 for 1M, or shorthand like 256k / 1m."
            ) from exc
    if value < 0 or (value and not 8192 <= value <= MAX_CONTEXT):
        raise ValueError(
            f"Context length {value} in {source} is out of range. "
            f"Use 0 (for {MAX_CONTEXT}) or an integer between 8192 and {MAX_CONTEXT}."
        )
    return value


def resolve_context(explicit: int | None = None, *, path: Path | None = None) -> tuple[int, str]:
    """Resolve context length with precedence from explicit user overrides to config.md defaults."""
    if explicit is not None:
        return parse_context_value(str(explicit), source="--context"), "cli"
    target = Path(path) if path is not None else CONTEXT_CONFIG_FILE
    if target.is_file():
        return load_context_config(target, default=DEFAULT_CONTEXT), str(target)
    env_raw = os.getenv("QWEN_CONTEXT", "").strip()
    if env_raw:
        return parse_context_value(env_raw, source="QWEN_CONTEXT"), "env"
    return DEFAULT_CONTEXT, "default"


HOST_KV_BYTES_PER_ROW = {
    "q8_0": 10880,   # 10 QSA layers * 2 planes * 16 Q8_0 blocks * 34 B
    "k8v4": 8320,    # 10 QSA layers * (16 Q8_0 * 34 B + 16 Q4_0 * 18 B)
    "nvfp4": 5760,   # 10 QSA layers * 2 planes * 32 NVFP4 groups * 9 B
}


def kv_format(context, backend="q4"):
    override = os.environ.get("QWEN_KV_FORMAT", "").strip().lower()
    fmt = override or RUNTIME_CONFIG["native"]["kv_format"]
    if fmt not in HOST_KV_BYTES_PER_ROW:
        raise ValueError(f"Unsupported kv_format: {fmt!r}")
    return fmt


def ple_table_path():
    """Return the PLE table served: standalone Q8_0 when present or expected, else legacy q4-ple shard."""
    q8 = model_path("ple")
    legacy = model_path("q4-ple")
    if q8.is_file() or not legacy.is_file():
        return q8
    return legacy


def uses_kv_block_cache(context, slots=0):
    """Whether the native engine should use the eager pinned-host KV block-cache path.

    On Windows above 512K context the block-cache ring pins the full-context host KV
    before build_mirror(), starving the cold-expert mirror on 32 GiB hosts.  Use the
    dual-tier CUDA VMM path there (the Round62 production behavior).
    """
    if slots > 1 or context < RUNTIME_CONFIG["native"]["kv_block_cache_threshold"]:
        return False
    if IS_WINDOWS and context > 524288:
        return False
    return True


def setup_production():
    """Fence off experimental overrides from the production inference server."""
    keep = {
        "QWEN_LOCAL_ADMIN",
        "QWEN_LOCAL_KEY",
        "QWEN_API_KEY",
        "QWEN_API_KEYS",
        "QWEN_API_KEYS_FILE",
        "QWEN_HOST",
        "QWEN_PORT",
        "QWEN_ALLOWED_HOSTS",
        "QWEN_CORS_ORIGINS",
        "QWEN_MAX_QUEUE",
        "QWEN_PARALLEL",
        "QWEN_THREADS",
        "QWEN_CONTEXT",
        "QWEN_CUDA_ARCH",
        "QWEN_DF2_SCREEN_VOCAB",
        "QWEN_KV_FORMAT",
        "QWEN_PIN_WORKERS",
        "QWEN_VRAM_RESERVE_MIB",
        "QWEN_ALLOW_ANONYMOUS",
    }
    for key in list(os.environ):
        if key.startswith(("QWEN_", "STRATA_")) and key not in keep:
            del os.environ[key]
    missing = missing_runtime_files("q4", "df2")
    if missing:
        raise RuntimeError(missing_runtime_message(missing))
    legacy = model_path("q4-ple")
    if legacy.is_file() and not second_shard(model_path("q4")).samefile(legacy):
        raise RuntimeError("Mismatched n-gram companion file")
    if not ple_table_path().is_file():
        second_shard(model_path("q4"))
        raise RuntimeError("Missing n-gram table")
    engine = executable()
    os.environ["QWEN_POLY_EXE"] = str(engine)
    os.environ["QWEN_KV_INDEX_BF16"] = "1"


def platform_build_info_path():
    """Return this host's source-build metadata, or None when it was not generated."""
    info_dir = BASE.parent / "native"
    prefix = "build-info-windows" if IS_WINDOWS else "build-info-linux"
    arch = detected_cuda_arch()
    stem = executable().stem.removeprefix("qwen4-")
    candidates = []
    if arch:
        candidates.append(info_dir / f"{prefix}-{arch}.json")
        if "_" in arch:
            candidates.append(info_dir / f"{prefix}-{arch.replace('_', '')}.json")
    if stem:
        candidates.append(info_dir / f"{prefix}-{stem}.json")
    candidates.append(info_dir / f"{prefix}.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_info_path():
    """Return platform metadata when present, otherwise the checked-in source metadata."""
    return platform_build_info_path() or (BASE.parent / "native" / "build-info.json")


def build_info():
    """Return build identity without treating historical Windows binary hashes as current."""
    path = platform_build_info_path()
    if path is not None:
        return json.loads(path.read_bytes())
    source = json.loads(build_info_path().read_bytes())
    # The checked-in metadata pins source and records the historical Windows
    # reference binary; it is not a hash of the executable built on this host.
    for key in (
        "platform",
        "target_arch",
        "cuda_version",
        "msvc_version",
        "built_at",
        "installed_path",
        "installed_sha256",
        "vision_path",
        "vision_sha256",
    ):
        source.pop(key, None)
    return source


def production_files():
    yield BASE / "mmproj-BF16.gguf", FILES["vision"][2]
    # The vision encoder is built from source on both Linux and Windows. Require
    # the executable to exist, but never pin it to a historical release hash.
    yield VISION_ENGINE, None
    for key in ("q4", "q4-ple"):
        yield model_path(key), FILES[key.replace("q4", WEIGHT_SOURCE)][2]
    yield model_path("ple"), FILES["ple"][2]
    for key in ("df2", "df2-cfg"):
        yield BASE / "df2" / FILES[key][1], FILES[key][2]
    local = json.loads(Path(__file__).with_name("package.json").read_bytes())["files"]
    for path in (
        DEFAULT_PROFILE,
        POLY / "draft_vocab.bin",
        *(TOKENIZER_DIR / name for name in TOKENIZER_FILES),
    ):
        yield path, local[path.name]
    info_path = platform_build_info_path()
    if info_path is not None:
        installed_sha256 = json.loads(info_path.read_bytes()).get("installed_sha256")
        if installed_sha256:
            yield executable(), installed_sha256


def verify_package(*, full=False):
    """Hash changed files before loading. Cache by filesystem identity and time."""
    stamp = repo_path(RUNTIME_CONFIG["paths"]["runtime_dir"]) / "verified.json"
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
    legacy = model_path("q4-ple")
    if legacy.is_file():
        if not second_shard(model_path("q4")).samefile(legacy):
            raise RuntimeError("Unexpected Q4_K_M companion file")
    elif not ple_table_path().is_file():
        second_shard(model_path("q4"))   # raises Missing published n-gram shard 2
    for path, digest in production_files():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required runtime file: {path}")
        if digest is None:
            verified[path.name] = identity(path, None)
            continue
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
            f.write(json.dumps(verified, indent=2).encode("utf-8"))
        Path(f.name).replace(stamp)


def _normalize_cuda_arch(raw):
    value = str(raw or "").strip().lower().removeprefix("sm")
    if "." in value:
        major, minor = value.split(".", 1)
        value = major + minor[:1]
    return f"sm{value}" if value.isdigit() and len(value) in (2, 3) else None


def detected_cuda_arch():
    override = _normalize_cuda_arch(os.environ.get("QWEN_CUDA_ARCH"))
    if override:
        return override
    return _probe_cuda_arch()


@lru_cache(maxsize=1)
def _probe_cuda_arch():
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return _normalize_cuda_arch(
            next((line.strip() for line in probe.stdout.splitlines() if line.strip()), "")
        )
    except (OSError, subprocess.SubprocessError):
        return None


def executable():
    override = os.environ.get("QWEN_POLY_EXE")
    if override:
        return Path(override)
    arch = detected_cuda_arch()
    candidates = []
    if arch:
        candidates.append(POLY / f"qwen4-{arch}{EXE}")
    candidates.extend((LOCAL_ENGINE, POLY / f"strata-poly{EXE}"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def model_path(key):
    if key in ("q4", "q4-ple"):
        if COMMUNITY:
            return BASE / HERETIC_DIR / FILES[key.replace("q4", WEIGHT_SOURCE)][1]
        return BASE / FILES[key][1]
    return BASE / Path(FILES[key][1]).name


def required_runtime_files(key, draft):
    """Return every file the reference service needs for the selected backend and draft."""
    paths = [
        executable(),
        VISION_ENGINE,
        BASE / FILES["vision"][1],
        DEFAULT_PROFILE,
        model_path(key),
        model_path("ple"),
        *(TOKENIZER_DIR / name for name in TOKENIZER_FILES),
    ]
    if key == "q4":
        paths.append(model_path("q4-ple"))
    if executable().name == f"strata-poly{EXE}" and IS_WINDOWS:
        paths.extend(TN / dll for dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"))
    if draft != "none":
        paths.append(POLY / "draft_vocab.bin")
    if draft == "df2":
        paths += [BASE / "df2" / name for name in ("model.safetensors", "config.json")]
    return list(dict.fromkeys(paths))


def missing_runtime_files(key="q4", draft="df2"):
    return [path for path in required_runtime_files(key, draft) if not path.is_file()]


def missing_runtime_message(missing):
    if not missing:
        return ""
    root = BASE.parent
    lines = ["Missing required runtime file(s):"]
    for path in missing:
        try:
            shown = path.relative_to(root).as_posix()
        except ValueError:
            shown = str(path)
        lines.append(f"  - {shown}")
    lines.append(
        "Download official weights/assets with `python3 setup_tools/fetch_lowbit.py` "
        "(Windows: `python setup_tools\\fetch_lowbit.py`) and build the engine with "
        "`deploy/linux/build-engine.sh` or `deploy/windows/build-engine.ps1`; "
        "then rerun `python local.py check --full`."
    )
    return "\n".join(lines)


def available(key, draft):
    return not missing_runtime_files(key, draft)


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


def env(context=DEFAULT_CONTEXT, slots=1):
    variables = os.environ.copy()
    for secret in ("QWEN_LOCAL_KEY", "QWEN_LOCAL_ADMIN", "QWEN_API_KEY", "QWEN_API_KEYS"):
        variables.pop(secret, None)
    if IS_WINDOWS:
        cuda = Path(variables.get("CUDA_PATH_V12_8", variables.get("CUDA_PATH", ""))) / "bin"
        variables["PATH"] = os.pathsep.join([str(cuda), str(TN), variables.get("PATH", "")])
    # Compute dynamic RAM-safe cold-expert DDR5 mirror cap + context/slots-aware GPU-pinning cap.
    # On 32 GiB Windows WDDM hosts (shared GPU pinned RAM cap ~50% of RAM), reserve exact
    # worst-case Q8_0 host KV for (context, slots) plus ~3.0 GiB fixed UVA/DWM/staging overhead.
    total_gib = 0.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        total_gib = vm.total / (1024**3)
        avail_gib = vm.available / (1024**3)
        mirror_gib = max(6, min(14, int(max(avail_gib - 6.0, 14.0 if total_gib >= 30.0 else 6.0))))
        if IS_WINDOWS and total_gib <= 36.0:
            n_seqs = (slots + 1) if slots > 1 else 1
            kv_dev_rows = 16384 if slots <= 1 else (8192 if slots <= 3 else 6144)
            active_kv = "q8_0" if slots > 1 else kv_format(context)
            bytes_per_row = HOST_KV_BYTES_PER_ROW[active_kv]
            host_kv_bytes = sum(
                max(0, context - min(context, (2 * kv_dev_rows) if s == 0 else kv_dev_rows)) * bytes_per_row
                for s in range(n_seqs)
            )
            host_kv_gib = host_kv_bytes / (1024**3)
            pin_gib = round(max(1.5, min(8.0, total_gib * 0.48 - 3.0 - host_kv_gib)), 1)
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", str(pin_gib))
    except Exception:
        mirror_gib = 14
        if IS_WINDOWS:
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", "3.0")
    variables.setdefault("STRATA_POLY_MIRROR_MAX_GIB", str(mirror_gib))
    for key, value in RUNTIME_CONFIG["native"]["environment_defaults"].items():
        variables.setdefault(key, value)
    if IS_WINDOWS:
        # Windows WDDM 32 GiB hosts: keep every cold expert resident (the mirror is mostly
        # pageable DDR5; only PIN_GIB is cudaHostRegister'd for GPU DMA).  The 512 MiB read
        # path and prompt-lent mirror copies were sized for headless hosts; on a 32 GiB
        # Windows laptop they compete with 1M host KV and shrink build_mirror().
        if total_gib >= 30.0:
            variables["STRATA_POLY_MIRROR_MAX_GIB"] = str(
                max(float(variables.get("STRATA_POLY_MIRROR_MAX_GIB", "0") or 0), 16.0)
            )
            variables["STRATA_POLY_MIRROR_LENT"] = "0"
        if "STRATA_POLY_READ_MIB" not in os.environ and variables.get("STRATA_POLY_READ_MIB") == "512":
            variables["STRATA_POLY_READ_MIB"] = "128"
    screen_override = os.environ.get("QWEN_DF2_SCREEN_VOCAB", "").strip()
    if screen_override:
        if not screen_override.isdigit():
            raise ValueError("QWEN_DF2_SCREEN_VOCAB must be a non-negative integer")
        variables["STRATA_POLY_DF2_SCREEN_VOCAB"] = screen_override
    variables.setdefault("STRATA_PLE_CACHE_FILE", str(DEFAULT_PLE_CACHE))
    return variables


def vram_reserve_mib(context, multi_batch):
    """VRAM margin left outside the engine's pool.

    Windows (WDDM) needs 384-512 MiB for DWM/DXGI. On a headless Linux host nothing else
    owns the GPU, so the margin shrinks to CUDA-context slack and the freed VRAM goes to
    hot experts. QWEN_VRAM_RESERVE_MIB overrides either default.
    """
    override = os.environ.get("QWEN_VRAM_RESERVE_MIB", "").strip()
    if override.isdigit() and int(override) >= 64:
        return override
    reserve = RUNTIME_CONFIG["native"]["vram_reserve_mib"]
    if not IS_WINDOWS:
        return str(reserve["linux"])
    if context > DEFAULT_CONTEXT:
        return str(reserve["windows_long"])
    return str(reserve["windows_multi_short"] if multi_batch else reserve["windows_single_short"])


def poly_command(key, draft, context, threads, profile, greedy, ple=None, *, slots=0):
    if ple is None:
        ple = SERVING_PLE if key == "q4" else "q8"
    if key == "q4" and ple not in (PACKAGE_PLE, SERVING_PLE):
        raise ValueError(f"{QUANTIZATION} must use its original second shard")
    if key != "q4" and ple == PACKAGE_PLE:
        raise ValueError("This PLE belongs to UD-Q4_K_M")
    model = model_path(key)
    second_shard(model)
    large = context > 524288
    kv = "q8_0" if slots else kv_format(context, key)
    engine = str(executable())
    prefix_dir = repo_path(RUNTIME_CONFIG["paths"]["prefix_cache_dir"])
    conv_dir = repo_path(RUNTIME_CONFIG["paths"]["conversation_cache_dir"])
    prefix_dir.mkdir(parents=True, exist_ok=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    multi_batch = slots > 1
    cmd = [
        engine,
        "--model",
        str(model),
        "--serve",
        "--trace-events",
        "--max-context",
        str(context),
        "--kv",
        kv,
        "--vram-pool",
        "--vram-reserve-mib",
        vram_reserve_mib(context, multi_batch),
        "--dense-requant",
        RUNTIME_CONFIG["native"]["dense_requant"],
        "--snap-dtype",
        RUNTIME_CONFIG["native"]["snap_dtype"],
        "--expert-profile",
        str(profile),
        "--threads",
        str(threads),
        "--eos-ids",
        ",".join(str(x) for x in RUNTIME_CONFIG["native"]["eos_ids"]),
        "--ple-direct" if large or key == "q4" or ple in ("bf16", PACKAGE_PLE) else "--ple-mmap",
        "--expert-swaps",
        "0",
        "--window",
        str(RUNTIME_CONFIG["native"]["window"]),
        "--prompt-batch",
        str(RUNTIME_CONFIG["native"]["prompt_batch_multi"] if multi_batch else RUNTIME_CONFIG["native"]["prompt_batch_single"]),
        "--stage-ahead",
        str(RUNTIME_CONFIG["native"]["stage_ahead"]),
        "--stage-ring",
        str(RUNTIME_CONFIG["native"]["stage_ring"]),
        "--stage-next",
        str(RUNTIME_CONFIG["native"]["stage_next"]),
        "--tail-skip",
        str(RUNTIME_CONFIG["native"]["tail_skip"]),
        "--defer-rank",
        RUNTIME_CONFIG["native"]["defer_rank"],
        "--radix-prefix",
        "--radix-fork-min",
        str(RUNTIME_CONFIG["native"]["radix_fork_min"]),
        "--checkpoint-dtype",
        RUNTIME_CONFIG["native"]["checkpoint_dtype"],
        "--shared-prefix-mib",
        str(RUNTIME_CONFIG["native"]["shared_prefix_mib"]),
        "--conversation-cache-mib",
        str(RUNTIME_CONFIG["native"]["conversation_cache_mib"]),
        "--conversation-cache-slots",
        str(max(RUNTIME_CONFIG["native"]["conversation_cache_slots_min"], slots * RUNTIME_CONFIG["native"]["conversation_cache_slots_multiplier"])),
        "--conversation-cache-min-tokens",
        str(RUNTIME_CONFIG["native"]["conversation_cache_min_tokens"]),
        "--conversation-cache-min-free-mib",
        str(RUNTIME_CONFIG["native"]["conversation_cache_min_free_mib"]),
        "--conversation-cache-disk-dir",
        str(conv_dir),
        "--conversation-cache-disk-mib",
        str(RUNTIME_CONFIG["native"]["conversation_cache_disk_mib"]),
        "--conversation-cache-disk-min-tokens",
        str(RUNTIME_CONFIG["native"]["conversation_cache_disk_min_tokens"]),
    ]
    pin_workers = os.environ.get("QWEN_PIN_WORKERS", "").strip()
    if not pin_workers and IS_WINDOWS:
        pin_workers = "auto"
    if pin_workers and pin_workers.lower() not in ("off", "none", "0"):
        cmd += ["--pin-workers", pin_workers]
    if uses_kv_block_cache(context, slots):
        # Bit-exact Q8_0 4K VRAM ring + 4096x4-cell VRAM LRU block cache (keeps CUDA graphs + DFlash2 active).
        cmd += [
            "--kv-block-cache",
            str(RUNTIME_CONFIG["native"]["kv_block_cache_size"]),
            "--kv-block-stage-above",
            str(RUNTIME_CONFIG["native"]["kv_block_stage_above"]),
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
        ]
    if ple == "bf16":
        cmd += ["--ple-gguf", str(model_path("ple-bf16"))]
    elif key == "q4" and ple == SERVING_PLE:
        cmd += ["--ple-gguf", str(ple_table_path())]
    if draft == "none":
        cmd.append("--no-draft")
    else:
        if draft == "df2":
            cmd += ["--dflash2", str(BASE / "df2"), "--draft-screen"]
        else:
            cmd += ["--draft-vocab-file", str(POLY / "draft_vocab.bin"), "--draft-head-q4"]
        if not greedy:
            cmd += ["--leviathan", "--draw-temp", str(RUNTIME_CONFIG["native"]["draw_temp"])]
    if RUNTIME_CONFIG["native"]["cold_lut"] == "q4":
        cmd.append("--cold-lut")
    elif RUNTIME_CONFIG["native"]["cold_lut"] == "q2":
        cmd.append("--cold-q2-lut")
    if RUNTIME_CONFIG["native"]["cold_lut_ram_mib"] > 0:
        cmd += ["--ram-experts-mib", str(RUNTIME_CONFIG["native"]["cold_lut_ram_mib"])]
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
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
        import codecs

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


@contextlib.contextmanager
def poly_session(args, context, folder, extra=()):
    profile = Path(folder) / "expert.prof"
    shutil.copyfile(DEFAULT_PROFILE, profile)
    slots = getattr(args, "slots", 0)
    cmd = poly_command(
        args.backend, args.draft, context, args.threads, profile, args.greedy, args.ple, slots=slots
    ) + list(extra)
    load = perf_counter()
    if getattr(args, "production", False) and (
        args.backend != "q4"
        or args.ple != SERVING_PLE
        or cmd.count("--ple-gguf") != 1
        or cmd[cmd.index("--ple-gguf") + 1] != str(ple_table_path())
        or "--hc-fp8" in cmd
        or executable() != LOCAL_ENGINE
        or any(k.startswith("QWEN_OVERLAY_") or k == "QWEN_BF16_TOKENS" for k in os.environ)
        or cmd.count("--model") != 1
        or cmd[cmd.index("--model") + 1] != str(model_path("q4"))
    ):
        raise RuntimeError("Production inference requires the pinned model for the active edition")
    variables = None
    if getattr(args, "production", False):
        verify_package()
        variables = env(context=context, slots=slots or 1)
    if args.ple in PLE_CACHE:
        # A row cache holds rows of one table format only.
        variables = variables if variables is not None else env(context=context, slots=slots or 1)
        variables["STRATA_PLE_CACHE_FILE"] = str(PLE_CACHE[args.ple])
    if getattr(args, "production", False):
        if slots > 1:
            variables.update(
                STRATA_POLY_HYBRID_DF2="1",
                STRATA_POLY_MULTI_SEG_ATTN="1",
                QWEN_KV_DEVICE_ROWS=str(8192 if slots <= 3 else 6144),
                QWEN_MIXED_PREFILL_ROWS="8192",
                QWEN_SLOT_CHECKPOINTS="1",
                QWEN_COOPERATIVE_PREFILL="1",
            )
        for flag in (
            "--model",
            "--draft-vocab-file",
            "--draft-model",
            "--dflash2",
            "--expert-profile",
            "--shared-prefix-dir",
            "--conversation-cache-disk-dir",
            "--ple-gguf",
        ):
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
