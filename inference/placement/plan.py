"""Choose a reproducible operating point without changing the model's routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .device import choose
from .features import DRAFTERS, DRAIN, KV_ANTICIPATION, PAIRS, PLE_READERS, checked_experiments
from .kv_budget import ArchiveBudget, archive_budget, archive_read_rows
from .laptop import tune_laptop


@dataclass(frozen=True)
class Machine:
    name: str
    gpu: str
    total_mib: int
    free_mib: int
    ram_mib: int
    available_mib: int
    physical_cores: int
    logical_cores: int
    driver: str
    architecture: str
    cpu: str
    core_classes: tuple[tuple[int, int], ...] = ()
    cache_groups: int = 0
    numa_nodes: int = 0
    memory_types: tuple[int, ...] = ()
    memory_mt_s: int = 0
    memory_modules: int = 0
    bandwidth_gbs: float = 0.0
    bandwidth_threads: int = 0
    isa: tuple[str, ...] = ()
    gpu_bus_id: str = ""


@dataclass(frozen=True)
class Plan:
    context: int = 32768
    backend: Literal["poly", "llama-cpu", "llama-vulkan", "llama-cuda"] = "poly"
    moe_cache_mib: int = 4096
    quantization: Literal["ud-q4-k-xl", "q4-k-pure"] = "ud-q4-k-xl"
    drafter: str = "draft"
    draft: Literal["off", "mtp", "dflash2"] = "mtp"
    window: int = 4
    window_policy: str = "upstream"
    window_slope: float | None = None
    threads: int = 0
    worker_tail: int = 0
    worker_spin_us: int | None = None
    concurrency: int = 1
    prompt_batch: int = 1024
    prefill_pipeline: bool = True
    reserve_mib: int = 512
    host_floor_mib: int | None = None
    kv: Literal["fp16", "q8_0", "k8v4"] = "fp16"
    kv_blocks: int = 0
    kv_stage_above: int = 1024
    kv_ahead: int = 0
    kv_forecast: bool = False
    kv_warm_mib: int = 0
    kv_prefill_mib: int = 0
    kv_read_rows: int = 0
    kv_io_hints: int = 0
    kv_io_span: int = 1
    kv_reuse_mib: int = 0
    ple_direct: bool = False
    ple_warm_mib: int = 0
    pin_mib: int | None = None
    prefix_mib: int = 0
    expert_swaps: int = 64
    strategy: Literal["baseline", "doorbell", "tiles", "forecast", "demand", "predict"] = "doorbell"
    resident: int | None = None
    vram_pool: bool = False
    kv_whole: bool = False
    chunked_kv: bool = False
    exact_sampling: bool = True
    fixed_costs: bool = True
    force_window: bool = False
    draft_cut: str = "off"
    diagnostic: bool = True
    pin_workers: bool = False
    compact_index: bool = False
    draft_screen: bool = False
    draft_vocabulary: Literal["full", "en-cjk", "en", "dynamic"] = "full"
    draft_lookup: int = 3
    bell_thread: bool = False
    bell_prearm: bool = False
    staged_tiles: tuple[int, ...] = ()
    prefill_kick_ms: int | None = None
    lend_stage: bool = False
    full_graph: bool | None = None
    aggregate_tokens: int = 0
    aggregate_stages: int = 0
    bulk_pin_mib: int = 0
    ple_prefetch: bool = False
    coalesce_staging: bool = False
    read_ahead: bool | None = None
    spin_backoff: bool = False
    trace_steps: bool = False
    trace_experts: bool = False
    expert_half_life: int | None = None
    expert_placement: Literal["per-byte", "frequency", "balanced", "transfer"] = "per-byte"
    trades_per_round: int | None = None
    duplicate_discount: int = 0
    q8_gemv_max: int = 3
    big_pool: bool = False
    demote_reclaim: bool = False
    chain_threshold: float | None = None
    cold_kernel: Literal["upstream", "all", "single", "multi"] = "upstream"
    cold_prefetch: int = 2
    cold_vnni: bool = True
    cold_gate_rows: int = 0
    cold_down_rows: int = 0
    experiments: tuple[str, ...] = ()
    draft_quant: Literal["auto", "q4_0", "q8_0", "bf16"] = "auto"
    ple_cache_rows: int | None = None

    @property
    def read_window(self) -> int:
        """Limit the rows covered in one native read without shortening the request."""
        if self.kv_read_rows or not self.kv_warm_mib:
            return self.kv_read_rows
        return archive_read_rows(self.context, self.prompt_batch, self.kv, self.kv_warm_mib)

    @property
    def weights(self) -> str:
        return "calibration" if self.quantization == "q4-k-pure" else "weights"

    @property
    def assets(self) -> tuple[str, ...]:
        return (self.weights, self.drafter) if self.draft == "dflash2" else (self.weights,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "experiments", checked_experiments(self.experiments))
        if not self.ple_direct and PLE_READERS.keys() & set(self.experiments):
            raise ValueError("Parallel PLE readers require direct row I/O")
        if self.worker_tail and DRAIN.keys() & set(self.experiments):
            raise ValueError("worker_tail would disable the selected CPU tail scheduler")
        two_row = PAIRS.keys() & set(self.experiments)
        if two_row:
            if self.cold_kernel not in ("multi", "all"):
                raise ValueError("Two-row pair dispatch needs the multi or all cold kernel")
            if "pairs-gu" not in two_row and "cold-q6" not in self.experiments:
                raise ValueError("Two-row down projection requires cold-q6")
        if set(self.experiments).intersection(KV_ANTICIPATION) and not self.kv_warm_mib:
            raise ValueError("KV anticipation requires an active cold archive")
        layer_modes = {"kv-retain-layer", "kv-decode-cache"}.intersection(self.experiments)
        if len(layer_modes) > 1:
            raise ValueError("KV layer pages can serve only one decode reuse strategy")
        if layer_modes and (
            not self.kv_prefill_mib or set(self.experiments).intersection(KV_ANTICIPATION)
        ):
            raise ValueError("KV layer reuse requires layer staging without anticipation")
        if self.experiments and self.backend != "poly":
            raise ValueError("Experimental kernels require the PolyStrata backend")
        if type(self.worker_tail) is not int or not 0 <= self.worker_tail <= 64:
            raise ValueError("The fast worker reserve must be within 0..64 tasks")
        if self.worker_spin_us is not None and (
            type(self.worker_spin_us) is not int or not 0 <= self.worker_spin_us <= 20000
        ):
            raise ValueError("Worker spin duration must be within 0..20000 microseconds")
        if self.backend != "poly" and (self.worker_tail or self.worker_spin_us is not None):
            raise ValueError("Worker scheduling controls require PolyStrata")
        if self.ple_cache_rows is not None and not 0 <= self.ple_cache_rows <= 67108864:
            raise ValueError("Invalid PLE cache size")
        if type(self.ple_warm_mib) is not int or not 0 <= self.ple_warm_mib <= 16384:
            raise ValueError("Invalid PLE mapped warm-up budget")
        if self.ple_warm_mib and (self.backend != "poly" or self.ple_direct):
            raise ValueError("PLE weight warm-up requires a mapped native model")
        if self.draft_quant not in ("auto", "q4_0", "q8_0", "bf16") or (
            self.draft_quant != "auto" and self.draft != "dflash2"
        ):
            raise ValueError("Unsupported DFlash2 quantization")
        if "draft-head-q4" in self.experiments and (self.draft == "off" or self.draft_screen):
            raise ValueError("Draft head Q4 requires an active drafter and --no-draft-screen")
        if self.expert_placement not in ("per-byte", "frequency", "balanced", "transfer") or (
            self.expert_placement != "per-byte" and self.backend != "poly"
        ):
            raise ValueError("Unsupported expert placement policy")
        if self.expert_half_life is not None and not 1 <= self.expert_half_life <= 4096:
            raise ValueError("Expert cache half-life must be within 1..4096")
        if self.trades_per_round is not None and not 1 <= self.trades_per_round <= 64:
            raise ValueError("The swap scheduler can request at most 64 trades per round")
        if not 0 <= self.duplicate_discount <= 100 or not 1 <= self.q8_gemv_max <= 8:
            raise ValueError("Invalid residency discount or Q8 GEMV width")
        if (
            self.expert_half_life
            or self.trades_per_round
            or self.duplicate_discount
            or self.trace_experts
        ) and (
            self.backend != "poly"
            or self.concurrency != 1
            or self.chunked_kv
            or not self.expert_swaps
        ):
            raise ValueError("Hot expert management requires single-slot adaptive placement")
        if self.cold_kernel not in ("upstream", "all", "single", "multi"):
            raise ValueError("Unknown cold expert kernel")
        if type(self.cold_prefetch) is not int or not 0 <= self.cold_prefetch <= 5:
            raise ValueError("Expected an expert prefetch mode from 0 to 5")
        if self.cold_gate_rows not in range(0, 33, 4) or self.cold_down_rows not in range(0, 65, 4):
            raise ValueError("Cold expert task sizes must be multiples of 4 up to 32/64 rows")
        if (
            self.draft_vocabulary not in ("full", "en-cjk", "en", "dynamic")
            or not 0 <= self.draft_lookup <= 256
        ):
            raise ValueError("Unsupported proposal vocabulary or history length")
        if self.draft == "off" and self.draft_vocabulary != "full":
            raise ValueError("Proposal filtering requires an active drafter")
        if self.draft_vocabulary == "dynamic" and not (
            self.backend == "poly" and self.draft == "dflash2" and self.draft_screen
        ):
            raise ValueError("Dynamic vocabulary requires DFlash2 with 2-bit draft screening")
        if self.quantization not in ("ud-q4-k-xl", "q4-k-pure"):
            raise ValueError("Unsupported Heretic quantization")
        if self.backend not in ("poly", "llama-cpu", "llama-vulkan", "llama-cuda"):
            raise ValueError("Unknown local backend")
        if self.backend != "poly" and (
            self.draft != "off" or self.concurrency != 1 or self.kv_blocks or self.kv == "k8v4"
        ):
            raise ValueError(
                "llama.cpp supports one sequence without a speculative draft or tiered KV here"
            )
        if self.drafter not in DRAFTERS or not 0 <= self.moe_cache_mib <= 262144:
            raise ValueError("Invalid drafter or device cache budget")
        if self.prefill_kick_ms is not None and not 0 <= self.prefill_kick_ms <= 1000:
            raise ValueError("Invalid WDDM queue interval")
        cap = 32768 if self.aggregate_stages else 16384
        if type(self.aggregate_tokens) is not int or (
            self.aggregate_tokens and not 2048 <= self.aggregate_tokens <= cap
        ):
            raise ValueError("Unsupported token aggregation span")
        if self.aggregate_stages and (
            not self.aggregate_tokens or self.aggregate_stages not in (2, 3, 4)
        ):
            raise ValueError("Prefill aggregation requires 2 to 4 staging buffers")
        if not 0 <= self.bulk_pin_mib <= 262144 or self.bulk_pin_mib and self.pin_mib:
            raise ValueError("Choose only one pinned memory manager")
        if self.chain_threshold is not None and not 0 <= self.chain_threshold <= 1:
            raise ValueError("Invalid draft chain threshold")
        tiles = tuple(self.staged_tiles)
        if (
            len(tiles) > 7
            or any(type(n) is not int or not 0 < n < 100000 for n in tiles)
            or sorted(set(tiles)) != list(tiles)
        ):
            raise ValueError("Tile sizes must be strictly increasing positive integers")
        object.__setattr__(self, "staged_tiles", tiles)
        if not 1 <= self.context <= 1048576:
            raise ValueError("Context must be within Qwen4's native limit")
        if self.draft not in ("off", "mtp", "dflash2") or not 1 <= self.window <= 32:
            raise ValueError("Unsupported drafter or verify window")
        if self.kv not in ("fp16", "q8_0", "k8v4"):
            raise ValueError("Unsupported KV format")
        if not 1 <= self.concurrency <= 16 or not 0 <= self.threads <= 512:
            raise ValueError("Invalid worker or sequence count")
        if self.resident is not None and (not 0 <= self.resident <= 10240 or self.expert_swaps):
            raise ValueError("A fixed resident set requires --expert-swaps 0 and 0..10240 slots")
        if self.draft_cut not in ("off", "auto", "on") and not 0 <= float(self.draft_cut) <= 1:
            raise ValueError("Invalid draft cutoff")
        if self.pin_mib is not None and not 0 <= self.pin_mib <= 262144:
            raise ValueError("Invalid pinned expert budget")
        if self.chunked_kv and not self.kv_blocks:
            raise ValueError("Chunked host KV requires a block cache")
        if self.kv_ahead and not (
            1 <= self.kv_ahead <= 512
            and self.kv_blocks
            and (self.chunked_kv or self.concurrency > 1)
            and self.kv in ("q8_0", "fp16")
        ):
            raise ValueError("KV prefetch needs 1..512 blocks and a chunked q8_0 or fp16 cache")
        if self.kv_forecast and not self.kv_ahead:
            raise ValueError("Cross-layer KV forecast requires a prefetch budget")
        if self.kv_warm_mib and not (
            1 <= self.kv_warm_mib <= 131072
            and self.chunked_kv
            and self.kv in ("fp16", "q8_0")
            and self.concurrency == 1
            and self.kv_stage_above == 0
            and self.backend == "poly"
        ):
            raise ValueError(
                "Cold KV requires one chunked Q8 or FP16 sequence with --kv-stage-above 0"
            )
        if not 1 <= self.kv_io_span <= 32 or self.kv_io_span > 1 and not self.kv_warm_mib:
            raise ValueError("Cold KV coalescing requires a warm cache and 1..32 blocks per read")
        if (
            type(self.kv_prefill_mib) is not int
            or not 0 <= self.kv_prefill_mib <= 4096
            or self.kv_prefill_mib
            and not self.kv_warm_mib
        ):
            raise ValueError("Layer prefetch requires a cold KV tier and a budget of 0..4096 MiB")
        if not 0 <= self.kv_io_hints <= 32 or self.kv_io_hints and not self.kv_warm_mib:
            raise ValueError("IOCP hints require a warm cache and a budget of 0 to 32")
        if (
            type(self.kv_reuse_mib) is not int
            or not 0 <= self.kv_reuse_mib <= 1024
            or self.kv_reuse_mib
            and not self.kv_warm_mib
        ):
            raise ValueError("KV read reuse requires the IOCP tier and a budget of 0 to 1024 MiB")
        if self.kv_whole and self.kv_blocks:
            raise ValueError("Preallocated KV and tiered KV are mutually exclusive")
        if self.kv_blocks and (self.kv_blocks < 1024 or self.kv_blocks % 32):
            raise ValueError("KV cache needs at least 1024 blocks, in groups of 32")
        if self.kv_stage_above < 0 or self.prefix_mib < 0 or not 0 <= self.expert_swaps <= 256:
            raise ValueError("Invalid cache budget")
        if not 32 <= self.prompt_batch <= 65536 or self.reserve_mib < 256:
            raise ValueError("Invalid prefill or VRAM budget")
        if self.host_floor_mib is not None and (
            self.backend != "poly"
            or type(self.host_floor_mib) is not int
            or not 0 <= self.host_floor_mib <= 131072
        ):
            raise ValueError("Invalid host memory floor for PolyStrata")
        if (
            type(self.kv_read_rows) is not int
            or self.kv_read_rows
            and (
                self.backend != "poly"
                or not self.prompt_batch <= self.kv_read_rows <= 1048576
                or self.kv_read_rows % self.prompt_batch
            )
        ):
            raise ValueError("KV read window must cover whole native prompt batches")
        if self.strategy not in ("baseline", "doorbell", "tiles", "forecast", "demand", "predict"):
            raise ValueError("Unknown execution strategy")
        if self.strategy in ("demand", "predict") and (self.concurrency != 1 or self.chunked_kv):
            raise ValueError("DMA staging shares the serial decode arena")


def recommend(
    host: Machine,
    context: int,
    concurrency: int = 1,
    backend: str | None = None,
    *,
    native_storage: bool = False,
    laptop_text: bool = False,
) -> Plan:
    if not backend:
        backend = choose(host.gpu, host.total_mib, host.architecture, vulkan_available=True)
    physical = max(1, host.physical_cores)
    smt = max(0, host.logical_cores - physical)
    mixed = 0 < smt < physical
    workers = max(1, min(physical, 2 * smt if mixed else physical, host.logical_cores - 2))
    if len(host.core_classes) > 1:
        fast = host.core_classes[-1][1]
        workers = min(physical, max(fast, min(2 * fast, host.logical_cores - 2)))
    if host.bandwidth_threads:
        workers = max(1, min(workers, max(8, host.bandwidth_threads * 2)))
    if backend != "poly":
        return Plan(
            backend=backend,
            context=context,
            draft="off",
            window=1,
            concurrency=concurrency,
            threads=workers,
            strategy="baseline",
            expert_swaps=0,
            prefill_pipeline=False,
            prompt_batch=512,
            moe_cache_mib=max(1024, host.total_mib or 4096),
        )
    limited = host.total_mib < 7000 or host.ram_mib < 22000
    large = host.total_mib >= 23000
    long_input = context > (131072 if large else 65536)
    reserve = min(1536, max(384, host.total_mib // 16))
    long_single = context >= 524288 and concurrency == 1
    if long_single and host.total_mib >= 7680:
        reserve = max(1280, reserve)
    use_speculation = not limited and (concurrency == 1 or host.total_mib >= 11000)
    whole = not long_input and context <= 32768 and concurrency == 1 and not limited
    archive = (
        archive_budget(context, host.ram_mib, host.available_mib)
        if native_storage and long_input and concurrency == 1
        else ArchiveBudget()
    )
    warm = archive.warm_mib
    plan = Plan(
        context=context,
        draft="dflash2" if use_speculation else "off",
        draft_screen=use_speculation,
        window=8 if use_speculation else 1,
        strategy="forecast" if use_speculation else "doorbell",
        threads=workers,
        prompt_batch=512 if limited else (1024 if long_input else 2048),
        reserve_mib=reserve,
        host_floor_mib=min(6144, max(3072, host.ram_mib // 6)) if long_single else None,
        concurrency=concurrency,
        kv_blocks=(4096 if large else 2048) if long_input else 0,
        kv_stage_above=0 if long_input or concurrency > 1 else 1024,
        kv_warm_mib=warm,
        kv_prefill_mib=archive.prefill_mib,
        kv_io_hints=32 if warm else 0,
        kv_io_span=16 if warm else 1,
        kv_reuse_mib=archive.reuse_mib,
        kv_ahead=128 if warm else 0,
        kv_whole=whole,
        chunked_kv=long_input,
        ple_direct=host.ram_mib < 46080,
        pin_mib=0 if host.ram_mib < 46080 else None,
        prefix_mib=0
        if warm or limited or context > 262144
        else min(2048, host.available_mib // 32),
    )
    return tune_laptop(plan, host, laptop_text=laptop_text) if native_storage else plan
