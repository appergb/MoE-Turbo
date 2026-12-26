#pragma once

// Domain value types for opt-in CUDA Prefill Hybrid Ring Streaming
// (MOE_TURBO_PREFILL_STREAMING, default OFF).
//
// Pure C++17: zero CUDA/HIP/Windows headers and zero bare min/max macro-unsafe
// calls so MSVC builds with <windows.h> remain macro-safe.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::prefill::streaming {

inline constexpr int kRingSlotsMin = 2;
inline constexpr int kRingSlotsDefault = 3;
inline constexpr int kRingSlotsMax = 4;

inline constexpr int kStageCapAutoMib = 192;
inline constexpr int kStageCapMinMib = 64;
inline constexpr int kStageCapMaxMib = 1024;

inline constexpr std::size_t kSlotAlignBytes = 256u;
inline constexpr std::size_t kTailAlignBytes = 256u;

struct Config {
    bool enabled = false;
    bool malformed = false;
    int ring_slots = 0;       // 0 = auto (inherit engine ring stage in [2, 4], else 3)
    int stage_cap_mib = -1;   // -1 = auto (inherit engine cap > 0, else 192), 0 = off, [64..1024] = explicit
    bool cap_stage = true;    // use the hybrid transfer only if the original staging area fits
    bool cross_layer = true;  // pre-stage il+1 chunks into freed ring slots while st_ finishes il (off on overflow)
    bool wddm_kick = true;    // cudaEventQuery flush on ready (worker) and free (consumer) events
    bool trace = false;       // emit single-line stderr telemetry summary at window exit
};

// Bit-packed lock-free representation of Config for < 1 ns hot-path reads.
inline constexpr std::uint64_t encode_config(const Config& c) noexcept {
    std::uint64_t bits = 0u;
    if (c.enabled) bits |= (1ull << 0);
    if (c.malformed) bits |= (1ull << 1);
    if (c.cap_stage) bits |= (1ull << 2);
    if (c.cross_layer) bits |= (1ull << 3);
    if (c.wddm_kick) bits |= (1ull << 4);
    if (c.trace) bits |= (1ull << 5);
    const std::uint64_t slots =
        (c.ring_slots >= 0 && c.ring_slots <= kRingSlotsMax) ? static_cast<std::uint64_t>(c.ring_slots) : 0ull;
    bits |= (slots & 0xfull) << 8;
    // stage_cap_mib encoded with +1 bias: -1 -> 0, 0 -> 1, 64..1024 -> 65..1025.
    std::uint64_t cap_enc = 0ull;
    if (c.stage_cap_mib == 0) {
        cap_enc = 1ull;
    } else if (c.stage_cap_mib >= kStageCapMinMib && c.stage_cap_mib <= kStageCapMaxMib) {
        cap_enc = static_cast<std::uint64_t>(c.stage_cap_mib) + 1ull;
    }
    bits |= (cap_enc & 0xfffu) << 16;
    return bits;
}

inline constexpr Config decode_config(std::uint64_t bits) noexcept {
    Config c{};
    c.enabled = (bits & (1ull << 0)) != 0u;
    c.malformed = (bits & (1ull << 1)) != 0u;
    c.cap_stage = (bits & (1ull << 2)) != 0u;
    c.cross_layer = (bits & (1ull << 3)) != 0u;
    c.wddm_kick = (bits & (1ull << 4)) != 0u;
    c.trace = (bits & (1ull << 5)) != 0u;
    c.ring_slots = static_cast<int>((bits >> 8) & 0xfull);
    const std::uint64_t cap_enc = (bits >> 16) & 0xfffu;
    if (cap_enc == 0ull) {
        c.stage_cap_mib = -1;
    } else if (cap_enc == 1ull) {
        c.stage_cap_mib = 0;
    } else {
        c.stage_cap_mib = static_cast<int>(cap_enc - 1ull);
    }
    return c;
}

enum class FallbackReason : std::uint8_t {
    Eligible = 0,
    Disabled,
    MalformedEnv,
    NonCudaBackend,
    NotWinOuter,
    NotAggWindow,
    AllCached,
    FullMirrorActive,
    StageDecodeLent,
    MissingStageBuffer,
    MissingUploadStream,
    MissingHostBounce,
    StageMisaligned,
    StageTooSmall,
    NotMoeMmqLayer,
    BounceBufferTooSmall,
    InvalidLayerCount,
    Count,
};

inline constexpr std::size_t kFallbackReasonCount = static_cast<std::size_t>(FallbackReason::Count);

inline constexpr const char* fallback_reason_name(FallbackReason r) noexcept {
    switch (r) {
        case FallbackReason::Eligible: return "eligible";
        case FallbackReason::Disabled: return "disabled";
        case FallbackReason::MalformedEnv: return "malformed_env";
        case FallbackReason::NonCudaBackend: return "non_cuda_backend";
        case FallbackReason::NotWinOuter: return "not_win_outer";
        case FallbackReason::NotAggWindow: return "not_agg_window";
        case FallbackReason::AllCached: return "all_cached";
        case FallbackReason::FullMirrorActive: return "full_mirror_active";
        case FallbackReason::StageDecodeLent: return "stage_decode_lent";
        case FallbackReason::MissingStageBuffer: return "missing_stage_buffer";
        case FallbackReason::MissingUploadStream: return "missing_upload_stream";
        case FallbackReason::MissingHostBounce: return "missing_host_bounce";
        case FallbackReason::StageMisaligned: return "stage_misaligned";
        case FallbackReason::StageTooSmall: return "stage_too_small";
        case FallbackReason::NotMoeMmqLayer: return "not_moe_mmq_layer";
        case FallbackReason::BounceBufferTooSmall: return "bounce_buffer_too_small";
        case FallbackReason::InvalidLayerCount: return "invalid_layer_count";
        case FallbackReason::Count: break;
    }
    return "unknown";
}

struct StageCapRequest {
    bool cuda_backend = false;
    bool cuda_agg_plan_ok = false;
    bool all_cached = false;
    bool full_mirror_active = false;
    bool has_upload_stream = false;
    bool win_outer_or_single = false;
    int engine_ring_stage = 0;
    int engine_ring_cap_mib = 0;
    std::size_t natural_wide_bytes = 0;
    std::size_t narrow_bytes = 0;
    std::size_t max_expert_bytes = 0;
    std::size_t tail_bytes = kTailAlignBytes;
};

struct StageCapResult {
    bool applied = false;
    std::size_t target_stage_bytes = 0;
    std::size_t saved_bytes = 0;
    int ring_slots = 0;
    FallbackReason reason = FallbackReason::Disabled;
};

struct WindowEligibilityRequest {
    bool cuda_backend = false;
    bool win_outer = false;
    bool win_is_agg = false;
    bool all_cached = false;
    bool full_mirror_active = false;
    bool stage_decode_lent = false;
    bool has_stage = false;
    bool has_upload_stream = false;
    bool has_host_bounce = false;
    int engine_ring_stage = 0;
    int n_layers = 0;
    std::uintptr_t stage_addr = 0;
    std::size_t stage_bytes = 0;
};

struct LayerEligibilityRequest {
    bool is_moe = false;
    bool has_mmq = false;
    int ring_slots = 0;
    std::size_t slot_stride = 0;
    std::size_t gu_step = 0;
    std::size_t d_bytes = 0;
    std::size_t chunk_bytes = 0;
    std::size_t tail_bytes = kTailAlignBytes;
};

struct EligibilityDecision {
    bool eligible = false;
    FallbackReason reason = FallbackReason::Disabled;
    int ring_slots = 0;
    std::size_t slot_stride = 0;
    int per_slot = 0;
};

struct ChunkSlice {
    int offset = 0;  // start index inside L.ahead
    int count = 0;   // number of experts in this chunk (1..per_slot)
};

struct SlotChunk {
    int slot = 0;
    int offset = 0;
    int count = 0;
};

struct PinnedDmaRun {
    int j0 = 0;
    int count = 0;
    const std::uint8_t* src = nullptr;
};

struct BounceRun {
    std::size_t k0 = 0;     // start index within current planar bounce sub-chunk [0..c)
    int j0 = 0;             // destination expert index within chunk [0..chunk_count)
    std::size_t count = 0;  // contiguous experts in this run
};

struct StreamJob {
    int layer_idx = -1;
    int chunk_idx = -1;
    int slot = 0;
    std::size_t slot_offset = 0;
    bool wait_slot_free = false;
    bool wait_ev_free = false;
    bool cross_layer_prefetched = false;
    std::uint64_t ticket_gen = 0;
    std::vector<std::int32_t> experts;
};

struct ChunkTransferMetrics {
    std::int64_t pinned_htod_bytes = 0;
    std::int64_t pinned_htod_count = 0;
    std::int64_t bounce_htod_bytes = 0;
    std::int64_t bounce_htod_count = 0;
    std::int64_t pinned_experts = 0;
    std::int64_t bounce_experts = 0;
    std::uint64_t bounce_subchunks = 0;
    std::uint64_t wddm_kicks = 0;
    double worker_stage_wait_ms = 0.0;
    double worker_host_copy_ms = 0.0;
    double worker_submit_ms = 0.0;

    std::int64_t total_htod_bytes() const noexcept { return pinned_htod_bytes + bounce_htod_bytes; }
    std::int64_t total_htod_count() const noexcept { return pinned_htod_count + bounce_htod_count; }

    void add(const ChunkTransferMetrics& o) noexcept {
        pinned_htod_bytes += o.pinned_htod_bytes;
        pinned_htod_count += o.pinned_htod_count;
        bounce_htod_bytes += o.bounce_htod_bytes;
        bounce_htod_count += o.bounce_htod_count;
        pinned_experts += o.pinned_experts;
        bounce_experts += o.bounce_experts;
        bounce_subchunks += o.bounce_subchunks;
        wddm_kicks += o.wddm_kicks;
        worker_stage_wait_ms += o.worker_stage_wait_ms;
        worker_host_copy_ms += o.worker_host_copy_ms;
        worker_submit_ms += o.worker_submit_ms;
    }
};

struct TelemetrySnapshot {
    std::uint64_t windows_started = 0;
    std::uint64_t layers_run = 0;
    std::uint64_t layers_overflow_reset = 0;
    std::uint64_t non_ring_drains = 0;
    std::uint64_t stage_cap_applied = 0;
    std::uint64_t stage_cap_saved_bytes = 0;
    std::uint64_t chunks_enqueued = 0;
    std::uint64_t chunks_pure_pinned = 0;
    std::uint64_t chunks_mixed = 0;
    std::uint64_t chunks_pure_bounce = 0;
    std::uint64_t cross_layer_chunks = 0;
    std::int64_t pinned_experts = 0;
    std::int64_t bounce_experts = 0;
    std::int64_t pinned_htod_bytes = 0;
    std::int64_t pinned_htod_count = 0;
    std::int64_t bounce_htod_bytes = 0;
    std::int64_t bounce_htod_count = 0;
    std::uint64_t bounce_subchunks = 0;
    std::uint64_t worker_wddm_kicks = 0;
    std::uint64_t consumer_wddm_kicks = 0;
    double worker_stage_wait_ms = 0.0;
    double worker_host_copy_ms = 0.0;
    double worker_submit_ms = 0.0;
    double main_ready_wait_ms = 0.0;
    std::uint64_t fallback_counts[kFallbackReasonCount] = {};
};

}  // namespace moe_turbo::prefill::streaming
