#pragma once

// Domain value objects for opt-in CUDA Exact-Order Async Sub-Batch Ring Staging
// (MOE_TURBO_AGG_ASYNC_RING=1) during token-aggregated MoE prefill (cuda_agg).
//
// Pure C++17/C++20 with zero CUDA, HIP, Metal, SYCL, or Windows headers so both
// the engine adapter and offline host verification tests share the exact types.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_turbo::prefill::aggregate {

inline constexpr const char* kEnvName = "MOE_TURBO_AGG_ASYNC_RING";
inline constexpr int kMinRingSlots = 2;
inline constexpr int kDefaultRingSlots = 3;
inline constexpr int kMaxRingSlots = 4;
inline constexpr int kDefaultCapMib = 192;
inline constexpr int kMinCapMib = 64;
inline constexpr int kMaxCapMib = 1024;
inline constexpr int kDefaultRampChunks = 2;
inline constexpr int kMaxRampChunks = 3;
inline constexpr int kMinFirstExperts = 1;
inline constexpr int kMaxFirstExperts = 64;
inline constexpr std::size_t kDefaultTailBytes = 256u;

enum class FallbackReason : std::uint32_t {
    Eligible = 0,
    Disabled = 1,
    MalformedEnv = 2,
    UnsupportedBackend = 3,
    AllCached = 4,
    NonblockingMirrorActive = 5,
    NotWindowOuter = 6,
    WindowNotAggregated = 7,
    MissingStageOrStream = 8,
    InvalidRingSlots = 9,
    SlotTooSmall = 10,
    PinBufferTooSmall = 11,
    Nvfp4ScatterActive = 12,
    UnalignedStage = 13,
    EmptyColdWork = 14,
    Count = 15,
};

inline constexpr const char* fallback_reason_name(FallbackReason reason) noexcept {
    switch (reason) {
        case FallbackReason::Eligible: return "eligible";
        case FallbackReason::Disabled: return "env-disabled";
        case FallbackReason::MalformedEnv: return "malformed-env";
        case FallbackReason::UnsupportedBackend: return "unsupported-backend";
        case FallbackReason::AllCached: return "all-cached";
        case FallbackReason::NonblockingMirrorActive: return "nonblocking-mirror-active";
        case FallbackReason::NotWindowOuter: return "not-window-outer";
        case FallbackReason::WindowNotAggregated: return "window-not-aggregated";
        case FallbackReason::MissingStageOrStream: return "missing-stage-or-stream";
        case FallbackReason::InvalidRingSlots: return "invalid-ring-slots";
        case FallbackReason::SlotTooSmall: return "slot-too-small";
        case FallbackReason::PinBufferTooSmall: return "pin-buffer-too-small";
        case FallbackReason::Nvfp4ScatterActive: return "nvfp4-scatter-active";
        case FallbackReason::UnalignedStage: return "unaligned-stage";
        case FallbackReason::EmptyColdWork: return "empty-cold-work";
        case FallbackReason::Count: break;
    }
    return "unknown";
}

struct Config {
    bool enabled = false;
    bool malformed = false;
    int slots = 0;                ///< 0 = inherit engine ring stage (or kDefaultRingSlots); else [2, 4]
    int cap_mib = 0;              ///< 0 = inherit engine ring cap (or kDefaultCapMib); else [64, 1024]
    bool cap_stage = true;        ///< cap widen_stage() to ring budget to reduce single-window VRAM peak
    int ramp_chunks = kDefaultRampChunks;  ///< number of initial small chunks for fast Chunk-0 startup [0, 3]
    int first_experts = 0;        ///< 0 = auto max(1, per_slot / 2); else explicit [1, 64]
    bool wddm_kick = true;        ///< flush WDDM command queue via cudaEventQuery after ready/free records
    bool trace = false;           ///< emit one-line stderr telemetry summary per window
};

struct EligibilityDecision {
    bool eligible = false;
    FallbackReason reason = FallbackReason::Disabled;
    int ring_slots = 0;
    std::size_t slot_stride = 0;
    int per_slot = 0;
    int per_pin = 0;
};

struct StageCapRequest {
    bool cuda_backend = false;
    bool cuda_agg_plan_ok = false;
    bool all_cached = false;
    bool has_upload_stream = false;
    bool nonblocking_mirror_active = false;
    bool win_outer_or_single = false;
    int engine_ring_stage = 0;
    int engine_ring_cap_mib = 0;
    std::size_t natural_wide_bytes = 0;
    std::size_t narrow_bytes = 0;
    std::size_t max_expert_bytes = 0;
    std::size_t tail_bytes = kDefaultTailBytes;
};

struct StageCapResult {
    bool applied = false;
    FallbackReason reason = FallbackReason::Disabled;
    int ring_slots = 0;
    std::size_t target_stage_bytes = 0;
    std::size_t saved_bytes = 0;
};

struct WindowEligibilityRequest {
    bool cuda_backend = false;
    bool win_outer = false;
    bool win_is_agg = false;
    bool all_cached = false;
    bool nonblocking_mirror_active = false;
    bool has_stage = false;
    bool has_upload_stream = false;
    bool has_host_pins = false;
    int engine_ring_stage = 0;
    std::uintptr_t stage_addr = 0;
    std::size_t stage_bytes = 0;
};

struct LayerEligibilityRequest {
    bool is_moe = false;
    bool has_mmq = false;
    bool use_nvfp4_scatter = false;
    int ring_slots = 0;
    std::size_t slot_stride = 0;
    std::size_t gu_step = 0;
    std::size_t d_bytes = 0;
    std::size_t chunk_bytes = 0;
    std::size_t tail_bytes = kDefaultTailBytes;
};

struct SliceSpec {
    std::int32_t expert_id = 0;
    int row_offset = 0;
    int len = 0;
};

struct SubbatchSpec {
    int total_rows = 0;
    int max_rows = 0;
    std::vector<SliceSpec> slices;
};

struct RingChunkOp {
    int subbatch_idx = 0;
    int slice_begin = 0;
    int slice_end = 0;
    int dx_row_offset = 0;
    bool is_segmented = false;
    bool emit_gather_add = true;
    std::vector<int> local_slot_indices;
};

struct RingChunk {
    std::vector<std::int32_t> experts;
    std::vector<RingChunkOp> ops;
};

struct RingPlan {
    std::vector<RingChunk> chunks;
    int total_subbatches = 0;
    int total_unique_experts_staged = 0;
    int heavy_dedup_saved = 0;
    int segmented_subbatches = 0;
    int segmented_chunks = 0;
};

struct TransferJob {
    std::uint64_t job_id = 0;
    int layer_idx = -1;
    int chunk_idx = 0;
    int slot = 0;
    bool wait_slot_free = false;
    bool wait_ev_free = false;
    const std::int32_t* experts = nullptr;
    int expert_count = 0;
    std::size_t slot_offset = 0;
};

struct ScheduledChunk {
    std::uint64_t job_id = 0;
    int slot = 0;
    int chunk_idx = 0;
};

struct TransferMetrics {
    std::int64_t htod_bytes = 0;
    std::int64_t htod_count = 0;
    double stage_wait_ms = 0.0;
    double host_copy_ms = 0.0;
    std::uint64_t wddm_kicks = 0;

    void accumulate(const TransferMetrics& other) noexcept {
        htod_bytes += other.htod_bytes;
        htod_count += other.htod_count;
        stage_wait_ms += other.stage_wait_ms;
        host_copy_ms += other.host_copy_ms;
        wddm_kicks += other.wddm_kicks;
    }
};

struct TelemetrySnapshot {
    std::uint64_t windows_active = 0;
    std::uint64_t layers_pipelined = 0;
    std::uint64_t layers_skipped_empty = 0;
    std::uint64_t total_chunks = 0;
    std::uint64_t total_subbatches = 0;
    std::uint64_t segmented_subbatches = 0;
    std::uint64_t heavy_dedup_saved = 0;
    std::uint64_t experts_staged = 0;
    std::int64_t htod_bytes = 0;
    std::int64_t htod_count = 0;
    std::uint64_t stage_cap_saved_bytes = 0;
    std::uint64_t wddm_kicks = 0;
    std::uint32_t max_in_flight = 0;
    double producer_stage_wait_ms = 0.0;
    double producer_host_copy_ms = 0.0;
    double consumer_enqueue_wait_ms = 0.0;
    std::uint64_t fallback_counts[static_cast<std::size_t>(FallbackReason::Count)] = {};
    FallbackReason last_fallback = FallbackReason::Eligible;
};

}  // namespace moe_turbo::prefill::aggregate
