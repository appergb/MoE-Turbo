#pragma once

#include <cstddef>
#include <cstdint>

namespace moe_turbo::experts::gr_bell_bridge {

// Fixed Qwen4 MoE + Gated Residual geometry supported by the fused bridge kernel.
inline constexpr int kExperts = 256;
inline constexpr int kUsed = 8;
inline constexpr int kEmbd = 2048;
inline constexpr int kHc = 4;
inline constexpr int kHcDim = kHc * kEmbd;  // 8192
inline constexpr int kHcLr = 256;
inline constexpr int kShortRows = 8;
inline constexpr int kMaxRows = 16;
inline constexpr int kMaxBellJobs = kMaxRows * kUsed;
inline constexpr int kMaxGroupSlots = 128;  // <= kPolyMoeMaxGroupSlots (512)
inline constexpr int kTypeQ8_0 = 8;
inline constexpr int kTypeBf16 = 30;
inline constexpr int kSlices = 8;
inline constexpr int kCtasPerSlice = 8;
inline constexpr int kGridCtas = kSlices * kCtasPerSlice;  // 64
inline constexpr int kBlockThreads = 512;                  // 16 warps

// 16-word (64-byte) per-Engine device arrival counter block:
//   words [0..7] : per-slice GR-up arrival counters (each 0 -> 7, self-reset to 0)
//   word  [8]    : global 8-slice router completion counter (0 -> 7, self-reset to 0)
//   words [9..15]: reserved zero padding (full 64B cache-line alignment)
inline constexpr int kCounterWords = 16;

enum class Mode : uint8_t {
    Off = 0,
    ShortRows = 1,  // Single-stream fused GR-up + 8-slice router + single bell (rows 1..8)
    Fused = 2,            // Single-stream fused GR-up + 8-slice router + single bell (rows 1..16)
    FusedAsync = 3,       // Fused + CUDA Graph side_st_ fork/join for post-bell sh_gate_inp
};

enum class BypassReason : uint8_t {
    None = 0,
    Disabled,
    ContextIneligible,      // not whole_rec and not unrecorded non-graph direct pass, or diverge/dump/block_pass
    BellIneligible,         // !bell || !bell_early_ring || bell_defer || has_ecard || router_rows_to_host
    LayerIneligible,        // !layer_moe || batched || layer_card_disabled || !mmvq_ok || !card_moe_ready
    RoutingOptionMismatch,  // tail_skip/renorm, cache/consensus bias, ahead, bf16 wide/tc override
    GrPathMismatch,         // hc_fp8, gr_planes_mma, !q_first, missing/split/unaligned GR weights or wrong types/scales
    ShapeMismatch,          // n_embd/hc/hc_lr/n_expert/n_used/stage_rows/bell_jobs_cap mismatch
    RowsOutOfRange,         // rows < 1 || rows > max_rows_for_mode || rows >= stage_rows
    RouterWeightMismatch,   // gate_inp or sh_gate_inp not BF16 scale=1 exact shape
    MissingBuffer,          // null required device/pinned buffer
    MisalignedPointer,      // pointer violates 16-byte / 4-byte vectorized alignment
    DownMmaUnavailable,     // rows > 8 requires gr_down_q8_mma which is disabled or unavailable
    DownLaunchFailed,       // runtime gr_down launch returned false
    BridgeLaunchFailed,     // runtime bridge kernel launch returned false
    Count,
};

inline constexpr const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::Off: return "off";
        case Mode::ShortRows: return "short";
        case Mode::Fused: return "fused";
        case Mode::FusedAsync: return "fused_async";
    }
    return "off";
}

inline constexpr const char* bypass_name(BypassReason r) noexcept {
    switch (r) {
        case BypassReason::None: return "none";
        case BypassReason::Disabled: return "disabled";
        case BypassReason::ContextIneligible: return "context_ineligible";
        case BypassReason::BellIneligible: return "bell_ineligible";
        case BypassReason::LayerIneligible: return "layer_ineligible";
        case BypassReason::RoutingOptionMismatch: return "routing_option_mismatch";
        case BypassReason::GrPathMismatch: return "gr_path_mismatch";
        case BypassReason::ShapeMismatch: return "shape_mismatch";
        case BypassReason::RowsOutOfRange: return "rows_out_of_range";
        case BypassReason::RouterWeightMismatch: return "router_weight_mismatch";
        case BypassReason::MissingBuffer: return "missing_buffer";
        case BypassReason::MisalignedPointer: return "misaligned_pointer";
        case BypassReason::DownMmaUnavailable: return "down_mma_unavailable";
        case BypassReason::DownLaunchFailed: return "down_launch_failed";
        case BypassReason::BridgeLaunchFailed: return "bridge_launch_failed";
        case BypassReason::Count: return "count";
    }
    return "unknown";
}

struct Config {
    Mode mode = Mode::Off;
    bool trace = false;

    constexpr bool enabled() const noexcept { return mode != Mode::Off; }
    constexpr bool allows_wide() const noexcept {
        return mode == Mode::Fused || mode == Mode::FusedAsync;
    }
    constexpr bool wants_async_side() const noexcept { return mode == Mode::FusedAsync; }
};

struct BridgeGateInput {
    // Execution context
    bool whole_rec = false;
    bool recording = false;
    bool graphs_enabled = false;
    bool bell_active = false;
    bool bell_early_ring = false;
    bool bell_defer = false;
    bool block_pass = false;
    bool dump = false;
    bool diverge_capture = false;
    bool has_ecard = false;
    bool layer_moe = false;
    bool batched = false;
    bool layer_card_disabled = false;
    bool mmvq_ids_supported = false;
    bool card_moe_ready = false;
    bool router_rows_to_host = false;
    bool ahead_active = false;
    bool tail_skip_or_renorm = false;
    bool route_bias_or_consensus = false;
    bool bf16_wide_override = false;
    bool hc_fp8_active = false;
    bool gr_planes_mma_active = false;
    bool q_first = false;
    bool gr_down_mma_enabled = true;
    bool force_short_down_mma = false;
    bool has_side_stream = false;
    bool side_shgate_pending = false;

    // Geometry
    int rows = 0;
    int stage_rows = 0;
    int bell_jobs_cap = 0;
    int bell_chunk_rows = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_embd = 0;
    int hc = 0;
    int hc_dim = 0;
    int hc_lr = 0;

    // GR weights (B.hc_ffn)
    bool gr_has_merged_down_inject = false;
    bool gr_has_split_inject = false;
    int gr_down_type = 0;
    float gr_down_scale = 0.0f;
    int gr_down_n_in = 0;
    int gr_down_n_out = 0;
    const void* gr_down_ptr = nullptr;

    int gr_up_type = 0;
    float gr_up_scale = 0.0f;
    int gr_up_n_in = 0;
    int gr_up_n_out = 0;
    const void* gr_up_ptr = nullptr;
    const void* gr_norm_ptr = nullptr;

    // Router & sh_gate_inp weights
    int gate_type = 0;
    float gate_scale = 0.0f;
    int gate_n_in = 0;
    int gate_n_out = 0;
    const void* gate_ptr = nullptr;

    bool fuse_sh_gate = false;
    int sh_gate_type = 0;
    float sh_gate_scale = 0.0f;
    int sh_gate_n_in = 0;
    int sh_gate_n_out = 0;
    const void* sh_gate_ptr = nullptr;

    // Buffers
    const void* r_ptr = nullptr;
    const void* ao_ptr = nullptr;
    const void* prev_inj_ptr = nullptr;
    const void* gr_xn_ptr = nullptr;
    const void* q8_ptr = nullptr;
    const void* gr_lo_ptr = nullptr;
    const void* gr_lo_q8_ptr = nullptr;
    const void* gr_gate_ptr = nullptr;
    const void* out_inj_ptr = nullptr;
    const void* xn_ptr = nullptr;
    const void* xq_ptr = nullptr;
    const void* hx_ptr = nullptr;
    const void* rl_ptr = nullptr;
    const void* sg_ptr = nullptr;
    const void* ids_ptr = nullptr;
    const void* wts_ptr = nullptr;
    const void* slots_ptr = nullptr;
    const void* bell_ptr = nullptr;
    const void* bell_seq_ptr = nullptr;
    const void* cnt_ptr = nullptr;
    const void* gr_q8_cnt_ptr = nullptr;

    bool want_group = false;
    const void* grp_ptr = nullptr;
};

struct BridgePlan {
    int rows = 0;
    int max_rows_bucket = 0;     // 1, 2, 4, 8, or 16
    bool inline_lo_quant = false;  // true for rows <= 8 (skips q4_gr_quant_lo_pdl)
    bool use_down_mma = false;   // true for rows 9..16 (uses q4_gr_down_q8_mma + pre-quantized lo_xq)
    bool defer_xq = false;       // true iff xq_ptr != nullptr (deferred strictly post-bell)
    bool defer_sh_gate = false;  // true iff sh_gate_inp runs strictly post-bell on st_
    bool async_side_shgate = false;  // true iff sh_gate_inp forks to side_st_ strictly post-bell
    bool build_groups = false;   // true iff rows >= 2 && want_group && grp_ptr != nullptr

    constexpr bool valid() const noexcept { return rows >= 1 && rows <= kMaxRows && max_rows_bucket > 0; }
};

struct TelemetrySnapshot {
    uint64_t hits = 0;
    uint64_t fallbacks = 0;
    uint64_t short_hits = 0;
    uint64_t wide_hits = 0;
    uint64_t inline_lo_quant_hits = 0;
    uint64_t deferred_xq_hits = 0;
    uint64_t deferred_shgate_st_hits = 0;
    uint64_t async_side_shgate_hits = 0;
    uint64_t groups_fused = 0;
    uint64_t rows_hist[kMaxRows + 1] = {};
    uint64_t bypass_counts[static_cast<size_t>(BypassReason::Count)] = {};
};

}  // namespace moe_turbo::experts::gr_bell_bridge
