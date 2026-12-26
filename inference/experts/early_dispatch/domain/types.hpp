#pragma once

// Pure domain value types for the CUDA early-dispatch vertical slice
// (MOE_TURBO_EARLY_DISPATCH). Compatible with C++17 (NVCC) and C++20 (host).
// Zero external dependencies beyond standard integer/size headers.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::experts::early_dispatch {

inline constexpr int kMaxRows = 8;
inline constexpr int kExperts = 256;
inline constexpr int kUsedExperts = 8;
inline constexpr int kEmbd = 2048;
inline constexpr int kRouterRowsPerCta = 4;
inline constexpr int kRouterCtas = kExperts / kRouterRowsPerCta;  // 64
inline constexpr int kMaxBellJobs = 64;                           // kMaxRows * kUsedExperts
inline constexpr int kTypeBf16 = 30;                              // GGML_TYPE_BF16 / poly kTypeBF16
inline constexpr std::size_t kAlign16 = 16u;
inline constexpr int kDoneCounterWords = 16;

/// Orthogonal, finite mode selection for MOE_TURBO_EARLY_DISPATCH (default Off).
enum class Mode : std::uint8_t {
    Off = 0,
    Bell = 1,              // Fused pre-bell router + route + count + float4 h_x_ + bell->ring (+ post-ring group)
    BellDeferShgate = 2,   // Same as Bell, plus defer sh_gate_inp GEMV into moe_shared after bell->ring
    Return = 3,            // Vectorized 128-bit ld.global.cv.v4.f32 bell return only
    All = 4,               // Bell + Return
    AllDeferShgate = 5,    // BellDeferShgate + Return
};

inline constexpr bool mode_uses_pre_bell(Mode m) noexcept {
    return m == Mode::Bell || m == Mode::BellDeferShgate || m == Mode::All || m == Mode::AllDeferShgate;
}

inline constexpr bool mode_defers_shgate(Mode m) noexcept {
    return m == Mode::BellDeferShgate || m == Mode::AllDeferShgate;
}

inline constexpr bool mode_uses_vec4_return(Mode m) noexcept {
    return m == Mode::Return || m == Mode::All || m == Mode::AllDeferShgate;
}

inline constexpr const char* mode_name(Mode m) noexcept {
    switch (m) {
        case Mode::Off: return "off";
        case Mode::Bell: return "bell";
        case Mode::BellDeferShgate: return "bell_defer_shgate";
        case Mode::Return: return "return";
        case Mode::All: return "all";
        case Mode::AllDeferShgate: return "all_defer_shgate";
    }
    return "off";
}

/// Immutable slice configuration supplied by a ConfigSource adapter.
struct PolicyConfig {
    Mode mode = Mode::Off;
    bool trace = false;

    constexpr bool enabled() const noexcept { return mode != Mode::Off; }
    constexpr bool uses_pre_bell() const noexcept { return mode_uses_pre_bell(mode); }
    constexpr bool defers_shgate() const noexcept { return mode_defers_shgate(mode); }
    constexpr bool uses_vec4_return() const noexcept { return mode_uses_vec4_return(mode); }
};

/// Strict fallback/bypass reasons for both pre-bell dispatch and vec4 return.
enum class BypassReason : std::uint8_t {
    None = 0,
    Disabled,
    NotWholeOrDirect,
    BellInactive,
    DeferredBell,
    DualBell,
    BlockPass,
    DumpActive,
    ExternalCard,
    TailFilterActive,
    RouteBiasActive,
    LayerUnsupported,
    RowsOutOfRange,
    GeometryMismatch,
    WeightTypeOrScale,
    PointerNullOrUnaligned,
    WideOrTcBf16Override,
    ReturnProfileOrVerifyQ8,
    ReturnAlignmentOrSize,
    LaunchFailed,
    Count
};

inline constexpr std::size_t bypass_index(BypassReason r) noexcept {
    return static_cast<std::size_t>(r);
}

inline constexpr const char* bypass_name(BypassReason r) noexcept {
    switch (r) {
        case BypassReason::None: return "none";
        case BypassReason::Disabled: return "disabled";
        case BypassReason::NotWholeOrDirect: return "not_whole_or_direct";
        case BypassReason::BellInactive: return "bell_inactive";
        case BypassReason::DeferredBell: return "deferred_bell";
        case BypassReason::DualBell: return "dual_bell";
        case BypassReason::BlockPass: return "block_pass";
        case BypassReason::DumpActive: return "dump_active";
        case BypassReason::ExternalCard: return "external_card";
        case BypassReason::TailFilterActive: return "tail_filter";
        case BypassReason::RouteBiasActive: return "route_bias";
        case BypassReason::LayerUnsupported: return "layer_unsupported";
        case BypassReason::RowsOutOfRange: return "rows_out_of_range";
        case BypassReason::GeometryMismatch: return "geometry";
        case BypassReason::WeightTypeOrScale: return "weight_type_or_scale";
        case BypassReason::PointerNullOrUnaligned: return "ptr_null_or_unaligned";
        case BypassReason::WideOrTcBf16Override: return "bf16_override";
        case BypassReason::ReturnProfileOrVerifyQ8: return "return_profile_or_vq8";
        case BypassReason::ReturnAlignmentOrSize: return "return_align_or_size";
        case BypassReason::LaunchFailed: return "launch_failed";
        case BypassReason::Count: return "count";
    }
    return "unknown";
}

/// Complete, pure host inputs to the pre-bell eligibility gate.
struct PreBellGateInput {
    bool whole_rec = false;
    bool recording = false;
    bool bell_active = false;
    bool bell_early_ring = false;
    bool bell_defer = false;
    bool block_pass = false;
    bool dump = false;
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
    bool bf16_tc_or_wide_override = false;

    int rows = 0;
    int stage_rows = 0;
    int bell_jobs_cap = 0;
    int bell_chunk_rows = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_embd = 0;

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

    const void* xn_ptr = nullptr;
    const void* hx_ptr = nullptr;
    const void* rl_ptr = nullptr;
    const void* sg_ptr = nullptr;
    const void* ids_ptr = nullptr;
    const void* wts_ptr = nullptr;
    const void* slots_ptr = nullptr;
    const void* bell_ptr = nullptr;
    const void* bell_seq_ptr = nullptr;
    const void* done_cnt_ptr = nullptr;

    bool want_group = false;
    const void* grp_ptr = nullptr;
};

/// Verified launch plan produced by the pure host gate.
struct PreBellPlan {
    int rows = 0;
    int copy_ctas = 0;
    bool run_sh_gate_cta = false;
    bool defer_sh_gate = false;
    bool build_groups = false;

    constexpr int arrival_ctas() const noexcept { return kRouterCtas + copy_ctas; }
    constexpr int total_ctas() const noexcept { return arrival_ctas() + (run_sh_gate_cta ? 1 : 0); }
    constexpr bool valid() const noexcept { return rows >= 1 && rows <= kMaxRows && copy_ctas >= 1; }
};

/// Pure host inputs to the vectorized 128-bit bell-return gate.
struct ReturnGateInput {
    bool is_profile_mode = false;
    bool verify_q8_taking = false;
    int elements = 0;
    const void* bell_ptr = nullptr;
    const void* seq_ptr = nullptr;
    const void* hy_ptr = nullptr;
    const void* acc_ptr = nullptr;
};

/// Verified launch plan for vectorized 128-bit bell return.
struct ReturnPlan {
    int elements = 0;
    int blocks = 0;

    constexpr bool valid() const noexcept { return elements > 0 && (elements & 3) == 0 && blocks >= 1; }
};

/// Snapshot of host + optional device telemetry counters.
struct TelemetrySnapshot {
    std::uint64_t pre_bell_hits = 0;
    std::uint64_t pre_bell_fallbacks = 0;
    std::uint64_t pre_bell_with_shgate = 0;
    std::uint64_t pre_bell_deferred_shgate = 0;
    std::uint64_t pre_bell_with_groups = 0;
    std::uint64_t pre_bell_rows[kMaxRows + 1] = {};
    std::uint64_t return_hits = 0;
    std::uint64_t return_fallbacks = 0;
    std::uint64_t return_bytes = 0;
    std::uint64_t fallback_by_reason[static_cast<std::size_t>(BypassReason::Count)] = {};

    bool device_counters_ok = false;
    std::uint64_t device_bell_execs = 0;
    std::uint64_t device_bell_rings = 0;
    std::uint64_t device_bell_empty = 0;
    std::uint64_t device_bell_aborts = 0;
    std::uint64_t device_bell_groups = 0;
    std::uint64_t device_return_execs = 0;
    std::uint64_t device_return_bytes = 0;
};

}  // namespace moe_turbo::experts::early_dispatch
