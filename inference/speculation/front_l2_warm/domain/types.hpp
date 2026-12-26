#pragma once

// Pure domain types for the opt-in binding L2 front-half weight warmer
// (MOE_TURBO_FRONT_L2_WARM, default OFF).
//
// Zero CUDA runtime, environment, or process-global dependencies so host
// policies, device kernels, and offline tests share one exact POD contract.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::speculation::front_l2_warm {

inline constexpr int kMaxSlices = 16;
inline constexpr int kMaxVerifyRows = 16;
inline constexpr int kDefaultGridBlocks = 16;
inline constexpr int kDefaultBudgetMiB = 28;
inline constexpr int kMinBudgetMiB = 1;
inline constexpr int kMaxBudgetMiB = 32;
inline constexpr int kMinGridBlocks = 4;
inline constexpr int kMaxGridBlocks = 32;
inline constexpr int kThreadsPerBlock = 256;
inline constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
inline constexpr int kWorkerWarpsPerBlock = kWarpsPerBlock - 1;
inline constexpr std::uintptr_t kL2LineBytes = 128u;
inline constexpr std::uintptr_t kSectorBytes = 32u;

inline constexpr int kTypeQ8_0 = 8;
inline constexpr int kTypeQ6_K = 14;
inline constexpr int kTypeQ8Planes = 1002;
inline constexpr int kQ8Block = 32;
inline constexpr int kQ6KBlock = 256;
inline constexpr int kQ8_0BlockBytes = 34;
inline constexpr int kQ6KBlockBytes = 210;

/// Device-side per-Engine synchronization & anti-DCE sink state (16 bytes).
/// Allocated via Engine::dmalloc() ONLY when front_l2_warm is enabled.
///   words[0]: L2 broadcast ring seq completed for bell 0 (single/first chunk)
///   words[1]: L2 broadcast ring seq completed for bell 1 (dual-bell second chunk)
///   words[2]: live XOR checksum sink so PTXAS never eliminates binding loads
///   words[3]: reserved (zero-initialized)
inline constexpr std::size_t kDeviceStateWords = 4u;

enum class WarmMode : std::uint8_t {
    Off = 0,
    /// Binding 32-byte sector-guaranteed ld.global.cg.u32 (hc_attn + QKV + L39 head).
    Sector32 = 1,
    /// Binding 32-byte sector-guaranteed on QKV only (ablation vs verify_q8).
    Sector32QkvOnly = 2,
    /// Binding 128-byte strided ld.global.cg.L2::128B.u32 (hc_attn + QKV + L39 head).
    Bind128 = 3,
    /// Binding 256-byte strided ld.global.cg.L2::256B.u32 (hc_attn + QKV + L39 head).
    Bind256 = 4,
    /// Contiguous binding 16-byte ld.global.cg.v4.u32 (hc_attn + QKV + L39 head).
    Full16 = 5,
    /// Non-binding prefetch.global.L2 with 1-poller L2 flag + hc_attn + L39 + vec4 merge
    /// (control ablation isolating binding loads from grid/slice/merge changes).
    Prefetch = 6,
};

enum class TargetSite : std::uint8_t {
    None = 0,
    NextLayerFront = 1,
    OutputHead = 2,
};

enum class BypassReason : std::uint8_t {
    None = 0,
    Disabled,
    RowsOutOfRange,
    NoBell,
    LayerOrder,
    MissingWeight,
    UnsupportedType,
    InvalidShape,
    UnalignedWeight,
    SlicesOverflow,
    BudgetZero,
    StalePending,
    ReturnProfileMode,
    DeferActive,
    MissingDevState,
    LaunchFailed,
    Count,
};

struct Config {
    WarmMode mode = WarmMode::Off;
    int grid_blocks = kDefaultGridBlocks;
    int budget_mib = kDefaultBudgetMiB;
    bool include_wo_tail = false;
    bool trace = false;

    constexpr bool enabled() const noexcept { return mode != WarmMode::Off; }
    constexpr bool include_hc_attn() const noexcept {
        return mode != WarmMode::Off && mode != WarmMode::Sector32QkvOnly;
    }
    constexpr bool include_output_head() const noexcept {
        return mode != WarmMode::Off && mode != WarmMode::Sector32QkvOnly;
    }
    constexpr std::uint32_t budget_bytes() const noexcept {
        return budget_mib > 0 ? static_cast<std::uint32_t>(budget_mib) * 1024u * 1024u : 0u;
    }
};

struct MatrixSpec {
    const void* ptr = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

/// One strictly-inward 128-byte-aligned read-only byte span inside an immutable
/// VRAM weight tensor. Every byte in [ptr, ptr + bytes) is guaranteed in-bounds.
struct WarmSlice {
    std::uint64_t ptr = 0;
    std::uint32_t bytes = 0;
};

/// Pure value descriptor passed by value into the bell-add CUDA kernel so
/// CUDA Graph capture/replay bakes immutable weight addresses with zero host I/O.
struct WarmPlan {
    WarmSlice slices[kMaxSlices]{};
    std::uint32_t n_slices = 0;
    std::uint32_t total_bytes = 0;
    std::uint32_t hc_bytes = 0;
    std::uint32_t qkv_bytes = 0;
    std::uint32_t head_bytes = 0;
    std::uint32_t wo_bytes = 0;
    std::uint16_t rows = 0;
    std::uint8_t site = 0;
    std::uint8_t mode = 0;

    constexpr bool valid() const noexcept {
        if (!n_slices || n_slices > kMaxSlices || total_bytes > (kMaxBudgetMiB << 20)) return false;
        std::uint32_t left = total_bytes;
        for (std::uint32_t i = 0; i < n_slices; ++i) {
            const auto& s = slices[i];
            if (!s.ptr || !s.bytes || s.bytes > left || s.ptr > UINT64_MAX - s.bytes ||
                ((s.ptr | s.bytes) & (kL2LineBytes - 1u))) return false;
            left -= s.bytes;
        }
        return left == 0;
    }
    constexpr void clear() noexcept {
        for (auto& s : slices) s = {};
        n_slices = 0;
        total_bytes = 0;
        hc_bytes = 0;
        qkv_bytes = 0;
        head_bytes = 0;
        wo_bytes = 0;
        rows = 0;
        site = 0;
        mode = 0;
    }
};

struct Stripe {
    std::uint32_t first = 0;
    std::uint32_t stride = 0;
    std::uint32_t warp_span = 0;
};

/// Disjoint, complete stripe decomposition across `blocks * kWorkerWarpsPerBlock`
/// worker warps (warp 0 of every block is dedicated to bell polling).
/// `step_bytes` is the byte stride between adjacent lanes in a warp:
///   - Full16:   16 B/lane -> 512 B/warp
///   - Sector32: 32 B/lane -> 1024 B/warp
///   - Bind128 / Prefetch: 128 B/lane -> 4096 B/warp
///   - Bind256:  256 B/lane -> 8192 B/warp
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
inline constexpr Stripe compute_stripe(std::uint32_t block, std::uint32_t blocks, std::uint32_t warp,
                                       std::uint32_t step_bytes) noexcept {
    const std::uint32_t warp_span = 32u * step_bytes;
    const std::uint32_t worker_id = block * static_cast<std::uint32_t>(kWorkerWarpsPerBlock) + (warp - 1u);
    const std::uint32_t total_workers = blocks * static_cast<std::uint32_t>(kWorkerWarpsPerBlock);
    return Stripe{worker_id * warp_span, total_workers * warp_span, warp_span};
}

struct DeviceCounters {
    std::uint64_t execs = 0;
    std::uint64_t dual_execs = 0;
    std::uint64_t empty_skips = 0;
    std::uint64_t aborts = 0;
    std::uint64_t early_exits = 0;
    std::uint64_t warmed_bytes = 0;
    std::uint64_t merged_bytes = 0;
};

struct TelemetrySnapshot {
    std::uint64_t scheduled = 0;
    std::uint64_t scheduled_bytes = 0;
    std::uint64_t scheduled_slices = 0;
    std::uint64_t next_layer_hits = 0;
    std::uint64_t output_head_hits = 0;
    std::uint64_t dual_bell_hits = 0;
    std::uint64_t hc_bytes = 0;
    std::uint64_t qkv_bytes = 0;
    std::uint64_t head_bytes = 0;
    std::uint64_t wo_bytes = 0;
    std::uint64_t fallback_total = 0;
    std::uint64_t rows_hits[kMaxVerifyRows + 1]{};
    std::uint64_t fallback_by_reason[static_cast<std::size_t>(BypassReason::Count)]{};
};

inline constexpr const char* mode_name(WarmMode m) noexcept {
    switch (m) {
        case WarmMode::Off: return "off";
        case WarmMode::Sector32: return "sector32";
        case WarmMode::Sector32QkvOnly: return "sector32_qkv";
        case WarmMode::Bind128: return "bind128";
        case WarmMode::Bind256: return "bind256";
        case WarmMode::Full16: return "full16";
        case WarmMode::Prefetch: return "prefetch";
    }
    return "off";
}

inline constexpr const char* site_name(TargetSite s) noexcept {
    switch (s) {
        case TargetSite::None: return "none";
        case TargetSite::NextLayerFront: return "next_layer";
        case TargetSite::OutputHead: return "output_head";
    }
    return "none";
}

inline constexpr const char* bypass_name(BypassReason why) noexcept {
    switch (why) {
        case BypassReason::None: return "none";
        case BypassReason::Disabled: return "disabled";
        case BypassReason::RowsOutOfRange: return "rows-out-of-range";
        case BypassReason::NoBell: return "no-bell";
        case BypassReason::LayerOrder: return "layer-order";
        case BypassReason::MissingWeight: return "missing-weight";
        case BypassReason::UnsupportedType: return "unsupported-type";
        case BypassReason::InvalidShape: return "invalid-shape";
        case BypassReason::UnalignedWeight: return "unaligned-weight";
        case BypassReason::SlicesOverflow: return "slices-overflow";
        case BypassReason::BudgetZero: return "budget-zero";
        case BypassReason::StalePending: return "stale-pending";
        case BypassReason::ReturnProfileMode: return "return-profile";
        case BypassReason::DeferActive: return "defer-active";
        case BypassReason::MissingDevState: return "missing-dev-state";
        case BypassReason::LaunchFailed: return "launch-failed";
        case BypassReason::Count: break;
    }
    return "unknown";
}

inline constexpr std::size_t bypass_index(BypassReason why) noexcept {
    return static_cast<std::size_t>(why);
}

inline constexpr std::uint32_t mode_step_bytes(WarmMode m) noexcept {
    switch (m) {
        case WarmMode::Full16: return 16u;
        case WarmMode::Sector32:
        case WarmMode::Sector32QkvOnly: return 32u;
        case WarmMode::Bind128:
        case WarmMode::Prefetch: return 128u;
        case WarmMode::Bind256: return 256u;
        case WarmMode::Off: break;
    }
    return 128u;
}

}  // namespace moe_turbo::speculation::front_l2_warm
