#pragma once

// Shared POD types for the opt-in verification Q8 projection prefetch policy
// (MOE_TURBO_VERIFY_Q8=1). Host and device headers include this file; it must
// stay free of CUDA and of process-global runtime state.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::speculation::projection {

inline constexpr int kMaxSlices = 16;
// DFlash2 verification batches up to 8 rows; two-block chained bursts emit
// 15/16 rows. Larger row counts are prefill/wide batches and fall back.
inline constexpr int kMaxVerifyRows = 16;
inline constexpr int kDefaultBudgetMiB = 24;
inline constexpr int kQ8PlanesType = 1002;
inline constexpr int kQ8Block = 32;
inline constexpr std::uintptr_t kPrefetchLineBytes = 128u;

// One warp waits for the same sequence in every block. The remaining
// warps divide the cache lines of each slice without a grid-wide barrier.
struct HintStripe {
    unsigned first;
    unsigned stride;
};

#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
inline constexpr HintStripe hint_stripe(unsigned block, unsigned blocks, unsigned warp,
                                        unsigned spacing = kPrefetchLineBytes) noexcept {
    const unsigned batch = 32u * spacing;
    constexpr unsigned issuing_warps = 15;
    return {(block * issuing_warps + warp - 1) * batch, blocks * issuing_warps * batch};
}

/// One output matrix of a projection call, in the metadata the builder needs.
struct MatrixMeta {
    const void* ptr = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

/// A prepacked slice of device weight bytes to prefetch into L2. `ptr` is
/// 128-byte aligned and `bytes` is a positive multiple of 128.
struct PrefetchSlice {
    std::uint64_t ptr = 0;
    std::uint32_t bytes = 0;
};

/// Pure value descriptor captured by value into the bell-add kernel arguments,
/// so CUDA Graph capture/replay reuses exact weight addresses without host I/O.
struct PrefetchDesc {
    PrefetchSlice slices[kMaxSlices]{};
    std::uint32_t n_slices = 0;
    std::uint32_t total_bytes = 0;
    std::uint16_t rows = 0;
    std::uint8_t site = 0;

    constexpr bool valid() const noexcept { return n_slices > 0 && total_bytes > 0; }
    constexpr void clear() noexcept {
        for (auto& slice : slices) slice = {};
        n_slices = 0;
        total_bytes = 0;
        rows = 0;
        site = 0;
    }
};

enum class Site : std::uint8_t {
    None = 0,
    Attn = 1,
};

enum class Bypass : std::uint8_t {
    None = 0,
    Disabled,
    RowsOutOfRange,
    NoNextLayer,
    NoBell,
    LayerOrder,
    MissingWeight,
    NotQ8Planes,
    Shape,
    Alignment,
    SlicesOverflow,
    BudgetZero,
    StalePending,
    NoRing,
    ChunkedOrDeferred,
    ReturnPath,
    LaunchFailed,
    Other,
    Count,
};

inline constexpr const char* bypass_name(Bypass why) noexcept {
    switch (why) {
        case Bypass::None: return "none";
        case Bypass::Disabled: return "disabled";
        case Bypass::RowsOutOfRange: return "rows-out-of-range";
        case Bypass::NoNextLayer: return "no-next-layer";
        case Bypass::NoBell: return "no-bell";
        case Bypass::LayerOrder: return "layer-order";
        case Bypass::MissingWeight: return "missing-weight";
        case Bypass::NotQ8Planes: return "not-q8-planes";
        case Bypass::Shape: return "shape";
        case Bypass::Alignment: return "alignment";
        case Bypass::SlicesOverflow: return "slices-overflow";
        case Bypass::BudgetZero: return "budget-zero";
        case Bypass::StalePending: return "stale-pending";
        case Bypass::NoRing: return "no-ring";
        case Bypass::ChunkedOrDeferred: return "chunked-or-deferred";
        case Bypass::ReturnPath: return "return-path";
        case Bypass::LaunchFailed: return "launch-failed";
        case Bypass::Other: return "other";
        case Bypass::Count: break;
    }
    return "unknown";
}

inline constexpr const char* site_name(Site site) noexcept {
    switch (site) {
        case Site::Attn: return "attn";
        case Site::None: break;
    }
    return "none";
}

inline constexpr std::size_t bypass_index(Bypass why) noexcept {
    return static_cast<std::size_t>(why);
}

}  // namespace moe_turbo::speculation::projection
