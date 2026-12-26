#pragma once

// Host-side policy for the exact Gated Residual (GR) large-batch prefill
// candidate. All modes are opt-in through MOE_TURBO_GR_PREFILL (decimal
// bitmask, default 0):
//
//   bit 0 (1): token-grouped exact RMSNorm reuse of block_out across hc=4
//   bit 1 (2): exact fused norm -> q8_planes activation for DenseTc GR
//              down/inject, skipping gr_xn_ storage and recomputing gate_mean's
//              xn from updated r + inverse RMS + w_norm
//   bit 2 (4): exact fused SiLU(/split) -> q8_planes activation for the up
//              projection when DenseTc handles up (skips lo FP32 round-trip)
//   bit 3 (8): exact 128-bit/share-staged gate_mean (same per-element FP32
//              order and Q8_1 bytes as the scalar CUDA kernel)
//
// Every kernel path keeps the baseline arithmetic/reduction order and falls
// back without side effects when a shape, alignment, weight type or runtime
// condition is outside the supported set. Counters live here for device tests.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::prefill::residual {

constexpr int kModeNormGrouped = 1;
constexpr int kModeNormQ8 = 2;
constexpr int kModeSiluQ8 = 4;
constexpr int kModeGateVector = 8;
constexpr int kAllModes = 15;
constexpr int kMinRows = 32;
constexpr int kNormEmbed = 2048;
constexpr int kHc = 4;
constexpr int kHcLr = 256;
constexpr int kHcDim = kHc * kNormEmbed;
constexpr int kQ8Block = 32;
constexpr int kQ8_0Type = 8;
constexpr int kQ8PlanesType = 1002;
constexpr const char* kEnvName = "MOE_TURBO_GR_PREFILL";

enum class Bypass : std::uint32_t {
    None = 0,
    ModeOff,
    RowsBelowMin,
    Shape,
    PointerNull,
    Alignment,
    ExistingOptEnabled,
    RecordingOrStep,
    WeightType,
    WeightShape,
    WeightScale,
    DenseTcUnsupported,
    Scratch,
    InjectUnmerged,
    UpQuantActive,
    UpNotFused,
    QFirstActive,
    Other,
};

inline const char* bypass_name(Bypass reason) noexcept {
    switch (reason) {
        case Bypass::None: return "none";
        case Bypass::ModeOff: return "mode-off";
        case Bypass::RowsBelowMin: return "rows-below-min";
        case Bypass::Shape: return "shape";
        case Bypass::PointerNull: return "null-pointer";
        case Bypass::Alignment: return "alignment";
        case Bypass::ExistingOptEnabled: return "existing-opt-enabled";
        case Bypass::RecordingOrStep: return "recording-or-step";
        case Bypass::WeightType: return "weight-type";
        case Bypass::WeightShape: return "weight-shape";
        case Bypass::WeightScale: return "weight-scale";
        case Bypass::DenseTcUnsupported: return "dense-tc-unsupported";
        case Bypass::Scratch: return "scratch";
        case Bypass::InjectUnmerged: return "inject-unmerged";
        case Bypass::UpQuantActive: return "up-quant-active";
        case Bypass::UpNotFused: return "up-not-fused";
        case Bypass::QFirstActive: return "q-first-active";
        case Bypass::Other: return "other";
    }
    return "unknown";
}

/// Strict decimal bitmask in [0, 15]; invalid/empty means default OFF (0).
constexpr int parse_mode(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    int value = 0;
    for (const char* p = raw; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        value = value * 10 + (*p - '0');
        if (value > kAllModes) return 0;
    }
    return value;
}

// The process plan is immutable during inference. Avoid a CRT environment lookup
// on every layer of each decoded token. Device checks can reload it between arms.
inline std::atomic<int> configured_mask{parse_mode(std::getenv(kEnvName))};
inline int mode_mask() noexcept { return configured_mask.load(std::memory_order_relaxed); }
inline void reload_mode() noexcept {
    configured_mask.store(parse_mode(std::getenv(kEnvName)), std::memory_order_relaxed);
}
inline bool has_mode(int bit) noexcept { return (mode_mask() & bit) != 0; }

inline int bit_index(int bit) noexcept {
    if (bit == kModeNormGrouped) return 0;
    if (bit == kModeNormQ8) return 1;
    if (bit == kModeSiluQ8) return 2;
    if (bit == kModeGateVector) return 3;
    return -1;
}

inline bool shape_ok(int rows, int n_embd, int hc, int hc_lr, int hc_dim) noexcept {
    return rows >= kMinRows && n_embd == kNormEmbed && hc == kHc && hc_lr == kHcLr && hc_dim == kHcDim;
}

inline bool is_q8_weight_type(int type) noexcept {
    return type == kQ8_0Type || type == kQ8PlanesType;
}

inline bool aligned_to(const void* p, std::uintptr_t bytes) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (bytes - 1u)) == 0u;
}

inline std::size_t align128(std::size_t n) noexcept { return (n + 127u) & ~std::size_t(127u); }
inline std::size_t align16(std::size_t n) noexcept { return (n + 15u) & ~std::size_t(15u); }

/// prefill_q8 activation plane layout helpers (match prefill_q8_gemm.hpp).
inline std::size_t act_scale_ld(std::size_t rows) noexcept { return align128(rows); }
inline std::size_t act_codes_bytes(std::size_t rows, std::size_t cols) noexcept { return rows * cols; }
inline std::size_t act_scale_off(std::size_t rows, std::size_t cols) noexcept {
    return align16(rows * cols);
}
inline std::size_t act_bytes(std::size_t rows, std::size_t cols) noexcept {
    return act_scale_off(rows, cols) + (align128(rows) * (cols / kQ8Block) * 4u);
}

struct Telemetry {
    std::atomic<std::uint64_t> hits[4]{};
    std::atomic<std::uint64_t> bypass_calls{0};
    std::atomic<std::uint32_t> last_bypass_bit{0};
    std::atomic<std::uint32_t> last_bypass_reason{0};
};

inline Telemetry g_telemetry{};

inline void note_hit(int bit) noexcept {
    const int i = bit_index(bit);
    if (i >= 0) g_telemetry.hits[i].fetch_add(1, std::memory_order_relaxed);
}

inline void note_bypass(int bit, Bypass reason) noexcept {
    g_telemetry.bypass_calls.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.last_bypass_bit.store(static_cast<std::uint32_t>(bit), std::memory_order_relaxed);
    g_telemetry.last_bypass_reason.store(static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
}

inline void reset_telemetry() noexcept {
    for (auto& hit : g_telemetry.hits) hit.store(0, std::memory_order_relaxed);
    g_telemetry.bypass_calls.store(0, std::memory_order_relaxed);
    g_telemetry.last_bypass_bit.store(0, std::memory_order_relaxed);
    g_telemetry.last_bypass_reason.store(0, std::memory_order_relaxed);
}

}  // namespace moe_turbo::prefill::residual
