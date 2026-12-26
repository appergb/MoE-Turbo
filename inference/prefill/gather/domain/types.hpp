#pragma once

// Domain types and constants for opt-in CUDA prefill MoE gather-add optimization
// (MOE_TURBO_PREFILL_GATHER).
//
// Zero CUDA/HIP/Windows headers so both C++ host code (engine.cpp, offline unit
// tests) and CUDA device code (kernels.cu, device A/B benchmarks) share the exact
// domain model.

#include <cstddef>
#include <cstdint>

namespace moe_turbo::prefill::gather {

inline constexpr const char* kEnvName = "MOE_TURBO_PREFILL_GATHER";
inline constexpr int kFastN4 = 512;          // Qwen4-35B-A3B n_embd=2048 -> 512 float4s (8192 B/row)
inline constexpr int kMaxDevices = 64;
inline constexpr int kRadixMaxTokens = 65536;
inline constexpr int kRadixMinUnique = 33;
inline constexpr int kDenseScanFactor = 6;   // linear epoch scan when win_tokens <= sub_n_tok * 6

enum class KernelVariant : std::uint8_t {
    k256x2 = 0,   // 256 threads/CTA, 2 float4/thread (1 CTA/token for n4=512, 100% sm_89 occupancy)
    k128x4 = 1,   // 128 threads/CTA, 4 float4/thread (1 CTA/token for n4=512, 4x ILP, 4x fewer metadata loads)
};

enum class CachePolicy : std::uint8_t {
    kStreamingCs = 0,    // __ldcs on dx4 & acc4, __stcs on acc4 (evict-first L1/L2, preserves hot L2 dx4)
    kL2EvictFirst = 1,   // sm_80+ createpolicy L2::evict_first + L1::no_allocate + L2::256B acc4 prefetch
    kNormal = 2,         // baseline normal cache ops (ablation mode for hoisting/geometry without cache hints)
};

enum class DispatchOrder : std::uint8_t {
    kForward = 0,   // i = 0 .. n_tok - 1
    kReverse = 1,   // i = n_tok - 1 .. 0 (drains most-recently-written dx tail in L2 first)
};

enum class CsrSortMethod : std::uint8_t {
    kNone = 0,
    kDenseLinearScan = 1,
    kRadix2Pass8Bit = 2,
    kStdSort = 3,
};

enum class FallbackReason : std::uint32_t {
    Eligible = 0,
    Disabled,
    MalformedEnv,
    NonCudaBackend,
    EmptyWork,
    InvalidAccRows,
    NullPointer,
    UnalignedDim,
    UnalignedPointer,
    ComputeCapability,
    LaunchError,
};

inline const char* kernel_variant_name(KernelVariant v) noexcept {
    switch (v) {
        case KernelVariant::k256x2: return "256x2";
        case KernelVariant::k128x4: return "128x4";
    }
    return "unknown";
}

inline const char* cache_policy_name(CachePolicy c) noexcept {
    switch (c) {
        case CachePolicy::kStreamingCs: return "cs";
        case CachePolicy::kL2EvictFirst: return "l2";
        case CachePolicy::kNormal: return "normal";
    }
    return "unknown";
}

inline const char* dispatch_order_name(DispatchOrder o) noexcept {
    switch (o) {
        case DispatchOrder::kForward: return "fwd";
        case DispatchOrder::kReverse: return "rev";
    }
    return "unknown";
}

inline const char* fallback_reason_name(FallbackReason r) noexcept {
    switch (r) {
        case FallbackReason::Eligible: return "eligible";
        case FallbackReason::Disabled: return "disabled";
        case FallbackReason::MalformedEnv: return "malformed-env";
        case FallbackReason::NonCudaBackend: return "non-cuda";
        case FallbackReason::EmptyWork: return "empty-work";
        case FallbackReason::InvalidAccRows: return "invalid-acc-rows";
        case FallbackReason::NullPointer: return "null-pointer";
        case FallbackReason::UnalignedDim: return "unaligned-dim";
        case FallbackReason::UnalignedPointer: return "unaligned-pointer";
        case FallbackReason::ComputeCapability: return "compute-capability";
        case FallbackReason::LaunchError: return "launch-error";
    }
    return "unknown";
}

struct Config {
    bool enabled = false;
    bool malformed = false;
    KernelVariant variant = KernelVariant::k256x2;
    CachePolicy cache = CachePolicy::kStreamingCs;
    DispatchOrder order = DispatchOrder::kForward;
    bool sort_tok = false;
    bool trace = false;

    static constexpr Config disabled() noexcept { return Config{}; }
};

constexpr std::uint32_t encode_config(const Config& c) noexcept {
    return (c.enabled ? 1u : 0u) |
           (c.malformed ? 2u : 0u) |
           ((static_cast<std::uint32_t>(c.variant) & 3u) << 2u) |
           ((static_cast<std::uint32_t>(c.cache) & 3u) << 4u) |
           ((static_cast<std::uint32_t>(c.order) & 1u) << 6u) |
           (c.sort_tok ? (1u << 7u) : 0u) |
           (c.trace ? (1u << 8u) : 0u);
}

constexpr Config decode_config(std::uint32_t bits) noexcept {
    Config c{};
    c.enabled = (bits & 1u) != 0u;
    c.malformed = (bits & 2u) != 0u;
    const std::uint32_t v = (bits >> 2u) & 3u;
    c.variant = (v == 1u) ? KernelVariant::k128x4 : KernelVariant::k256x2;
    const std::uint32_t ca = (bits >> 4u) & 3u;
    c.cache = (ca == 1u) ? CachePolicy::kL2EvictFirst
                         : (ca == 2u ? CachePolicy::kNormal : CachePolicy::kStreamingCs);
    c.order = ((bits >> 6u) & 1u) != 0u ? DispatchOrder::kReverse : DispatchOrder::kForward;
    c.sort_tok = ((bits >> 7u) & 1u) != 0u;
    c.trace = ((bits >> 8u) & 1u) != 0u;
    return c;
}

struct LaunchRequest {
    const void* dx = nullptr;
    const void* tok_ids = nullptr;
    const void* tok_off = nullptr;
    const void* row_idx = nullptr;
    const void* row_w = nullptr;
    const void* acc = nullptr;
    int n_embd = 0;
    int n_tok = 0;
    int n_rows = 0;
    int acc_rows = 0;
    int compute_major = 0;
    bool cuda_backend = true;
};

struct EligibilityDecision {
    bool eligible = false;
    FallbackReason reason = FallbackReason::Disabled;
    int n4 = 0;
    bool fast_512 = false;
    KernelVariant variant = KernelVariant::k256x2;
    CachePolicy cache = CachePolicy::kStreamingCs;
    DispatchOrder order = DispatchOrder::kForward;
};

struct CsrSortResult {
    bool applied = false;
    CsrSortMethod method = CsrSortMethod::kNone;
    int total_rows = 0;
};

struct TelemetrySnapshot {
    std::uint64_t fast_launches = 0;
    std::uint64_t fast_512_launches = 0;
    std::uint64_t fast_generic_launches = 0;
    std::uint64_t total_tokens_dispatched = 0;
    std::uint64_t total_rows_dispatched = 0;
    std::uint64_t fallback_calls = 0;
    std::uint64_t fallback_disabled = 0;
    std::uint64_t fallback_malformed = 0;
    std::uint64_t fallback_unaligned_dim = 0;
    std::uint64_t fallback_unaligned_ptr = 0;
    std::uint64_t fallback_compute_cap = 0;
    std::uint64_t fallback_other = 0;
    std::uint64_t csr_sort_calls = 0;
    std::uint64_t csr_sort_tokens = 0;
    std::uint64_t csr_sort_linear_scans = 0;
    std::uint64_t csr_sort_radix_sorts = 0;
    std::uint64_t csr_sort_std_sorts = 0;
    FallbackReason last_fallback = FallbackReason::Disabled;
    int last_n_embd = 0;
    int last_n_tok = 0;
    int last_n_rows = 0;
    KernelVariant last_variant = KernelVariant::k256x2;
    CachePolicy last_cache = CachePolicy::kStreamingCs;
    DispatchOrder last_order = DispatchOrder::kForward;
};

}  // namespace moe_turbo::prefill::gather
