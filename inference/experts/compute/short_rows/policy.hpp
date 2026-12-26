#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::short_rows {

// Hardware & launch geometry for SM80+ (targeted at RTX 4070 Laptop 8 GB, sm_89, 36 SMs).
inline constexpr int kThreadsPerBlock = 256;
inline constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
inline constexpr int kDownRowsPerBlock = 64;
inline constexpr int kMaxGuChunk = 8;
inline constexpr int kMinArchMajor = 8;
inline constexpr int kMinBlockPairK = 512;
inline constexpr int kMaxDim = 4096;
inline constexpr int kSingleStepDim = 512;

inline constexpr size_t kInputAlignBytes = 16u;
inline constexpr size_t kMinScalarAlignBytes = 2u;  // 16-bit alignment boundary

inline constexpr int kTypeQ4K = 12;
inline constexpr int kTypeQ5K = 13;
inline constexpr int kTypeQ6K = 14;

struct Stats {
    uint64_t gu_launches = 0;
    uint64_t gu_single_launches = 0;
    uint64_t gu_grouped_launches = 0;
    uint64_t down_launches = 0;
    uint64_t down_single_step_launches = 0;
    uint64_t down_multi_step_launches = 0;
    uint64_t fallback_gu_launches = 0;
    uint64_t fallback_down_launches = 0;
};

inline std::atomic<int> override_state{-1};
inline std::atomic<uint64_t> gu_launches{0};
inline std::atomic<uint64_t> gu_single_launches{0};
inline std::atomic<uint64_t> gu_grouped_launches{0};
inline std::atomic<uint64_t> down_launches{0};
inline std::atomic<uint64_t> down_single_step_launches{0};
inline std::atomic<uint64_t> down_multi_step_launches{0};
inline std::atomic<uint64_t> fallback_gu_launches{0};
inline std::atomic<uint64_t> fallback_down_launches{0};

inline bool parse_enabled(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

// Default OFF; opt in explicitly via MOE_TURBO_SHORT_ROWS=1.
inline bool enabled() noexcept {
    static const bool active_env = parse_enabled(std::getenv("MOE_TURBO_SHORT_ROWS"));
    return active_env;
}

// Test/benchmark override: -1 = follow MOE_TURBO_SHORT_ROWS env var, 0 = force baseline, 1 = force short_rows.
inline void set_override(int mode) noexcept {
    override_state.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

inline int override_mode() noexcept {
    return override_state.load(std::memory_order_relaxed);
}

inline bool active() noexcept {
    const int ov = override_mode();
    return ov >= 0 ? (ov != 0) : enabled();
}

inline void reset_stats() noexcept {
    gu_launches.store(0, std::memory_order_relaxed);
    gu_single_launches.store(0, std::memory_order_relaxed);
    gu_grouped_launches.store(0, std::memory_order_relaxed);
    down_launches.store(0, std::memory_order_relaxed);
    down_single_step_launches.store(0, std::memory_order_relaxed);
    down_multi_step_launches.store(0, std::memory_order_relaxed);
    fallback_gu_launches.store(0, std::memory_order_relaxed);
    fallback_down_launches.store(0, std::memory_order_relaxed);
}

inline Stats snapshot_stats() noexcept {
    return Stats{
        gu_launches.load(std::memory_order_relaxed),
        gu_single_launches.load(std::memory_order_relaxed),
        gu_grouped_launches.load(std::memory_order_relaxed),
        down_launches.load(std::memory_order_relaxed),
        down_single_step_launches.load(std::memory_order_relaxed),
        down_multi_step_launches.load(std::memory_order_relaxed),
        fallback_gu_launches.load(std::memory_order_relaxed),
        fallback_down_launches.load(std::memory_order_relaxed),
    };
}

inline constexpr bool format_supported(int type) noexcept {
    return type == kTypeQ4K || type == kTypeQ5K || type == kTypeQ6K;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr size_t weight_fast_align(int type) noexcept {
    // block_q4_K (144 B) and block_q5_K (176 B) are multiples of 16 B -> uint4 (LDG.128) header + int32 loads.
    // A 2-block block_q6_K pair (420 B) is a multiple of 4 B -> uint32 (LDG.32) coalesced loads.
    return (type == kTypeQ6K) ? size_t(4) : size_t(16);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool blob_fast_aligned(uintptr_t addr, int type) noexcept {
    const size_t align = weight_fast_align(type);
    return addr != 0u && (addr & (align - 1u)) == 0u;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool blob_half_aligned(uintptr_t addr) noexcept {
    return addr != 0u && (addr & (kMinScalarAlignBytes - 1u)) == 0u;
}

inline constexpr bool offset_aligned(int type, size_t byte_offset) noexcept {
    const size_t align = weight_fast_align(type);
    return (byte_offset & (align - 1u)) == 0u;
}

inline constexpr bool half_offset_aligned(size_t byte_offset) noexcept {
    return (byte_offset & (kMinScalarAlignBytes - 1u)) == 0u;
}

inline constexpr bool input_aligned(uintptr_t addr) noexcept {
    return addr != 0u && (addr & (kInputAlignBytes - 1u)) == 0u;
}

inline constexpr bool arch_eligible(int sm_major) noexcept {
    return sm_major >= kMinArchMajor;
}

// short_rows reads xq/hq via SM89's L1 cache with zero dynamic SMEM.
inline constexpr size_t dynamic_smem_bytes() noexcept {
    return 0u;
}

inline constexpr size_t gu_static_smem_bytes(bool use_grp) noexcept {
    return static_cast<size_t>(use_grp ? kMaxGuChunk : 1) * 64u * sizeof(float);
}

inline constexpr size_t down_static_smem_bytes() noexcept {
    return 0u;
}

inline constexpr bool down_single_step(int n_ff) noexcept {
    return n_ff == kSingleStepDim;
}

inline constexpr bool gu_eligible(bool is_active, bool sm_ok, int gu_type,
                                  int n_embd, int n_ff, int n_tok, int n_used,
                                  size_t up_off, uintptr_t xq_addr, uintptr_t hq_addr) noexcept {
    if (!is_active || !sm_ok || !format_supported(gu_type)) return false;
    if (n_tok < 1 || n_used < 1) return false;
    const int64_t rr = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr < 1 || rr > 65535) return false;
    if (n_embd < kMinBlockPairK || n_embd > kMaxDim || (n_embd % kMinBlockPairK) != 0) return false;
    if (n_ff < 32 || n_ff > kMaxDim || (n_ff % 32) != 0) return false;
    if (!half_offset_aligned(up_off) || !offset_aligned(gu_type, up_off)) return false;
    if (!input_aligned(xq_addr) || !input_aligned(hq_addr)) return false;
    return true;
}

inline constexpr bool down_eligible(bool is_active, bool sm_ok, int d_type,
                                    int n_embd, int n_ff, int n_tok, int n_used,
                                    size_t down_off, uintptr_t hq_addr) noexcept {
    if (!is_active || !sm_ok || !format_supported(d_type)) return false;
    if (n_tok < 1 || n_used < 1) return false;
    const int64_t rr = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr < 1 || rr > 65535) return false;
    if (n_ff < kMinBlockPairK || n_ff > kMaxDim || (n_ff % kMinBlockPairK) != 0) return false;
    if (n_embd < 32 || n_embd > kMaxDim || (n_embd % 32) != 0) return false;
    if (!half_offset_aligned(down_off) || !offset_aligned(d_type, down_off)) return false;
    if (!input_aligned(hq_addr)) return false;
    return true;
}

}  // namespace moe_turbo::short_rows
