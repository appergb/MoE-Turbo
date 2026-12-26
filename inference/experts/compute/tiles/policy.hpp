#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace moe_turbo::tiles {

inline constexpr int kThreadsPerBlock = 256;
inline constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
inline constexpr int kMinBlocksPerSm = 4;
inline constexpr int kDownRowsPerBlock = 64;
inline constexpr int kMinArchMajor = 8;
inline constexpr int kMinBlockPairK = 512;
inline constexpr int kMaxDim = 4096;
inline constexpr int kQ8BlockValues = 32;
inline constexpr size_t kQ8BlockBytes = 36u;
inline constexpr size_t kInputAlignBytes = 16u;
inline constexpr size_t kMaxDynamicSmemBytes = 46080u;
inline constexpr size_t kTargetDynamicSmemBytes = 20480u;

inline constexpr int kTypeQ4K = 12;
inline constexpr int kTypeQ5K = 13;
inline constexpr int kTypeQ6K = 14;

struct Stats {
    uint64_t gu_launches = 0;
    uint64_t down_launches = 0;
    uint64_t fallback_gu_launches = 0;
    uint64_t fallback_down_launches = 0;
};

inline std::atomic<int> override_state{-1};
inline std::atomic<uint64_t> gu_launches{0};
inline std::atomic<uint64_t> down_launches{0};
inline std::atomic<uint64_t> fallback_gu_launches{0};
inline std::atomic<uint64_t> fallback_down_launches{0};

inline bool parse_enabled(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool enabled() noexcept {
    static const bool active_env = parse_enabled(std::getenv("MOE_TURBO_Q4_TILES"));
    return active_env;
}

// Test/benchmark override: -1 = follow MOE_TURBO_Q4_TILES env var, 0 = force baseline, 1 = force tiled.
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
    down_launches.store(0, std::memory_order_relaxed);
    fallback_gu_launches.store(0, std::memory_order_relaxed);
    fallback_down_launches.store(0, std::memory_order_relaxed);
}

inline Stats snapshot_stats() noexcept {
    return Stats{
        gu_launches.load(std::memory_order_relaxed),
        down_launches.load(std::memory_order_relaxed),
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
inline constexpr size_t weight_offset_align(int type) noexcept {
    return (type == kTypeQ6K) ? size_t(4) : size_t(8);
}

inline constexpr bool offset_aligned(int type, size_t byte_offset) noexcept {
    const size_t align = weight_offset_align(type);
    return (byte_offset & (align - 1u)) == 0u;
}

inline constexpr bool input_aligned(uintptr_t addr) noexcept {
    return addr != 0u && (addr & (kInputAlignBytes - 1u)) == 0u;
}

inline constexpr bool arch_eligible(int sm_major) noexcept {
    return sm_major >= kMinArchMajor;
}

inline constexpr size_t dynamic_smem_bytes(int chunk_nt, int n_in) noexcept {
    return static_cast<size_t>(chunk_nt) * static_cast<size_t>(n_in / kQ8BlockValues) * kQ8BlockBytes;
}

inline constexpr size_t gu_static_smem_bytes(int chunk_nt) noexcept {
    return static_cast<size_t>(chunk_nt) * 64u * sizeof(float);
}

inline constexpr size_t down_static_smem_bytes(int chunk_nt) noexcept {
    return static_cast<size_t>(chunk_nt) * static_cast<size_t>(kDownRowsPerBlock) * sizeof(float);
}

// Select MAX_CN in {1, 4, 8} so DFlash2 verify steps (n_tok = 5..8) avoid double-pass weight re-reads
// while keeping per-CTA shared memory <= 20 KiB dynamic so >= 4 CTAs/SM remain resident on SM80/86/89/120.
inline constexpr int select_chunk_nt(bool use_grp, int n_tok, int n_in) noexcept {
    if (!use_grp) return 1;
    if (n_tok <= 4) return 4;
    return dynamic_smem_bytes(8, n_in) <= kTargetDynamicSmemBytes ? 8 : 4;
}

inline constexpr bool gu_eligible(bool is_active, bool sm_ok, int gu_type,
                                  int n_embd, int n_ff, int n_tok, int n_used,
                                  size_t up_off, uintptr_t xq_addr, bool use_grp) noexcept {
    if (!is_active || !sm_ok || !format_supported(gu_type)) return false;
    if (n_tok < 1 || n_used < 1) return false;
    const int64_t rr = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr < 1 || rr > 65535) return false;
    if (n_embd < kMinBlockPairK || n_embd > kMaxDim || (n_embd % kMinBlockPairK) != 0) return false;
    if (n_ff < 32 || n_ff > kMaxDim || (n_ff % 32) != 0) return false;
    if (!offset_aligned(gu_type, up_off) || !input_aligned(xq_addr)) return false;
    const int cn = select_chunk_nt(use_grp, n_tok, n_embd);
    const size_t dyn = dynamic_smem_bytes(cn, n_embd);
    return dyn <= kMaxDynamicSmemBytes && (dyn + gu_static_smem_bytes(cn)) <= 49152u;
}

inline constexpr bool down_eligible(bool is_active, bool sm_ok, int d_type,
                                    int n_embd, int n_ff, int n_tok, int n_used,
                                    size_t down_off, uintptr_t hq_addr, bool use_grp) noexcept {
    if (!is_active || !sm_ok || !format_supported(d_type)) return false;
    if (n_tok < 1 || n_used < 1) return false;
    const int64_t rr = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr < 1 || rr > 65535) return false;
    if (n_ff < kMinBlockPairK || n_ff > kMaxDim || (n_ff % kMinBlockPairK) != 0) return false;
    if (n_embd < 32 || n_embd > kMaxDim || (n_embd % 32) != 0) return false;
    if (!offset_aligned(d_type, down_off) || !input_aligned(hq_addr)) return false;
    const int cn = select_chunk_nt(use_grp, n_tok, n_ff);
    const size_t dyn = dynamic_smem_bytes(cn, n_ff);
    return dyn <= kMaxDynamicSmemBytes && (dyn + down_static_smem_bytes(cn)) <= 49152u;
}

}  // namespace moe_turbo::tiles
