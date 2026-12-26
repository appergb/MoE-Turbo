#pragma once

// Portable host+device Q4_K / Q5_K / Q6_K bit-unpacking and lane-indexing helpers
// for the active_rows vertical slice. Self-contained (zero dependency on short_rows
// or q4_tiles), preserving exact 0-ULP GGML / Strata quant math.

#include "types.hpp"

#include <cstddef>
#include <cstdint>

namespace moe_turbo::experts::compute::active_rows::codec {

#if defined(__CUDACC__)
#define AR_HD __host__ __device__ __forceinline__
#else
#define AR_HD inline
#endif

inline constexpr std::size_t kQ4BlockBytes = 144u;
inline constexpr std::size_t kQ5BlockBytes = 176u;
inline constexpr std::size_t kQ6BlockBytes = 210u;
inline constexpr std::size_t kQ6PairBytes = 2u * kQ6BlockBytes;  // 420 B (4B aligned)
inline constexpr int kQ6B1QlAlignedWordBase = 52;                // byte 208 (4B aligned)

// ---- Alignment helpers ----

AR_HD constexpr std::size_t weight_fast_align(int type) noexcept {
    // Q4_K (144 B) and Q5_K (176 B) are multiples of 16 B -> LDG.128 headers + LDG.32 quants.
    // A 2-block Q6_K pair (420 B) is a multiple of 4 B -> LDG.32 coalesced loads.
    return (type == kTypeQ6K) ? std::size_t(4) : std::size_t(16);
}

AR_HD constexpr bool blob_fast_aligned(std::uintptr_t addr, int type) noexcept {
    const std::size_t align = weight_fast_align(type);
    return addr != 0u && (addr & (align - 1u)) == 0u;
}

AR_HD constexpr bool blob_half_aligned(std::uintptr_t addr) noexcept {
    return addr != 0u && (addr & (kMinScalarAlignBytes - 1u)) == 0u;
}

// ---- Q4_K / Q5_K lane indexing (32 lanes cover 2 super-blocks = 512 elements) ----

AR_HD constexpr int q45_blk_local(int lane) noexcept { return lane >> 4; }
AR_HD constexpr int q45_g4(int lane) noexcept { return (lane & 15) >> 2; }
AR_HD constexpr int q45_l4(int lane) noexcept { return lane & 3; }
AR_HD constexpr int q45_bq8_offset(int lane) noexcept { return q45_g4(lane) << 1; }
AR_HD constexpr int q45_qs_byte_offset(int lane) noexcept {
    return 16 * q45_bq8_offset(lane) + 4 * q45_l4(lane);
}

struct ScaleMinPacked {
    std::uint32_t scm;  // byte0=sc0, byte1=sc1, byte2=m0, byte3=m1
};

AR_HD constexpr int scm_sc0(std::uint32_t scm) noexcept { return static_cast<int>(scm & 0xFFu); }
AR_HD constexpr int scm_sc1(std::uint32_t scm) noexcept { return static_cast<int>((scm >> 8) & 0xFFu); }
AR_HD constexpr int scm_m0(std::uint32_t scm) noexcept { return static_cast<int>((scm >> 16) & 0xFFu); }
AR_HD constexpr int scm_m1(std::uint32_t scm) noexcept { return static_cast<int>((scm >> 24) & 0xFFu); }

/// Exact 0-ULP decode of GGML Q4_K / Q5_K 12-byte packed scales from 3 uint32 header words.
AR_HD constexpr ScaleMinPacked unpack_q45_scales_from_hdr(std::uint32_t h1, std::uint32_t h2,
                                                          std::uint32_t h3, int g4) noexcept {
    const bool odd = (g4 & 1) != 0;
    const std::uint32_t s0 = odd ? (h1 >> 16) : (h1 & 0xFFFFu);
    const std::uint32_t s2 = odd ? (h2 >> 16) : (h2 & 0xFFFFu);
    const std::uint32_t s4 = odd ? (h3 >> 16) : (h3 & 0xFFFFu);
    const std::uint32_t hi = (g4 >= 2) ? 0xFFFFu : 0u;
    const std::uint32_t aux0 =
        ((s0 & 0x3F3Fu) & ~hi) | ((((s4 >> 0) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi);
    const std::uint32_t aux1 =
        ((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi);
    return ScaleMinPacked{aux0 | (aux1 << 16)};
}

struct Q45UnpackedQuants {
    std::int32_t q00;
    std::int32_t q10;
    std::int32_t q01;
    std::int32_t q11;
};

AR_HD constexpr Q45UnpackedQuants unpack_q4_quants(std::uint32_t v0, std::uint32_t v1) noexcept {
    return Q45UnpackedQuants{
        static_cast<std::int32_t>(v0 & 0x0F0F0F0Fu),
        static_cast<std::int32_t>(v1 & 0x0F0F0F0Fu),
        static_cast<std::int32_t>((v0 >> 4) & 0x0F0F0F0Fu),
        static_cast<std::int32_t>((v1 >> 4) & 0x0F0F0F0Fu),
    };
}

AR_HD constexpr Q45UnpackedQuants unpack_q5_quants(std::uint32_t vl0, std::uint32_t vl1,
                                                   std::uint32_t qh0, std::uint32_t qh1,
                                                   int bq8_offset) noexcept {
    const std::uint32_t vh0 = qh0 >> bq8_offset;
    const std::uint32_t vh1 = qh1 >> bq8_offset;
    return Q45UnpackedQuants{
        static_cast<std::int32_t>((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x10101010u)),
        static_cast<std::int32_t>((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x10101010u)),
        static_cast<std::int32_t>(((vl0 >> 4) & 0x0F0F0F0Fu) | (((vh0 >> 1) << 4) & 0x10101010u)),
        static_cast<std::int32_t>(((vl1 >> 4) & 0x0F0F0F0Fu) | (((vh1 >> 1) << 4) & 0x10101010u)),
    };
}

// ---- Q6_K lane indexing (32 lanes cover 1 super-block = 256 elements) ----

AR_HD constexpr int q6_qh_word_index(int lane) noexcept {
    return 8 * (lane >> 4) + (lane & 7);
}

AR_HD constexpr int q6_vh_shift(int lane) noexcept {
    return 2 * ((lane & 15) >> 3);
}

AR_HD constexpr int q6_scale_offset(int lane) noexcept {
    return 8 * (lane >> 4) + ((lane & 15) >> 2);
}

AR_HD constexpr int q6_bq8_offset(int lane) noexcept {
    return 4 * (lane >> 4) + ((lane & 15) >> 3);
}

AR_HD std::uint32_t shift_right_16(std::uint32_t lo, std::uint32_t hi) noexcept {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, 16);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

#undef AR_HD

}  // namespace moe_turbo::experts::compute::active_rows::codec
