#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MOE_TILES_HD __host__ __device__ __forceinline__
#else
#define MOE_TILES_HD inline
#endif

namespace moe_turbo::tiles::layout {

// Bit-exact cooperative load & unpack indices for Q4_K (12), Q5_K (13), and Q6_K (14).
// Shared by the CUDA kernel (q4_tiles.cuh) and the offline host verification test.

struct ScaleMinPair {
    uint16_t aux0;
    uint16_t aux1;
};

// Matches moe_grouped.cu's k_scale_min(b->scales, 2 * g4, aux) bit-for-bit from the three
// little-endian 32-bit scale words h1 (bytes 4..7), h2 (bytes 8..11), h3 (bytes 12..15).
MOE_TILES_HD ScaleMinPair k_scale_min_from_words(uint32_t h1, uint32_t h2, uint32_t h3, int g4) noexcept {
    const int jm = g4 & 1;
    const uint32_t s0 = jm ? (h1 >> 16) : (h1 & 0xFFFFu);
    const uint32_t s2 = jm ? (h2 >> 16) : (h2 & 0xFFFFu);
    const uint32_t s4 = jm ? (h3 >> 16) : (h3 & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g4 >= 2));
    const uint16_t a0 =
        static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t a1 =
        static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    return ScaleMinPair{a0, a1};
}

// Coalesced uint2 (8-byte) index inside a block_q4_K / block_q5_K 128-byte qs array.
// Across l4 = 0,1,2,3 within each 32-byte chunk g4, indices are {0, 2, 1, 3} + 4*g4, covering
// all 128 contiguous bytes in one LDG.64 instruction; one xor-1 shuffle yields exact v[0], v[1].
MOE_TILES_HD int q45k_qs_vec2_index(int g4, int l4) noexcept {
    return (g4 << 2) + ((l4 & 1) << 1) + (l4 >> 1);
}

// Coalesced uint2 (8-byte) index inside a block_q5_K 32-byte qh array: {0, 2, 1, 3}.
MOE_TILES_HD int q5k_qh_vec2_index(int l4) noexcept {
    return ((l4 & 1) << 1) + (l4 >> 1);
}

// Combine adjacent 32-bit words (lo = W[m], hi = W[m+1]) shifted right by 16 bits.
// Extracts little-endian 32-bit word starting at byte offset 4*m + 2 (block 1 of a Q6_K pair).
MOE_TILES_HD uint32_t shift_right_16(uint32_t lo, uint32_t hi) noexcept {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, 16);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

// Q6_K per-lane indices for iqs = lane in [0..31] (matches Split<14>::load in moe_grouped.cu).
MOE_TILES_HD int q6k_qh_word_index(int lane) noexcept {
    return 8 * (lane >> 4) + (lane & 7);
}

MOE_TILES_HD int q6k_vh_shift(int lane) noexcept {
    return 2 * ((lane & 15) >> 3);
}

MOE_TILES_HD int q6k_scale_byte_pos(int lane) noexcept {
    return (lane & 15) >> 2;
}

MOE_TILES_HD int q6k_bq8_offset(int lane) noexcept {
    return 4 * (lane >> 4) + ((lane & 15) >> 3);
}

MOE_TILES_HD int q6k_extract_s8(uint32_t word, int byte_pos) noexcept {
    return static_cast<int>(static_cast<int8_t>((word >> (8 * byte_pos)) & 0xFFu));
}

// Safe lane selector for block 1 of a 420-byte Q6_K pair (words 52..104 in w1[20..31], w2[0..31], w3[0..8]).
MOE_TILES_HD int q6k_b1_ql_w1_lane(int lane) noexcept {
    return (lane < 12) ? (20 + lane) : 0;
}

MOE_TILES_HD int q6k_b1_ql_w2_lane(int lane) noexcept {
    return (lane >= 12) ? (lane - 12) : 0;
}

MOE_TILES_HD int q6k_b1_qh_w2_lo_lane(int qh_idx) noexcept {
    return (qh_idx < 12) ? (20 + qh_idx) : 0;
}

MOE_TILES_HD int q6k_b1_qh_w3_lo_lane(int qh_idx) noexcept {
    return (qh_idx >= 12) ? (qh_idx - 12) : 0;
}

MOE_TILES_HD int q6k_b1_qh_w2_hi_lane(int qh_idx) noexcept {
    return (qh_idx < 11) ? (21 + qh_idx) : 0;
}

MOE_TILES_HD int q6k_b1_qh_w3_hi_lane(int qh_idx) noexcept {
    return (qh_idx >= 11) ? (qh_idx - 11) : 0;
}

}  // namespace moe_turbo::tiles::layout

#undef MOE_TILES_HD
