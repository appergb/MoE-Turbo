#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MOE_SR_HD __host__ __device__ __forceinline__
#else
#define MOE_SR_HD inline
#endif

namespace moe_turbo::short_rows::codec {

// Portable bit-exact index & unpack helpers for Q4_K (12), Q5_K (13), and Q6_K (14).
// Shared between the CUDA short_rows kernels and the offline host verification suite.

struct ScaleMinPacked {
    uint32_t scm;  // bytes [0..3] = {sc0, sc1, m0, m1} = aux[0] | (aux[1] << 16)
};

// Matches moe_grouped.cu's k_scale_min(b->scales, 2 * g4, aux) bit-for-bit directly from
// the three little-endian 32-bit words (hdr.y, hdr.z, hdr.w) of a 16-byte uint4 header load.
MOE_SR_HD ScaleMinPacked unpack_q45_scales_from_hdr(uint32_t h1, uint32_t h2, uint32_t h3, int g4) noexcept {
    const int jm = g4 & 1;
    const uint32_t s0 = jm ? (h1 >> 16) : (h1 & 0xFFFFu);
    const uint32_t s2 = jm ? (h2 >> 16) : (h2 & 0xFFFFu);
    const uint32_t s4 = jm ? (h3 >> 16) : (h3 & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(g4 >= 2));
    const uint32_t a0 =
        (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi)) & 0xFFFFu;
    const uint32_t a1 =
        (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi)) & 0xFFFFu;
    return ScaleMinPacked{a0 | (a1 << 16)};
}

MOE_SR_HD ScaleMinPacked pack_aux_u16(uint16_t aux0, uint16_t aux1) noexcept {
    return ScaleMinPacked{static_cast<uint32_t>(aux0) | (static_cast<uint32_t>(aux1) << 16)};
}

MOE_SR_HD int scm_sc0(uint32_t scm) noexcept { return static_cast<int>(scm & 0xFFu); }
MOE_SR_HD int scm_sc1(uint32_t scm) noexcept { return static_cast<int>((scm >> 8) & 0xFFu); }
MOE_SR_HD int scm_m0(uint32_t scm) noexcept { return static_cast<int>((scm >> 16) & 0xFFu); }
MOE_SR_HD int scm_m1(uint32_t scm) noexcept { return static_cast<int>((scm >> 24) & 0xFFu); }

// Pre-unpacked 4-bit (Q4_K) or 5-bit (Q5_K) dp4a operand words for i = 0, 1.
struct Q45UnpackedQuants {
    int q00;  // sub-group i = 0, word 0
    int q10;  // sub-group i = 0, word 1
    int q01;  // sub-group i = 1, word 0
    int q11;  // sub-group i = 1, word 1
};

MOE_SR_HD Q45UnpackedQuants unpack_q4_quants(uint32_t v0, uint32_t v1) noexcept {
    return Q45UnpackedQuants{
        static_cast<int>(v0 & 0x0F0F0F0Fu),
        static_cast<int>(v1 & 0x0F0F0F0Fu),
        static_cast<int>((v0 >> 4) & 0x0F0F0F0Fu),
        static_cast<int>((v1 >> 4) & 0x0F0F0F0Fu),
    };
}

// Note: bq8_offset in {0, 2, 4, 6}, i in {0, 1} -> total shift in [0..7], so every byte's
// extracted high bit lies strictly within bits [0..31] and unsigned shift matches
// ((int(qh) >> bq8_offset) >> i) << 4 & 0x10101010 bit-for-bit across all 2^32 inputs.
MOE_SR_HD Q45UnpackedQuants unpack_q5_quants(uint32_t vl0, uint32_t vl1,
                                             uint32_t qh0_raw, uint32_t qh1_raw,
                                             int bq8_offset) noexcept {
    const uint32_t vh0 = qh0_raw >> bq8_offset;
    const uint32_t vh1 = qh1_raw >> bq8_offset;
    return Q45UnpackedQuants{
        static_cast<int>((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x10101010u)),
        static_cast<int>((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x10101010u)),
        static_cast<int>(((vl0 >> 4) & 0x0F0F0F0Fu) | (((vh0 >> 1) << 4) & 0x10101010u)),
        static_cast<int>(((vl1 >> 4) & 0x0F0F0F0Fu) | (((vh1 >> 1) << 4) & 0x10101010u)),
    };
}

// Combine adjacent little-endian 32-bit words (lo = W[m], hi = W[m+1]) shifted right by 16 bits.
// Used for block 1 of a 420-byte Q6_K pair whose ql[128] begins at byte offset 210 = 4*52 + 2.
MOE_SR_HD uint32_t shift_right_16(uint32_t lo, uint32_t hi) noexcept {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, 16);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

// Q4_K / Q5_K per-lane geometry for k = 32*step + lane (VDR = 2, QI = 32, ipb = 16).
MOE_SR_HD int q45_blk_local(int lane) noexcept { return lane >> 4; }
MOE_SR_HD int q45_g4(int lane) noexcept { return (lane & 15) >> 2; }
MOE_SR_HD int q45_l4(int lane) noexcept { return lane & 3; }
MOE_SR_HD int q45_bq8_offset(int lane) noexcept { return q45_g4(lane) << 1; }
MOE_SR_HD int q45_qs_byte_offset(int lane) noexcept {
    return 16 * q45_bq8_offset(lane) + 4 * q45_l4(lane);
}

// Q6_K per-lane geometry for iqs = lane in [0..31] (matches Split<14> in moe_grouped.cu).
inline constexpr int kQ6PairBytes = 420;
inline constexpr int kQ6B1QlAlignedWordBase = 52;  // byte offset 208 = 4 * 52; b1.ql starts at 210

MOE_SR_HD int q6_qh_word_index(int lane) noexcept { return 8 * (lane >> 4) + (lane & 7); }
MOE_SR_HD int q6_vh_shift(int lane) noexcept { return 2 * ((lane & 15) >> 3); }
MOE_SR_HD int q6_scale_offset(int lane) noexcept { return 8 * (lane >> 4) + ((lane & 15) >> 2); }
MOE_SR_HD int q6_bq8_offset(int lane) noexcept { return 4 * (lane >> 4) + ((lane & 15) >> 3); }

}  // namespace moe_turbo::short_rows::codec

#undef MOE_SR_HD
