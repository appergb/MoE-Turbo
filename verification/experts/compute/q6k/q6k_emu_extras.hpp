// q6k_emu_extras.hpp - additional portable lane-exact intrinsics for the Q6_K kernel
// source on non-x86 hosts.  Included after ../q4k_emu_simd.hpp, which supplies the
// common AVX2/FMA/VNNI subset used by cpu_q6k_compute.inc.
#pragma once

#include "../q4k_emu_simd.hpp"

inline __m256i _mm256_slli_epi16(__m256i a, int n) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i)
        q4k_emu::wr16(r.b, i, static_cast<uint16_t>(q4k_emu::rd16(a.b, i) << n));
    return r;
}

inline __m256i _mm256_slli_epi32(__m256i a, int n) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i)
        q4k_emu::wr32(r.b, i, static_cast<uint32_t>(q4k_emu::rd32(a.b, i) << n));
    return r;
}

inline __m256i _mm256_srli_epi32(__m256i a, int n) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i)
        q4k_emu::wr32(r.b, i, static_cast<uint32_t>(q4k_emu::rd32(a.b, i) >> n));
    return r;
}

inline __m256i _mm256_sub_epi32(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) q4k_emu::wr32(r.b, i, q4k_emu::rd32(a.b, i) - q4k_emu::rd32(b.b, i));
    return r;
}

inline __m256i _mm256_cvtepi8_epi16(__m128i a) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i)
        q4k_emu::wr16(r.b, i, static_cast<uint16_t>(static_cast<int16_t>(static_cast<int8_t>(a.b[i]))));
    return r;
}
