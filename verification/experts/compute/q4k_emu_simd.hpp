// q4k_emu_simd.hpp - portable lane-exact emulation of the small AVX2/AVX-VNNI subset
// used by cpu_q4k_compute.inc, so the exact kernel source can be compiled and executed
// on non-x86 hosts (e.g. Apple Silicon) for bit-exact parity testing.
//
// Not for production builds.  Compile the emulation test with -fno-strict-aliasing on
// GCC/Clang (the kernel reinterprets aligned byte masks as vector pointers, as on x86).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

enum { _MM_HINT_T0 = 3, _MM_HINT_T1 = 2 };

struct alignas(16) __m128i {
    uint8_t b[16];
};
struct alignas(32) __m256i {
    uint8_t b[32];
};
struct alignas(16) __m128 {
    float f[4];
};
struct alignas(32) __m256 {
    float f[8];
};

namespace q4k_emu {

inline uint16_t rd16(const uint8_t* b, int i) noexcept {
    uint16_t v;
    std::memcpy(&v, b + 2 * i, 2);
    return v;
}
inline void wr16(uint8_t* b, int i, uint16_t v) noexcept { std::memcpy(b + 2 * i, &v, 2); }
inline uint32_t rd32(const uint8_t* b, int i) noexcept {
    uint32_t v;
    std::memcpy(&v, b + 4 * i, 4);
    return v;
}
inline void wr32(uint8_t* b, int i, uint32_t v) noexcept { std::memcpy(b + 4 * i, &v, 4); }

inline int16_t s16(const uint8_t* b, int i) noexcept { return static_cast<int16_t>(rd16(b, i)); }
inline int32_t s32(const uint8_t* b, int i) noexcept { return static_cast<int32_t>(rd32(b, i)); }

inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline int16_t sat16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}
}  // namespace q4k_emu

// --- 128-bit integer ---------------------------------------------------------------
inline __m128i _mm_setzero_si128() noexcept {
    __m128i r{};
    return r;
}
inline __m128i _mm_set1_epi8(int v) noexcept {
    __m128i r;
    for (int i = 0; i < 16; ++i) r.b[i] = static_cast<uint8_t>(v);
    return r;
}
inline __m128i _mm_set_epi32(int e3, int e2, int e1, int e0) noexcept {
    __m128i r{};
    q4k_emu::wr32(r.b, 0, static_cast<uint32_t>(e0));
    q4k_emu::wr32(r.b, 1, static_cast<uint32_t>(e1));
    q4k_emu::wr32(r.b, 2, static_cast<uint32_t>(e2));
    q4k_emu::wr32(r.b, 3, static_cast<uint32_t>(e3));
    return r;
}
inline __m128i _mm_cvtsi32_si128(int v) noexcept {
    __m128i r{};
    q4k_emu::wr32(r.b, 0, static_cast<uint32_t>(v));
    return r;
}
inline __m128i _mm_loadu_si128(const __m128i* p) noexcept { return *p; }
inline __m128i _mm_load_si128(const __m128i* p) noexcept { return *p; }
inline __m128i _mm_and_si128(__m128i a, __m128i b) noexcept {
    __m128i r;
    for (int i = 0; i < 16; ++i) r.b[i] = a.b[i] & b.b[i];
    return r;
}
inline __m128i _mm_or_si128(__m128i a, __m128i b) noexcept {
    __m128i r;
    for (int i = 0; i < 16; ++i) r.b[i] = a.b[i] | b.b[i];
    return r;
}
inline __m128i _mm_srli_epi16(__m128i a, int n) noexcept {
    __m128i r{};
    for (int i = 0; i < 8; ++i)
        q4k_emu::wr16(r.b, i, static_cast<uint16_t>(q4k_emu::rd16(a.b, i) >> n));
    return r;
}
inline __m128i _mm_shuffle_epi8(__m128i a, __m128i mask) noexcept {
    __m128i r{};
    for (int i = 0; i < 16; ++i) {
        const uint8_t idx = mask.b[i];
        r.b[i] = (idx & 0x80u) ? 0u : a.b[idx & 0x0fu];
    }
    return r;
}
inline __m128i _mm_madd_epi16(__m128i a, __m128i b) noexcept {
    __m128i r{};
    for (int k = 0; k < 4; ++k) {
        const int64_t p = static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k)) * q4k_emu::s16(b.b, 2 * k) +
                          static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k + 1)) * q4k_emu::s16(b.b, 2 * k + 1);
        q4k_emu::wr32(r.b, k, static_cast<uint32_t>(static_cast<int32_t>(p)));
    }
    return r;
}
inline __m128i _mm_hadd_epi16(__m128i a, __m128i b) noexcept {
    __m128i r{};
    for (int k = 0; k < 4; ++k) {
        q4k_emu::wr16(r.b, k, static_cast<uint16_t>(q4k_emu::rd16(a.b, 2 * k) + q4k_emu::rd16(a.b, 2 * k + 1)));
        q4k_emu::wr16(r.b, 4 + k, static_cast<uint16_t>(q4k_emu::rd16(b.b, 2 * k) + q4k_emu::rd16(b.b, 2 * k + 1)));
    }
    return r;
}


inline __m128i _mm_hadd_epi32(__m128i a, __m128i b) noexcept {
    __m128i r{};
    uint32_t p[4], q[4];
    for (int i = 0; i < 4; ++i) { p[i] = q4k_emu::rd32(a.b, i); q[i] = q4k_emu::rd32(b.b, i); }
    q4k_emu::wr32(r.b, 0, p[0] + p[1]);
    q4k_emu::wr32(r.b, 1, p[2] + p[3]);
    q4k_emu::wr32(r.b, 2, q[0] + q[1]);
    q4k_emu::wr32(r.b, 3, q[2] + q[3]);
    return r;
}
inline int _mm_extract_epi32(__m128i a, int imm) noexcept {
    return static_cast<int32_t>(q4k_emu::rd32(a.b, imm & 3));
}

// --- 256-bit integer ---------------------------------------------------------------
inline __m256i _mm256_setzero_si256() noexcept {
    __m256i r{};
    return r;
}
inline __m256i _mm256_set1_epi8(int v) noexcept {
    __m256i r;
    for (int i = 0; i < 32; ++i) r.b[i] = static_cast<uint8_t>(v);
    return r;
}
inline __m256i _mm256_loadu_si256(const __m256i* p) noexcept { return *p; }
inline __m256i _mm256_load_si256(const __m256i* p) noexcept { return *p; }
inline __m256i _mm256_and_si256(__m256i a, __m256i b) noexcept {
    __m256i r;
    for (int i = 0; i < 32; ++i) r.b[i] = a.b[i] & b.b[i];
    return r;
}
inline __m256i _mm256_srli_epi16(__m256i a, int n) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i)
        q4k_emu::wr16(r.b, i, static_cast<uint16_t>(q4k_emu::rd16(a.b, i) >> n));
    return r;
}
inline __m256i _mm256_shuffle_epi8(__m256i a, __m256i mask) noexcept {
    __m256i r{};
    for (int lane = 0; lane < 2; ++lane) {
        for (int i = 0; i < 16; ++i) {
            const uint8_t idx = mask.b[lane * 16 + i];
            r.b[lane * 16 + i] = (idx & 0x80u) ? 0u : a.b[lane * 16 + (idx & 0x0fu)];
        }
    }
    return r;
}
inline __m256i _mm256_cvtepu8_epi16(__m128i a) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i) q4k_emu::wr16(r.b, i, a.b[i]);
    return r;
}
inline __m256i _mm256_castsi128_si256(__m128i a) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i) r.b[i] = a.b[i];
    return r;
}
inline __m128i _mm256_castsi256_si128(__m256i a) noexcept {
    __m128i r{};
    for (int i = 0; i < 16; ++i) r.b[i] = a.b[i];
    return r;
}
inline __m128i _mm256_extracti128_si256(__m256i a, int imm) noexcept {
    __m128i r{};
    for (int i = 0; i < 16; ++i) r.b[i] = a.b[16 * (imm & 1) + i];
    return r;
}
inline __m256i _mm256_inserti128_si256(__m256i a, __m128i b, int imm) noexcept {
    for (int i = 0; i < 16; ++i) a.b[16 * (imm & 1) + i] = b.b[i];
    return a;
}

inline __m256i _mm256_set1_epi16(int v) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i) q4k_emu::wr16(r.b, i, static_cast<uint16_t>(v));
    return r;
}
inline __m256i _mm256_set1_epi32(int v) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) q4k_emu::wr32(r.b, i, static_cast<uint32_t>(v));
    return r;
}
inline __m256i _mm256_or_si256(__m256i a, __m256i b) noexcept {
    __m256i r;
    for (int i = 0; i < 32; ++i) r.b[i] = a.b[i] | b.b[i];
    return r;
}
inline __m256i _mm256_cmpeq_epi8(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 32; ++i) r.b[i] = a.b[i] == b.b[i] ? 0xffu : 0x00u;
    return r;
}
inline __m256i _mm256_sign_epi8(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 32; ++i) {
        const int8_t sb = static_cast<int8_t>(b.b[i]);
        const int8_t sa = static_cast<int8_t>(a.b[i]);
        if (sb < 0) r.b[i] = static_cast<uint8_t>(sa == -128 ? -128 : -sa);
        else if (sb == 0) r.b[i] = 0;
        else r.b[i] = a.b[i];
    }
    return r;
}
inline __m256i _mm256_dpbusd_avx_epi32(__m256i acc, __m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int l = 0; l < 8; ++l) {
        int64_t sum = q4k_emu::rd32(acc.b, l);
        for (int k = 0; k < 4; ++k) {
            const int idx = 4 * l + k;
            sum += static_cast<int64_t>(a.b[idx]) * static_cast<int64_t>(static_cast<int8_t>(b.b[idx]));
        }
        q4k_emu::wr32(r.b, l, static_cast<uint32_t>(static_cast<int32_t>(sum)));
    }
    return r;
}

inline __m256i _mm256_madd_epi16(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int k = 0; k < 8; ++k) {
        const int64_t p = static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k)) * q4k_emu::s16(b.b, 2 * k) +
                          static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k + 1)) * q4k_emu::s16(b.b, 2 * k + 1);
        q4k_emu::wr32(r.b, k, static_cast<uint32_t>(static_cast<int32_t>(p)));
    }
    return r;
}
inline __m256i _mm256_maddubs_epi16(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int k = 0; k < 16; ++k) {
        const int32_t p = static_cast<int32_t>(a.b[2 * k]) * static_cast<int32_t>(static_cast<int8_t>(b.b[2 * k])) +
                          static_cast<int32_t>(a.b[2 * k + 1]) *
                              static_cast<int32_t>(static_cast<int8_t>(b.b[2 * k + 1]));
        q4k_emu::wr16(r.b, k, static_cast<uint16_t>(q4k_emu::sat16(p)));
    }
    return r;
}
inline __m256i _mm256_add_epi32(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int k = 0; k < 8; ++k) q4k_emu::wr32(r.b, k, q4k_emu::rd32(a.b, k) + q4k_emu::rd32(b.b, k));
    return r;
}
inline __m256i _mm256_dpwssd_avx_epi32(__m256i acc, __m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int k = 0; k < 8; ++k) {
        const int64_t p = static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k)) * q4k_emu::s16(b.b, 2 * k) +
                          static_cast<int64_t>(q4k_emu::s16(a.b, 2 * k + 1)) * q4k_emu::s16(b.b, 2 * k + 1);
        q4k_emu::wr32(r.b, k,
                      q4k_emu::rd32(acc.b, k) + static_cast<uint32_t>(static_cast<int32_t>(p)));
    }
    return r;
}

// --- float -------------------------------------------------------------------------
inline __m128 _mm_setzero_ps() noexcept {
    __m128 r{};
    for (int i = 0; i < 4; ++i) r.f[i] = 0.f;
    return r;
}
inline __m256 _mm256_setzero_ps() noexcept {
    __m256 r{};
    for (int i = 0; i < 8; ++i) r.f[i] = 0.f;
    return r;
}
inline __m128 _mm_set1_ps(float v) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = v;
    return r;
}
inline __m256 _mm256_set1_ps(float v) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = v;
    return r;
}
inline __m128 _mm_add_ps(__m128 a, __m128 b) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = a.f[i] + b.f[i];
    return r;
}
inline __m128 _mm_add_ss(__m128 a, __m128 b) noexcept {
    __m128 r = a;
    r.f[0] = a.f[0] + b.f[0];
    return r;
}
inline __m128 _mm_movehl_ps(__m128 a, __m128 b) noexcept {
    __m128 r;
    r.f[0] = b.f[2];
    r.f[1] = b.f[3];
    r.f[2] = a.f[2];
    r.f[3] = a.f[3];
    return r;
}
inline __m128 _mm_movehdup_ps(__m128 a) noexcept {
    __m128 r;
    r.f[0] = a.f[1];
    r.f[1] = a.f[1];
    r.f[2] = a.f[3];
    r.f[3] = a.f[3];
    return r;
}
inline __m128 _mm_cvtph_ps(__m128i a) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = q4k_emu::half_to_float(q4k_emu::rd16(a.b, i));
    return r;
}
inline float _mm_cvtss_f32(__m128 a) noexcept { return a.f[0]; }
inline __m128 _mm_cvtepi32_ps(__m128i a) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = static_cast<float>(q4k_emu::s32(a.b, i));
    return r;
}
inline __m256 _mm256_cvtepi32_ps(__m256i a) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = static_cast<float>(q4k_emu::s32(a.b, i));
    return r;
}
inline __m128 _mm_fmadd_ps(__m128 a, __m128 b, __m128 c) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = std::fma(a.f[i], b.f[i], c.f[i]);
    return r;
}
inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = std::fma(a.f[i], b.f[i], c.f[i]);
    return r;
}
inline __m128 _mm256_castps256_ps128(__m256 a) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = a.f[i];
    return r;
}
inline __m128 _mm256_extractf128_ps(__m256 a, int imm) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = a.f[4 * (imm & 1) + i];
    return r;
}
inline void _mm_prefetch(const char*, int) noexcept {}
