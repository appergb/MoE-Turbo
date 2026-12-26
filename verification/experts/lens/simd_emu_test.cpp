// Portable lane-exact AVX2 + AVX-VNNI emulation parity test for
// inference/experts/lens/compute/simd_kernels.hpp.
//
// Compiles and executes the EXACT production SIMD kernel source on any host
// (including Apple Silicon ARM64) for BOTH MOE_TURBO_LENS_VNNI=0 (_avx2) and
// MOE_TURBO_LENS_VNNI=1 (_avxvnni), asserting bit-exact parity against
// quantize_rows_scalar() and score_q8_32_scalar().
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#if defined(MOE_TURBO_LENS_NATIVE)
#include "strata/quant/isa.hpp"
#include "inference/experts/lens/compute/scorer.hpp"
#else
#define MOE_TURBO_LENS_EMU 1

// Minimal lane-exact AVX2 + FMA + AVX-VNNI intrinsic subset used by simd_kernels.hpp.
struct alignas(16) __m128i { uint8_t b[16]; };
struct alignas(32) __m256i { uint8_t b[32]; };
struct alignas(16) __m128 { float f[4]; };
struct alignas(32) __m256 { float f[8]; };

constexpr int _CMP_EQ_OQ = 0;
constexpr int _MM_FROUND_TO_NEAREST_INT = 0x00;
constexpr int _MM_FROUND_NO_EXC = 0x08;

namespace lens_emu {

inline uint16_t rd16(const uint8_t* p, int i) noexcept {
    uint16_t v;
    std::memcpy(&v, p + 2 * i, 2);
    return v;
}
inline void wr16(uint8_t* p, int i, uint16_t v) noexcept { std::memcpy(p + 2 * i, &v, 2); }
inline uint32_t rd32(const uint8_t* p, int i) noexcept {
    uint32_t v;
    std::memcpy(&v, p + 4 * i, 4);
    return v;
}
inline void wr32(uint8_t* p, int i, uint32_t v) noexcept { std::memcpy(p + 4 * i, &v, 4); }
inline int16_t s16(const uint8_t* p, int i) noexcept { return static_cast<int16_t>(rd16(p, i)); }
inline int32_t s32(const uint8_t* p, int i) noexcept { return static_cast<int32_t>(rd32(p, i)); }
inline int16_t sat16(int32_t v) noexcept { return static_cast<int16_t>(std::clamp(v, -32768, 32767)); }
inline int8_t sat8(int32_t v) noexcept { return static_cast<int8_t>(std::clamp(v, -128, 127)); }

}  // namespace lens_emu

inline __m256i _mm256_setzero_si256() noexcept { return __m256i{}; }
inline __m256 _mm256_setzero_ps() noexcept { return __m256{}; }
inline __m128 _mm_setzero_ps() noexcept { return __m128{}; }

inline __m256 _mm256_set1_ps(float v) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = v;
    return r;
}
inline __m128 _mm_set1_ps(float v) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = v;
    return r;
}
inline __m256i _mm256_set1_epi16(int16_t v) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i) lens_emu::wr16(r.b, i, static_cast<uint16_t>(v));
    return r;
}
inline __m256i _mm256_setr_epi32(int e0, int e1, int e2, int e3, int e4, int e5, int e6, int e7) noexcept {
    __m256i r{};
    const int vals[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    for (int i = 0; i < 8; ++i) lens_emu::wr32(r.b, i, static_cast<uint32_t>(vals[i]));
    return r;
}

inline __m256i _mm256_load_si256(const __m256i* p) noexcept {
    // Deliberately dereferences `p` to assert 32-byte alignment under UBSan!
    return *p;
}
inline __m256i _mm256_loadu_si256(const void* p) noexcept {
    __m256i r;
    std::memcpy(&r, p, 32);
    return r;
}
inline void _mm256_storeu_si256(void* p, __m256i v) noexcept { std::memcpy(p, &v, 32); }
inline __m256 _mm256_loadu_ps(const float* p) noexcept {
    __m256 r;
    std::memcpy(r.f, p, 32);
    return r;
}
inline __m128 _mm_loadu_ps(const float* p) noexcept {
    __m128 r;
    std::memcpy(r.f, p, 16);
    return r;
}
inline __m128 _mm_load_ps(const float* p) noexcept { return _mm_loadu_ps(p); }
inline void _mm_store_ps(float* p, __m128 v) noexcept { std::memcpy(p, v.f, 16); }

inline __m128i _mm256_castsi256_si128(__m256i a) noexcept {
    __m128i r;
    std::memcpy(r.b, a.b, 16);
    return r;
}
inline __m128i _mm256_extracti128_si256(__m256i a, int imm) noexcept {
    __m128i r;
    std::memcpy(r.b, a.b + (imm & 1) * 16, 16);
    return r;
}
inline __m128 _mm256_castps256_ps128(__m256 a) noexcept {
    __m128 r;
    std::memcpy(r.f, a.f, 16);
    return r;
}
inline __m128 _mm256_extractf128_ps(__m256 a, int imm) noexcept {
    __m128 r;
    std::memcpy(r.f, a.f + (imm & 1) * 4, 16);
    return r;
}

inline __m256 _mm256_sub_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = a.f[i] - b.f[i];
    return r;
}
inline __m256 _mm256_mul_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = a.f[i] * b.f[i];
    return r;
}
inline __m256 _mm256_max_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = (a.f[i] > b.f[i]) ? a.f[i] : b.f[i];
    return r;
}
inline __m256 _mm256_min_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = (a.f[i] < b.f[i]) ? a.f[i] : b.f[i];
    return r;
}
inline __m256 _mm256_andnot_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a.f[i], 4);
        std::memcpy(&ub, &b.f[i], 4);
        const uint32_t ur = (~ua) & ub;
        std::memcpy(&r.f[i], &ur, 4);
    }
    return r;
}
inline __m256 _mm256_and_ps(__m256 a, __m256 b) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a.f[i], 4);
        std::memcpy(&ub, &b.f[i], 4);
        const uint32_t ur = ua & ub;
        std::memcpy(&r.f[i], &ur, 4);
    }
    return r;
}
inline __m256 _mm256_cmp_ps(__m256 a, __m256 b, int /*imm*/) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) {
        const uint32_t mask = (a.f[i] == b.f[i]) ? 0xffffffffu : 0u;
        std::memcpy(&r.f[i], &mask, 4);
    }
    return r;
}
inline int _mm256_movemask_ps(__m256 a) noexcept {
    int m = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t u;
        std::memcpy(&u, &a.f[i], 4);
        if (u & 0x80000000u) m |= (1 << i);
    }
    return m;
}
inline __m256 _mm256_round_ps(__m256 a, int /*mode*/) noexcept {
    __m256 r;
    for (int i = 0; i < 8; ++i) r.f[i] = std::nearbyint(a.f[i]);
    return r;
}
inline __m256i _mm256_cvtps_epi32(__m256 a) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) lens_emu::wr32(r.b, i, static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(a.f[i]))));
    return r;
}
inline __m128 _mm_max_ps(__m128 a, __m128 b) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = (a.f[i] > b.f[i]) ? a.f[i] : b.f[i];
    return r;
}
inline __m128 _mm_movehl_ps(__m128 a, __m128 b) noexcept { return {b.f[2], b.f[3], a.f[2], a.f[3]}; }
inline __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm) noexcept {
    return {a.f[imm & 3], a.f[(imm >> 2) & 3], b.f[(imm >> 4) & 3], b.f[(imm >> 6) & 3]};
}
inline float _mm_cvtss_f32(__m128 a) noexcept { return a.f[0]; }

inline __m128 _mm_add_ps(__m128 a, __m128 b) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = a.f[i] + b.f[i];
    return r;
}
inline __m128 _mm_mul_ps(__m128 a, __m128 b) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = a.f[i] * b.f[i];
    return r;
}
inline __m128 _mm_fmadd_ps(__m128 a, __m128 b, __m128 c) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = std::fmaf(a.f[i], b.f[i], c.f[i]);
    return r;
}
inline __m128 _mm_cvtepi32_ps(__m128i a) noexcept {
    __m128 r;
    for (int i = 0; i < 4; ++i) r.f[i] = static_cast<float>(lens_emu::s32(a.b, i));
    return r;
}
inline __m128i _mm_add_epi32(__m128i a, __m128i b) noexcept {
    __m128i r{};
    for (int i = 0; i < 4; ++i) {
        lens_emu::wr32(r.b, i, static_cast<uint32_t>(lens_emu::s32(a.b, i) + lens_emu::s32(b.b, i)));
    }
    return r;
}
inline __m256i _mm256_packs_epi32(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int lane = 0; lane < 2; ++lane) {
        for (int i = 0; i < 4; ++i) {
            lens_emu::wr16(r.b, lane * 8 + i, static_cast<uint16_t>(lens_emu::sat16(lens_emu::s32(a.b, lane * 4 + i))));
            lens_emu::wr16(r.b, lane * 8 + 4 + i, static_cast<uint16_t>(lens_emu::sat16(lens_emu::s32(b.b, lane * 4 + i))));
        }
    }
    return r;
}
inline __m256i _mm256_packs_epi16(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int lane = 0; lane < 2; ++lane) {
        for (int i = 0; i < 8; ++i) {
            r.b[lane * 16 + i] = static_cast<uint8_t>(lens_emu::sat8(lens_emu::s16(a.b, lane * 8 + i)));
            r.b[lane * 16 + 8 + i] = static_cast<uint8_t>(lens_emu::sat8(lens_emu::s16(b.b, lane * 8 + i)));
        }
    }
    return r;
}
inline __m256i _mm256_permutevar8x32_epi32(__m256i a, __m256i idx) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) {
        const int sel = lens_emu::s32(idx.b, i) & 7;
        lens_emu::wr32(r.b, i, lens_emu::rd32(a.b, sel));
    }
    return r;
}
inline __m256i _mm256_abs_epi8(__m256i a) noexcept {
    __m256i r{};
    for (int i = 0; i < 32; ++i) {
        const int8_t v = static_cast<int8_t>(a.b[i]);
        r.b[i] = static_cast<uint8_t>(v < 0 ? -static_cast<int>(v) : static_cast<int>(v));
    }
    return r;
}
inline __m256i _mm256_sign_epi8(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 32; ++i) {
        const int8_t va = static_cast<int8_t>(a.b[i]);
        const int8_t vb = static_cast<int8_t>(b.b[i]);
        int out = 0;
        if (vb < 0) out = -static_cast<int>(va);
        else if (vb > 0) out = static_cast<int>(va);
        r.b[i] = static_cast<uint8_t>(static_cast<int8_t>(out));
    }
    return r;
}
inline __m256i _mm256_maddubs_epi16(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 16; ++i) {
        const int32_t p0 = static_cast<int32_t>(a.b[2 * i]) * static_cast<int32_t>(static_cast<int8_t>(b.b[2 * i]));
        const int32_t p1 = static_cast<int32_t>(a.b[2 * i + 1]) * static_cast<int32_t>(static_cast<int8_t>(b.b[2 * i + 1]));
        lens_emu::wr16(r.b, i, static_cast<uint16_t>(lens_emu::sat16(p0 + p1)));
    }
    return r;
}
inline __m256i _mm256_madd_epi16(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) {
        const int32_t s = static_cast<int32_t>(lens_emu::s16(a.b, 2 * i)) * static_cast<int32_t>(lens_emu::s16(b.b, 2 * i)) +
                          static_cast<int32_t>(lens_emu::s16(a.b, 2 * i + 1)) * static_cast<int32_t>(lens_emu::s16(b.b, 2 * i + 1));
        lens_emu::wr32(r.b, i, static_cast<uint32_t>(s));
    }
    return r;
}
inline __m256i _mm256_dpbusd_avx_epi32(__m256i acc, __m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int i = 0; i < 8; ++i) {
        int32_t s = lens_emu::s32(acc.b, i);
        for (int j = 0; j < 4; ++j) {
            s += static_cast<int32_t>(a.b[4 * i + j]) * static_cast<int32_t>(static_cast<int8_t>(b.b[4 * i + j]));
        }
        lens_emu::wr32(r.b, i, static_cast<uint32_t>(s));
    }
    return r;
}
inline __m256i _mm256_hadd_epi32(__m256i a, __m256i b) noexcept {
    __m256i r{};
    for (int lane = 0; lane < 2; ++lane) {
        const int base = lane * 4;
        lens_emu::wr32(r.b, base + 0, static_cast<uint32_t>(lens_emu::s32(a.b, base + 0) + lens_emu::s32(a.b, base + 1)));
        lens_emu::wr32(r.b, base + 1, static_cast<uint32_t>(lens_emu::s32(a.b, base + 2) + lens_emu::s32(a.b, base + 3)));
        lens_emu::wr32(r.b, base + 2, static_cast<uint32_t>(lens_emu::s32(b.b, base + 0) + lens_emu::s32(b.b, base + 1)));
        lens_emu::wr32(r.b, base + 3, static_cast<uint32_t>(lens_emu::s32(b.b, base + 2) + lens_emu::s32(b.b, base + 3)));
    }
    return r;
}

// Instantiate BOTH AVX2 and AVX-VNNI production kernels directly in this emulation harness!
#define MOE_TURBO_LENS_VNNI 0
#define MOE_TURBO_LENS_NAME(name) name##_avx2
#include "inference/experts/lens/compute/simd_kernels.hpp"
#undef MOE_TURBO_LENS_VNNI
#undef MOE_TURBO_LENS_NAME

#define MOE_TURBO_LENS_VNNI 1
#define MOE_TURBO_LENS_NAME(name) name##_avxvnni
#include "inference/experts/lens/compute/simd_kernels.hpp"
#undef MOE_TURBO_LENS_VNNI
#undef MOE_TURBO_LENS_NAME

#endif
#include "inference/experts/lens/compute/weights.hpp"

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void run_shape(int n_expert, int n_embd, int rows, bool with_bias, bool with_nan, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd);
    std::vector<float> x(static_cast<std::size_t>(rows) * n_embd);
    std::vector<float> bias(static_cast<std::size_t>(n_expert));
    for (float& v : w) v = dist(rng);
    for (float& v : x) v = dist(rng);
    for (float& v : bias) v = 0.25f * dist(rng);

    // Zero block + extreme values + optional NaN/Inf.
    for (int i = 0; i < 32 && i < n_embd; ++i) x[static_cast<std::size_t>(i)] = 0.0f;
    if (with_nan && n_embd >= 64) {
        x[35] = std::numeric_limits<float>::quiet_NaN();
        if (rows > 1) x[static_cast<std::size_t>(n_embd) + 3] = std::numeric_limits<float>::infinity();
    }

    moe_turbo::lens::RouterWeightTable wt;
    check(wt.ingest_f32_matrix(0, n_expert, n_embd, w.data(), with_bias ? bias.data() : nullptr), "ingest");
    const auto view = wt.layer_view(0);
    const int nb = n_embd / 32;

    std::vector<int8_t> s8_ref(static_cast<std::size_t>(rows) * n_embd), s8_avx(s8_ref.size());
    std::vector<uint8_t> abs_ref(s8_ref.size()), abs_avx(s8_ref.size());
    std::vector<float> sc_ref(static_cast<std::size_t>(rows) * nb), sc_avx(sc_ref.size());

    moe_turbo::lens::quantize_rows_scalar(x.data(), rows, nb, s8_ref.data(), abs_ref.data(), sc_ref.data());
    moe_turbo::lens::quantize_rows_avx2(x.data(), rows, nb, s8_avx.data(), abs_avx.data(), sc_avx.data());

    check(s8_ref == s8_avx, "quantize x_s8 bit-exact scalar vs AVX2");
    check(abs_ref == abs_avx, "quantize x_abs bit-exact scalar vs AVX2");
    check(std::memcmp(sc_ref.data(), sc_avx.data(), sc_ref.size() * sizeof(float)) == 0,
          "quantize x_scale bit-exact scalar vs AVX2");

    std::vector<float> out_scalar(static_cast<std::size_t>(rows) * n_expert);
    std::vector<float> out_avx2(out_scalar.size());
    std::vector<float> out_vnni(out_scalar.size());

    // Pass unpadded raw bias pointer to also test tail-quad ASan safety!
    const float* raw_bias = with_bias ? bias.data() : nullptr;

    check(moe_turbo::lens::score_q8_32_scalar(view.quads, view.n_expert, view.n_blocks,
                                              s8_ref.data(), abs_ref.data(), sc_ref.data(),
                                              rows, raw_bias, out_scalar.data(), nullptr, nullptr),
          "scalar ok");
    check(moe_turbo::lens::score_q8_32_avx2(view.quads, view.n_expert, view.n_blocks,
                                            s8_avx.data(), abs_avx.data(), sc_avx.data(),
                                            rows, raw_bias, out_avx2.data(), nullptr, nullptr),
          "avx2 ok");
    check(moe_turbo::lens::score_q8_32_avxvnni(view.quads, view.n_expert, view.n_blocks,
                                               s8_avx.data(), abs_avx.data(), sc_avx.data(),
                                               rows, raw_bias, out_vnni.data(), nullptr, nullptr),
          "avxvnni ok");

    check(std::memcmp(out_scalar.data(), out_avx2.data(), out_scalar.size() * sizeof(float)) == 0,
          "score_q8_32 bit-exact scalar vs AVX2");
    check(std::memcmp(out_scalar.data(), out_vnni.data(), out_scalar.size() * sizeof(float)) == 0,
          "score_q8_32 bit-exact scalar vs AVX-VNNI");

    // Verify mid-GEMV preemption callback triggers identically across all 3 kernels.
    if (n_expert >= 32) {
        struct Counter { int calls = 0; int limit = 2; };
        auto cb = [](void* p) noexcept -> bool {
            auto* c = static_cast<Counter*>(p);
            return ++c->calls >= c->limit;
        };
        Counter c1{}, c2{}, c3{};
        check(!moe_turbo::lens::score_q8_32_scalar(view.quads, view.n_expert, view.n_blocks,
                                                   s8_ref.data(), abs_ref.data(), sc_ref.data(),
                                                   rows, raw_bias, out_scalar.data(), cb, &c1),
              "scalar preempted");
        check(!moe_turbo::lens::score_q8_32_avx2(view.quads, view.n_expert, view.n_blocks,
                                                 s8_avx.data(), abs_avx.data(), sc_avx.data(),
                                                 rows, raw_bias, out_avx2.data(), cb, &c2),
              "avx2 preempted");
        check(!moe_turbo::lens::score_q8_32_avxvnni(view.quads, view.n_expert, view.n_blocks,
                                                    s8_avx.data(), abs_avx.data(), sc_avx.data(),
                                                    rows, raw_bias, out_vnni.data(), cb, &c3),
              "avxvnni preempted");
        check(c1.calls == c2.calls && c2.calls == c3.calls, "identical preemption cadence");
    }
}

}  // namespace

int main() {
#if defined(MOE_TURBO_LENS_NATIVE)
    const auto& caps = strata::quant::caps();
    if (!caps.avx2 || !caps.avx_vnni) {
        std::puts("Skipped native SIMD comparison on CPU without AVX2 and AVX-VNNI");
        return 77;
    }
#endif
    std::mt19937 rng(0x51D13E01u);
    for (int ne : {1, 3, 4, 7, 17, 64, 255, 256}) {
        for (int embd : {32, 64, 128}) {
            for (int rows : {1, 2, 6, 8}) {
                run_shape(ne, embd, rows, (ne & 1) != 0, (rows == 6), rng);
            }
        }
    }
    // Full Qwen3.5/Qwen3.6/Qwen4 production shape: 256 experts x 2048 dim x {1, 6, 8} rows.
    for (int rows : {1, 6, 8}) {
        run_shape(256, 2048, rows, true, true, rng);
    }
    std::puts("router_lens_simd: PASS (bit-exact Scalar == AVX2 == AVX-VNNI)");
    return 0;
}
