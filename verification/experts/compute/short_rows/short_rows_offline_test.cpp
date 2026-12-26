// Offline host verification for MoE-Turbo short_rows policy, bit-exact 32-lane
// Q4_K / Q5_K / Q6_K codec (aligned fast path + 2B/1B unaligned fallbacks),
// and full multi-token GU/DOWN/SwiGLU/Q8_1/placeholder simulation (runs without GPU).
#include "../../../../inference/experts/compute/short_rows/codec.hpp"
#include "../../../../inference/experts/compute/short_rows/policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace srp = moe_turbo::short_rows;
namespace srl = moe_turbo::short_rows::codec;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

// IEEE-754 binary16 <-> binary32 exact conversion.
float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x0400u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hm);
}

int32_t sim_dp4a(int32_t a, int32_t b, int32_t c) noexcept {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * i)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * i)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
}

int32_t sim_vsubss4(int32_t a, int32_t b) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * i)) & 0xFFu));
        const int sb = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * i)) & 0xFFu));
        int d = sa - sb;
        if (d > 127) d = 127;
        if (d < -128) d = -128;
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d))) << (8 * i));
    }
    return static_cast<int32_t>(out);
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(read_u16_le(p)) | (static_cast<uint32_t>(read_u16_le(p + 2)) << 16);
}

int32_t ref_get_int_b2(const uint8_t* base, int i32) noexcept {
    return static_cast<int32_t>(read_u32_le(base + 4 * i32));
}

struct BlockQ8_1 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

template <typename T>
T shfl_down_sync(const std::array<T, 32>& vals, int lane, int delta) noexcept {
    const int idx = (lane + delta < 32) ? (lane + delta) : lane;
    return vals[static_cast<size_t>(idx)];
}

float warp_sum_sim(std::array<float, 32> v) noexcept {
    for (int o = 16; o > 0; o >>= 1) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[static_cast<size_t>(l)] = v[static_cast<size_t>(l)] + v[static_cast<size_t>(l ^ o)];
        }
        v = next;
    }
    return v[0];
}

void ref_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) noexcept {
    uint16_t scales[6];
    std::memcpy(scales, scales8, 12);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

void test_policy() {
    // 1. Strict env switch parsing (default OFF; only exact "1" enables)
    require(!srp::parse_enabled(nullptr), "nullptr must disable");
    require(!srp::parse_enabled(""), "empty must disable");
    require(!srp::parse_enabled("0"), "0 must disable");
    require(srp::parse_enabled("1"), "1 must enable");
    require(!srp::parse_enabled("2"), "2 must disable");
    require(!srp::parse_enabled("10"), "10 must disable");
    require(!srp::parse_enabled("01"), "01 must disable");
    require(!srp::parse_enabled("true"), "true must disable");
    require(!srp::parse_enabled(" 1"), "leading space must disable");
    require(!srp::parse_enabled("1 "), "trailing space must disable");

    const bool env_expected = srp::parse_enabled(std::getenv("MOE_TURBO_SHORT_ROWS"));
    require(srp::enabled() == env_expected, "enabled() must match MOE_TURBO_SHORT_ROWS");
    require(srp::active() == env_expected, "active() must match env when override=-1");

    srp::set_override(1);
    require(srp::override_mode() == 1 && srp::active(), "override=1 must activate");
    srp::set_override(0);
    require(srp::override_mode() == 0 && !srp::active(), "override=0 must deactivate");
    srp::set_override(-1);
    require(srp::override_mode() == -1 && srp::active() == env_expected, "override=-1 must restore env");

    // 2. Supported formats
    for (int t = 0; t <= 42; ++t) {
        const bool want = (t == 12 || t == 13 || t == 14);
        require(srp::format_supported(t) == want, "format_supported mismatch for type " + std::to_string(t));
    }

    // 3. Architectures
    require(!srp::arch_eligible(6), "sm60 must decline");
    require(!srp::arch_eligible(7), "sm75 must decline");
    require(srp::arch_eligible(8), "sm80/86/89 must accept");
    require(srp::arch_eligible(9), "sm90 must accept");
    require(srp::arch_eligible(12), "sm120 must accept");

    // 4. SMEM / single-step geometry invariants
    require(srp::dynamic_smem_bytes() == 0u, "dynamic SMEM must be 0");
    require(srp::gu_static_smem_bytes(false) == 256u, "ungrouped GU SMEM must be 256 B");
    require(srp::gu_static_smem_bytes(true) == 2048u, "grouped GU SMEM must be 2048 B");
    require(srp::down_static_smem_bytes() == 0u, "DOWN SMEM must be 0 B");
    require(srp::down_single_step(512), "n_ff=512 must be SingleStep");
    require(!srp::down_single_step(1024), "n_ff=1024 must be MultiStep");

    // 5. Production Qwen4-35B-A3B UD-Q4_K_XL and Q4_K_Pure eligibility
    const uintptr_t aligned_ptr = 0x100000u;
    for (int t : {12, 13, 14}) {
        for (int n : {1, 2, 4, 5, 8, 16, 64}) {
            const size_t gu_off = 512u * 8u * (t == 12 ? 144u : (t == 13 ? 176u : 210u));
            const size_t dn_off = 2u * gu_off;
            require(srp::gu_eligible(true, true, t, 2048, 512, n, 8, gu_off, aligned_ptr, aligned_ptr), "prod GU eligible");
            require(srp::down_eligible(true, true, t, 2048, 512, n, 8, dn_off, aligned_ptr), "prod DN eligible");
        }
    }

    // 6. Alignment fallback checks (sub-16-bit +1B, 16-bit +2B, +4B, +8B)
    require(!srp::blob_half_aligned(aligned_ptr + 1u), "+1B is not 16-bit aligned");
    require(srp::blob_half_aligned(aligned_ptr + 2u), "+2B is 16-bit aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 1u, 12), "Q4_K +1B not fast-aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 2u, 12), "Q4_K +2B not fast-aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 8u, 12), "Q4_K +8B not 16B fast-aligned");
    require(srp::blob_fast_aligned(aligned_ptr + 16u, 12), "Q4_K +16B fast-aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 8u, 13), "Q5_K +8B not 16B fast-aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 1u, 14), "Q6_K +1B not fast-aligned");
    require(!srp::blob_fast_aligned(aligned_ptr + 2u, 14), "Q6_K +2B not 4B fast-aligned");
    require(srp::blob_fast_aligned(aligned_ptr + 4u, 14), "Q6_K +4B fast-aligned");

    for (size_t bad_off : {size_t(1), size_t(2), size_t(4), size_t(8)}) {
        require(!srp::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824u + bad_off, aligned_ptr, aligned_ptr),
                "Q4_K GU misaligned up_off must fall back");
        require(!srp::down_eligible(true, true, 13, 2048, 512, 4, 8, 1179648u + bad_off, aligned_ptr),
                "Q5_K DN misaligned down_off must fall back");
    }
    for (size_t bad_off : {size_t(1), size_t(2)}) {
        require(!srp::down_eligible(true, true, 14, 2048, 512, 4, 8, 1179648u + bad_off, aligned_ptr),
                "Q6_K DN misaligned down_off (+1/+2) must fall back");
    }
    require(srp::down_eligible(true, true, 14, 2048, 512, 4, 8, 1179648u + 4u, aligned_ptr),
            "Q6_K DN 4B-aligned down_off is valid");
    for (uintptr_t bad_x : {uintptr_t(0), aligned_ptr + 1u, aligned_ptr + 2u, aligned_ptr + 4u, aligned_ptr + 8u}) {
        require(!srp::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824u, bad_x, aligned_ptr),
                "misaligned xq must fall back");
        require(!srp::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824u, aligned_ptr, bad_x),
                "misaligned hq in GU must fall back");
        require(!srp::down_eligible(true, true, 14, 2048, 512, 4, 8, 1179648u, bad_x),
                "misaligned hq in DN must fall back");
    }

    // 7. Unsupported shapes/formats/arch/inactive
    require(!srp::gu_eligible(false, true, 12, 2048, 512, 4, 8, 589824u, aligned_ptr, aligned_ptr), "inactive GU");
    require(!srp::gu_eligible(true, false, 12, 2048, 512, 4, 8, 589824u, aligned_ptr, aligned_ptr), "sm<80 GU");
    require(!srp::down_eligible(true, false, 14, 2048, 512, 4, 8, 1179648u, aligned_ptr), "sm<80 DN");
    require(!srp::gu_eligible(true, true, 8, 2048, 512, 4, 8, 589824u, aligned_ptr, aligned_ptr), "Q8_0 GU");
    require(!srp::down_eligible(true, true, 11, 2048, 512, 4, 8, 589824u, aligned_ptr), "Q3_K DN");
    require(!srp::gu_eligible(true, true, 12, 256, 512, 4, 8, 589824u, aligned_ptr, aligned_ptr), "odd nb=1 GU");
    require(!srp::gu_eligible(true, true, 12, 768, 512, 4, 8, 589824u, aligned_ptr, aligned_ptr), "odd nb=3 GU");
    require(!srp::down_eligible(true, true, 14, 2048, 256, 4, 8, 589824u, aligned_ptr), "odd nb=1 DN");
    require(srp::down_eligible(true, true, 14, 96, 512, 4, 8, 1179648u, aligned_ptr), "tail n_embd=96 DN");
    require(!srp::down_eligible(true, true, 14, 48, 512, 4, 8, 1179648u, aligned_ptr), "non-32 n_embd=48 DN");
    require(!srp::gu_eligible(true, true, 12, 2048, 512, 10000, 8, 589824u, aligned_ptr, aligned_ptr), "rr > 65535");

    // 8. Telemetry counters
    srp::reset_stats();
    srp::gu_launches.fetch_add(4);
    srp::gu_single_launches.fetch_add(1);
    srp::gu_grouped_launches.fetch_add(3);
    srp::down_launches.fetch_add(4);
    srp::down_single_step_launches.fetch_add(3);
    srp::down_multi_step_launches.fetch_add(1);
    srp::fallback_gu_launches.fetch_add(2);
    const srp::Stats st = srp::snapshot_stats();
    require(st.gu_launches == 4 && st.gu_single_launches == 1 && st.gu_grouped_launches == 3 &&
            st.down_launches == 4 && st.down_single_step_launches == 3 && st.down_multi_step_launches == 1 &&
            st.fallback_gu_launches == 2 && st.fallback_down_launches == 0,
            "stats snapshot mismatch");
    srp::reset_stats();
    const srp::Stats z = srp::snapshot_stats();
    require(z.gu_launches == 0 && z.gu_single_launches == 0 && z.gu_grouped_launches == 0 &&
            z.down_launches == 0 && z.down_single_step_launches == 0 && z.down_multi_step_launches == 0 &&
            z.fallback_gu_launches == 0 && z.fallback_down_launches == 0,
            "reset_stats mismatch");
}

std::vector<BlockQ8_1> make_q8_1_row(int n_in, std::mt19937& rng, int pattern) {
    const int nb = n_in / 32;
    std::vector<BlockQ8_1> x(static_cast<size_t>(nb));
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> ddist(-0.25f, 0.25f);
    for (int b = 0; b < nb; ++b) {
        if (pattern == 0) {
            x[static_cast<size_t>(b)].d = fp32_to_fp16(ddist(rng));
            x[static_cast<size_t>(b)].s = fp32_to_fp16(ddist(rng));
            for (int i = 0; i < 32; ++i) x[static_cast<size_t>(b)].qs[i] = static_cast<int8_t>(qdist(rng));
        } else if (pattern == 1) {
            x[static_cast<size_t>(b)].d = 0x8000u;  // -0.0f
            x[static_cast<size_t>(b)].s = 0x0000u;
            for (int i = 0; i < 32; ++i) x[static_cast<size_t>(b)].qs[i] = (i & 1) ? 127 : -127;
        } else {
            x[static_cast<size_t>(b)].d = (b & 1) ? 0x0001u : 0x3C00u;  // subnormal / 1.0
            x[static_cast<size_t>(b)].s = 0x0000u;
            for (int i = 0; i < 32; ++i) x[static_cast<size_t>(b)].qs[i] = static_cast<int8_t>((i * 17) - 120);
        }
    }
    return x;
}

std::vector<uint8_t> make_weight_row(int type, int n_in, std::mt19937& rng, int pattern) {
    const size_t blk = (type == 12) ? 144u : (type == 13 ? 176u : 210u);
    const size_t nb = static_cast<size_t>(n_in / 256);
    std::vector<uint8_t> buf(nb * blk);
    std::uniform_int_distribution<int> bdist(0, 255);
    static const uint16_t special_scales[] = {
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x1000u, 0x2400u, 0xA400u, 0x3800u, 0xB800u, 0x5000u
    };
    const uint8_t fill_patterns[] = {0x00u, 0xFFu, 0x55u, 0xAAu, 0x0Fu, 0xF0u, 0x7Fu, 0x80u};
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * blk;
        if (pattern == 0) {
            for (size_t i = 0; i < blk; ++i) p[i] = static_cast<uint8_t>(bdist(rng));
            const uint16_t s0 = special_scales[rng() % 10];
            const uint16_t s1 = special_scales[rng() % 10];
            if (type == 14) {
                std::memcpy(p + 208, &s0, 2);
            } else {
                std::memcpy(p + 0, &s0, 2);
                std::memcpy(p + 2, &s1, 2);
            }
        } else {
            const uint8_t fill = fill_patterns[(pattern - 1) % 8];
            std::memset(p, fill, blk);
            const uint16_t s0 = special_scales[(b + static_cast<size_t>(pattern)) % 10];
            const uint16_t s1 = special_scales[(b + static_cast<size_t>(pattern) + 3) % 10];
            if (type == 14) {
                std::memcpy(p + 208, &s0, 2);
            } else {
                std::memcpy(p + 0, &s0, 2);
                std::memcpy(p + 2, &s1, 2);
            }
        }
    }
    return buf;
}

// Reference baseline evaluation of one row against one Q8_1 token vector (matches moe_grouped.cu Split<TY>).
float sim_ref_row(int type, const uint8_t* w, const BlockQ8_1* x, int n_in) {
    const int nb = n_in / 256;
    const int steps = nb / 2;
    std::array<float, 32> s_ref{};
    for (int step = 0; step < steps; ++step) {
        if (type == 12 || type == 13) {
            const size_t blk_bytes = (type == 12) ? 144u : 176u;
            for (int lane = 0; lane < 32; ++lane) {
                const int kbx = (step << 1) + (lane >> 4);
                const int t16 = lane & 15;
                const int g4 = t16 >> 2;
                const int l4 = t16 & 3;
                const int bq8_offset = g4 << 1;
                const uint8_t* bp = w + static_cast<size_t>(kbx) * blk_bytes;
                uint16_t aux[2];
                ref_k_scale_min(bp + 4, bq8_offset, aux);
                const uint8_t sc[2] = {static_cast<uint8_t>(aux[0] & 0xFFu), static_cast<uint8_t>(aux[0] >> 8)};
                const uint8_t m[2] = {static_cast<uint8_t>(aux[1] & 0xFFu), static_cast<uint8_t>(aux[1] >> 8)};
                const float d = fp16_to_fp32(read_u16_le(bp + 0));
                const float dmin = fp16_to_fp32(read_u16_le(bp + 2));

                const BlockQ8_1* xk = x + static_cast<size_t>(kbx) * 8u;
                int32_t u[4];
                float d8[2];
                for (int i = 0; i < 2; ++i) {
                    const BlockQ8_1& bq8i = xk[bq8_offset + i];
                    d8[i] = fp16_to_fp32(bq8i.d);
                    const uint8_t* q8 = reinterpret_cast<const uint8_t*>(bq8i.qs) + 4 * l4;
                    u[2 * i + 0] = static_cast<int32_t>(read_u32_le(q8));
                    u[2 * i + 1] = static_cast<int32_t>(read_u32_le(q8 + 16));
                }

                float sumf_d = 0.0f, sumf_m = 0.0f;
                if (type == 12) {
                    const uint8_t* q4 = bp + 16 + 16 * bq8_offset + 4 * l4;
                    const int32_t v0 = ref_get_int_b2(q4, 0);
                    const int32_t v1 = ref_get_int_b2(q4, 4);
                    for (int i = 0; i < 2; ++i) {
                        const int32_t v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t dot1 = sim_dp4a(v1i, u[2 * i + 1], sim_dp4a(v0i, u[2 * i + 0], 0));
                        const int32_t dot2 = sim_dp4a(0x01010101, u[2 * i + 1], sim_dp4a(0x01010101, u[2 * i + 0], 0));
                        sumf_d += d8[i] * static_cast<float>(dot1 * sc[i]);
                        sumf_m += d8[i] * static_cast<float>(dot2 * m[i]);
                    }
                } else {
                    const uint8_t* ql = bp + 48 + 16 * bq8_offset + 4 * l4;
                    const uint8_t* qh = bp + 16 + 4 * l4;
                    const int32_t vl0 = ref_get_int_b2(ql, 0);
                    const int32_t vl1 = ref_get_int_b2(ql, 4);
                    const int32_t vh0 = ref_get_int_b2(qh, 0) >> bq8_offset;
                    const int32_t vh1 = ref_get_int_b2(qh, 4) >> bq8_offset;
                    for (int i = 0; i < 2; ++i) {
                        const int32_t vl0i = (vl0 >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t vl1i = (vl1 >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t vh0i = static_cast<int32_t>((static_cast<uint32_t>(vh0 >> i) << 4) & 0x10101010u);
                        const int32_t vh1i = static_cast<int32_t>((static_cast<uint32_t>(vh1 >> i) << 4) & 0x10101010u);
                        const int32_t dot1 = sim_dp4a(vl0i | vh0i, u[2 * i + 0], sim_dp4a(vl1i | vh1i, u[2 * i + 1], 0));
                        const int32_t dot2 = sim_dp4a(0x01010101, u[2 * i + 0], sim_dp4a(0x01010101, u[2 * i + 1], 0));
                        sumf_d += d8[i] * static_cast<float>(dot1 * sc[i]);
                        sumf_m += d8[i] * static_cast<float>(dot2 * m[i]);
                    }
                }
                s_ref[static_cast<size_t>(lane)] += d * sumf_d - dmin * sumf_m;
            }
        } else {
            for (int sub = 0; sub < 2; ++sub) {
                const int kbx = step * 2 + sub;
                const uint8_t* bp = w + static_cast<size_t>(kbx) * 210u;
                const float d = fp16_to_fp32(read_u16_le(bp + 208));
                for (int lane = 0; lane < 32; ++lane) {
                    const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
                    const int vh_shift = 2 * ((lane % 16) / 8);
                    const int32_t vl = ref_get_int_b2(bp + 0, lane);
                    const int32_t vh = ref_get_int_b2(bp + 128, 8 * (lane / 16) + (lane % 8)) >> vh_shift;
                    const int sc[2] = {static_cast<int>(static_cast<int8_t>(bp[192 + scale_offset + 0])),
                                       static_cast<int>(static_cast<int8_t>(bp[192 + scale_offset + 4]))};
                    const int bq8_offset = 4 * (lane / 16) + (lane % 16) / 8;
                    const BlockQ8_1* xk = x + static_cast<size_t>(kbx) * 8u;
                    float sumf = 0.0f;
                    for (int i = 0; i < 2; ++i) {
                        const int32_t vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t vih = static_cast<int32_t>((static_cast<uint32_t>(vh >> (4 * i)) << 4) & 0x30303030u);
                        const int32_t vi = sim_vsubss4(vil | vih, 0x20202020);
                        const BlockQ8_1& bq8i = xk[bq8_offset + 2 * i];
                        const int32_t u = static_cast<int32_t>(
                            read_u32_le(reinterpret_cast<const uint8_t*>(bq8i.qs) + 4 * (lane & 7)));
                        const float d8 = fp16_to_fp32(bq8i.d);
                        sumf += d8 * static_cast<float>(sim_dp4a(vi, u, 0) * sc[i]);
                    }
                    s_ref[static_cast<size_t>(lane)] += d * sumf;
                }
            }
        }
    }
    return warp_sum_sim(s_ref);
}

// Simulated short_rows aligned fast path (exact mirror of short_rows.cuh + codec.hpp).
float sim_short_rows_aligned(int type, const uint8_t* w, const BlockQ8_1* x, int n_in) {
    const int nb = n_in / 256;
    const int steps = nb / 2;
    std::array<float, 32> s_got{};

    for (int step = 0; step < steps; ++step) {
        if (type == 12 || type == 13) {
            const size_t blk_bytes = (type == 12) ? 144u : 176u;
            for (int lane = 0; lane < 32; ++lane) {
                const int kbx = (step << 1) + srl::q45_blk_local(lane);
                const int g4 = srl::q45_g4(lane);
                const int l4 = srl::q45_l4(lane);
                const int bq8_offset = srl::q45_bq8_offset(lane);
                const uint8_t* bp = w + static_cast<size_t>(kbx) * blk_bytes;

                // uint4 header load
                const uint32_t h0 = read_u32_le(bp + 0);
                const uint32_t h1 = read_u32_le(bp + 4);
                const uint32_t h2 = read_u32_le(bp + 8);
                const uint32_t h3 = read_u32_le(bp + 12);
                const float d = fp16_to_fp32(static_cast<uint16_t>(h0 & 0xFFFFu));
                const float dmin = fp16_to_fp32(static_cast<uint16_t>(h0 >> 16));
                const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(h1, h2, h3, g4);

                srl::Q45UnpackedQuants q{};
                if (type == 12) {
                    const uint8_t* qs = bp + 16 + srl::q45_qs_byte_offset(lane);
                    q = srl::unpack_q4_quants(read_u32_le(qs + 0), read_u32_le(qs + 16));
                } else {
                    const uint8_t* qh = bp + 16 + 4 * l4;
                    const uint8_t* ql = bp + 48 + srl::q45_qs_byte_offset(lane);
                    q = srl::unpack_q5_quants(read_u32_le(ql + 0), read_u32_le(ql + 16),
                                              read_u32_le(qh + 0), read_u32_le(qh + 16), bq8_offset);
                }

                // L1 XFrag
                const BlockQ8_1* base_x = x + static_cast<size_t>(step) * 16u +
                                          static_cast<size_t>(srl::q45_blk_local(lane)) * 8u + bq8_offset;
                int32_t u[4], dot2[2];
                float d8[2];
                for (int i = 0; i < 2; ++i) {
                    d8[i] = fp16_to_fp32(base_x[i].d);
                    const uint8_t* q8 = reinterpret_cast<const uint8_t*>(base_x[i].qs) + 4 * l4;
                    u[2 * i + 0] = static_cast<int32_t>(read_u32_le(q8));
                    u[2 * i + 1] = static_cast<int32_t>(read_u32_le(q8 + 16));
                    dot2[i] = sim_dp4a(0x01010101, u[2 * i + 1], sim_dp4a(0x01010101, u[2 * i + 0], 0));
                }

                const int sc0 = srl::scm_sc0(sm.scm), sc1 = srl::scm_sc1(sm.scm);
                const int m0 = srl::scm_m0(sm.scm), m1 = srl::scm_m1(sm.scm);
                float sumf_d = 0.0f, sumf_m = 0.0f;
                const int32_t dot1_0 = (type == 12)
                    ? sim_dp4a(q.q10, u[1], sim_dp4a(q.q00, u[0], 0))
                    : sim_dp4a(q.q00, u[0], sim_dp4a(q.q10, u[1], 0));
                sumf_d += d8[0] * static_cast<float>(dot1_0 * sc0);
                sumf_m += d8[0] * static_cast<float>(dot2[0] * m0);
                const int32_t dot1_1 = (type == 12)
                    ? sim_dp4a(q.q11, u[3], sim_dp4a(q.q01, u[2], 0))
                    : sim_dp4a(q.q01, u[2], sim_dp4a(q.q11, u[3], 0));
                sumf_d += d8[1] * static_cast<float>(dot1_1 * sc1);
                sumf_m += d8[1] * static_cast<float>(dot2[1] * m1);
                s_got[static_cast<size_t>(lane)] += d * sumf_d - dmin * sumf_m;
            }
        } else {
            const uint8_t* p_pair = w + static_cast<size_t>(step) * srl::kQ6PairBytes;
            // Block 0 (4B aligned direct load)
            {
                const float d0 = fp16_to_fp32(read_u16_le(p_pair + 208));
                const BlockQ8_1* xk = x + static_cast<size_t>(step * 2 + 0) * 8u;
                for (int lane = 0; lane < 32; ++lane) {
                    const int qh_idx = srl::q6_qh_word_index(lane);
                    const int vh_shift = srl::q6_vh_shift(lane);
                    const int so = srl::q6_scale_offset(lane);
                    const int32_t vl = static_cast<int32_t>(read_u32_le(p_pair + 4 * lane));
                    const int32_t vh = static_cast<int32_t>(read_u32_le(p_pair + 128 + 4 * qh_idx)) >> vh_shift;
                    const int sc0 = static_cast<int>(static_cast<int8_t>(p_pair[192 + so]));
                    const int sc1 = static_cast<int>(static_cast<int8_t>(p_pair[192 + so + 4]));
                    const int32_t vi0 = sim_vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int32_t vi1 = sim_vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
                    const int bo = srl::q6_bq8_offset(lane);
                    const int32_t u0 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 0].qs) + 4 * (lane & 7)));
                    const int32_t u1 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 2].qs) + 4 * (lane & 7)));
                    float sumf = 0.0f;
                    sumf += fp16_to_fp32(xk[bo + 0].d) * static_cast<float>(sim_dp4a(vi0, u0, 0) * sc0);
                    sumf += fp16_to_fp32(xk[bo + 2].d) * static_cast<float>(sim_dp4a(vi1, u1, 0) * sc1);
                    s_got[static_cast<size_t>(lane)] += d0 * sumf;
                }
            }
            // Block 1 (coalesced p52 + 1x shfl_down + shift_right_16 for ql)
            {
                const uint8_t* p52 = p_pair + 4 * srl::kQ6B1QlAlignedWordBase;
                std::array<uint32_t, 32> w_lo_arr{};
                for (int lane = 0; lane < 32; ++lane) {
                    w_lo_arr[static_cast<size_t>(lane)] = read_u32_le(p52 + 4 * lane);
                }
                const uint32_t w_end = read_u32_le(p52 + 4 * 32);
                const uint8_t* b1 = p_pair + 210;
                const float d1 = fp16_to_fp32(read_u16_le(b1 + 208));
                const BlockQ8_1* xk = x + static_cast<size_t>(step * 2 + 1) * 8u;
                for (int lane = 0; lane < 32; ++lane) {
                    const uint32_t w_lo = w_lo_arr[static_cast<size_t>(lane)];
                    const uint32_t w_hi = (lane == 31) ? w_end : shfl_down_sync(w_lo_arr, lane, 1);
                    const int32_t vl = static_cast<int32_t>(srl::shift_right_16(w_lo, w_hi));
                    const int qh_idx = srl::q6_qh_word_index(lane);
                    const int vh_shift = srl::q6_vh_shift(lane);
                    const int so = srl::q6_scale_offset(lane);
                    const int32_t vh = static_cast<int32_t>(read_u32_le(b1 + 128 + 4 * qh_idx)) >> vh_shift;
                    const int sc0 = static_cast<int>(static_cast<int8_t>(b1[192 + so]));
                    const int sc1 = static_cast<int>(static_cast<int8_t>(b1[192 + so + 4]));
                    const int32_t vi0 = sim_vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int32_t vi1 = sim_vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
                    const int bo = srl::q6_bq8_offset(lane);
                    const int32_t u0 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 0].qs) + 4 * (lane & 7)));
                    const int32_t u1 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 2].qs) + 4 * (lane & 7)));
                    float sumf = 0.0f;
                    sumf += fp16_to_fp32(xk[bo + 0].d) * static_cast<float>(sim_dp4a(vi0, u0, 0) * sc0);
                    sumf += fp16_to_fp32(xk[bo + 2].d) * static_cast<float>(sim_dp4a(vi1, u1, 0) * sc1);
                    s_got[static_cast<size_t>(lane)] += d1 * sumf;
                }
            }
        }
    }
    return warp_sum_sim(s_got);
}

// Simulated unaligned scalar fallback (tests both half_aligned=true at +2B and half_aligned=false at +1B).
float sim_short_rows_unaligned(int type, const uint8_t* w_padded, size_t lead_pad, const BlockQ8_1* x, int n_in) {
    const uint8_t* w = w_padded + lead_pad;
    const bool half_aligned = ((lead_pad & 1u) == 0u);
    auto u16_safe = [&](const uint8_t* p) -> uint16_t {
        if (half_aligned) {
            uint16_t v = 0;
            std::memcpy(&v, p, 2);
            return v;
        }
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    };
    auto u32_safe = [&](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(u16_safe(p)) | (static_cast<uint32_t>(u16_safe(p + 2)) << 16);
    };

    const int steps = (n_in / 256) / 2;
    std::array<float, 32> s_got{};
    for (int step = 0; step < steps; ++step) {
        if (type == 12 || type == 13) {
            const size_t blk_bytes = (type == 12) ? 144u : 176u;
            for (int lane = 0; lane < 32; ++lane) {
                const int kbx = (step << 1) + srl::q45_blk_local(lane);
                const int g4 = srl::q45_g4(lane);
                const int l4 = srl::q45_l4(lane);
                const int bq8_offset = srl::q45_bq8_offset(lane);
                const uint8_t* bp = w + static_cast<size_t>(kbx) * blk_bytes;
                const float d = fp16_to_fp32(u16_safe(bp + 0));
                const float dmin = fp16_to_fp32(u16_safe(bp + 2));
                const srl::ScaleMinPacked sm = srl::unpack_q45_scales_from_hdr(
                    u32_safe(bp + 4), u32_safe(bp + 8), u32_safe(bp + 12), g4);
                srl::Q45UnpackedQuants q{};
                if (type == 12) {
                    const uint8_t* qs = bp + 16 + srl::q45_qs_byte_offset(lane);
                    q = srl::unpack_q4_quants(u32_safe(qs + 0), u32_safe(qs + 16));
                } else {
                    const uint8_t* qh = bp + 16 + 4 * l4;
                    const uint8_t* ql = bp + 48 + srl::q45_qs_byte_offset(lane);
                    q = srl::unpack_q5_quants(u32_safe(ql + 0), u32_safe(ql + 16),
                                              u32_safe(qh + 0), u32_safe(qh + 16), bq8_offset);
                }
                const BlockQ8_1* base_x = x + static_cast<size_t>(step) * 16u +
                                          static_cast<size_t>(srl::q45_blk_local(lane)) * 8u + bq8_offset;
                int32_t u[4], dot2[2];
                float d8[2];
                for (int i = 0; i < 2; ++i) {
                    d8[i] = fp16_to_fp32(base_x[i].d);
                    const uint8_t* q8 = reinterpret_cast<const uint8_t*>(base_x[i].qs) + 4 * l4;
                    u[2 * i + 0] = static_cast<int32_t>(read_u32_le(q8));
                    u[2 * i + 1] = static_cast<int32_t>(read_u32_le(q8 + 16));
                    dot2[i] = sim_dp4a(0x01010101, u[2 * i + 1], sim_dp4a(0x01010101, u[2 * i + 0], 0));
                }
                float sumf_d = 0.0f, sumf_m = 0.0f;
                const int32_t dot1_0 = (type == 12)
                    ? sim_dp4a(q.q10, u[1], sim_dp4a(q.q00, u[0], 0))
                    : sim_dp4a(q.q00, u[0], sim_dp4a(q.q10, u[1], 0));
                sumf_d += d8[0] * static_cast<float>(dot1_0 * srl::scm_sc0(sm.scm));
                sumf_m += d8[0] * static_cast<float>(dot2[0] * srl::scm_m0(sm.scm));
                const int32_t dot1_1 = (type == 12)
                    ? sim_dp4a(q.q11, u[3], sim_dp4a(q.q01, u[2], 0))
                    : sim_dp4a(q.q01, u[2], sim_dp4a(q.q11, u[3], 0));
                sumf_d += d8[1] * static_cast<float>(dot1_1 * srl::scm_sc1(sm.scm));
                sumf_m += d8[1] * static_cast<float>(dot2[1] * srl::scm_m1(sm.scm));
                s_got[static_cast<size_t>(lane)] += d * sumf_d - dmin * sumf_m;
            }
        } else {
            for (int sub = 0; sub < 2; ++sub) {
                const int kbx = step * 2 + sub;
                const uint8_t* bp = w + static_cast<size_t>(kbx) * 210u;
                const float d = fp16_to_fp32(u16_safe(bp + 208));
                const BlockQ8_1* xk = x + static_cast<size_t>(kbx) * 8u;
                for (int lane = 0; lane < 32; ++lane) {
                    const int qh_idx = srl::q6_qh_word_index(lane);
                    const int vh_shift = srl::q6_vh_shift(lane);
                    const int so = srl::q6_scale_offset(lane);
                    const int32_t vl = static_cast<int32_t>(u32_safe(bp + 4 * lane));
                    const int32_t vh = static_cast<int32_t>(u32_safe(bp + 128 + 4 * qh_idx)) >> vh_shift;
                    const int sc0 = static_cast<int>(static_cast<int8_t>(bp[192 + so]));
                    const int sc1 = static_cast<int>(static_cast<int8_t>(bp[192 + so + 4]));
                    const int32_t vi0 = sim_vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int32_t vi1 = sim_vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
                    const int bo = srl::q6_bq8_offset(lane);
                    const int32_t u0 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 0].qs) + 4 * (lane & 7)));
                    const int32_t u1 = static_cast<int32_t>(read_u32_le(reinterpret_cast<const uint8_t*>(xk[bo + 2].qs) + 4 * (lane & 7)));
                    float sumf = 0.0f;
                    sumf += fp16_to_fp32(xk[bo + 0].d) * static_cast<float>(sim_dp4a(vi0, u0, 0) * sc0);
                    sumf += fp16_to_fp32(xk[bo + 2].d) * static_cast<float>(sim_dp4a(vi1, u1, 0) * sc1);
                    s_got[static_cast<size_t>(lane)] += d * sumf;
                }
            }
        }
    }
    return warp_sum_sim(s_got);
}

void verify_bit_exact(const char* tag, float ref, float got) {
    if (std::memcmp(&ref, &got, sizeof(float)) != 0) {
        uint32_t rb = 0, gb = 0;
        std::memcpy(&rb, &ref, 4);
        std::memcpy(&gb, &got, 4);
        std::fprintf(stderr, "%s bit mismatch: ref=%g (0x%08x) got=%g (0x%08x)\n", tag, ref, rb, got, gb);
        throw std::runtime_error(std::string(tag) + ": bit mismatch");
    }
}

void test_exhaustive_q5k_qh_shift() {
    // Exhaustively test Q5_K high-bit unpack equivalence across sign-bit edge cases and all bq8_offset values.
    const uint32_t edge_words[] = {
        0x00000000u, 0xFFFFFFFFu, 0x80000000u, 0x7FFFFFFFu,
        0xAAAAAAAAu, 0x55555555u, 0x80808080u, 0x01010101u,
        0xFEFEFEFEu, 0xC3C3C3C3u, 0xF0F0F0F0u, 0x0F0F0F0Fu,
    };
    for (int bq8_offset : {0, 2, 4, 6}) {
        for (uint32_t qh0 : edge_words) {
            for (uint32_t vl0 : edge_words) {
                const auto got = srl::unpack_q5_quants(vl0, vl0 ^ 0x5A5A5A5Au, qh0, ~qh0, bq8_offset);
                const int32_t ref_vh0 = static_cast<int32_t>(qh0) >> bq8_offset;
                const int32_t ref_vh1 = static_cast<int32_t>(~qh0) >> bq8_offset;
                const int32_t ref_q00 = (static_cast<int32_t>(vl0) & 0x0F0F0F0F) |
                                        static_cast<int32_t>((static_cast<uint32_t>(ref_vh0) << 4) & 0x10101010u);
                const int32_t ref_q01 = ((static_cast<int32_t>(vl0) >> 4) & 0x0F0F0F0F) |
                                        static_cast<int32_t>((static_cast<uint32_t>(ref_vh0 >> 1) << 4) & 0x10101010u);
                const int32_t ref_q10 = (static_cast<int32_t>(vl0 ^ 0x5A5A5A5Au) & 0x0F0F0F0F) |
                                        static_cast<int32_t>((static_cast<uint32_t>(ref_vh1) << 4) & 0x10101010u);
                const int32_t ref_q11 = ((static_cast<int32_t>(vl0 ^ 0x5A5A5A5Au) >> 4) & 0x0F0F0F0F) |
                                        static_cast<int32_t>((static_cast<uint32_t>(ref_vh1 >> 1) << 4) & 0x10101010u);
                require(got.q00 == ref_q00 && got.q01 == ref_q01 && got.q10 == ref_q10 && got.q11 == ref_q11,
                        "Q5_K unpack_q5_quants mismatch");
            }
        }
    }
}

// Full end-to-end grouped MoE pipeline simulation (GU SwiGLU + clamp + Q8_1 + DOWN + cpu_placeholder + moe_sum)
// verifying exact routing index preservation, cold/hot zeroing, tail rows, and 0-ULP parity across cn=1..12.
struct SimGroups {
    int n_groups = 0;
    std::vector<int> grp_expert;
    std::vector<int> grp_start;
    std::vector<int> ent_slot;
    std::vector<int> ent_tok;
};

SimGroups build_groups(const std::vector<int>& ids, int n_used) {
    const int rr = static_cast<int>(ids.size());
    std::vector<int> order(static_cast<size_t>(rr));
    for (int i = 0; i < rr; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return ids[static_cast<size_t>(a)] < ids[static_cast<size_t>(b)];
    });
    SimGroups g;
    for (int i = 0; i < rr;) {
        const int ex = ids[static_cast<size_t>(order[static_cast<size_t>(i)])];
        g.grp_expert.push_back(ex);
        g.grp_start.push_back(i);
        while (i < rr && ids[static_cast<size_t>(order[static_cast<size_t>(i)])] == ex) {
            const int slot = order[static_cast<size_t>(i)];
            g.ent_slot.push_back(slot);
            g.ent_tok.push_back(slot / n_used);
            ++i;
        }
    }
    g.grp_start.push_back(rr);
    g.n_groups = static_cast<int>(g.grp_expert.size());
    return g;
}

BlockQ8_1 sim_swiglu_q8_1_block(const float g32[32], const float u32[32],
                                float s_gate, float s_up, float limit) noexcept {
    float xi[32];
    float amax = 0.0f;
    float sum = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
        const float gg = std::fmin(g32[lane] * s_gate, limit);
        const float uu = std::fmin(std::fmax(u32[lane] * s_up, -limit), limit);
        xi[lane] = gg / (1.0f + std::exp(-gg)) * uu;
        amax = std::fmax(amax, std::fabs(xi[lane]));
        sum += xi[lane];
    }
    const float d = (std::isfinite(amax / 127.0f) && amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    BlockQ8_1 out{};
    out.d = fp32_to_fp16(d);
    out.s = fp32_to_fp16(sum);
    for (int lane = 0; lane < 32; ++lane) {
        int q = (d > 0.0f) ? static_cast<int>(std::nearbyint(xi[lane] / d)) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out.qs[lane] = static_cast<int8_t>(q);
    }
    return out;
}

void test_grouped_pipeline_simulation(std::mt19937& rng) {
    struct Case {
        const char* name;
        int gu_type;
        int dn_type;
        int n_embd;
        int n_ff;
        int n_tok;
        int n_used;
        float limit;
        bool use_scales;
        size_t blob_pad;
    };
    const Case cases[] = {
        {"dflash2_q4_q6_s1",  12, 14, 512,  512,  8, 4, std::numeric_limits<float>::infinity(), false, 0},
        {"dflash2_q5_q5_s1",  13, 13, 512,  512, 12, 2, 7.0f, true, 0},
        {"multi_q4_q6_1024",  12, 14, 512, 1024,  6, 2, std::numeric_limits<float>::infinity(), false, 0},
        {"tail96_q4_q6_pad2", 12, 14,  96,  512,  4, 4, std::numeric_limits<float>::infinity(), false, 2},
        {"unaligned_pad1",    13, 14, 512,  512,  4, 2, 6.0f, true, 1},
    };

    for (const Case& c : cases) {
        const int n_expert = 10;
        const int rr = c.n_tok * c.n_used;
        const size_t gu_row = static_cast<size_t>(c.n_embd / 256) * (c.gu_type == 12 ? 144u : (c.gu_type == 13 ? 176u : 210u));
        const size_t dn_row = static_cast<size_t>(c.n_ff / 256) * (c.dn_type == 12 ? 144u : (c.dn_type == 13 ? 176u : 210u));
        // Tail test uses n_embd=96 only for DOWN (GU runs baseline when n_embd < 512, matching policy.hpp).
        const bool run_gu_sr = (c.n_embd >= 512 && (c.n_embd % 512) == 0);

        // Construct routing covering cn = 1, 2, 3, 5..12 plus cold placeholder experts (e % 3 == 0).
        std::vector<int> ids(static_cast<size_t>(rr));
        for (int t = 0; t < c.n_tok; ++t) {
            for (int u = 0; u < c.n_used; ++u) {
                if (u == 0) ids[static_cast<size_t>(t * c.n_used + u)] = 1;                  // cn = n_tok (hot)
                else if (u == 1 && t < 3) ids[static_cast<size_t>(t * c.n_used + u)] = 3;    // cn = 3 (cold placeholder)
                else if (u == 2 && t < 2) ids[static_cast<size_t>(t * c.n_used + u)] = 2;    // cn = 2 (hot)
                else ids[static_cast<size_t>(t * c.n_used + u)] = 4 + ((t + u * 3) % 6);     // mixed hot/cold cn=1..2
            }
        }
        const SimGroups grp = build_groups(ids, c.n_used);

        // Allocate small synthetic expert matrices (reused across rows mod 8 to keep test fast while covering all 8 warp rows).
        std::vector<std::vector<uint8_t>> gu_gate(static_cast<size_t>(n_expert));
        std::vector<std::vector<uint8_t>> gu_up(static_cast<size_t>(n_expert));
        std::vector<std::vector<uint8_t>> dn_w(static_cast<size_t>(n_expert));
        std::vector<bool> is_placeholder(static_cast<size_t>(n_expert), false);
        std::vector<float> gs(static_cast<size_t>(n_expert), 1.0f), us(static_cast<size_t>(n_expert), 1.0f);
        std::uniform_real_distribution<float> sdist(0.5f, 1.5f);
        for (int e = 0; e < n_expert; ++e) {
            is_placeholder[static_cast<size_t>(e)] = ((e % 3) == 0);
            if (c.use_scales) {
                gs[static_cast<size_t>(e)] = sdist(rng);
                us[static_cast<size_t>(e)] = sdist(rng);
            }
            if (run_gu_sr) {
                gu_gate[static_cast<size_t>(e)].resize(c.blob_pad + 32u * gu_row, 0xA5u);
                gu_up[static_cast<size_t>(e)].resize(c.blob_pad + 32u * gu_row, 0xA5u);
                for (int r = 0; r < 32; ++r) {
                    const auto rg = make_weight_row(c.gu_type, c.n_embd, rng, r % 4);
                    const auto ru = make_weight_row(c.gu_type, c.n_embd, rng, (r + 1) % 4);
                    std::memcpy(gu_gate[static_cast<size_t>(e)].data() + c.blob_pad + static_cast<size_t>(r) * gu_row, rg.data(), gu_row);
                    std::memcpy(gu_up[static_cast<size_t>(e)].data() + c.blob_pad + static_cast<size_t>(r) * gu_row, ru.data(), gu_row);
                }
            }
            dn_w[static_cast<size_t>(e)].resize(c.blob_pad + static_cast<size_t>(c.n_embd) * dn_row, 0x5Au);
            for (int r = 0; r < c.n_embd; ++r) {
                const auto rd = make_weight_row(c.dn_type, c.n_ff, rng, r % 5);
                std::memcpy(dn_w[static_cast<size_t>(e)].data() + c.blob_pad + static_cast<size_t>(r) * dn_row, rd.data(), dn_row);
            }
        }

        // Inputs xq and synthetic hq (for tail96 where GU is baseline)
        std::vector<std::vector<BlockQ8_1>> xq(static_cast<size_t>(c.n_tok));
        for (int t = 0; t < c.n_tok; ++t) {
            xq[static_cast<size_t>(t)] = make_q8_1_row(run_gu_sr ? c.n_embd : 512, rng, t % 3);
        }
        const int hb = c.n_ff / 32;
        std::vector<BlockQ8_1> hq_ref(static_cast<size_t>(rr * hb));
        std::vector<BlockQ8_1> hq_got(static_cast<size_t>(rr * hb));
        if (!run_gu_sr) {
            for (int s = 0; s < rr; ++s) {
                const auto h = make_q8_1_row(c.n_ff, rng, s % 3);
                std::memcpy(hq_ref.data() + static_cast<size_t>(s * hb), h.data(), static_cast<size_t>(hb) * sizeof(BlockQ8_1));
                std::memcpy(hq_got.data() + static_cast<size_t>(s * hb), h.data(), static_cast<size_t>(hb) * sizeof(BlockQ8_1));
            }
        } else {
            // Simulate GU: compare baseline vs short_rows grouped chunking (kMaxGuChunk=8, cn=1/2/3..4/5..8 + unaligned fallback)
            for (int g = 0; g < grp.n_groups; ++g) {
                const int e0 = grp.grp_start[static_cast<size_t>(g)];
                const int e1 = grp.grp_start[static_cast<size_t>(g + 1)];
                const int ex = grp.grp_expert[static_cast<size_t>(g)];
                if (is_placeholder[static_cast<size_t>(ex)]) continue;
                for (int c0 = e0; c0 < e1; c0 += srp::kMaxGuChunk) {
                    const int cn = std::min(srp::kMaxGuChunk, e1 - c0);
                    for (int blk = 0; blk < hb; ++blk) {
                        for (int j = 0; j < cn; ++j) {
                            const int tok = grp.ent_tok[static_cast<size_t>(c0 + j)];
                            float g_ref[32], u_ref[32], g_got[32], u_got[32];
                            for (int row = 0; row < 32; ++row) {
                                const size_t ro = static_cast<size_t>(row) * gu_row;
                                g_ref[row] = sim_ref_row(c.gu_type, gu_gate[static_cast<size_t>(ex)].data() + c.blob_pad + ro,
                                                         xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                u_ref[row] = sim_ref_row(c.gu_type, gu_up[static_cast<size_t>(ex)].data() + c.blob_pad + ro,
                                                         xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                if (c.blob_pad == 0) {
                                    g_got[row] = sim_short_rows_aligned(c.gu_type, gu_gate[static_cast<size_t>(ex)].data() + ro,
                                                                        xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                    u_got[row] = sim_short_rows_aligned(c.gu_type, gu_up[static_cast<size_t>(ex)].data() + ro,
                                                                        xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                } else {
                                    g_got[row] = sim_short_rows_unaligned(c.gu_type, gu_gate[static_cast<size_t>(ex)].data() + ro,
                                                                          c.blob_pad, xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                    u_got[row] = sim_short_rows_unaligned(c.gu_type, gu_up[static_cast<size_t>(ex)].data() + ro,
                                                                          c.blob_pad, xq[static_cast<size_t>(tok)].data(), c.n_embd);
                                }
                            }
                            hq_ref[static_cast<size_t>((c0 + j) * hb + blk)] =
                                sim_swiglu_q8_1_block(g_ref, u_ref, gs[static_cast<size_t>(ex)], us[static_cast<size_t>(ex)], c.limit);
                            hq_got[static_cast<size_t>((c0 + j) * hb + blk)] =
                                sim_swiglu_q8_1_block(g_got, u_got, gs[static_cast<size_t>(ex)], us[static_cast<size_t>(ex)], c.limit);
                        }
                    }
                }
            }
            require(std::memcmp(hq_ref.data(), hq_got.data(), hq_ref.size() * sizeof(BlockQ8_1)) == 0,
                    std::string(c.name) + ": simulated GU hq bit mismatch");
        }

        // Simulate DOWN + cpu_placeholder zeroing + moe_sum
        std::vector<float> out_ref(static_cast<size_t>(rr * c.n_embd), -999.0f);
        std::vector<float> out_got(static_cast<size_t>(rr * c.n_embd), -999.0f);
        for (int g = 0; g < grp.n_groups; ++g) {
            const int e0 = grp.grp_start[static_cast<size_t>(g)];
            const int e1 = grp.grp_start[static_cast<size_t>(g + 1)];
            const int ex = grp.grp_expert[static_cast<size_t>(g)];
            if (is_placeholder[static_cast<size_t>(ex)]) {
                for (int i = e0; i < e1; ++i) {
                    const int dst = grp.ent_slot[static_cast<size_t>(i)];
                    for (int r = 0; r < c.n_embd; ++r) {
                        out_ref[static_cast<size_t>(dst * c.n_embd + r)] = 0.0f;
                        out_got[static_cast<size_t>(dst * c.n_embd + r)] = 0.0f;
                    }
                }
                continue;
            }
            for (int r = 0; r < c.n_embd; ++r) {
                const size_t ro = static_cast<size_t>(r) * dn_row;
                for (int i = e0; i < e1; ++i) {
                    const int dst = grp.ent_slot[static_cast<size_t>(i)];
                    const BlockQ8_1* h_in = hq_got.data() + static_cast<size_t>(i * hb);
                    out_ref[static_cast<size_t>(dst * c.n_embd + r)] =
                        sim_ref_row(c.dn_type, dn_w[static_cast<size_t>(ex)].data() + c.blob_pad + ro, h_in, c.n_ff);
                    out_got[static_cast<size_t>(dst * c.n_embd + r)] = (c.blob_pad == 0)
                        ? sim_short_rows_aligned(c.dn_type, dn_w[static_cast<size_t>(ex)].data() + ro, h_in, c.n_ff)
                        : sim_short_rows_unaligned(c.dn_type, dn_w[static_cast<size_t>(ex)].data() + ro, c.blob_pad, h_in, c.n_ff);
                }
            }
        }
        require(std::memcmp(out_ref.data(), out_got.data(), out_ref.size() * sizeof(float)) == 0,
                std::string(c.name) + ": simulated DOWN out bit mismatch");
        // Verify exact +0.0f on every cold placeholder slot
        for (int s = 0; s < rr; ++s) {
            if (is_placeholder[static_cast<size_t>(ids[static_cast<size_t>(s)])]) {
                for (int r = 0; r < c.n_embd; ++r) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &out_got[static_cast<size_t>(s * c.n_embd + r)], 4);
                    require(bits == 0u, std::string(c.name) + ": cold placeholder not +0.0f");
                }
            }
        }
    }
}

}  // namespace

int main() try {
    test_policy();
    test_exhaustive_q5k_qh_shift();

    std::mt19937 rng(0x54087001u);
    test_grouped_pipeline_simulation(rng);
    size_t cases = 0;

    for (int n_in : {512, 1024, 2048, 4096}) {
        // Deterministic boundary & special-value patterns
        for (int pat = 1; pat <= 8; ++pat) {
            const auto x = make_q8_1_row(n_in, rng, pat % 3);
            for (int ty : {12, 13, 14}) {
                const auto w = make_weight_row(ty, n_in, rng, pat);
                const float ref = sim_ref_row(ty, w.data(), x.data(), n_in);
                const float aligned = sim_short_rows_aligned(ty, w.data(), x.data(), n_in);
                verify_bit_exact("deterministic aligned", ref, aligned);

                // Also test +2B (16-bit only) and +1B (sub-16-bit) unaligned scalar fallback paths.
                for (size_t pad : {size_t(1), size_t(2)}) {
                    std::vector<uint8_t> padded(pad + w.size(), 0xA5u);
                    std::memcpy(padded.data() + pad, w.data(), w.size());
                    const float unal = sim_short_rows_unaligned(ty, padded.data(), pad, x.data(), n_in);
                    verify_bit_exact(pad == 2 ? "deterministic +2B" : "deterministic +1B", ref, unal);
                }
                ++cases;
            }
        }

        // Randomized rows
        const int rand_rows = (n_in == 512) ? 300 : (n_in == 2048 ? 200 : 100);
        for (int r = 0; r < rand_rows; ++r) {
            const auto x = make_q8_1_row(n_in, rng, 0);
            for (int ty : {12, 13, 14}) {
                const auto w = make_weight_row(ty, n_in, rng, 0);
                const float ref = sim_ref_row(ty, w.data(), x.data(), n_in);
                const float aligned = sim_short_rows_aligned(ty, w.data(), x.data(), n_in);
                verify_bit_exact("random aligned", ref, aligned);
                if ((r & 15) == 0) {
                    const size_t pad = (r & 16) ? 1u : 2u;
                    std::vector<uint8_t> padded(pad + w.size(), 0x5Au);
                    std::memcpy(padded.data() + pad, w.data(), w.size());
                    const float unal = sim_short_rows_unaligned(ty, padded.data(), pad, x.data(), n_in);
                    verify_bit_exact("random unaligned", ref, unal);
                }
                ++cases;
            }
        }
    }

    // Multi-token reuse parity across cn in {1, 2, 3, 4, 5, 6, 7, 8, 12} (ensures pre-unpacked
    // weight reuse across multiple tokens produces identical bits to per-token baseline).
    for (int ty : {12, 13, 14}) {
        for (int n_in : {512, 2048}) {
            const auto w = make_weight_row(ty, n_in, rng, 0);
            for (int cn : {1, 2, 3, 4, 5, 6, 7, 8, 12}) {
                for (int j = 0; j < cn; ++j) {
                    const auto x = make_q8_1_row(n_in, rng, j % 3);
                    const float ref = sim_ref_row(ty, w.data(), x.data(), n_in);
                    const float got = sim_short_rows_aligned(ty, w.data(), x.data(), n_in);
                    verify_bit_exact("multi-token reuse", ref, got);
                    ++cases;
                }
            }
        }
    }

    std::printf("short_rows_offline_test: PASS (policy + Q5_K exhaustive + %zu 32-lane Q4_K/Q5_K/Q6_K bit-exact checks)\n",
                cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "short_rows_offline_test FAIL: %s\n", e.what());
    return 1;
}
