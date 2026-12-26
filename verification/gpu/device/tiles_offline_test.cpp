// Offline host verification for MoE-Turbo Q4_K / Q5_K / Q6_K tile policy and
// bit-exact 32-lane warp-cooperative loader + dot-product parity (runs without GPU).
#include "inference/experts/compute/tiles/layout.hpp"
#include "inference/experts/compute/tiles/policy.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace q4t = moe_turbo::tiles;
namespace q4l = moe_turbo::tiles::layout;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// IEEE-754 binary16 -> binary32 exact conversion (matches CUDA __half2float for all finite/zero/subnormal bits).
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
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

// Exact bit-level DP4A (signed 8-bit x 4 + int32 acc).
int32_t sim_dp4a(int32_t a, int32_t b, int32_t c) noexcept {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * i)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * i)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
}

// Exact CUDA __vsubss4 (4x saturating signed byte subtraction).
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

int32_t read_u16_as_i32_b2(const uint8_t* base, int i32) noexcept {
    uint16_t lo = 0, hi = 0;
    std::memcpy(&lo, base + 4 * i32, 2);
    std::memcpy(&hi, base + 4 * i32 + 2, 2);
    return static_cast<int32_t>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

uint32_t read_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

struct U2 {
    uint32_t x;
    uint32_t y;
};

U2 read_u64_pair(const uint8_t* p) noexcept {
    return U2{read_u32(p), read_u32(p + 4)};
}

struct BlockQ8_1 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

// Exact 32-lane warp shuffle primitives.
template <typename T>
T shfl_sync(const std::array<T, 32>& vals, int lane, int src_in_group, int width = 32) noexcept {
    const int base = lane & ~(width - 1);
    const int idx = base + (src_in_group & (width - 1));
    return vals[static_cast<size_t>(idx)];
}

template <typename T>
T shfl_xor_sync(const std::array<T, 32>& vals, int lane, int mask) noexcept {
    return vals[static_cast<size_t>(lane ^ mask)];
}

template <typename T>
T shfl_down_sync(const std::array<T, 32>& vals, int lane, int delta) noexcept {
    const int idx = (lane + delta < 32) ? (lane + delta) : lane;
    return vals[static_cast<size_t>(idx)];
}

float warp_sum_sim(std::array<float, 32> v) noexcept {
    for (int o = 16; o > 0; o >>= 1) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) next[static_cast<size_t>(l)] = v[static_cast<size_t>(l)] + v[static_cast<size_t>(l ^ o)];
        v = next;
    }
    return v[0];
}

// Baseline moe_grouped.cu k_scale_min reference.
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
    require(!q4t::parse_enabled(nullptr), "nullptr must disable");
    require(!q4t::parse_enabled(""), "empty must disable");
    require(!q4t::parse_enabled("0"), "0 must disable");
    require(q4t::parse_enabled("1"), "1 must enable");
    require(!q4t::parse_enabled("2"), "2 must disable");
    require(!q4t::parse_enabled("10"), "10 must disable");
    require(!q4t::parse_enabled("01"), "01 must disable");
    require(!q4t::parse_enabled("true"), "true must disable");
    require(!q4t::parse_enabled(" 1"), "leading space must disable");
    require(!q4t::parse_enabled("1 "), "trailing space must disable");

    const char* env_raw = std::getenv("MOE_TURBO_Q4_TILES");
    const bool env_expected = q4t::parse_enabled(env_raw);
    require(q4t::enabled() == env_expected, "enabled() must match MOE_TURBO_Q4_TILES");
    require(q4t::active() == env_expected, "active() must match MOE_TURBO_Q4_TILES when override=-1");

    q4t::set_override(1);
    require(q4t::override_mode() == 1 && q4t::active(), "override=1 must activate");
    q4t::set_override(0);
    require(q4t::override_mode() == 0 && !q4t::active(), "override=0 must deactivate");
    q4t::set_override(-1);
    require(q4t::override_mode() == -1, "override=-1 must restore env");

    // Formats
    for (int t = 0; t <= 42; ++t) {
        const bool expected = (t == 12 || t == 13 || t == 14);
        require(q4t::format_supported(t) == expected, "format_supported mismatch");
    }

    // Architectures
    require(!q4t::arch_eligible(6), "sm60 must decline");
    require(!q4t::arch_eligible(7), "sm75 must decline");
    require(q4t::arch_eligible(8), "sm80/86/89 must accept");
    require(q4t::arch_eligible(9), "sm90 must accept");
    require(q4t::arch_eligible(12), "sm120 must accept");

    // chunk_nt selection (including use_grp=true at n_tok=1 force_group case and 4096 SMEM cap)
    require(q4t::select_chunk_nt(false, 1, 2048) == 1, "ungrouped n=1 -> 1");
    require(q4t::select_chunk_nt(false, 8, 2048) == 1, "ungrouped n=8 -> 1");
    require(q4t::select_chunk_nt(true, 1, 2048) == 4, "force_group n=1 -> 4");
    require(q4t::select_chunk_nt(true, 4, 2048) == 4, "grouped n=4 -> 4");
    require(q4t::select_chunk_nt(true, 5, 2048) == 8, "grouped n=5 k=2048 -> 8");
    require(q4t::select_chunk_nt(true, 8, 2048) == 8, "grouped n=8 k=2048 -> 8");
    require(q4t::select_chunk_nt(true, 8, 512) == 8, "grouped n=8 k=512 -> 8");
    require(q4t::select_chunk_nt(true, 8, 4096) == 4, "grouped n=8 k=4096 -> 4 (SMEM target)");

    // Production Qwen4-35B-A3B UD-Q4_K_XL & Q4_K_Pure eligibility
    const uintptr_t aligned_ptr = 0x100000u;
    for (int t : {12, 13, 14}) {
        for (int n : {1, 2, 4, 5, 8, 16, 64}) {
            const bool grp = n > 1;
            const size_t gu_off = 512u * 8u * (t == 12 ? 144u : (t == 13 ? 176u : 210u));
            const size_t dn_off = 2u * gu_off;
            require(q4t::gu_eligible(true, true, t, 2048, 512, n, 8, gu_off, aligned_ptr, grp),
                    "production GU must be eligible");
            require(q4t::down_eligible(true, true, t, 2048, 512, n, 8, dn_off, aligned_ptr, grp),
                    "production DN must be eligible");
        }
    }

    // Negative / fallback cases
    require(!q4t::gu_eligible(false, true, 12, 2048, 512, 4, 8, 589824, aligned_ptr, true), "inactive GU");
    require(!q4t::gu_eligible(true, false, 12, 2048, 512, 4, 8, 589824, aligned_ptr, true), "low-arch GU");
    require(!q4t::down_eligible(true, false, 14, 2048, 512, 4, 8, 1179648, aligned_ptr, true), "low-arch DN");
    require(!q4t::gu_eligible(true, true, 8, 2048, 512, 4, 8, 589824, aligned_ptr, true), "Q8_0 GU unsupported");
    require(!q4t::down_eligible(true, true, 11, 2048, 512, 4, 8, 589824, aligned_ptr, true), "Q3_K DN unsupported");
    require(!q4t::gu_eligible(true, true, 12, 256, 512, 4, 8, 589824, aligned_ptr, true), "odd nb=1 GU");
    require(!q4t::gu_eligible(true, true, 12, 768, 512, 4, 8, 589824, aligned_ptr, true), "odd nb=3 GU");
    require(!q4t::down_eligible(true, true, 12, 2048, 256, 4, 8, 589824, aligned_ptr, true), "odd nb=1 DN");
    require(!q4t::down_eligible(true, true, 14, 2048, 768, 4, 8, 589824, aligned_ptr, true), "odd nb=3 DN");
    require(!q4t::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824 + 4, aligned_ptr, true), "Q4_K up_off misaligned");
    require(!q4t::down_eligible(true, true, 13, 2048, 512, 4, 8, 1179648 + 4, aligned_ptr, true), "Q5_K down_off misaligned");
    require(!q4t::down_eligible(true, true, 14, 2048, 512, 4, 8, 1179648 + 2, aligned_ptr, true), "Q6_K down_off misaligned");
    require(q4t::down_eligible(true, true, 14, 2048, 512, 4, 8, 1179648 + 4, aligned_ptr, true), "Q6_K 4B down_off valid");
    require(!q4t::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824, aligned_ptr + 8, true), "xq 8B misaligned");
    require(!q4t::down_eligible(true, true, 12, 2048, 512, 4, 8, 589824, aligned_ptr + 4, true), "hq 4B misaligned");
    require(!q4t::gu_eligible(true, true, 12, 2048, 512, 4, 8, 589824, 0, true), "null xq");
    require(!q4t::down_eligible(true, true, 12, 2048, 512, 4, 8, 589824, 0, true), "null hq");
    require(q4t::down_eligible(true, true, 14, 96, 512, 4, 8, 1179648, aligned_ptr, true), "tail n_embd=96 DN valid");
    require(!q4t::down_eligible(true, true, 14, 48, 512, 4, 8, 1179648, aligned_ptr, true), "non-32 n_embd=48 DN invalid");
    require(!q4t::gu_eligible(true, true, 12, 2048, 512, 10000, 8, 589824, aligned_ptr, false), "rr > 65535");

    // Telemetry counters
    q4t::reset_stats();
    q4t::gu_launches.fetch_add(3);
    q4t::down_launches.fetch_add(2);
    q4t::fallback_gu_launches.fetch_add(1);
    const q4t::Stats st = q4t::snapshot_stats();
    require(st.gu_launches == 3 && st.down_launches == 2 &&
            st.fallback_gu_launches == 1 && st.fallback_down_launches == 0,
            "stats mismatch");
    q4t::reset_stats();
    const q4t::Stats z = q4t::snapshot_stats();
    require(z.gu_launches == 0 && z.down_launches == 0 &&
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
            const uint16_t s0 = special_scales[rng() % (sizeof(special_scales) / sizeof(special_scales[0]))];
            const uint16_t s1 = special_scales[rng() % (sizeof(special_scales) / sizeof(special_scales[0]))];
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

void verify_q4k_row(const std::vector<uint8_t>& w, const std::vector<BlockQ8_1>& x, int n_in) {
    const int nb = n_in / 256;
    const int steps = nb / 2;
    std::array<float, 32> s_ref{};
    std::array<float, 32> s_tile{};

    for (int step = 0; step < steps; ++step) {
        std::array<uint32_t, 32> h_lanes{};
        std::array<U2, 32> qp_lanes{};
        std::array<uint32_t, 32> send_lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int kbx = (step << 1) + (lane >> 4);
            const int t16 = lane & 15;
            const int g4 = t16 >> 2;
            const int l4 = t16 & 3;
            const uint8_t* bp = w.data() + static_cast<size_t>(kbx) * 144u;
            h_lanes[static_cast<size_t>(lane)] = read_u32(bp + 4 * l4);
            qp_lanes[static_cast<size_t>(lane)] = read_u64_pair(bp + 16 + 8 * q4l::q45k_qs_vec2_index(g4, l4));
            send_lanes[static_cast<size_t>(lane)] =
                (l4 & 1) ? qp_lanes[static_cast<size_t>(lane)].x : qp_lanes[static_cast<size_t>(lane)].y;
        }

        for (int lane = 0; lane < 32; ++lane) {
            const int kbx = (step << 1) + (lane >> 4);
            const int t16 = lane & 15;
            const int iqs = 2 * t16;
            const int g4 = t16 >> 2;
            const int l4 = t16 & 3;
            const int bq8_offset = 2 * g4;

            // Reference Split<12>::load
            const uint8_t* bp = w.data() + static_cast<size_t>(kbx) * 144u;
            const uint8_t* q4 = bp + 16 + 16 * bq8_offset + 4 * l4;
            const int32_t ref_v0 = read_u16_as_i32_b2(q4, 0);
            const int32_t ref_v1 = read_u16_as_i32_b2(q4, 4);
            uint16_t ref_aux[2];
            ref_k_scale_min(bp + 4, bq8_offset, ref_aux);
            const uint32_t ref_dm = read_u32(bp);

            // Tiled TileCodec<12>::unpack_row
            const uint32_t dm_u32 = shfl_sync(h_lanes, lane, 0, 4);
            const uint32_t h1 = shfl_sync(h_lanes, lane, 1, 4);
            const uint32_t h2 = shfl_sync(h_lanes, lane, 2, 4);
            const uint32_t h3 = shfl_sync(h_lanes, lane, 3, 4);
            const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
            const uint32_t recv = shfl_xor_sync(send_lanes, lane, 1);
            const int32_t tile_v0 = static_cast<int32_t>((l4 & 1) ? recv : qp_lanes[static_cast<size_t>(lane)].x);
            const int32_t tile_v1 = static_cast<int32_t>((l4 & 1) ? qp_lanes[static_cast<size_t>(lane)].y : recv);

            require(tile_v0 == ref_v0 && tile_v1 == ref_v1, "Q4_K v mismatch");
            require(sm.aux0 == ref_aux[0] && sm.aux1 == ref_aux[1], "Q4_K aux mismatch");
            require(dm_u32 == ref_dm, "Q4_K dm mismatch");

            // Dot product parity
            const BlockQ8_1* xk = x.data() + static_cast<size_t>(kbx) * 8u;
            int32_t u[4];
            float d8[2];
            for (int i = 0; i < 2; ++i) {
                const BlockQ8_1& bq8i = xk[bq8_offset + i];
                d8[i] = fp16_to_fp32(bq8i.d);
                const uint8_t* q8 = reinterpret_cast<const uint8_t*>(bq8i.qs) + 4 * ((iqs / 2) % 4);
                u[2 * i + 0] = static_cast<int32_t>(read_u32(q8));
                u[2 * i + 1] = static_cast<int32_t>(read_u32(q8 + 16));
            }
            const uint8_t sc[2] = {static_cast<uint8_t>(ref_aux[0] & 0xFFu), static_cast<uint8_t>(ref_aux[0] >> 8)};
            const uint8_t m[2] = {static_cast<uint8_t>(ref_aux[1] & 0xFFu), static_cast<uint8_t>(ref_aux[1] >> 8)};

            auto eval_q4 = [&](int32_t v0, int32_t v1, uint32_t dm_bits) {
                float sumf_d = 0.0f, sumf_m = 0.0f;
                for (int i = 0; i < 2; ++i) {
                    const int32_t v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
                    const int32_t v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
                    const int32_t dot1 = sim_dp4a(v1i, u[2 * i + 1], sim_dp4a(v0i, u[2 * i + 0], 0));
                    const int32_t dot2 = sim_dp4a(0x01010101, u[2 * i + 1], sim_dp4a(0x01010101, u[2 * i + 0], 0));
                    sumf_d += d8[i] * static_cast<float>(dot1 * sc[i]);
                    sumf_m += d8[i] * static_cast<float>(dot2 * m[i]);
                }
                const float d = fp16_to_fp32(static_cast<uint16_t>(dm_bits & 0xFFFFu));
                const float dmin = fp16_to_fp32(static_cast<uint16_t>(dm_bits >> 16));
                return d * sumf_d - dmin * sumf_m;
            };
            s_ref[static_cast<size_t>(lane)] += eval_q4(ref_v0, ref_v1, ref_dm);
            s_tile[static_cast<size_t>(lane)] += eval_q4(tile_v0, tile_v1, dm_u32);
        }
    }

    const float r = warp_sum_sim(s_ref);
    const float t = warp_sum_sim(s_tile);
    require(std::memcmp(&r, &t, sizeof(float)) == 0, "Q4_K warp_sum bit mismatch");
}

void verify_q5k_row(const std::vector<uint8_t>& w, const std::vector<BlockQ8_1>& x, int n_in) {
    const int nb = n_in / 256;
    const int steps = nb / 2;
    std::array<float, 32> s_ref{};
    std::array<float, 32> s_tile{};

    for (int step = 0; step < steps; ++step) {
        std::array<uint32_t, 32> h_lanes{};
        std::array<U2, 32> qp_lanes{};
        std::array<U2, 32> qhp_lanes{};
        std::array<uint32_t, 32> send_lanes{};
        std::array<uint32_t, 32> hsend_lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int kbx = (step << 1) + (lane >> 4);
            const int t16 = lane & 15;
            const int g4 = t16 >> 2;
            const int l4 = t16 & 3;
            const uint8_t* bp = w.data() + static_cast<size_t>(kbx) * 176u;
            h_lanes[static_cast<size_t>(lane)] = read_u32(bp + 4 * l4);
            qhp_lanes[static_cast<size_t>(lane)] = read_u64_pair(bp + 16 + 8 * q4l::q5k_qh_vec2_index(l4));
            qp_lanes[static_cast<size_t>(lane)] = read_u64_pair(bp + 48 + 8 * q4l::q45k_qs_vec2_index(g4, l4));
            send_lanes[static_cast<size_t>(lane)] =
                (l4 & 1) ? qp_lanes[static_cast<size_t>(lane)].x : qp_lanes[static_cast<size_t>(lane)].y;
            hsend_lanes[static_cast<size_t>(lane)] =
                (l4 & 1) ? qhp_lanes[static_cast<size_t>(lane)].x : qhp_lanes[static_cast<size_t>(lane)].y;
        }

        for (int lane = 0; lane < 32; ++lane) {
            const int kbx = (step << 1) + (lane >> 4);
            const int t16 = lane & 15;
            const int g4 = t16 >> 2;
            const int l4 = t16 & 3;
            const int bq8_offset = 2 * g4;

            // Reference Split<13>::load
            const uint8_t* bp = w.data() + static_cast<size_t>(kbx) * 176u;
            const uint8_t* ql = bp + 48 + 16 * bq8_offset + 4 * l4;
            const uint8_t* qh = bp + 16 + 4 * l4;
            const int32_t ref_vl0 = read_u16_as_i32_b2(ql, 0);
            const int32_t ref_vl1 = read_u16_as_i32_b2(ql, 4);
            const int32_t ref_vh0 = read_u16_as_i32_b2(qh, 0) >> bq8_offset;
            const int32_t ref_vh1 = read_u16_as_i32_b2(qh, 4) >> bq8_offset;
            uint16_t ref_aux[2];
            ref_k_scale_min(bp + 4, bq8_offset, ref_aux);
            const uint32_t ref_dm = read_u32(bp);

            // Tiled TileCodec<13>::unpack_row
            const uint32_t dm_u32 = shfl_sync(h_lanes, lane, 0, 4);
            const uint32_t h1 = shfl_sync(h_lanes, lane, 1, 4);
            const uint32_t h2 = shfl_sync(h_lanes, lane, 2, 4);
            const uint32_t h3 = shfl_sync(h_lanes, lane, 3, 4);
            const q4l::ScaleMinPair sm = q4l::k_scale_min_from_words(h1, h2, h3, g4);
            const uint32_t recv = shfl_xor_sync(send_lanes, lane, 1);
            const uint32_t hrecv = shfl_xor_sync(hsend_lanes, lane, 1);
            const int32_t tile_vl0 = static_cast<int32_t>((l4 & 1) ? recv : qp_lanes[static_cast<size_t>(lane)].x);
            const int32_t tile_vl1 = static_cast<int32_t>((l4 & 1) ? qp_lanes[static_cast<size_t>(lane)].y : recv);
            const int32_t tile_vh0 = static_cast<int32_t>((l4 & 1) ? hrecv : qhp_lanes[static_cast<size_t>(lane)].x) >> bq8_offset;
            const int32_t tile_vh1 = static_cast<int32_t>((l4 & 1) ? qhp_lanes[static_cast<size_t>(lane)].y : hrecv) >> bq8_offset;

            require(tile_vl0 == ref_vl0 && tile_vl1 == ref_vl1, "Q5_K vl mismatch");
            require(tile_vh0 == ref_vh0 && tile_vh1 == ref_vh1, "Q5_K vh mismatch");
            require(sm.aux0 == ref_aux[0] && sm.aux1 == ref_aux[1], "Q5_K aux mismatch");
            require(dm_u32 == ref_dm, "Q5_K dm mismatch");

            const BlockQ8_1* xk = x.data() + static_cast<size_t>(kbx) * 8u;
            int32_t u[4];
            float d8[2];
            for (int i = 0; i < 2; ++i) {
                const BlockQ8_1& bq8i = xk[bq8_offset + i];
                d8[i] = fp16_to_fp32(bq8i.d);
                const uint8_t* q8 = reinterpret_cast<const uint8_t*>(bq8i.qs) + 4 * l4;
                u[2 * i + 0] = static_cast<int32_t>(read_u32(q8));
                u[2 * i + 1] = static_cast<int32_t>(read_u32(q8 + 16));
            }
            const uint8_t sc[2] = {static_cast<uint8_t>(ref_aux[0] & 0xFFu), static_cast<uint8_t>(ref_aux[0] >> 8)};
            const uint8_t m[2] = {static_cast<uint8_t>(ref_aux[1] & 0xFFu), static_cast<uint8_t>(ref_aux[1] >> 8)};

            auto eval_q5 = [&](int32_t vl0, int32_t vl1, int32_t vh0, int32_t vh1, uint32_t dm_bits) {
                float sumf_d = 0.0f, sumf_m = 0.0f;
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
                const float d = fp16_to_fp32(static_cast<uint16_t>(dm_bits & 0xFFFFu));
                const float dmin = fp16_to_fp32(static_cast<uint16_t>(dm_bits >> 16));
                return d * sumf_d - dmin * sumf_m;
            };
            s_ref[static_cast<size_t>(lane)] += eval_q5(ref_vl0, ref_vl1, ref_vh0, ref_vh1, ref_dm);
            s_tile[static_cast<size_t>(lane)] += eval_q5(tile_vl0, tile_vl1, tile_vh0, tile_vh1, dm_u32);
        }
    }

    const float r = warp_sum_sim(s_ref);
    const float t = warp_sum_sim(s_tile);
    require(std::memcmp(&r, &t, sizeof(float)) == 0, "Q5_K warp_sum bit mismatch");
}

void verify_q6k_row(const std::vector<uint8_t>& w, const std::vector<BlockQ8_1>& x, int n_in) {
    const int nb = n_in / 256;
    const int steps = nb / 2;
    std::array<float, 32> s_ref{};
    std::array<float, 32> s_tile{};

    for (int step = 0; step < steps; ++step) {
        const uint8_t* pair_base = w.data() + static_cast<size_t>(step) * 420u;
        std::array<uint32_t, 32> w0{}, w1{}, w2{}, w3{};
        for (int lane = 0; lane < 32; ++lane) {
            w0[static_cast<size_t>(lane)] = read_u32(pair_base + 4 * lane);
            w1[static_cast<size_t>(lane)] = read_u32(pair_base + 4 * (32 + lane));
            w2[static_cast<size_t>(lane)] = read_u32(pair_base + 4 * (64 + lane));
            w3[static_cast<size_t>(lane)] = (lane < 9) ? read_u32(pair_base + 4 * (96 + lane)) : 0u;
        }

        // Precompute ql1_lo across lanes for shfl_down_sync
        std::array<uint32_t, 32> ql1_lo_arr{};
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t a = shfl_sync(w1, lane, q4l::q6k_b1_ql_w1_lane(lane));
            const uint32_t b = shfl_sync(w2, lane, q4l::q6k_b1_ql_w2_lane(lane));
            ql1_lo_arr[static_cast<size_t>(lane)] = (lane < 12) ? a : b;
        }

        auto check_block = [&](int sub_b) {
            const int kbx = step * 2 + sub_b;
            const uint8_t* bp = w.data() + static_cast<size_t>(kbx) * 210u;
            for (int lane = 0; lane < 32; ++lane) {
                // Reference Split<14>::load
                const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
                const int vh_shift = 2 * ((lane % 16) / 8);
                const int32_t ref_vl = read_u16_as_i32_b2(bp + 0, lane);
                const int32_t ref_vh = read_u16_as_i32_b2(bp + 128, 8 * (lane / 16) + (lane % 8)) >> vh_shift;
                const int ref_sc0 = static_cast<int>(static_cast<int8_t>(bp[192 + scale_offset + 0]));
                const int ref_sc1 = static_cast<int>(static_cast<int8_t>(bp[192 + scale_offset + 4]));
                uint16_t ref_d_bits = 0;
                std::memcpy(&ref_d_bits, bp + 208, 2);

                // Tiled TileCodec<14>::unpack_b0 / unpack_b1
                int32_t tile_vl = 0, tile_vh = 0;
                int tile_sc0 = 0, tile_sc1 = 0;
                uint16_t tile_d_bits = 0;
                const int qh_idx = q4l::q6k_qh_word_index(lane);
                const int t_vh_shift = q4l::q6k_vh_shift(lane);
                const int byte_pos = q4l::q6k_scale_byte_pos(lane);

                if (sub_b == 0) {
                    tile_vl = static_cast<int32_t>(w0[static_cast<size_t>(lane)]);
                    tile_vh = static_cast<int32_t>(shfl_sync(w1, lane, qh_idx)) >> t_vh_shift;
                    const int sc_base = 16 + 2 * (lane >> 4);
                    tile_sc0 = q4l::q6k_extract_s8(shfl_sync(w1, lane, sc_base), byte_pos);
                    tile_sc1 = q4l::q6k_extract_s8(shfl_sync(w1, lane, sc_base + 1), byte_pos);
                    tile_d_bits = static_cast<uint16_t>(shfl_sync(w1, lane, 20) & 0xFFFFu);
                } else {
                    const uint32_t ql1_lo = ql1_lo_arr[static_cast<size_t>(lane)];
                    const uint32_t ql1_w84 = shfl_sync(w2, lane, 20);
                    const uint32_t ql1_down = shfl_down_sync(ql1_lo_arr, lane, 1);
                    const uint32_t ql1_hi = (lane == 31) ? ql1_w84 : ql1_down;
                    tile_vl = static_cast<int32_t>(q4l::shift_right_16(ql1_lo, ql1_hi));

                    const uint32_t qh_w2_lo = shfl_sync(w2, lane, q4l::q6k_b1_qh_w2_lo_lane(qh_idx));
                    const uint32_t qh_w3_lo = shfl_sync(w3, lane, q4l::q6k_b1_qh_w3_lo_lane(qh_idx));
                    const uint32_t qh_lo = (qh_idx < 12) ? qh_w2_lo : qh_w3_lo;
                    const uint32_t qh_w2_hi = shfl_sync(w2, lane, q4l::q6k_b1_qh_w2_hi_lane(qh_idx));
                    const uint32_t qh_w3_hi = shfl_sync(w3, lane, q4l::q6k_b1_qh_w3_hi_lane(qh_idx));
                    const uint32_t qh_hi = (qh_idx < 11) ? qh_w2_hi : qh_w3_hi;
                    tile_vh = static_cast<int32_t>(q4l::shift_right_16(qh_lo, qh_hi)) >> t_vh_shift;

                    const int s_base = 4 + 2 * (lane >> 4);
                    const uint32_t s_a = shfl_sync(w3, lane, s_base);
                    const uint32_t s_b = shfl_sync(w3, lane, s_base + 1);
                    const uint32_t s_c = shfl_sync(w3, lane, s_base + 2);
                    tile_sc0 = q4l::q6k_extract_s8(q4l::shift_right_16(s_a, s_b), byte_pos);
                    tile_sc1 = q4l::q6k_extract_s8(q4l::shift_right_16(s_b, s_c), byte_pos);
                    tile_d_bits = static_cast<uint16_t>(shfl_sync(w3, lane, 8) >> 16);
                }

                require(tile_vl == ref_vl, "Q6_K vl mismatch");
                require(tile_vh == ref_vh, "Q6_K vh mismatch");
                require(tile_sc0 == ref_sc0 && tile_sc1 == ref_sc1, "Q6_K scale mismatch");
                require(tile_d_bits == ref_d_bits, "Q6_K d mismatch");

                auto eval_q6 = [&](int32_t vl, int32_t vh, int sc0, int sc1, uint16_t d_bits) {
                    const int sc[2] = {sc0, sc1};
                    const int bq8_offset = q4l::q6k_bq8_offset(lane);
                    const BlockQ8_1* xk = x.data() + static_cast<size_t>(kbx) * 8u;
                    float sumf = 0.0f;
                    for (int i = 0; i < 2; ++i) {
                        const int32_t vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                        const int32_t vih = static_cast<int32_t>((static_cast<uint32_t>(vh >> (4 * i)) << 4) & 0x30303030u);
                        const int32_t vi = sim_vsubss4(vil | vih, 0x20202020);
                        const BlockQ8_1& bq8i = xk[bq8_offset + 2 * i];
                        const int32_t u = static_cast<int32_t>(
                            read_u32(reinterpret_cast<const uint8_t*>(bq8i.qs) + 4 * (lane & 7)));
                        const float d8 = fp16_to_fp32(bq8i.d);
                        sumf += d8 * static_cast<float>(sim_dp4a(vi, u, 0) * sc[i]);
                    }
                    return fp16_to_fp32(d_bits) * sumf;
                };
                s_ref[static_cast<size_t>(lane)] += eval_q6(ref_vl, ref_vh, ref_sc0, ref_sc1, ref_d_bits);
                s_tile[static_cast<size_t>(lane)] += eval_q6(tile_vl, tile_vh, tile_sc0, tile_sc1, tile_d_bits);
            }
        };

        check_block(0);
        check_block(1);
    }

    const float r = warp_sum_sim(s_ref);
    const float t = warp_sum_sim(s_tile);
    require(std::memcmp(&r, &t, sizeof(float)) == 0, "Q6_K warp_sum bit mismatch");
}

}  // namespace

int main() try {
    test_policy();

    std::mt19937 rng(0x711E5u);
    size_t cases = 0;
    for (int n_in : {512, 1024, 2048, 4096}) {
        // Extreme deterministic patterns
        for (int pat = 1; pat <= 8; ++pat) {
            const auto x = make_q8_1_row(n_in, rng, pat % 3);
            verify_q4k_row(make_weight_row(12, n_in, rng, pat), x, n_in);
            verify_q5k_row(make_weight_row(13, n_in, rng, pat), x, n_in);
            verify_q6k_row(make_weight_row(14, n_in, rng, pat), x, n_in);
            cases += 3;
        }
        // Randomized rows
        const int rand_rows = (n_in == 512) ? 300 : (n_in == 2048 ? 200 : 100);
        for (int r = 0; r < rand_rows; ++r) {
            const auto x = make_q8_1_row(n_in, rng, 0);
            verify_q4k_row(make_weight_row(12, n_in, rng, 0), x, n_in);
            verify_q5k_row(make_weight_row(13, n_in, rng, 0), x, n_in);
            verify_q6k_row(make_weight_row(14, n_in, rng, 0), x, n_in);
            cases += 3;
        }
    }

    std::printf("tiles_offline_test: PASS (policy + %zu 32-lane Q4_K/Q5_K/Q6_K bit-exact row checks)\n", cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tiles_offline_test FAIL: %s\n", e.what());
    return 1;
}
