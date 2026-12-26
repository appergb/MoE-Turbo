#pragma once

// Portable host C++17/20 bit-exact 0-ULP reference model for gr_bell_bridge offline verification.
// Reproduces exact IEEE-754 half conversion, Q8_1 quantization (warp_max/warp_sum/q8_1_finite),
// baseline q4_gr_up_q8_fast / poly_q80_mma_wide + q4_gr_gate_mean, baseline gemv_rows_bf16_vec8,
// 8-slice coalesced router reduction, route_kernel<8>, count_picks, single bell compaction,
// and PolyMoeGroups construction.

#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace moe_turbo::experts::gr_bell_bridge::ref {

inline uint32_t f32_to_u32(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float bf16_to_f32(uint16_t h) noexcept {
    return u32_to_f32(static_cast<uint32_t>(h) << 16);
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    const uint32_t u = f32_to_u32(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches CUDA __float2half).
inline uint16_t f32_to_f16_rne(float v) noexcept {
    const uint32_t u = f32_to_u32(v);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 128) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < -14) {
        if (exp < -25) return sign;
        const uint32_t full = mant | 0x00800000u;
        const int shift = -14 - exp + 13;  // 14..24
        const uint32_t res = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t round_up = (rem > half_bit || (rem == half_bit && (res & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (res + round_up));
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t res = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (h_exp + res + round_up));
}

// Exact IEEE-754 binary16 -> binary32 (matches CUDA __half2float).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    if (exp == 0) {
        if (mant == 0) return u32_to_f32(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return u32_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31) {
        if (mant == 0) return u32_to_f32(sign | 0x7f800000u);
        return u32_to_f32(sign | 0x7fc00000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

struct Q80Block {
    uint16_t d = 0;
    int8_t qs[32] = {};
};
static_assert(sizeof(Q80Block) == 34, "Q8_0 block size");

struct Q81Block {
    uint16_t d = 0;
    uint16_t s = 0;
    int8_t qs[32] = {};
};
static_assert(sizeof(Q81Block) == 36, "Q8_1 block size");

inline float q8_1_finite(float v) noexcept {
    constexpr float kHalfMax = 65504.0f;
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
}

inline int8_t q8_1_quant(float xi, float d, float amax) noexcept {
    if (amax == 0.0f) return 0;
    const float q = std::round(xi / d);
    return static_cast<int8_t>(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
}

inline float warp_sum_xor32(std::array<float, 32> v) noexcept {
    for (int off = 16; off > 0; off >>= 1) {
        std::array<float, 32> nxt{};
        for (int lane = 0; lane < 32; ++lane) nxt[lane] = v[lane] + v[lane ^ off];
        v = nxt;
    }
    return v[0];
}

inline float warp_max_xor32(std::array<float, 32> v) noexcept {
    for (int off = 16; off > 0; off >>= 1) {
        std::array<float, 32> nxt{};
        for (int lane = 0; lane < 32; ++lane) nxt[lane] = std::fmax(v[lane], v[lane ^ off]);
        v = nxt;
    }
    return v[0];
}

inline Q81Block quantize_q8_1_block(const float* src32) noexcept {
    std::array<float, 32> a{};
    std::array<float, 32> x{};
    for (int i = 0; i < 32; ++i) {
        x[i] = src32[i];
        a[i] = std::fabs(src32[i]);
    }
    const float amax = warp_max_xor32(a);
    const float sum = warp_sum_xor32(x);
    const float d = q8_1_finite(amax / 127.0f);
    Q81Block out{};
    out.d = f32_to_f16_rne(q8_1_finite(d));
    out.s = f32_to_f16_rne(q8_1_finite(sum));
    for (int i = 0; i < 32; ++i) out.qs[i] = q8_1_quant(src32[i], d, amax);
    return out;
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline int dp4a_ref(const int8_t* a4, const int8_t* b4, int acc) noexcept {
    int s = acc;
    for (int i = 0; i < 4; ++i) s += static_cast<int>(a4[i]) * static_cast<int>(b4[i]);
    return s;
}

// Baseline 1: q4_gr_quant_lo_pdl + q4_gr_up_q8_fast_kernel<MAX_T, QUANT=true>
inline void baseline_gr_up_q8_fast(const Q80Block* w_up,
                                   const float* lo_f32,
                                   const float* gr_xn,
                                   int rows,
                                   std::vector<float>& xn_out,
                                   std::vector<Q81Block>& xq_out) {
    const int nb_q8 = kHcLr / 32;  // 8
    std::vector<Q81Block> lo_xq(static_cast<size_t>(rows) * nb_q8);
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < nb_q8; ++b) {
            lo_xq[static_cast<size_t>(t) * nb_q8 + b] =
                quantize_q8_1_block(lo_f32 + static_cast<size_t>(t) * kHcLr + b * 32);
        }
    }

    xn_out.assign(static_cast<size_t>(rows) * kEmbd, 0.0f);
    xq_out.assign(static_cast<size_t>(rows) * (kEmbd / 32), Q81Block{});

    for (int d = 0; d < kEmbd; ++d) {
        std::vector<float> mix(static_cast<size_t>(rows), 0.0f);
        for (int c = 0; c < kHc; ++c) {
            const Q80Block* wrow = w_up + (static_cast<size_t>(c) * kEmbd + d) * nb_q8;
            for (int t = 0; t < rows; ++t) {
                std::array<float, 32> lane_acc{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int b = lane >> 2;
                    const int iqs = (lane & 3) << 1;
                    const Q80Block& wb = wrow[b];
                    const Q81Block& xb = lo_xq[static_cast<size_t>(t) * nb_q8 + b];
                    int sumi = dp4a_ref(wb.qs + iqs * 4, xb.qs + iqs * 4, 0);
                    sumi = dp4a_ref(wb.qs + (iqs + 1) * 4, xb.qs + (iqs + 1) * 4, sumi);
                    float a = 0.0f;
                    a += f16_to_f32(wb.d) * f16_to_f32(xb.d) * static_cast<float>(sumi);
                    lane_acc[lane] = a;
                }
                const float g = warp_sum_xor32(lane_acc);
                const float xv = gr_xn[(static_cast<size_t>(t) * kHc + c) * kEmbd + d];
                mix[t] = std::fma(xv, sigmoid_f32(g), mix[t]);
            }
        }
        for (int t = 0; t < rows; ++t) {
            xn_out[static_cast<size_t>(t) * kEmbd + d] = mix[t] * (1.0f / static_cast<float>(kHc));
        }
    }
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < kEmbd / 32; ++b) {
            xq_out[static_cast<size_t>(t) * (kEmbd / 32) + b] =
                quantize_q8_1_block(xn_out.data() + static_cast<size_t>(t) * kEmbd + b * 32);
        }
    }
}

// Baseline 2 (rows = 9..16): poly_q80_mma_wide_kernel (wide_reduce_epilogue) + q4_gr_gate_mean_kernel
inline void baseline_gr_up_wide_mma_and_mean(const Q80Block* w_up,
                                             const Q81Block* lo_xq,
                                             const float* gr_xn,
                                             int rows,
                                             std::vector<float>& xn_out,
                                             std::vector<Q81Block>& xq_out) {
    const int nb_q8 = kHcLr / 32;  // 8
    std::vector<float> gate(static_cast<size_t>(rows) * kHcDim, 0.0f);
    for (int r = 0; r < kHcDim; ++r) {
        const Q80Block* wrow = w_up + static_cast<size_t>(r) * nb_q8;
        for (int t = 0; t < rows; ++t) {
            float s_part[32];
            for (int wp = 0; wp < 8; ++wp) {
                const Q80Block& wb = wrow[wp];
                const Q81Block& xb = lo_xq[static_cast<size_t>(t) * nb_q8 + wp];
                const float da = f16_to_f32(wb.d);
                const float dx = f16_to_f32(xb.d);
                for (int grp = 0; grp < 4; ++grp) {
                    const int iqs = grp * 2;
                    int si = dp4a_ref(wb.qs + iqs * 4, xb.qs + iqs * 4, 0);
                    si = dp4a_ref(wb.qs + (iqs + 1) * 4, xb.qs + (iqs + 1) * 4, si);
                    float acc = 0.0f;
                    acc += da * dx * static_cast<float>(si);
                    s_part[4 * wp + grp] = acc;
                }
            }
            // Exact wide_reduce_epilogue (wide_mmvq.cu:114-119)
            float r16[16], r8[8], r4[4];
            for (int L = 0; L < 16; ++L) r16[L] = s_part[L] + s_part[L + 16];
            for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
            for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
            const float r2a = r4[0] + r4[2];
            const float r2b = r4[1] + r4[3];
            gate[static_cast<size_t>(t) * kHcDim + r] = r2a + r2b;
        }
    }

    xn_out.assign(static_cast<size_t>(rows) * kEmbd, 0.0f);
    xq_out.assign(static_cast<size_t>(rows) * (kEmbd / 32), Q81Block{});
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < kEmbd; ++d) {
            float acc = 0.0f;
            for (int c = 0; c < kHc; ++c) {
                const size_t idx = (static_cast<size_t>(t) * kHc + c) * kEmbd + d;
                acc = std::fma(gr_xn[idx], sigmoid_f32(gate[idx]), acc);
            }
            xn_out[static_cast<size_t>(t) * kEmbd + d] = acc * (1.0f / static_cast<float>(kHc));
        }
        for (int b = 0; b < kEmbd / 32; ++b) {
            xq_out[static_cast<size_t>(t) * (kEmbd / 32) + b] =
                quantize_q8_1_block(xn_out.data() + static_cast<size_t>(t) * kEmbd + b * 32);
        }
    }
}

inline float bf16_vec8_dot8(const uint16_t* w8, const float* x8) noexcept {
    const float w0 = bf16_to_f32(w8[0]);
    const float w1 = bf16_to_f32(w8[1]);
    const float w2 = bf16_to_f32(w8[2]);
    const float w3 = bf16_to_f32(w8[3]);
    const float w4 = bf16_to_f32(w8[4]);
    const float w5 = bf16_to_f32(w8[5]);
    const float w6 = bf16_to_f32(w8[6]);
    const float w7 = bf16_to_f32(w8[7]);
    return std::fma(w0, x8[0],
           std::fma(w1, x8[1],
           std::fma(w2, x8[2],
           std::fma(w3, x8[3],
           std::fma(w4, x8[4],
           std::fma(w5, x8[5],
           std::fma(w6, x8[6], w7 * x8[7])))))));
}

// Baseline gemv_rows_bf16_vec8_kernel (256 threads = 8 warps x 32 lanes, n_in = 2048).
inline void baseline_gemv_bf16_vec8(const uint16_t* w, const float* x, int n_out, int rows,
                                    std::vector<float>& y) {
    y.assign(static_cast<size_t>(rows) * n_out, 0.0f);
    for (int o = 0; o < n_out; ++o) {
        const uint16_t* wrow = w + static_cast<size_t>(o) * kEmbd;
        for (int t = 0; t < rows; ++t) {
            const float* xr = x + static_cast<size_t>(t) * kEmbd;
            float part[8];
            for (int warp = 0; warp < 8; ++warp) {
                std::array<float, 32> lane_v{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int col = (warp * 32 + lane) * 8;
                    lane_v[lane] = bf16_vec8_dot8(wrow + col, xr + col);
                }
                part[warp] = warp_sum_xor32(lane_v);
            }
            float s = 0.0f;
            for (int k = 0; k < 8; ++k) s += part[k];
            y[static_cast<size_t>(t) * n_out + o] = s;
        }
    }
}

struct BellState {
    int32_t layer = 0;
    int32_t n = 0;
    int32_t rows = 0;
    uint32_t ring = 0;
    uint32_t abort = 0;
    int32_t e[kMaxBellJobs] = {};
    int32_t row[kMaxBellJobs] = {};
    float w[kMaxBellJobs] = {};
    uint32_t seq[2] = {0, 0};
};

struct GroupsState {
    int32_t n_groups = 0;
    int32_t grp_expert[kMaxGroupSlots] = {};
    uint16_t grp_start[kMaxGroupSlots + 1] = {};
    uint16_t ent_slot[kMaxGroupSlots] = {};
    uint16_t ent_tok[kMaxGroupSlots] = {};
};

// Exact route_kernel<8> (gate==0, norm==true, unbiased).
inline void route_rows_exact(const float* rl, int rows,
                             std::vector<int32_t>& ids, std::vector<float>& wts) {
    ids.assign(static_cast<size_t>(rows) * kUsed, 0);
    wts.assign(static_cast<size_t>(rows) * kUsed, 0.0f);
    for (int t = 0; t < rows; ++t) {
        const float* lg = rl + static_cast<size_t>(t) * kExperts;
        float pv[kExperts];
        float pick[kExperts];
        std::array<float, 32> lane_mx{};
        for (int lane = 0; lane < 32; ++lane) {
            float m = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < 8; ++k) {
                const int e = lane + k * 32;
                pv[e] = lg[e] * 1.0f;
                m = std::fmax(m, pv[e]);
            }
            lane_mx[lane] = m;
        }
        const float mx = warp_max_xor32(lane_mx);
        std::array<float, 32> lane_sum{};
        for (int lane = 0; lane < 32; ++lane) {
            float s = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const int e = lane + k * 32;
                pv[e] = std::exp(pv[e] - mx);
                s += pv[e];
            }
            lane_sum[lane] = s;
        }
        const float inv = 1.0f / warp_sum_xor32(lane_sum);
        for (int e = 0; e < kExperts; ++e) {
            pv[e] *= inv;
            pick[e] = pv[e] + 0.0f;
            if (!(pick[e] > -std::numeric_limits<float>::infinity())) {
                pick[e] = -std::numeric_limits<float>::max();
                pv[e] = 0.0f;
            }
        }
        float sum_w = 0.0f;
        int32_t row_id[kUsed] = {};
        float row_w[kUsed] = {};
        for (int j = 0; j < kUsed; ++j) {
            float best = -std::numeric_limits<float>::infinity();
            int at = kExperts;
            for (int e = 0; e < kExperts; ++e) {
                if (pick[e] > best || (pick[e] == best && e < at)) {
                    best = pick[e];
                    at = e;
                }
            }
            if (at >= kExperts) at = j;
            float pw = 0.0f;
            if (at < kExperts) {
                pw = pv[at];
                pick[at] = -std::numeric_limits<float>::infinity();
                if (!std::isfinite(pw)) pw = 0.0f;
            }
            sum_w += pw;
            row_id[j] = at;
            row_w[j] = pw;
        }
        for (int j = 0; j < kUsed; ++j) {
            const int slot = t * kUsed + j;
            if (row_id[j] < 0 || row_id[j] >= kExperts) {
                ids[slot] = 0;
                wts[slot] = 0.0f;
            } else {
                ids[slot] = row_id[j];
                wts[slot] = row_w[j] / std::fmax(sum_w, 6.103515625e-5f);
            }
        }
    }
}

inline void build_groups_exact(const int32_t* ids, int count, GroupsState& out) noexcept {
    out = GroupsState{};
    int ng = 0;
    std::array<uint16_t, kMaxGroupSlots> grp{};
    std::array<uint16_t, kMaxGroupSlots> cnt{};
    std::array<int, kMaxGroupSlots> prev{};
    std::array<int, kMaxGroupSlots> lead{};
    for (int i = 0; i < count; ++i) {
        int p = 0;
        int ld = i;
        for (int k = 0; k < i; ++k) {
            if (ids[k] == ids[i]) {
                if (p == 0) ld = k;
                ++p;
            }
        }
        prev[i] = p;
        lead[i] = ld;
        if (p == 0) {
            grp[i] = static_cast<uint16_t>(ng);
            out.grp_expert[ng] = ids[i];
            int c = 1;
            for (int k = i + 1; k < count; ++k) {
                if (ids[k] == ids[i]) ++c;
            }
            cnt[ng] = static_cast<uint16_t>(c);
            ++ng;
        }
    }
    out.n_groups = ng;
    uint16_t acc = 0;
    for (int g = 0; g < ng; ++g) {
        out.grp_start[g] = acc;
        acc = static_cast<uint16_t>(acc + cnt[g]);
    }
    out.grp_start[ng] = acc;
    for (int i = 0; i < count; ++i) {
        const int g = grp[lead[i]];
        const int pos = out.grp_start[g] + prev[i];
        out.ent_slot[pos] = static_cast<uint16_t>(i);
        out.ent_tok[pos] = static_cast<uint16_t>(i / kUsed);
    }
}

inline void publish_bell_chunk(const uint8_t* hot_mask, const int32_t* ids, const float* wts,
                               int layer, int row_offset, int chunk_rows, BellState& bell) noexcept {
    if (bell.abort != 0) {
        bell.seq[1] = 0u;
        return;
    }
    int n = 0;
    for (int r = 0; r < chunk_rows; ++r) {
        for (int k = 0; k < kUsed; ++k) {
            const int slot = (row_offset + r) * kUsed + k;
            const int32_t id = ids[slot];
            if (id >= 0 && id < kExperts && hot_mask[id] == 0) {
                bell.e[n] = id;
                bell.row[n] = r;
                bell.w[n] = wts[slot];
                ++n;
            }
        }
    }
    if (n == 0) {
        bell.seq[1] = 0u;
        return;
    }
    bell.layer = layer;
    bell.n = n;
    bell.rows = chunk_rows;
    uint32_t s = ++bell.seq[0];
    if (s == 0u) s = ++bell.seq[0];
    bell.ring = s;
    bell.seq[1] = s;
}

// Model of the fused 8-slice gr_bell_bridge_kernel + deferred xq quant + sh_gate_inp.
struct FusedOutput {
    std::vector<float> xn;
    std::vector<float> hx;
    std::vector<Q81Block> xq;
    std::vector<float> rl;
    std::vector<float> sg;
    std::vector<int32_t> ids;
    std::vector<float> wts;
    std::vector<int32_t> uses;
    BellState bell{};
    GroupsState groups{};
};

inline void fused_bridge_model(const Q80Block* w_up,
                               const Q81Block* lo_xq,   // nullptr => inline quant of lo_f32
                               const float* lo_f32,
                               const float* gr_xn,
                               const uint16_t* w_gate,
                               const uint16_t* w_sh,    // optional
                               const uint8_t* hot_mask,
                               int layer,
                               int rows,
                               bool build_groups,
                               FusedOutput& out) {
    const int nb_q8 = kHcLr / 32;  // 8

    // Stage 0: inline or pre-quantized lo
    std::vector<Q81Block> lo_s(static_cast<size_t>(rows) * nb_q8);
    if (lo_xq != nullptr) {
        std::copy(lo_xq, lo_xq + static_cast<size_t>(rows) * nb_q8, lo_s.begin());
    } else {
        for (int t = 0; t < rows; ++t) {
            for (int b = 0; b < nb_q8; ++b) {
                lo_s[static_cast<size_t>(t) * nb_q8 + b] =
                    quantize_q8_1_block(lo_f32 + static_cast<size_t>(t) * kHcLr + b * 32);
            }
        }
    }

    // Stage 1: 64 CTAs (32 cols/CTA) -> xn + hx
    out.xn.assign(static_cast<size_t>(rows) * kEmbd, 0.0f);
    out.hx.assign(static_cast<size_t>(rows) * kEmbd, 0.0f);
    for (int blk = 0; blk < kGridCtas; ++blk) {
        const int d0 = blk * 32;
        for (int col = 0; col < 32; ++col) {
            const int d = d0 + col;
            std::vector<float> mix(static_cast<size_t>(rows), 0.0f);
            for (int c = 0; c < kHc; ++c) {
                const Q80Block* wrow = w_up + (static_cast<size_t>(c) * kEmbd + d) * nb_q8;
                for (int t = 0; t < rows; ++t) {
                    std::array<float, 32> lane_acc{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int b = lane >> 2;
                        const int iqs = (lane & 3) << 1;
                        const Q80Block& wb = wrow[b];
                        const Q81Block& xb = lo_s[static_cast<size_t>(t) * nb_q8 + b];
                        int sumi = dp4a_ref(wb.qs + iqs * 4, xb.qs + iqs * 4, 0);
                        sumi = dp4a_ref(wb.qs + (iqs + 1) * 4, xb.qs + (iqs + 1) * 4, sumi);
                        float a = 0.0f;
                        a += f16_to_f32(wb.d) * f16_to_f32(xb.d) * static_cast<float>(sumi);
                        lane_acc[lane] = a;
                    }
                    const float g = warp_sum_xor32(lane_acc);
                    const float xv = gr_xn[(static_cast<size_t>(t) * kHc + c) * kEmbd + d];
                    mix[t] = std::fma(xv, sigmoid_f32(g), mix[t]);
                }
            }
            for (int t = 0; t < rows; ++t) {
                const float mv = mix[t] * 0.25f;
                out.xn[static_cast<size_t>(t) * kEmbd + d] = mv;
                out.hx[static_cast<size_t>(t) * kEmbd + d] = mv;
            }
        }
    }

    // Stage 2: 8 independent slices of 256 cols -> part_buf[(slice * rows + t) * 256 + e]
    std::vector<float> part_buf(static_cast<size_t>(kSlices) * rows * kExperts, 0.0f);
    for (int slice = 0; slice < kSlices; ++slice) {
        const int c0 = slice * 256;
        for (int e = 0; e < kExperts; ++e) {
            const uint16_t* wslice = w_gate + static_cast<size_t>(e) * kEmbd + c0;
            for (int t = 0; t < rows; ++t) {
                const float* xs = out.xn.data() + static_cast<size_t>(t) * kEmbd + c0;
                std::array<float, 32> lane_v{};
                for (int lane = 0; lane < 32; ++lane) {
                    lane_v[lane] = bf16_vec8_dot8(wslice + lane * 8, xs + lane * 8);
                }
                part_buf[(static_cast<size_t>(slice) * rows + t) * kExperts + e] = warp_sum_xor32(lane_v);
            }
        }
    }

    // Stage 3: reduce slices 0..7 -> rl, route, count_picks, single bell, post-bell groups
    out.rl.assign(static_cast<size_t>(rows) * kExperts, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int e = 0; e < kExperts; ++e) {
            float s = 0.0f;
            for (int k = 0; k < kSlices; ++k) {
                s += part_buf[(static_cast<size_t>(k) * rows + t) * kExperts + e];
            }
            out.rl[static_cast<size_t>(t) * kExperts + e] = s;
        }
    }

    route_rows_exact(out.rl.data(), rows, out.ids, out.wts);

    out.uses.assign(kExperts, 0);
    for (int i = 0; i < rows * kUsed; ++i) {
        const int32_t id = out.ids[i];
        if (id >= 0 && id < kExperts) ++out.uses[id];
    }

    publish_bell_chunk(hot_mask, out.ids.data(), out.wts.data(), layer, 0, rows, out.bell);

    if (build_groups && rows >= 2) {
        build_groups_exact(out.ids.data(), rows * kUsed, out.groups);
    }

    // Post-bell deferred xq quantization & sh_gate_inp
    out.xq.assign(static_cast<size_t>(rows) * (kEmbd / 32), Q81Block{});
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < kEmbd / 32; ++b) {
            out.xq[static_cast<size_t>(t) * (kEmbd / 32) + b] =
                quantize_q8_1_block(out.xn.data() + static_cast<size_t>(t) * kEmbd + b * 32);
        }
    }
    if (w_sh != nullptr) {
        baseline_gemv_bf16_vec8(w_sh, out.xn.data(), 1, rows, out.sg);
    }
}

}  // namespace moe_turbo::experts::gr_bell_bridge::ref
