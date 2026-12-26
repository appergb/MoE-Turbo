#pragma once

// Portable host-side bit-exact reference model for early_dispatch kernels.
// Used by offline C++20 verification to prove exact FP32/BF16 arithmetic
// equivalence against gemv_rows_bf16_vec8_kernel, route_kernel<8>,
// publish_cold_jobs, poly_moe_group_kernel<64>, and bell_add_kernel.

#include "../domain/types.hpp"

#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace moe_turbo::experts::early_dispatch::reference {

inline float bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline std::uint16_t f32_to_bf16_rne(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    const std::uint32_t bias = 0x7fffu + lsb;
    return static_cast<std::uint16_t>((u + bias) >> 16);
}

/// Exact simulation of warp_sum(x) = XOR butterfly with offsets 16, 8, 4, 2, 1.
inline float sim_warp_sum_32(const std::array<float, 32>& lane_vals) noexcept {
    std::array<float, 32> cur = lane_vals;
    for (int o = 16; o > 0; o >>= 1) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[static_cast<std::size_t>(l)] =
                cur[static_cast<std::size_t>(l)] + cur[static_cast<std::size_t>(l ^ o)];
        }
        cur = next;
    }
    return cur[0];
}

/// Exact 0-ULP reference of gemv_rows_bf16_vec8_kernel for 1 output row (n_in == 2048).
inline float sim_bf16_vec8_row(const std::uint16_t* w_row, const float* x_row) noexcept {
    float warp_part[8]{};
    for (int warp = 0; warp < 8; ++warp) {
        std::array<float, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            const int base = tid * 8;
            const float w0 = bf16_to_f32(w_row[base + 0]);
            const float w1 = bf16_to_f32(w_row[base + 1]);
            const float w2 = bf16_to_f32(w_row[base + 2]);
            const float w3 = bf16_to_f32(w_row[base + 3]);
            const float w4 = bf16_to_f32(w_row[base + 4]);
            const float w5 = bf16_to_f32(w_row[base + 5]);
            const float w6 = bf16_to_f32(w_row[base + 6]);
            const float w7 = bf16_to_f32(w_row[base + 7]);
            lanes[static_cast<std::size_t>(lane)] =
                std::fmaf(w0, x_row[base + 0],
                std::fmaf(w1, x_row[base + 1],
                std::fmaf(w2, x_row[base + 2],
                std::fmaf(w3, x_row[base + 3],
                std::fmaf(w4, x_row[base + 4],
                std::fmaf(w5, x_row[base + 5],
                std::fmaf(w6, x_row[base + 6], w7 * x_row[base + 7])))))));
        }
        warp_part[warp] = sim_warp_sum_32(lanes);
    }
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += warp_part[k];
    return s;
}

/// Exact simulation of route_kernel<8> (gate==0, norm==true, unbiased, n_expert=256, n_used=8).
inline void sim_route_kernel_8_row(const float* lg, std::int32_t* out_ids, float* out_wts) noexcept {
    float pv[32][8]{};
    float pick[32][8]{};
    std::array<float, 32> mx_lanes{};
    for (int lane = 0; lane < 32; ++lane) {
        float mx = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < 8; ++k) {
            const float v = lg[lane + k * 32] * 1.0f;
            pv[lane][k] = v;
            mx = std::fmaxf(mx, v);
        }
        mx_lanes[static_cast<std::size_t>(lane)] = mx;
    }
    for (int o = 16; o > 0; o >>= 1) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[static_cast<std::size_t>(l)] =
                std::fmaxf(mx_lanes[static_cast<std::size_t>(l)], mx_lanes[static_cast<std::size_t>(l ^ o)]);
        }
        mx_lanes = next;
    }
    const float mx = mx_lanes[0];

    std::array<float, 32> sum_lanes{};
    for (int lane = 0; lane < 32; ++lane) {
        float sm = 0.0f;
        for (int k = 0; k < 8; ++k) {
            pv[lane][k] = std::expf(pv[lane][k] - mx);
            sm += pv[lane][k];
        }
        sum_lanes[static_cast<std::size_t>(lane)] = sm;
    }
    const float inv = 1.0f / sim_warp_sum_32(sum_lanes);
    for (int lane = 0; lane < 32; ++lane) {
        for (int k = 0; k < 8; ++k) {
            pv[lane][k] *= inv;
            pick[lane][k] = pv[lane][k] + 0.0f;
            if (!(pick[lane][k] > -std::numeric_limits<float>::infinity())) {
                pick[lane][k] = -FLT_MAX;
                pv[lane][k] = 0.0f;
            }
        }
    }

    float sum_w = 0.0f;
    float mine[8]{};
    int my_id[8]{};
    for (int j = 0; j < 8; ++j) {
        std::array<float, 32> best_l{};
        std::array<int, 32> at_l{};
        for (int lane = 0; lane < 32; ++lane) {
            float best = -std::numeric_limits<float>::infinity();
            int at = 256;
            for (int k = 0; k < 8; ++k) {
                if (pick[lane][k] > best) {
                    best = pick[lane][k];
                    at = lane + k * 32;
                }
            }
            best_l[static_cast<std::size_t>(lane)] = best;
            at_l[static_cast<std::size_t>(lane)] = at;
        }
        for (int o = 16; o > 0; o >>= 1) {
            std::array<float, 32> nb = best_l;
            std::array<int, 32> na = at_l;
            for (int l = 0; l < 32; ++l) {
                const float b = best_l[static_cast<std::size_t>(l ^ o)];
                const int a = at_l[static_cast<std::size_t>(l ^ o)];
                if (b > nb[static_cast<std::size_t>(l)] ||
                    (b == nb[static_cast<std::size_t>(l)] && a < na[static_cast<std::size_t>(l)])) {
                    nb[static_cast<std::size_t>(l)] = b;
                    na[static_cast<std::size_t>(l)] = a;
                }
            }
            best_l = nb;
            at_l = na;
        }
        int at = at_l[0];
        if (at >= 256) at = j;
        float pw = 0.0f;
        if (at < 256) {
            const int lane = at & 31;
            const int k = at >> 5;
            pw = pv[lane][k];
            pick[lane][k] = -std::numeric_limits<float>::infinity();
            if (!std::isfinite(pw)) pw = 0.0f;
        }
        sum_w += pw;
        mine[j] = pw;
        my_id[j] = at;
    }

    for (int lane = 0; lane < 8; ++lane) {
        if (my_id[lane] < 0 || my_id[lane] >= 256) {
            out_ids[lane] = 0;
            out_wts[lane] = 0.0f;
        } else {
            out_ids[lane] = my_id[lane];
            out_wts[lane] = mine[lane] / std::fmaxf(sum_w, 6.103515625e-5f);
        }
    }
}

struct SimBellState {
    std::uint32_t ring = 0;
    std::uint32_t ack = 0;
    std::uint32_t abort = 0;
    int layer = -1;
    int n = 0;
    int rows = 0;
    std::array<int, 64> e{};
    std::array<int, 64> row{};
    std::array<float, 64> w{};
};

struct SimGroups {
    std::int32_t n_groups = 0;
    std::array<std::int32_t, 64> grp_expert{};
    std::array<std::uint16_t, 65> grp_start{};
    std::array<std::uint16_t, 64> ent_slot{};
    std::array<std::uint16_t, 64> ent_tok{};
};

/// Exact reference of publish_cold_jobs (token/route order compaction + seq wrap).
inline void sim_publish_cold_jobs(const std::array<bool, 256>& resident, const std::int32_t* ids,
                                  const float* wts, int layer, int rows,
                                  const float* x, float* hx, SimBellState& bell,
                                  std::uint32_t seq[2], std::int32_t* uses) noexcept {
    const int rr = rows * 8;
    int total = 0;
    for (int tid = 0; tid < rr; ++tid) {
        const int id = ids[tid];
        if (uses != nullptr && id >= 0 && id < 256) uses[id] += 1;
        if (id >= 0 && id < 256 && !resident[static_cast<std::size_t>(id)]) ++total;
    }
    if (bell.abort != 0 || total == 0) {
        seq[1] = 0u;
        return;
    }
    int idx = 0;
    for (int tid = 0; tid < rr; ++tid) {
        const int id = ids[tid];
        if (id >= 0 && id < 256 && !resident[static_cast<std::size_t>(id)]) {
            bell.e[static_cast<std::size_t>(idx)] = id;
            bell.row[static_cast<std::size_t>(idx)] = tid >> 3;
            bell.w[static_cast<std::size_t>(idx)] = wts[tid];
            ++idx;
        }
    }
    bell.layer = layer;
    bell.n = total;
    bell.rows = rows;
    std::memcpy(hx, x, static_cast<std::size_t>(rows) * kEmbd * sizeof(float));
    std::uint32_t s = ++seq[0];
    if (s == 0u) s = ++seq[0];
    bell.ring = s;
    seq[1] = s;
}

/// Exact reference of poly_moe_group_kernel<64> (order of first appearance).
inline void sim_poly_moe_group_64(const std::int32_t* ids, int rr, SimGroups& out) noexcept {
    out = SimGroups{};
    std::array<int, 64> lead_of{};
    std::array<int, 64> prev_of{};
    std::array<int, 64> grp_of{};
    std::array<int, 64> cnt_of{};
    int ng = 0;
    for (int tid = 0; tid < rr; ++tid) {
        int prev = 0;
        int lead = tid;
        for (int k = 0; k < tid; ++k) {
            if (ids[k] == ids[tid]) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        lead_of[static_cast<std::size_t>(tid)] = lead;
        prev_of[static_cast<std::size_t>(tid)] = prev;
        if (prev == 0) {
            grp_of[static_cast<std::size_t>(tid)] = ng;
            out.grp_expert[static_cast<std::size_t>(ng)] = ids[tid];
            int cnt = 1;
            for (int k = tid + 1; k < rr; ++k) {
                if (ids[k] == ids[tid]) ++cnt;
            }
            cnt_of[static_cast<std::size_t>(ng)] = cnt;
            ++ng;
        }
    }
    out.n_groups = ng;
    std::uint16_t acc = 0;
    for (int g = 0; g < ng; ++g) {
        out.grp_start[static_cast<std::size_t>(g)] = acc;
        acc = static_cast<std::uint16_t>(acc + cnt_of[static_cast<std::size_t>(g)]);
    }
    out.grp_start[static_cast<std::size_t>(ng)] = acc;
    for (int tid = 0; tid < rr; ++tid) {
        const int g = grp_of[static_cast<std::size_t>(lead_of[static_cast<std::size_t>(tid)])];
        const int pos = static_cast<int>(out.grp_start[static_cast<std::size_t>(g)]) +
                        prev_of[static_cast<std::size_t>(tid)];
        out.ent_slot[static_cast<std::size_t>(pos)] = static_cast<std::uint16_t>(tid);
        out.ent_tok[static_cast<std::size_t>(pos)] = static_cast<std::uint16_t>(tid / 8);
    }
}

/// Exact reference of our fused early_router_bell_kernel (for 0-ULP comparison).
inline void sim_early_router_bell(const std::uint16_t* w_gate, const std::uint16_t* w_sh,
                                  const float* x, float* hx, float* rl, float* sg,
                                  const std::array<bool, 256>& resident,
                                  std::int32_t* ids, float* wts, SimBellState& bell,
                                  std::uint32_t seq[2], std::int32_t* uses,
                                  SimGroups* grp_out, int layer, int rows) noexcept {
    // Copy CTAs write hx concurrently with router CTAs (always bit-exact copy of x).
    std::memcpy(hx, x, static_cast<std::size_t>(rows) * kEmbd * sizeof(float));

    // Uncounted sh_gate CTA (when w_sh != nullptr).
    if (w_sh != nullptr && sg != nullptr) {
        for (int t = 0; t < rows; ++t) {
            sg[t] = sim_bf16_vec8_row(w_sh, x + static_cast<std::size_t>(t) * kEmbd);
        }
    }

    // 64 Router CTAs x 4 rows/CTA.
    for (int blk = 0; blk < 64; ++blk) {
        for (int t = 0; t < rows; ++t) {
            const float* xt = x + static_cast<std::size_t>(t) * kEmbd;
            for (int r = 0; r < 4; ++r) {
                const int o = blk * 4 + r;
                rl[static_cast<std::size_t>(t) * 256u + static_cast<std::size_t>(o)] =
                    sim_bf16_vec8_row(w_gate + static_cast<std::size_t>(o) * kEmbd, xt);
            }
        }
    }

    // Winning CTA: route_kernel<8>.
    for (int t = 0; t < rows; ++t) {
        sim_route_kernel_8_row(rl + static_cast<std::size_t>(t) * 256u,
                               ids + static_cast<std::size_t>(t) * 8u,
                               wts + static_cast<std::size_t>(t) * 8u);
    }

    // Count picks + cold compaction + bell->ring.
    const int rr = rows * 8;
    int total = 0;
    for (int tid = 0; tid < rr; ++tid) {
        const int id = ids[tid];
        if (uses != nullptr && id >= 0 && id < 256) uses[id] += 1;
        if (id >= 0 && id < 256 && !resident[static_cast<std::size_t>(id)]) ++total;
    }
    if (bell.abort != 0 || total == 0) {
        seq[1] = 0u;
    } else {
        int idx = 0;
        for (int tid = 0; tid < rr; ++tid) {
            const int id = ids[tid];
            if (id >= 0 && id < 256 && !resident[static_cast<std::size_t>(id)]) {
                bell.e[static_cast<std::size_t>(idx)] = id;
                bell.row[static_cast<std::size_t>(idx)] = tid >> 3;
                bell.w[static_cast<std::size_t>(idx)] = wts[tid];
                ++idx;
            }
        }
        bell.layer = layer;
        bell.n = total;
        bell.rows = rows;
        std::uint32_t s = ++seq[0];
        if (s == 0u) s = ++seq[0];
        bell.ring = s;
        seq[1] = s;
    }

    // Post-ring PolyMoeGroups (runs even when total == 0!).
    if (grp_out != nullptr && rows > 1 && rr <= 64) {
        sim_poly_moe_group_64(ids, rr, *grp_out);
    }
}

/// Exact reference of bell_add_kernel vs early_bell_return_vec4_kernel.
inline void sim_bell_return_vec4(const float* hy, float* acc, int elements, std::uint32_t active_seq) noexcept {
    if (active_seq == 0u) return;
    for (int i = 0; i < elements; ++i) acc[i] += hy[i];
}

}  // namespace moe_turbo::experts::early_dispatch::reference
