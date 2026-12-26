// GPU device verification and CUDA Graph microbenchmark for MOE_TURBO_SHORT_ROWS=1.
// Pure C++20 host driver reusing verification/gpu/device/fixture.hpp (drop-in for
// verification/gpu/device/CMakeLists.txt or standalone verification/experts/compute/short_rows/CMakeLists.txt).
#include "../../../gpu/device/fixture.hpp"
#include "moe_grouped.hpp"
#include "moe_turbo_short_rows_policy.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe::check;
namespace poly = strata::poly;
namespace srp = moe_turbo::short_rows;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

uint16_t float_to_fp16(float f) noexcept {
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

size_t block_bytes(int type) {
    switch (type) {
        case 8: return 34u;
        case 11: return 110u;
        case 12: return 144u;
        case 13: return 176u;
        case 14: return 210u;
        default: throw std::invalid_argument("unsupported test quant type");
    }
}

int block_qk(int type) {
    return (type == 8) ? 32 : 256;
}

size_t matrix_bytes(int type, int n_in, int n_out) {
    return static_cast<size_t>(n_out) * static_cast<size_t>(n_in / block_qk(type)) * block_bytes(type);
}

void fill_random_matrix(uint8_t* dst, int type, int n_in, int n_out, std::mt19937& rng) {
    const size_t blk = block_bytes(type);
    const size_t n_blocks = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / block_qk(type));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(-8e-3f, 8e-3f);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = dst + b * blk;
        for (size_t i = 0; i < blk; ++i) p[i] = static_cast<uint8_t>(byte_dist(rng));
        uint16_t s0 = float_to_fp16(scale_dist(rng));
        uint16_t s1 = float_to_fp16(scale_dist(rng));
        if ((b % 97u) == 0u) s0 = 0x0000u;
        if ((b % 97u) == 1u) s0 = 0x8000u;
        if ((b % 97u) == 2u) s0 = 0x0001u;
        switch (type) {
            case 8:
                std::memcpy(p + 0, &s0, 2);
                break;
            case 11:
                std::memcpy(p + 108, &s0, 2);
                break;
            case 12:
            case 13:
                std::memcpy(p + 0, &s0, 2);
                std::memcpy(p + 2, &s1, 2);
                break;
            case 14:
                std::memcpy(p + 208, &s0, 2);
                break;
            default:
                throw std::invalid_argument("unsupported fill type");
        }
    }
}

// Routing patterns:
//   0: tiles_check apples-to-apples pattern (high multiplicity on e=0..3 + scatter)
//   1: shifted discrete scatter with random duplicates
//   2: pure distinct / cn=1 heavy
//   3: DFlash2 realistic hot-expert distribution (~55% cn=1, ~25% cn=2, ~15% cn=3..4, ~5% cn=5..8)
std::vector<int32_t> make_routing(int n_tok, int n_used, int n_expert, int pattern, std::mt19937& rng) {
    const int rr = n_tok * n_used;
    std::vector<int32_t> ids(static_cast<size_t>(rr));
    if (pattern == 0) {
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u < 2) ids[static_cast<size_t>(t * n_used + u)] = u;
                else if (u == 2 && t < 6) ids[static_cast<size_t>(t * n_used + u)] = 2;
                else if (u == 3 && (t % 2) == 0) ids[static_cast<size_t>(t * n_used + u)] = 3;
                else ids[static_cast<size_t>(t * n_used + u)] =
                         4 + static_cast<int32_t>((t * 17 + u * 31) % std::max(1, n_expert - 4));
            }
        }
    } else if (pattern == 1) {
        std::uniform_int_distribution<int> edist(0, n_expert - 1);
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                ids[static_cast<size_t>(t * n_used + u)] =
                    (u == 0 && t < 8) ? 5 : static_cast<int32_t>(edist(rng));
            }
        }
    } else if (pattern == 2) {
        for (int i = 0; i < rr; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7 + 3) % n_expert);
    } else {
        // Realistic DFlash2 window routing: 1 shared heavy expert (cn up to 5..6), a few cn=2..3 pairs,
        // majority distinct cn=1 experts (mirrors routed-code-01.mthot.gz).
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                int32_t e = 0;
                if (u == 0 && t < 6) e = 0;                                   // cn up to 6
                else if (u == 1 && t < 3) e = 1;                              // cn = 3
                else if (u == 2) e = 10 + (t / 2);                            // cn = 2 pairs
                else if (u == 3 && t < 4) e = 20 + (t / 2);                   // cn = 2 pairs
                else e = 40 + ((t * 13 + u * 29) % std::max(1, n_expert - 40));  // distinct cn = 1
                ids[static_cast<size_t>(t * n_used + u)] = e % n_expert;
            }
        }
    }
    return ids;
}

struct ExpertPool {
    size_t gu_bytes = 0;
    size_t down_off = 0;
    size_t total_bytes = 0;
    std::vector<std::unique_ptr<Device<uint8_t>>> blobs;
    Device<uint8_t> placeholder;

    ExpertPool(int gu_type, int d_type, int n_embd, int n_ff, int pool_count, std::mt19937& rng, const Stream& stream)
        : gu_bytes(matrix_bytes(gu_type, n_embd, n_ff)),
          down_off(2u * gu_bytes),
          total_bytes(down_off + matrix_bytes(d_type, n_ff, n_embd)),
          placeholder(total_bytes) {
        check(cudaMemsetAsync(placeholder.ptr, 0, total_bytes, stream.value));
        blobs.reserve(static_cast<size_t>(pool_count));
        std::vector<uint8_t> host(total_bytes);
        for (int i = 0; i < pool_count; ++i) {
            fill_random_matrix(host.data(), gu_type, n_embd, n_ff, rng);
            fill_random_matrix(host.data() + gu_bytes, gu_type, n_embd, n_ff, rng);
            fill_random_matrix(host.data() + down_off, d_type, n_ff, n_embd, rng);
            auto dev = std::make_unique<Device<uint8_t>>(total_bytes);
            dev->put(host.data(), host.size());
            blobs.push_back(std::move(dev));
        }
    }

    std::vector<const void*> make_table(int n_expert, int mode, int shift, int single_expert) const {
        std::vector<const void*> tbl(static_cast<size_t>(n_expert), nullptr);
        for (int e = 0; e < n_expert; ++e) {
            const void* hot = blobs[static_cast<size_t>(e) % blobs.size()]->ptr;
            if (mode == 0) {
                tbl[static_cast<size_t>(e)] = hot;
            } else if (mode == 1) {
                tbl[static_cast<size_t>(e)] = ((e + shift) % 3 != 0) ? hot : placeholder.ptr;
            } else if (mode == 2) {
                tbl[static_cast<size_t>(e)] = placeholder.ptr;
            } else {
                tbl[static_cast<size_t>(e)] = (e == single_expert) ? hot : placeholder.ptr;
            }
        }
        return tbl;
    }
};

void check_guard_and_bitwise(const std::string& label, const std::vector<float>& ref,
                             const std::vector<float>& cand_padded, size_t margin, uint8_t poison_byte) {
    require(cand_padded.size() == ref.size() + 2 * margin, label + ": buffer size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        const float expected = ref[i];
        const float actual = cand_padded[i + margin];
        if (!std::isfinite(expected) || !std::isfinite(actual) ||
            std::memcmp(&expected, &actual, sizeof(float)) != 0) {
            uint32_t eb = 0, ab = 0;
            std::memcpy(&eb, &expected, 4);
            std::memcpy(&ab, &actual, 4);
            std::fprintf(stderr, "%s mismatch at %zu: got=%g (0x%08x) expected=%g (0x%08x)\n",
                         label.c_str(), i, actual, ab, expected, eb);
            throw std::runtime_error(label + ": bitwise output mismatch");
        }
    }
    const auto* raw = reinterpret_cast<const uint8_t*>(cand_padded.data());
    const size_t total_b = cand_padded.size() * sizeof(float);
    const size_t lo_b = margin * sizeof(float);
    const size_t hi_b = (margin + ref.size()) * sizeof(float);
    for (size_t i = 0; i < total_b; ++i) {
        if ((i < lo_b || i >= hi_b) && raw[i] != poison_byte) {
            throw std::runtime_error(label + ": output guard margin corrupted");
        }
    }
}

void run_parity_case(const char* label, int gu_type, int d_type, int n_embd, int n_ff,
                     int n_expert, int n_used, std::initializer_list<int> n_tok_list,
                     float clamp_limit, bool with_scales, bool force_grp,
                     bool expect_gu_hit, bool expect_dn_hit, bool use_env_path,
                     bool check_graph, bool run_bench, int sm_major, std::mt19937& rng) {
    constexpr size_t kMargin = 32;
    const int max_n = *std::max_element(n_tok_list.begin(), n_tok_list.end());
    const int max_rr = max_n * n_used;

    Stream stream;
    Inputs x(n_embd, max_n, rng, stream);
    const int pool_n = (n_embd == 2048 && n_ff == 512 && run_bench) ? 24 : 12;
    ExpertPool pool(gu_type, d_type, n_embd, n_ff, pool_n, rng, stream);

    const size_t hq_row = strata::kernels::native_q8_1_bytes(n_ff, 1);
    Device<uint8_t> hq_ref(hq_row * static_cast<size_t>(max_rr));
    Device<uint8_t> hq_got(hq_row * static_cast<size_t>(max_rr));
    Device<uint8_t> grp_ref(poly::kPolyMoeGroupBytes);
    Device<uint8_t> grp_got(poly::kPolyMoeGroupBytes);
    Device<float> out_ref(static_cast<size_t>(max_rr) * static_cast<size_t>(n_embd));
    Device<float> out_got(static_cast<size_t>(max_rr) * static_cast<size_t>(n_embd) + 2 * kMargin);
    Device<float> sum_ref(static_cast<size_t>(max_n) * static_cast<size_t>(n_embd));
    Device<float> sum_got(static_cast<size_t>(max_n) * static_cast<size_t>(n_embd) + 2 * kMargin);
    Device<const void*> d_table(static_cast<size_t>(n_expert));
    Device<int32_t> d_ids(static_cast<size_t>(max_rr));
    Device<float> d_wts(static_cast<size_t>(max_rr));

    std::unique_ptr<Device<float>> d_gs, d_us;
    if (with_scales) {
        auto gs = random_values(static_cast<size_t>(n_expert), rng);
        auto us = random_values(static_cast<size_t>(n_expert), rng);
        d_gs = std::make_unique<Device<float>>(gs.size());
        d_us = std::make_unique<Device<float>>(us.size());
        d_gs->put(gs.data(), gs.size());
        d_us->put(us.data(), us.size());
    }

    poly::poly_moe_fused_set_force_group(force_grp ? 1 : -1);

    for (int n_tok : n_tok_list) {
        const int rr = n_tok * n_used;
        const size_t out_n = static_cast<size_t>(rr) * static_cast<size_t>(n_embd);
        const size_t sum_n = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t hq_n = static_cast<size_t>(rr) * hq_row;

        const auto wts_host = random_values(static_cast<size_t>(rr), rng);
        const auto residual_host = random_values(sum_n, rng);
        d_wts.put(wts_host.data(), wts_host.size());

        struct Pattern {
            const char* name;
            int table_mode;
            int route_pat;
            int shift;
            bool pass_placeholder;
        };
        const Pattern patterns[] = {
            {"no_ph",      0, 0, 0, false},
            {"all_hot",    0, 0, 0, true},
            {"discrete",   1, 0, 1, true},
            {"dflash2",    1, 3, 1, true},
            {"single_hit", 3, 1, 0, true},
            {"all_empty",  2, 0, 0, true},
        };

        for (const Pattern& pat : patterns) {
            const auto ids = make_routing(n_tok, n_used, n_expert, pat.route_pat, rng);
            d_ids.put(ids.data(), ids.size());
            const auto tbl = pool.make_table(n_expert, pat.table_mode, pat.shift, ids[0]);
            d_table.put(tbl.data(), tbl.size());

            poly::PolyMoeFusedArgs a{};
            a.table = d_table.ptr;
            a.ids = d_ids.ptr;
            a.up_off = pool.gu_bytes;
            a.down_off = pool.down_off;
            a.xq = x.quantized.ptr;
            a.gate_scale = d_gs ? d_gs->ptr : nullptr;
            a.up_scale = d_us ? d_us->ptr : nullptr;
            a.clamp_limit = clamp_limit;
            a.n_tok = n_tok;
            a.n_used = n_used;
            a.n_embd = n_embd;
            a.n_ff = n_ff;
            a.cpu_placeholder = pat.pass_placeholder ? pool.placeholder.ptr : nullptr;
            a.grp_bytes = poly::kPolyMoeGroupBytes;

            // 1. Baseline oracle (override = 0)
            srp::set_override(0);
            poly::PolyMoeFusedArgs a_ref = a;
            a_ref.hq = hq_ref.ptr;
            a_ref.out = out_ref.ptr;
            a_ref.grp_buf = grp_ref.ptr;
            check(cudaMemsetAsync(hq_ref.ptr, 0xff, hq_n, stream.value));
            check(cudaMemsetAsync(out_ref.ptr, 0xff, out_n * sizeof(float), stream.value));
            sum_ref.put(residual_host.data(), sum_n);
            require(poly::poly_moe_fused_run(gu_type, d_type, a_ref, stream.value),
                    std::string(label) + ": baseline poly_moe_fused_run failed");
            poly::moe_sum(out_ref.ptr, d_wts.ptr, sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
            stream.sync();
            const auto ref_out = out_ref.get(out_n);
            const auto ref_sum = sum_ref.get(sum_n);
            const auto ref_hq = hq_ref.get(hq_n);

            // 2. Candidate short_rows run (real MOE_TURBO_SHORT_ROWS env path when enabled, else override=1)
            srp::set_override(use_env_path ? -1 : 1);
            srp::reset_stats();
            poly::PolyMoeFusedArgs a_got = a;
            a_got.hq = hq_got.ptr;
            a_got.out = out_got.ptr + kMargin;
            a_got.grp_buf = grp_got.ptr;
            check(cudaMemsetAsync(hq_got.ptr, 0xff, hq_n, stream.value));
            check(cudaMemsetAsync(out_got.ptr, 0x5a, (out_n + 2 * kMargin) * sizeof(float), stream.value));
            check(cudaMemsetAsync(out_got.ptr + kMargin, 0xff, out_n * sizeof(float), stream.value));
            check(cudaMemsetAsync(sum_got.ptr, 0x5a, (sum_n + 2 * kMargin) * sizeof(float), stream.value));
            check(cudaMemcpyAsync(sum_got.ptr + kMargin, residual_host.data(), sum_n * sizeof(float),
                                  cudaMemcpyHostToDevice, stream.value));

            require(poly::poly_moe_fused_run(gu_type, d_type, a_got, stream.value),
                    std::string(label) + ": candidate poly_moe_fused_run failed");
            poly::moe_sum(out_got.ptr + kMargin, d_wts.ptr, sum_got.ptr + kMargin, n_embd, n_used, n_tok, stream.value);
            stream.sync();

            const srp::Stats st = srp::snapshot_stats();
            const bool sm_ok = srp::arch_eligible(sm_major);
            const uint64_t want_gu = (sm_ok && expect_gu_hit) ? 1u : 0u;
            const uint64_t want_dn = (sm_ok && expect_dn_hit) ? 1u : 0u;
            const bool want_grp = (force_grp || n_tok > 1);
            const bool want_s1 = srp::down_single_step(n_ff);
            const std::string tag = std::string(label) + " n=" + std::to_string(n_tok) + " " + pat.name;
            if (st.gu_launches != want_gu || st.down_launches != want_dn ||
                st.gu_grouped_launches != (want_gu && want_grp ? 1u : 0u) ||
                st.gu_single_launches != (want_gu && !want_grp ? 1u : 0u) ||
                st.down_single_step_launches != (want_dn && want_s1 ? 1u : 0u) ||
                st.down_multi_step_launches != (want_dn && !want_s1 ? 1u : 0u)) {
                std::fprintf(stderr, "%s: dispatch hit mismatch (got gu=%llu[%llu/%llu] dn=%llu[%llu/%llu], expected gu=%llu dn=%llu)\n",
                             tag.c_str(),
                             static_cast<unsigned long long>(st.gu_launches),
                             static_cast<unsigned long long>(st.gu_single_launches),
                             static_cast<unsigned long long>(st.gu_grouped_launches),
                             static_cast<unsigned long long>(st.down_launches),
                             static_cast<unsigned long long>(st.down_single_step_launches),
                             static_cast<unsigned long long>(st.down_multi_step_launches),
                             static_cast<unsigned long long>(want_gu),
                             static_cast<unsigned long long>(want_dn));
                throw std::runtime_error(tag + ": silent fallback or unexpected dispatch");
            }

            const auto got_out = out_got.get(out_n + 2 * kMargin);
            const auto got_sum = sum_got.get(sum_n + 2 * kMargin);
            check_guard_and_bitwise(tag + " out", ref_out, got_out, kMargin, 0x5a);
            check_guard_and_bitwise(tag + " moe_sum", ref_sum, got_sum, kMargin, 0x5a);

            if (pat.pass_placeholder) {
                for (int s = 0; s < rr; ++s) {
                    if (tbl[static_cast<size_t>(ids[static_cast<size_t>(s)])] == pool.placeholder.ptr) {
                        for (int j = 0; j < n_embd; ++j) {
                            const float v = got_out[kMargin + static_cast<size_t>(s) * n_embd + j];
                            uint32_t vb = 0;
                            std::memcpy(&vb, &v, 4);
                            if (vb != 0u) throw std::runtime_error(tag + ": placeholder output not exact +0.0f");
                        }
                    }
                }
                if (pat.table_mode == 2) {
                    check_guard_and_bitwise(tag + " all_empty residual", residual_host, got_sum, kMargin, 0x5a);
                }
            }
            if (pat.table_mode == 0) {
                const auto got_hq = hq_got.get(hq_n);
                if (std::memcmp(ref_hq.data(), got_hq.data(), hq_n) != 0) {
                    throw std::runtime_error(tag + ": intermediate hq bit mismatch");
                }
            }
        }

        // 3. CUDA Graph capture & dynamic multi-pattern replay
        if (check_graph) {
            const auto seed_ids = make_routing(n_tok, n_used, n_expert, 0, rng);
            const auto seed_tbl = pool.make_table(n_expert, 1, 0, seed_ids[0]);
            d_ids.put(seed_ids.data(), seed_ids.size());
            d_table.put(seed_tbl.data(), seed_tbl.size());

            poly::PolyMoeFusedArgs a_g{};
            a_g.table = d_table.ptr;
            a_g.ids = d_ids.ptr;
            a_g.up_off = pool.gu_bytes;
            a_g.down_off = pool.down_off;
            a_g.xq = x.quantized.ptr;
            a_g.hq = hq_got.ptr;
            a_g.out = out_got.ptr + kMargin;
            a_g.grp_buf = grp_got.ptr;
            a_g.grp_bytes = poly::kPolyMoeGroupBytes;
            a_g.gate_scale = d_gs ? d_gs->ptr : nullptr;
            a_g.up_scale = d_us ? d_us->ptr : nullptr;
            a_g.clamp_limit = clamp_limit;
            a_g.n_tok = n_tok;
            a_g.n_used = n_used;
            a_g.n_embd = n_embd;
            a_g.n_ff = n_ff;
            a_g.cpu_placeholder = pool.placeholder.ptr;

            srp::set_override(use_env_path ? -1 : 1);
            srp::reset_stats();
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
            require(poly::poly_moe_fused_run(gu_type, d_type, a_g, stream.value),
                    std::string(label) + ": graph capture failed");
            poly::moe_sum(out_got.ptr + kMargin, d_wts.ptr, sum_got.ptr + kMargin, n_embd, n_used, n_tok, stream.value);
            check(cudaStreamEndCapture(stream.value, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));

            const srp::Stats cap_st = srp::snapshot_stats();
            const bool sm_ok = srp::arch_eligible(sm_major);
            const uint64_t want_gu = (sm_ok && expect_gu_hit) ? 1u : 0u;
            const uint64_t want_dn = (sm_ok && expect_dn_hit) ? 1u : 0u;
            if (cap_st.gu_launches != want_gu || cap_st.down_launches != want_dn) {
                throw std::runtime_error(std::string(label) + ": CUDA graph captured fallback instead of short_rows");
            }

            struct ReplayStep { int table_mode; int route_pat; int shift; const char* tag; };
            const ReplayStep replays[] = {
                {1, 0, 0, "g_discrete0"},
                {1, 3, 1, "g_dflash2"},
                {2, 0, 0, "g_all_empty"},
                {0, 0, 0, "g_all_hot"},
                {3, 1, 0, "g_single_hit"},
                {1, 1, 2, "g_discrete_shift"},
            };
            for (const ReplayStep& rp : replays) {
                const auto ids = make_routing(n_tok, n_used, n_expert, rp.route_pat, rng);
                const auto tbl = pool.make_table(n_expert, rp.table_mode, rp.shift, ids[0]);
                const auto wts = random_values(static_cast<size_t>(rr), rng);
                const auto res = random_values(sum_n, rng);
                d_ids.put(ids.data(), ids.size());
                d_table.put(tbl.data(), tbl.size());
                d_wts.put(wts.data(), wts.size());

                check(cudaMemsetAsync(hq_got.ptr, 0xff, hq_n, stream.value));
                check(cudaMemsetAsync(out_got.ptr, 0x5a, (out_n + 2 * kMargin) * sizeof(float), stream.value));
                check(cudaMemsetAsync(out_got.ptr + kMargin, 0xff, out_n * sizeof(float), stream.value));
                check(cudaMemsetAsync(sum_got.ptr, 0x5a, (sum_n + 2 * kMargin) * sizeof(float), stream.value));
                check(cudaMemcpyAsync(sum_got.ptr + kMargin, res.data(), sum_n * sizeof(float),
                                      cudaMemcpyHostToDevice, stream.value));
                check(cudaGraphLaunch(exec, stream.value));
                stream.sync();
                const auto got_out = out_got.get(out_n + 2 * kMargin);
                const auto got_sum = sum_got.get(sum_n + 2 * kMargin);

                srp::set_override(0);
                poly::PolyMoeFusedArgs a_ref = a_g;
                a_ref.hq = hq_ref.ptr;
                a_ref.out = out_ref.ptr;
                a_ref.grp_buf = grp_ref.ptr;
                check(cudaMemsetAsync(hq_ref.ptr, 0xff, hq_n, stream.value));
                check(cudaMemsetAsync(out_ref.ptr, 0xff, out_n * sizeof(float), stream.value));
                sum_ref.put(res.data(), sum_n);
                require(poly::poly_moe_fused_run(gu_type, d_type, a_ref, stream.value), "graph ref failed");
                poly::moe_sum(out_ref.ptr, d_wts.ptr, sum_ref.ptr, n_embd, n_used, n_tok, stream.value);
                stream.sync();
                const auto ref_out = out_ref.get(out_n);
                const auto ref_sum = sum_ref.get(sum_n);

                const std::string tag = std::string(label) + " n=" + std::to_string(n_tok) + " " + rp.tag;
                check_guard_and_bitwise(tag + " out", ref_out, got_out, kMargin, 0x5a);
                check_guard_and_bitwise(tag + " moe_sum", ref_sum, got_sum, kMargin, 0x5a);
            }

            // CUDA Graph replay timing microbenchmarks (both tiles_check pattern 0 and realistic DFlash2 mix)
            if (run_bench && (n_tok == 1 || n_tok == 4 || n_tok == 8)) {
                auto bench_pattern = [&](const char* pat_name, int route_pat) {
                    const auto ids = make_routing(n_tok, n_used, n_expert, route_pat, rng);
                    const auto tbl = pool.make_table(n_expert, 1, 1, ids[0]);
                    d_ids.put(ids.data(), ids.size());
                    d_table.put(tbl.data(), tbl.size());

                    auto measure_graph = [&](int ov) -> double {
                        srp::set_override(ov);
                        srp::reset_stats();
                        cudaGraph_t bg{};
                        cudaGraphExec_t be{};
                        check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
                        require(poly::poly_moe_fused_run(gu_type, d_type, a_g, stream.value), "bench capture failed");
                        check(cudaStreamEndCapture(stream.value, &bg));
                        check(cudaGraphInstantiate(&be, bg, 0));
                        if (ov == 1 && srp::arch_eligible(sm_major)) {
                            const srp::Stats bst = srp::snapshot_stats();
                            if (bst.gu_launches != 1u || bst.down_launches != 1u) {
                                throw std::runtime_error(std::string(label) + ": bench graph did not capture short_rows");
                            }
                        }

                        cudaEvent_t ev0{}, ev1{};
                        check(cudaEventCreate(&ev0));
                        check(cudaEventCreate(&ev1));
                        for (int w = 0; w < 8; ++w) check(cudaGraphLaunch(be, stream.value));
                        stream.sync();

                        constexpr int repeats = 64;
                        std::array<float, 5> ms{};
                        for (float& sample : ms) {
                            check(cudaEventRecord(ev0, stream.value));
                            for (int rep = 0; rep < repeats; ++rep) check(cudaGraphLaunch(be, stream.value));
                            check(cudaEventRecord(ev1, stream.value));
                            check(cudaEventSynchronize(ev1));
                            check(cudaEventElapsedTime(&sample, ev0, ev1));
                        }
                        std::sort(ms.begin(), ms.end());
                        check(cudaEventDestroy(ev0));
                        check(cudaEventDestroy(ev1));
                        check(cudaGraphExecDestroy(be));
                        check(cudaGraphDestroy(bg));
                        return static_cast<double>(ms[2]) * 1000.0 / repeats;
                    };

                    const double base_us = measure_graph(0);
                    const double short_us = measure_graph(1);
                    std::printf("short_rows %-12s %-8s gu=%2d dn=%2d n=%2d base_us=%7.2f short_us=%7.2f ratio=%.3fx\n",
                                label, pat_name, gu_type, d_type, n_tok, base_us, short_us,
                                (short_us > 0.0) ? (base_us / short_us) : 0.0);
                };

                bench_pattern("tiles0", 0);
                if (n_tok >= 4) bench_pattern("dflash2", 3);
            }

            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }

    poly::poly_moe_fused_set_force_group(-1);
    srp::set_override(-1);
}

void verify_misaligned_offset_and_input_fallback(std::mt19937& rng) {
    const int n_embd = 512, n_ff = 512, n_expert = 8, n_used = 4, n_tok = 4;
    const int rr = n_tok * n_used;
    const size_t gu_b = matrix_bytes(12, n_embd, n_ff);
    const size_t dn_b = matrix_bytes(14, n_ff, n_embd);

    // Test 1: up_off misaligned by +8 (<16B for Q4_K) and down_off misaligned by +2 (<4B for Q6_K).
    // Note: +8 and +2 are 2B-aligned so baseline moe_grouped.cu safely computes the reference.
    {
        const size_t up_off = gu_b + 8u;
        const size_t down_off = up_off + gu_b + 2u;
        const size_t total = down_off + dn_b;

        Stream stream;
        Inputs x(n_embd, n_tok, rng, stream);
        std::vector<uint8_t> host(total, 0);
        fill_random_matrix(host.data(), 12, n_embd, n_ff, rng);
        fill_random_matrix(host.data() + up_off, 12, n_embd, n_ff, rng);
        fill_random_matrix(host.data() + down_off, 14, n_ff, n_embd, rng);
        Device<uint8_t> blob(total);
        blob.put(host.data(), host.size());

        std::vector<const void*> tbl(static_cast<size_t>(n_expert), blob.ptr);
        Device<const void*> d_table(tbl.size());
        d_table.put(tbl.data(), tbl.size());
        const auto ids = make_routing(n_tok, n_used, n_expert, 0, rng);
        Device<int32_t> d_ids(ids.size());
        d_ids.put(ids.data(), ids.size());

        const size_t hq_row = strata::kernels::native_q8_1_bytes(n_ff, 1);
        Device<uint8_t> hq(hq_row * static_cast<size_t>(rr));
        Device<uint8_t> grp(poly::kPolyMoeGroupBytes);
        Device<float> out_ref(static_cast<size_t>(rr) * n_embd);
        Device<float> out_got(static_cast<size_t>(rr) * n_embd);

        poly::PolyMoeFusedArgs a{};
        a.table = d_table.ptr;
        a.ids = d_ids.ptr;
        a.up_off = up_off;
        a.down_off = down_off;
        a.xq = x.quantized.ptr;
        a.hq = hq.ptr;
        a.grp_buf = grp.ptr;
        a.grp_bytes = poly::kPolyMoeGroupBytes;
        a.clamp_limit = std::numeric_limits<float>::infinity();
        a.n_tok = n_tok;
        a.n_used = n_used;
        a.n_embd = n_embd;
        a.n_ff = n_ff;

        srp::set_override(0);
        a.out = out_ref.ptr;
        require(poly::poly_moe_fused_run(12, 14, a, stream.value), "misaligned ref failed");
        stream.sync();
        const auto ref = out_ref.get(out_ref.capacity);

        srp::set_override(1);
        srp::reset_stats();
        a.out = out_got.ptr;
        require(poly::poly_moe_fused_run(12, 14, a, stream.value), "misaligned cand failed");
        stream.sync();
        const srp::Stats st = srp::snapshot_stats();
        if (st.gu_launches != 0 || st.down_launches != 0 ||
            st.fallback_gu_launches != 1 || st.fallback_down_launches != 1) {
            throw std::runtime_error("misaligned offsets (+8/+2) did not safely fall back");
        }
        const auto got = out_got.get(out_got.capacity);
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
            throw std::runtime_error("misaligned offset fallback output mismatch");
        }
        srp::set_override(-1);
    }

    // Test 2: xq / hq misaligned by +4 (<16B input alignment) must safely fall back and stay bit-exact.
    {
        Stream stream;
        Inputs x(n_embd, n_tok, rng, stream);
        ExpertPool pool(12, 14, n_embd, n_ff, 4, rng, stream);
        const auto tbl = pool.make_table(n_expert, 0, 0, 0);
        Device<const void*> d_table(tbl.size());
        d_table.put(tbl.data(), tbl.size());
        const auto ids = make_routing(n_tok, n_used, n_expert, 0, rng);
        Device<int32_t> d_ids(ids.size());
        d_ids.put(ids.data(), ids.size());

        const size_t xq_bytes = x.stride * static_cast<size_t>(n_tok);
        const size_t hq_bytes = strata::kernels::native_q8_1_bytes(n_ff, 1) * static_cast<size_t>(rr);
        Device<uint8_t> xq_shifted(xq_bytes + 4u);
        Device<uint8_t> hq_shifted(hq_bytes + 4u);
        check(cudaMemcpyAsync(xq_shifted.ptr + 4u, x.quantized.ptr, xq_bytes, cudaMemcpyDeviceToDevice, stream.value));
        Device<uint8_t> grp(poly::kPolyMoeGroupBytes);
        Device<float> out_ref(static_cast<size_t>(rr) * n_embd);
        Device<float> out_got(static_cast<size_t>(rr) * n_embd);

        poly::PolyMoeFusedArgs a{};
        a.table = d_table.ptr;
        a.ids = d_ids.ptr;
        a.up_off = pool.gu_bytes;
        a.down_off = pool.down_off;
        a.xq = xq_shifted.ptr + 4u;
        a.hq = hq_shifted.ptr + 4u;
        a.grp_buf = grp.ptr;
        a.grp_bytes = poly::kPolyMoeGroupBytes;
        a.clamp_limit = std::numeric_limits<float>::infinity();
        a.n_tok = n_tok;
        a.n_used = n_used;
        a.n_embd = n_embd;
        a.n_ff = n_ff;

        srp::set_override(0);
        a.out = out_ref.ptr;
        require(poly::poly_moe_fused_run(12, 14, a, stream.value), "shifted-input ref failed");
        stream.sync();
        const auto ref = out_ref.get(out_ref.capacity);

        srp::set_override(1);
        srp::reset_stats();
        a.out = out_got.ptr;
        require(poly::poly_moe_fused_run(12, 14, a, stream.value), "shifted-input cand failed");
        stream.sync();
        const srp::Stats st = srp::snapshot_stats();
        if (st.gu_launches != 0 || st.down_launches != 0 ||
            st.fallback_gu_launches != 1 || st.fallback_down_launches != 1) {
            throw std::runtime_error("misaligned xq/hq (+4B) did not safely fall back");
        }
        const auto got = out_got.get(out_got.capacity);
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
            throw std::runtime_error("misaligned xq/hq fallback output mismatch");
        }
        srp::set_override(-1);
    }

    // Test 3: Verify host policy rejects sub-16-bit (+1B) offsets without launching.
    const uintptr_t aligned_addr = 0x100000u;
    require(!srp::gu_eligible(true, true, 12, 512, 512, 4, 4, gu_b + 1u, aligned_addr, aligned_addr),
            "+1B up_off must be declined by host policy");
    require(!srp::down_eligible(true, true, 14, 512, 512, 4, 4, 2u * gu_b + 1u, aligned_addr),
            "+1B down_off must be declined by host policy");
}

void verify_default_off_when_env_disabled(std::mt19937& rng) {
    if (srp::enabled()) return;
    const int n_embd = 512, n_ff = 512, n_expert = 8, n_used = 4, n_tok = 4;
    const int rr = n_tok * n_used;
    Stream stream;
    Inputs x(n_embd, n_tok, rng, stream);
    ExpertPool pool(12, 14, n_embd, n_ff, 4, rng, stream);
    const auto tbl = pool.make_table(n_expert, 0, 0, 0);
    Device<const void*> d_table(tbl.size());
    d_table.put(tbl.data(), tbl.size());
    const auto ids = make_routing(n_tok, n_used, n_expert, 0, rng);
    Device<int32_t> d_ids(ids.size());
    d_ids.put(ids.data(), ids.size());
    Device<uint8_t> hq(strata::kernels::native_q8_1_bytes(n_ff, 1) * static_cast<size_t>(rr));
    Device<uint8_t> grp(poly::kPolyMoeGroupBytes);
    Device<float> out(static_cast<size_t>(rr) * n_embd);

    poly::PolyMoeFusedArgs a{};
    a.table = d_table.ptr;
    a.ids = d_ids.ptr;
    a.up_off = pool.gu_bytes;
    a.down_off = pool.down_off;
    a.xq = x.quantized.ptr;
    a.hq = hq.ptr;
    a.out = out.ptr;
    a.grp_buf = grp.ptr;
    a.grp_bytes = poly::kPolyMoeGroupBytes;
    a.clamp_limit = std::numeric_limits<float>::infinity();
    a.n_tok = n_tok;
    a.n_used = n_used;
    a.n_embd = n_embd;
    a.n_ff = n_ff;

    srp::set_override(-1);
    srp::reset_stats();
    require(poly::poly_moe_fused_run(12, 14, a, stream.value), "default-off launch failed");
    stream.sync();
    const srp::Stats st = srp::snapshot_stats();
    if (st.gu_launches != 0 || st.down_launches != 0) {
        throw std::runtime_error("short_rows launched while MOE_TURBO_SHORT_ROWS is disabled");
    }
}

}  // namespace

int main() try {
    int dev = 0;
    check(cudaGetDevice(&dev));
    int major = 0, minor = 0, mp = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    check(cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev));

    const bool env_on = srp::enabled();
    std::printf("short_rows_check: device=%d sm=%d.%d mp=%d MOE_TURBO_SHORT_ROWS=%d\n",
                dev, major, minor, mp, env_on ? 1 : 0);

    std::mt19937 rng(0x40705408u);
    const float inf = std::numeric_limits<float>::infinity();

    // 1. Verify default OFF when MOE_TURBO_SHORT_ROWS != "1".
    verify_default_off_when_env_disabled(rng);

    // 2. Production Qwen4-35B-A3B UD-Q4_K_XL and Q4_K_Pure dimensions (2048x512, n_used=8, n_expert=256).
    run_parity_case("ud_q4k_q6k", 12, 14, 2048, 512, 256, 8, {1, 2, 3, 4, 5, 6, 7, 8, 12, 16},
                    inf, false, false, true, true, env_on, true, true, major, rng);
    run_parity_case("ud_q5k_q5k", 13, 13, 2048, 512, 256, 8, {1, 2, 4, 5, 8, 12},
                    inf, false, false, true, true, env_on, true, true, major, rng);
    run_parity_case("pure_q4k",   12, 12, 2048, 512, 256, 8, {1, 4, 5, 8, 12},
                    inf, false, false, true, true, env_on, true, true, major, rng);
    run_parity_case("sym_q6k",    14, 14, 2048, 512, 256, 8, {1, 4, 8},
                    inf, false, false, true, true, env_on, true, false, major, rng);

    // 3. Finite SwiGLU clamp + per-expert gate/up scales + force_group at n_tok=1 + multi-step DOWN (n_ff=1024) + wide K.
    run_parity_case("clamp_sc",   12, 14,  512,  512,  64, 8, {1, 4, 8},
                    7.0f, true, false, true, true, env_on, true, false, major, rng);
    run_parity_case("force_g1",   13, 13,  512,  512,  32, 8, {1},
                    inf, false, true, true, true, env_on, true, false, major, rng);
    run_parity_case("multi_d1k",  12, 14,  512, 1024,  32, 8, {1, 2, 4, 8},
                    inf, false, false, true, true, env_on, true, false, major, rng);
    run_parity_case("multi_d5k",  13, 13,  512, 1024,  32, 8, {1, 2, 4, 8},
                    inf, false, false, true, true, env_on, false, false, major, rng);
    run_parity_case("wide_4096",  12, 14, 4096,  512,  32, 8, {1, 4, 8},
                    inf, false, false, true, true, env_on, false, false, major, rng);

    // 4. Tail rows (n_embd=96 % 64 != 0) + partial eligibility (GU fallback / DN hit and vice versa).
    run_parity_case("tail_dn96",   8, 14,   96,  512,  32, 4, {1, 2, 4, 8},
                    inf, false, false, false, true, env_on, true, false, major, rng);
    run_parity_case("tail_dn96m",  8, 12,   96, 1024,  32, 4, {1, 2, 4, 8},
                    inf, false, false, false, true, env_on, false, false, major, rng);
    run_parity_case("partial_gu", 12,  8,  512,  512,  32, 4, {1, 4, 8},
                    inf, false, false, true, false, env_on, false, false, major, rng);

    // 5. Inapplicable shapes & unsupported formats must cleanly fall back and remain bit-exact.
    run_parity_case("odd_nb256",  12, 14,  256,  256,  32, 4, {1, 4, 8},
                    inf, false, false, false, false, env_on, false, false, major, rng);
    run_parity_case("unsup_q8",    8,  8,  512,  512,  32, 4, {1, 4},
                    inf, false, false, false, false, env_on, false, false, major, rng);
    run_parity_case("unsup_q3k",  11, 11,  512,  512,  32, 4, {1, 4},
                    inf, false, false, false, false, env_on, false, false, major, rng);

    // 6. Misaligned offsets and inputs must safely fall back and stay bit-exact.
    verify_misaligned_offset_and_input_fallback(rng);

    std::puts("short_rows_check: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "short_rows_check FAIL: %s\n", e.what());
    return 1;
}
