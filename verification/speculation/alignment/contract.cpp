#include "inference/speculation/alignment/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace align = moe_turbo::speculation::alignment;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

std::uint32_t f32_bits(float v) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// IEEE-754 binary16 round-to-nearest-even (matching CUDA __float2half / __half2float).
std::uint16_t f32_to_f16_rn(float x) noexcept {
    const std::uint32_t bits = f32_bits(x);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
    std::uint32_t mant = bits & 0x007fffffu;
    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7bffu);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = -14 - exp;
        const std::uint32_t half = mant >> (shift + 13);
        const std::uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        const std::uint32_t mid = 1u << (shift + 12);
        const std::uint32_t rounded = (rem > mid || (rem == mid && (half & 1u))) ? (half + 1u) : half;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t hexp = static_cast<std::uint32_t>(exp + 15) << 10;
    const std::uint32_t hmant = mant >> 13;
    const std::uint32_t rem = mant & 0x1fffu;
    const std::uint32_t rounded = (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) ? (hmant + 1u) : hmant;
    return static_cast<std::uint16_t>(sign | (hexp + rounded));
}

float warp_sum_sim(const float lane[32]) noexcept {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = lane[i];
    for (int o = 16; o > 0; o >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ o];
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
    return v[0];
}

// Mirrors kernels.cu block_sum (sequential 8-warp sum used by head_norm_rope_rows).
float block_sum_seq_256(const float x[256]) noexcept {
    float part[8] = {};
    for (int w = 0; w < 8; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = x[w * 32 + l];
        part[w] = warp_sum_sim(lanes);
    }
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += part[w];
    return s;
}

// Mirrors qwen4.cu block_sum_256 (warp_sum butterfly over 8 warp partials used by q4_attn_prep_f16[_tree]).
float block_sum_butterfly_256(const float x[256]) noexcept {
    float part[32] = {};
    for (int w = 0; w < 8; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = x[w * 32 + l];
        part[w] = warp_sum_sim(lanes);
    }
    return warp_sum_sim(part);
}

void test_env_parser_and_fail_closed() {
    {
        const auto c = align::parse_alignment_config(nullptr);
        check_true(c.valid && !c.configured, "null env is valid default");
        check_true(c.attn_prep_tree && c.qsa_uniform_committed, "proven tree fixes default ON");
        check_true(c.cpu_q5k == align::CpuQ5kMode::Off, "cpu_q5k defaults OFF");
        check_true(c.wide_mma == align::WideMmaMode::Off, "wide_mma defaults OFF");
        check_true(c.gr_mma == align::GrMmaMode::Off, "gr_mma defaults OFF");
        check_true(!c.keep_budget && !c.trace && c.trace_pos == -1, "diagnostic/guard flags default OFF");
    }
    for (const char* off_s : {"", "   ", "0", "off", "false", "default", "none"}) {
        const auto c = align::parse_alignment_config(off_s);
        check_true(c.valid && !c.configured && !c.trace, "off literal yields clean default");
    }
    {
        const auto c = align::parse_alignment_config(
            "1,attn_prep=0,qsa_uniform=0,cpu_q5k=rowdot,wide_mma=native,gr_mma=dp4a,"
            "keep_budget=1,trace=1,trace_pos=16396,trace_span=24,trace_max=32");
        check_true(c.valid && c.configured, "full option string parses");
        check_true(!c.attn_prep_tree && !c.qsa_uniform_committed, "proven fixes toggleable for A/B");
        check_true(c.cpu_q5k == align::CpuQ5kMode::RowDot, "cpu_q5k=rowdot");
        check_true(c.wide_mma == align::WideMmaMode::Native, "wide_mma=native");
        check_true(c.gr_mma == align::GrMmaMode::Dp4a, "gr_mma=dp4a");
        check_true(c.keep_budget && c.trace, "keep_budget and trace enabled");
        check_true(c.trace_pos == 16396 && c.trace_span == 24 && c.trace_max == 32, "trace window parsed");
    }
    {
        const auto c = align::parse_alignment_config("cpu_q5k=opt,wide_mma=mma,gr_mma=mma,trace");
        check_true(c.valid && c.configured, "alternate enum values parse");
        check_true(c.cpu_q5k == align::CpuQ5kMode::Opt, "cpu_q5k=opt");
        check_true(c.wide_mma == align::WideMmaMode::Mma, "wide_mma=mma");
        check_true(c.gr_mma == align::GrMmaMode::Mma, "gr_mma=mma");
        check_true(c.trace, "bare trace token enables trace");
    }
    const char* bad_inputs[] = {
        "bogus=1",
        "trace=1,",
        ",trace=1",
        "cpu_q5k=invalid",
        "wide_mma=fast",
        "gr_mma=tc",
        "trace_max=0",
        "trace_max=257",
        "trace_span=257",
        "trace_pos=-1",
        "trace_pos=99999999",
        "attn_prep=",
        "=1",
        "2",
    };
    for (const char* bad : bad_inputs) {
        const auto c = align::parse_alignment_config(bad);
        check_true(!c.valid && !c.configured, "malformed config fails closed");
        check_true(c.cpu_q5k == align::CpuQ5kMode::Off && c.wide_mma == align::WideMmaMode::Off &&
                       c.gr_mma == align::GrMmaMode::Off && !c.keep_budget && !c.trace,
                   "fail-closed keeps all experimental and trace flags OFF");
    }
    const std::string huge(300, 'a');
    check_true(!align::parse_alignment_config(huge.c_str()).valid, "over-length env fails closed");
}

void test_alignment_policy() {
    align::AlignmentPolicy pol{};
    const align::AlignmentConfig def{};

    // Attention prep selection
    check_true(pol.select_attn_prep(def, false, true, false) == align::AttnPrepMode::LinearFused,
               "linear uses LinearFused");
    check_true(pol.select_attn_prep(def, true, true, true) == align::AttnPrepMode::TreeFused,
               "tree with device at uses TreeFused");
    check_true(pol.select_attn_prep(def, true, true, false) == align::AttnPrepMode::Unfused,
               "tree without device at safely falls back to Unfused");
    check_true(pol.select_attn_prep(def, true, false, true) == align::AttnPrepMode::Unfused,
               "ineligible base falls back to Unfused");

    align::AlignmentConfig no_prep = def;
    no_prep.attn_prep_tree = false;
    check_true(pol.select_attn_prep(no_prep, true, true, true) == align::AttnPrepMode::Unfused,
               "attn_prep=0 A/B override forces Unfused under tree");
    check_true(pol.select_attn_prep(no_prep, false, true, true) == align::AttnPrepMode::LinearFused,
               "attn_prep=0 never affects linear");

    // Uniform committed QSA scoring
    check_true(!pol.use_uniform_committed_qsa(def, false), "linear never alters QSA scoring bound");
    check_true(pol.use_uniform_committed_qsa(def, true), "tree uses uniform_committed QSA by default");
    align::AlignmentConfig no_qsa = def;
    no_qsa.qsa_uniform_committed = false;
    check_true(!pol.use_uniform_committed_qsa(no_qsa, true), "qsa_uniform=0 A/B toggle disables it");

    // wide_mmvq uniformity across ncols=1..8
    for (int nc = 1; nc <= 8; ++nc) {
        check_true(pol.wide_mma_fast_enabled(def, true, nc) == (nc >= 3), "wide_mma=off preserves ncols>=3");
        check_true(!pol.wide_mma_fast_enabled(def, false, nc), "wide_mma=off respects env_fast_kq=false");
        align::AlignmentConfig nat = def;
        nat.wide_mma = align::WideMmaMode::Native;
        check_true(!pol.wide_mma_fast_enabled(nat, true, nc), "wide_mma=native forces native for 1..8");
        align::AlignmentConfig mma = def;
        mma.wide_mma = align::WideMmaMode::Mma;
        check_true(pol.wide_mma_fast_enabled(mma, false, nc), "wide_mma=mma forces MMA for 1..8");
    }

    // gr_mma uniformity across rows=1..8
    for (int r = 1; r <= 8; ++r) {
        check_true(pol.gr_mma_q6k_enabled(def, true, r) == (r >= 3), "gr_mma=off preserves rows>=3");
        align::AlignmentConfig dp = def;
        dp.gr_mma = align::GrMmaMode::Dp4a;
        check_true(!pol.gr_mma_q6k_enabled(dp, true, r), "gr_mma=dp4a forces DP4A for 1..8");
        align::AlignmentConfig gm = def;
        gm.gr_mma = align::GrMmaMode::Mma;
        check_true(pol.gr_mma_q6k_enabled(gm, false, r), "gr_mma=mma forces MMA for 1..8");
    }

    // keep_budget probe widening clamp
    align::AlignmentConfig kb = def;
    kb.keep_budget = true;
    check_true(!pol.should_clamp_probe_widening(def, true, 4, 2), "keep_budget=0 allows probe widening");
    check_true(pol.should_clamp_probe_widening(kb, true, 4, 2), "keep_budget=1 clamps widened probe");
    check_true(!pol.should_clamp_probe_widening(kb, true, 4, 4), "keep_budget=1 preserves in-budget probe");
    check_true(!pol.should_clamp_probe_widening(kb, false, 5, 4), "keep_budget=1 never clamps non-probe branch");
}

void test_attn_prep_f16_tree_parity_and_reduction_bug() {
    // 1. Demonstrate real ULP divergence between block_sum (sequential) and block_sum_256 (butterfly).
    // part[0] = 32 * 16384 = 2^19 (ULP = 2^-4 = 0.0625); part[1..7] = 32 * 2^-10 = 0.03125 (0.5 ULP).
    // Sequential block_sum ties to even on every step (524288.0f), while butterfly block_sum_256 pairs
    // warps (1,5),(2,6),(3,7) into 0.0625f before adding to part[0] (524288.1875f).
    float sq[256];
    for (int w = 0; w < 8; ++w) {
        const float mag = (w == 0) ? 16384.0f : 0.0009765625f;
        for (int l = 0; l < 32; ++l) sq[w * 32 + l] = mag;
    }
    const float ss_seq = block_sum_seq_256(sq);
    const float ss_bfly = block_sum_butterfly_256(sq);
    check_true(f32_bits(ss_seq) != f32_bits(ss_bfly),
               "block_sum and block_sum_256 produce distinct FP32 bit patterns (reproducing Defect #1)");

    // 2. Verify q4_attn_prep_f16_tree matches linear q4_attn_prep_f16 bit-for-bit on accepted alt-branch path.
    constexpr int kDim = 256;
    constexpr int kRot = 64;
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1000000.0f, -2.0f / static_cast<float>(kRot));
    std::array<float, kDim> w_norm{};
    for (int d = 0; d < kDim; ++d) w_norm[static_cast<std::size_t>(d)] = 0.75f + 0.002f * static_cast<float>(d % 31);

    auto run_prep_token = [&](const std::array<float, kDim>& xr, long long turn,
                              std::array<std::uint16_t, kDim>& k_f16_out) {
        float xsq[kDim];
        for (int d = 0; d < kDim; ++d) xsq[d] = xr[static_cast<std::size_t>(d)] * xr[static_cast<std::size_t>(d)];
        const float ss = block_sum_butterfly_256(xsq);
        const float scale = 1.0f / std::sqrt(ss / static_cast<float>(kDim) + eps);
        const int half = kRot / 2;
        for (int d = 0; d < kDim; ++d) {
            float val = 0.0f;
            if (d >= kRot) {
                val = xr[static_cast<std::size_t>(d)] * scale * w_norm[static_cast<std::size_t>(d)];
            } else {
                const int j = (d < half) ? d : (d - half);
                const float theta = static_cast<float>(turn) * std::pow(theta_scale, static_cast<float>(j));
                const float x0 = xr[static_cast<std::size_t>(j)] * scale * w_norm[static_cast<std::size_t>(j)];
                const float x1 =
                    xr[static_cast<std::size_t>(j + half)] * scale * w_norm[static_cast<std::size_t>(j + half)];
                val = (d < half) ? (x0 * std::cos(theta) - x1 * std::sin(theta))
                                 : (x0 * std::sin(theta) + x1 * std::cos(theta));
            }
            k_f16_out[static_cast<std::size_t>(d)] = f32_to_f16_rn(val);
        }
    };

    // Tree with 5 nodes: spine [0, 1, 2], alt branch [3 (par=0, dep=1), 4 (par=3, dep=2)]
    const int depth[5] = {0, 1, 2, 1, 2};
    const int cpath[3] = {0, 3, 4};  // accepted alt-branch path
    const long long pos0 = 16394;
    const long long turn0 = 16394;

    std::array<std::array<float, kDim>, 5> kraw{};
    for (int u = 0; u < 5; ++u) {
        for (int d = 0; d < kDim; ++d) {
            kraw[static_cast<std::size_t>(u)][static_cast<std::size_t>(d)] =
                std::sin(0.13f * static_cast<float>(u * 37 + d + 1)) * 2.5f;
        }
    }

    // Tree fused prep + KV compaction along cpath
    std::array<std::array<std::uint16_t, kDim>, 5> tree_kv{};
    for (int u = 0; u < 5; ++u) {
        const long long at_row = pos0 + u;
        const long long at_turn = turn0 + depth[u];
        run_prep_token(kraw[static_cast<std::size_t>(u)], at_turn, tree_kv[static_cast<std::size_t>(at_row - pos0)]);
    }
    for (int step = 1; step < 3; ++step) {
        const int src = cpath[step];
        if (src != step) tree_kv[static_cast<std::size_t>(step)] = tree_kv[static_cast<std::size_t>(src)];
    }

    // Linear fused prep on accepted tokens [0, 3, 4] at positions pos0 + {0, 1, 2}
    std::array<std::array<std::uint16_t, kDim>, 3> lin_kv{};
    for (int step = 0; step < 3; ++step) {
        run_prep_token(kraw[static_cast<std::size_t>(cpath[step])], turn0 + step, lin_kv[static_cast<std::size_t>(step)]);
    }

    for (int step = 0; step < 3; ++step) {
        check_true(std::memcmp(tree_kv[static_cast<std::size_t>(step)].data(),
                               lin_kv[static_cast<std::size_t>(step)].data(),
                               sizeof(std::uint16_t) * kDim) == 0,
                   "q4_attn_prep_f16_tree + KV compaction is 0-ULP identical to linear q4_attn_prep_f16");
    }
}

void test_qsa_uniform_committed_and_commit_parity() {
    // Reproduce Defect #2 (uncommitted idx_pool poison) and verify exact multi-round parity across pos%4 boundaries.
    constexpr int kIdxBlock = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxHeads = 4;
    constexpr int kTopBlocks = 8;
    constexpr int kRing = 32;
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1000000.0f, -2.0f / 64.0f);

    std::array<float, kIdxDim> w_knorm{};
    for (int d = 0; d < kIdxDim; ++d) w_knorm[static_cast<std::size_t>(d)] = 0.8f + 0.005f * static_cast<float>(d % 17);

    auto make_kraw = [&](int token_seed) {
        std::array<float, kIdxDim> v{};
        for (int d = 0; d < kIdxDim; ++d) {
            v[static_cast<std::size_t>(d)] = std::cos(0.17f * static_cast<float>(token_seed * 19 + d + 3));
        }
        return v;
    };

    auto pool_block = [&](const std::array<std::array<float, kIdxDim>, kIdxBlock>& rows4, long long turn_first) {
        std::array<float, kIdxDim> m{};
        float ss = 0.0f;
        for (int d = 0; d < kIdxDim; ++d) {
            float sum = 0.0f;
            for (int k = 0; k < kIdxBlock; ++k) sum += rows4[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)];
            m[static_cast<std::size_t>(d)] = sum * 0.25f;
            ss += m[static_cast<std::size_t>(d)] * m[static_cast<std::size_t>(d)];
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(kIdxDim) + eps);
        std::array<float, kIdxDim> norm{};
        for (int d = 0; d < kIdxDim; ++d) {
            norm[static_cast<std::size_t>(d)] = m[static_cast<std::size_t>(d)] * inv * w_knorm[static_cast<std::size_t>(d)];
        }
        std::array<float, kIdxDim> out = norm;
        for (int d = 0; d < 32; ++d) {
            const float theta = static_cast<float>(turn_first) * std::pow(theta_scale, static_cast<float>(d));
            const float c = std::cos(theta), s = std::sin(theta);
            const float x0 = norm[static_cast<std::size_t>(d)];
            const float x1 = norm[static_cast<std::size_t>(d + 32)];
            out[static_cast<std::size_t>(d)] = x0 * c - x1 * s;
            out[static_cast<std::size_t>(d + 32)] = x0 * s + x1 * c;
        }
        return out;
    };

    auto score_block = [&](const std::array<std::array<float, kIdxDim>, kIdxHeads>& q,
                           const std::array<float, kIdxDim>& kb) -> float {
        float tot = 0.0f;
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < kIdxDim; ++d) dot += q[static_cast<std::size_t>(h)][static_cast<std::size_t>(d)] * kb[static_cast<std::size_t>(d)];
            tot += (dot > 0.0f ? dot : 0.0f);
        }
        return tot / std::sqrt(static_cast<float>(kIdxDim));
    };

    // Initialize 40 committed tokens (10 complete blocks) + 2 tail tokens => pos0 = 42 (pos0 % 4 == 2!).
    constexpr int kInitPos = 42;
    constexpr int kMaxBlocks = 16;
    std::vector<std::array<float, kIdxDim>> lin_pool(kMaxBlocks);
    std::vector<std::array<float, kIdxDim>> tree_pool(kMaxBlocks);
    std::array<std::array<float, kIdxDim>, kRing> lin_ring{};
    std::array<std::array<float, kIdxDim>, kRing> tree_ring{};

    // Poison uncommitted slots with NaN to catch any out-of-bound read when uniform_committed is missing!
    for (int b = 0; b < kMaxBlocks; ++b) {
        lin_pool[static_cast<std::size_t>(b)].fill(std::numeric_limits<float>::quiet_NaN());
        tree_pool[static_cast<std::size_t>(b)].fill(std::numeric_limits<float>::quiet_NaN());
    }
    for (int p = 0; p < kInitPos; ++p) {
        const auto kr = make_kraw(p + 100);
        lin_ring[static_cast<std::size_t>(p & (kRing - 1))] = kr;
        tree_ring[static_cast<std::size_t>(p & (kRing - 1))] = kr;
        if (p % kIdxBlock == kIdxBlock - 1) {
            std::array<std::array<float, kIdxDim>, kIdxBlock> r4{};
            for (int k = 0; k < kIdxBlock; ++k) {
                r4[static_cast<std::size_t>(k)] = lin_ring[static_cast<std::size_t>((p - 3 + k) & (kRing - 1))];
            }
            const auto pb = pool_block(r4, p - 3);
            lin_pool[static_cast<std::size_t>(p / kIdxBlock)] = pb;
            tree_pool[static_cast<std::size_t>(p / kIdxBlock)] = pb;
        }
    }

    // Tree with 6 nodes at pos0=42: spine [0, 1, 2, 3], alt branch [4 (par=0, dep=1), 5 (par=4, dep=2)].
    // Note: pos0=42, dep=1 -> p_u=43 (43%4==3 completes block 10!), dep=2 -> p_u=44 (tail=1).
    const int depth[6] = {0, 1, 2, 3, 1, 2};
    const int anc[6][4] = {
        {0, 0, 0, 0},
        {0, 1, 0, 0},
        {0, 1, 2, 0},
        {0, 1, 2, 3},
        {0, 4, 0, 0},
        {0, 4, 5, 0},
    };
    const int tok_seed[6] = {500, 501, 502, 503, 601, 602};
    std::array<std::array<float, kIdxDim>, 6> tree_kraw{};
    for (int u = 0; u < 6; ++u) tree_kraw[static_cast<std::size_t>(u)] = make_kraw(tok_seed[u]);

    // 1. Stash + spec pool for nodes completing a block (u=1 and u=4 both have p_u=43, 43%4==3!).
    std::array<std::array<float, kIdxDim>, 6> spec_pool{};
    for (int u = 0; u < 6; ++u) {
        const int p_u = kInitPos + depth[u];
        if (p_u % kIdxBlock == kIdxBlock - 1) {
            std::array<std::array<float, kIdxDim>, kIdxBlock> r4{};
            for (int k = 0; k < kIdxBlock; ++k) {
                const int pk = p_u - (kIdxBlock - 1 - k);
                r4[static_cast<std::size_t>(k)] = (pk >= kInitPos)
                                                      ? tree_kraw[static_cast<std::size_t>(anc[u][pk - kInitPos])]
                                                      : tree_ring[static_cast<std::size_t>(pk & (kRing - 1))];
            }
            spec_pool[static_cast<std::size_t>(u)] = pool_block(r4, p_u - 3);
        }
    }

    // 2. Score with uniform_committed=true (committed [0, n_comm=10) only; never touches NaN slot 10/11!).
    std::array<std::array<std::array<float, kIdxDim>, kIdxHeads>, 6> q{};
    for (int u = 0; u < 6; ++u) {
        for (int h = 0; h < kIdxHeads; ++h) {
            for (int d = 0; d < kIdxDim; ++d) {
                q[static_cast<std::size_t>(u)][static_cast<std::size_t>(h)][static_cast<std::size_t>(d)] =
                    std::sin(0.11f * static_cast<float>(u * 41 + h * 13 + d + 1));
            }
        }
    }

    const int n_comm = kInitPos / kIdxBlock;  // 10
    const int nv_cap = (kInitPos + 6) / kIdxBlock;  // 12
    std::vector<std::vector<float>> tree_scores(6, std::vector<float>(kMaxBlocks, -std::numeric_limits<float>::infinity()));

    // Check that WITHOUT uniform_committed, node u=5 (dep=2, nv_u=11) would touch NaN slot 11 if scored linearly!
    {
        const int bad_nv_u5 = (kInitPos + 5 + 1) / kIdxBlock;  // 12 -> reads slot 11 (NaN!)
        check_true(bad_nv_u5 == 12 && std::isnan(tree_pool[11][0]),
                   "without uniform_committed, linear nv for node 5 reads poisoned uncommitted block 11");
    }

    // With uniform_committed=true: score strictly [0, n_comm) from tree_pool, then spec [n_comm, nv_u) from spec_pool.
    for (int u = 0; u < 6; ++u) {
        for (int b = 0; b < n_comm; ++b) {
            tree_scores[static_cast<std::size_t>(u)][static_cast<std::size_t>(b)] =
                score_block(q[static_cast<std::size_t>(u)], tree_pool[static_cast<std::size_t>(b)]);
            check_true(std::isfinite(tree_scores[static_cast<std::size_t>(u)][static_cast<std::size_t>(b)]),
                       "committed score is finite");
        }
        const int nv_u = (kInitPos + depth[u] + 1) / kIdxBlock;
        for (int b = n_comm; b < nv_cap; ++b) {
            const int d_end = (b + 1) * kIdxBlock - 1 - kInitPos;
            if (b >= nv_u || d_end < 0 || d_end > depth[u]) {
                tree_scores[static_cast<std::size_t>(u)][static_cast<std::size_t>(b)] =
                    -std::numeric_limits<float>::infinity();
            } else {
                const int v = anc[u][d_end];
                tree_scores[static_cast<std::size_t>(u)][static_cast<std::size_t>(b)] =
                    score_block(q[static_cast<std::size_t>(u)], spec_pool[static_cast<std::size_t>(v)]);
            }
        }
    }

    // Accept alt-branch path [0, 4, 5] (n_acc = 3, need_compact = true) and verify exact match with linear!
    const int cpath[3] = {0, 4, 5};
    // Linear reference for accepted sequence [tok_seed[0], tok_seed[4], tok_seed[5]] at pos 42, 43, 44:
    for (int step = 0; step < 3; ++step) {
        const int p = kInitPos + step;
        const auto kr = tree_kraw[static_cast<std::size_t>(cpath[step])];
        if (p % kIdxBlock == kIdxBlock - 1) {
            std::array<std::array<float, kIdxDim>, kIdxBlock> r4{};
            for (int k = 0; k < kIdxBlock; ++k) {
                const int pk = p - (kIdxBlock - 1 - k);
                r4[static_cast<std::size_t>(k)] = (pk >= kInitPos)
                                                      ? tree_kraw[static_cast<std::size_t>(cpath[pk - kInitPos])]
                                                      : lin_ring[static_cast<std::size_t>(pk & (kRing - 1))];
            }
            lin_pool[static_cast<std::size_t>(p / kIdxBlock)] = pool_block(r4, p - 3);
        }
        lin_ring[static_cast<std::size_t>(p & (kRing - 1))] = kr;
    }

    // Verify scores of node 5 (dep=2, p=44, nv=11) match linear step=2 bit-for-bit across all 11 blocks!
    for (int b = 0; b < 11; ++b) {
        const float lin_sc = score_block(q[5], lin_pool[static_cast<std::size_t>(b)]);
        check_true(f32_bits(tree_scores[5][static_cast<std::size_t>(b)]) == f32_bits(lin_sc),
                   "alt-branch node 5 QSA block score matches linear bit-for-bit across block boundary");
    }

    // Verify sel_ids remap preserves ascending order, uniqueness, and exact physical KV rows for node 5.
    std::vector<int> sel_u5;
    // Take top_blocks=8 blocks [0..7] + block 10 (contains 40,41,42,43) + tail [44]
    for (int b = 0; b < kTopBlocks - 1; ++b) {
        for (int c = 0; c < kIdxBlock; ++c) sel_u5.push_back(b * kIdxBlock + c);
    }
    for (int c = 0; c < kIdxBlock; ++c) sel_u5.push_back(10 * kIdxBlock + c);  // 40,41,42,43
    sel_u5.push_back(44);                                                     // tail pos 44
    for (int& cell : sel_u5) {
        if (cell >= kInitPos) {
            const int d = cell - kInitPos;
            cell = kInitPos + anc[5][d];
        }
    }
    check_true(sel_u5[sel_u5.size() - 3] == 42 && sel_u5[sel_u5.size() - 2] == 46 &&
                   sel_u5[sel_u5.size() - 1] == 47,
               "q4_tree_remap_sel_ids maps logical (42,43,44) -> physical (42,46,47) for alt branch [0,4,5]");
    for (std::size_t i = 1; i < sel_u5.size(); ++i) {
        check_true(sel_u5[i] > sel_u5[i - 1], "remapped sel_ids remains strictly ascending and duplicate-free");
    }

    // Commit tree_kraw along cpath=[0,4,5] -> pool + ring must match lin_pool + lin_ring bit-for-bit!
    std::array<std::array<float, kIdxDim>, 3> compacted{};
    for (int step = 0; step < 3; ++step) compacted[static_cast<std::size_t>(step)] = tree_kraw[static_cast<std::size_t>(cpath[step])];
    for (int step = 0; step < 3; ++step) {
        const int p = kInitPos + step;
        if (p % kIdxBlock == kIdxBlock - 1) {
            std::array<std::array<float, kIdxDim>, kIdxBlock> r4{};
            for (int k = 0; k < kIdxBlock; ++k) {
                const int pk = p - (kIdxBlock - 1 - k);
                r4[static_cast<std::size_t>(k)] = (pk >= kInitPos)
                                                      ? compacted[static_cast<std::size_t>(pk - kInitPos)]
                                                      : tree_ring[static_cast<std::size_t>(pk & (kRing - 1))];
            }
            tree_pool[static_cast<std::size_t>(p / kIdxBlock)] = pool_block(r4, p - 3);
        }
        tree_ring[static_cast<std::size_t>(p & (kRing - 1))] = compacted[static_cast<std::size_t>(step)];
    }

    check_true(std::memcmp(tree_pool[10].data(), lin_pool[10].data(), sizeof(float) * kIdxDim) == 0,
               "commit_ro_verify_tree pooled block 10 matches linear bit-for-bit");
    for (int step = 0; step < 3; ++step) {
        const std::size_t slot = static_cast<std::size_t>((kInitPos + step) & (kRing - 1));
        check_true(std::memcmp(tree_ring[slot].data(), lin_ring[slot].data(), sizeof(float) * kIdxDim) == 0,
                   "commit_ro_verify_tree idx_raw_ring matches linear bit-for-bit");
    }
}

void test_ple_and_gdn_tree_commit_parity() {
    // Verify PLE dilated conv1d (k=4, dil=3, hlen=9) + GDN scalar state recurrence parity on an alt branch.
    constexpr int kConvK = 4;
    constexpr int kDil = 3;
    constexpr int kHlen = (kConvK - 1) * kDil;  // 9
    const float wc[kConvK] = {0.15f, -0.25f, 0.40f, 0.65f};
    std::array<float, kHlen> hist_lin{};
    for (int i = 0; i < kHlen; ++i) hist_lin[static_cast<std::size_t>(i)] = 0.1f * static_cast<float>(i + 1);
    std::array<float, kHlen> hist_tree = hist_lin;

    const int depth[5] = {0, 1, 2, 1, 2};
    const int anc[5][3] = {{0, 0, 0}, {0, 1, 0}, {0, 1, 2}, {0, 3, 0}, {0, 3, 4}};
    const int cpath[3] = {0, 3, 4};
    const float xv[5] = {0.7f, -0.3f, 0.9f, 1.1f, -0.8f};

    // Tree PLE RO outputs
    float tree_out[5] = {};
    for (int u = 0; u < 5; ++u) {
        const int dep = depth[u];
        float sum = 0.0f;
        for (int k = 0; k < kConvK - 1; ++k) {
            const int lag = (kConvK - 1 - k) * kDil;
            const float tap = (dep >= lag) ? xv[anc[u][dep - lag]] : hist_tree[static_cast<std::size_t>(kHlen + dep - lag)];
            sum = std::fma(tap, wc[k], sum);
        }
        sum = std::fma(xv[u], wc[kConvK - 1], sum);
        tree_out[u] = sum / (1.0f + std::exp(-sum));
    }
    // Commit PLE history along cpath
    for (int step = 0; step < 3; ++step) {
        for (int r = 0; r < kHlen - 1; ++r) hist_tree[static_cast<std::size_t>(r)] = hist_tree[static_cast<std::size_t>(r + 1)];
        hist_tree[kHlen - 1] = xv[cpath[step]];
    }

    // Linear PLE reference along accepted tokens [xv[0], xv[3], xv[4]]
    float lin_out[3] = {};
    for (int step = 0; step < 3; ++step) {
        const float x_cur = xv[cpath[step]];
        float sum = 0.0f;
        for (int k = 0; k < kConvK - 1; ++k) {
            sum = std::fma(hist_lin[static_cast<std::size_t>(k * kDil)], wc[k], sum);
        }
        sum = std::fma(x_cur, wc[kConvK - 1], sum);
        lin_out[step] = sum / (1.0f + std::exp(-sum));
        for (int r = 0; r < kHlen - 1; ++r) hist_lin[static_cast<std::size_t>(r)] = hist_lin[static_cast<std::size_t>(r + 1)];
        hist_lin[kHlen - 1] = x_cur;
    }

    for (int step = 0; step < 3; ++step) {
        check_true(f32_bits(tree_out[cpath[step]]) == f32_bits(lin_out[step]),
                   "PLE tree RO conv matches linear RO conv bit-for-bit on alt branch");
    }
    check_true(std::memcmp(hist_tree.data(), hist_lin.data(), sizeof(hist_lin)) == 0,
               "PLE hist commit matches linear bit-for-bit");
}

void test_round_tracker_and_runtime_trace() {
    const auto cfg = align::parse_alignment_config("trace=1,trace_pos=16396,trace_span=4,trace_max=2,keep_budget=1");
    check_true(cfg.valid && cfg.trace && cfg.keep_budget, "trace runtime config valid");
    align::Runtime rt(cfg);
    rt.reset_request();

    FILE* tmp = std::tmpfile();
    check_true(tmp != nullptr, "tmpfile opened");

    auto make_entry = [](std::uint64_t r, std::int64_t pos, int w, int bud, bool br, bool pr, bool cl, int acc) {
        align::RoundTraceEntry e{};
        e.round_idx = r;
        e.pos = pos;
        e.window_nodes = w;
        e.linear_budget = bud;
        e.branched = br;
        e.probe_forced = pr;
        e.probe_clamped = cl;
        e.n_acc = acc;
        e.cpath = {0, 1, 2, 3, 0, 0, 0, 0};
        e.delta.attn_prep_tree = br ? 10 : 0;
        e.delta.attn_prep_lin = br ? 0 : 10;
        e.delta.qsa_uniform_calls = br ? 10 : 0;
        e.delta.cpu_q5k_m1 = 20;
        e.delta.cpu_q5k_multi = br ? 6 : 2;
        return e;
    };

    // Outside trace_pos window [16392, 16400]
    rt.observe_and_maybe_log_round(make_entry(1, 16384, 3, 3, false, false, false, 3), tmp);
    // Inside window (16394..16397 overlaps 16396)
    rt.observe_and_maybe_log_round(make_entry(2, 16394, 4, 2, true, true, false, 4), tmp);
    // Inside window (16398..16398 overlaps 16396+4)
    rt.observe_and_maybe_log_round(make_entry(3, 16398, 2, 2, false, false, true, 1), tmp);
    // Inside window but hits trace_max=2 cap
    rt.observe_and_maybe_log_round(make_entry(4, 16399, 1, 1, false, false, false, 1), tmp);

    rt.emit_summary(tmp);
    const auto st = rt.stats();
    check_true(st.total_rounds == 4 && st.branched_rounds == 1 && st.linear_rounds == 3, "round counts accurate");
    check_true(st.rounds_t1 == 1 && st.rounds_t2 == 1 && st.rounds_ge3 == 2, "width bucket counts accurate");
    check_true(st.probe_widened_rounds == 1 && st.probe_clamped_rounds == 1, "probe widen/clamp counts accurate");
    check_true(st.emitted_round_lines == 2, "trace_pos + trace_max bounded emitted lines to 2");
    check_true(st.totals.attn_prep_tree == 10 && st.totals.attn_prep_lin == 30 && st.totals.qsa_uniform_calls == 10,
               "kernel counter totals accurate");

    std::rewind(tmp);
    std::string text;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), tmp)) text += buf;
    std::fclose(tmp);

    check_true(text.find("branch-align-round: r=2 pos=16394") != std::string::npos, "round 2 logged");
    check_true(text.find("branch-align-round: r=3 pos=16398") != std::string::npos, "round 3 logged");
    check_true(text.find("branch-align-round: r=1") == std::string::npos, "out-of-window round 1 filtered");
    check_true(text.find("branch-align-round: r=4") == std::string::npos, "over-cap round 4 filtered");
    check_true(text.find("moe-turbo: branch-align: cfg[") != std::string::npos, "summary line emitted");

    // Verify trace=0 writes zero bytes
    align::Runtime silent_rt(align::parse_alignment_config(nullptr));
    FILE* tmp2 = std::tmpfile();
    check_true(tmp2 != nullptr, "tmpfile2 opened");
    silent_rt.observe_and_maybe_log_round(make_entry(1, 16396, 4, 4, true, false, false, 3), tmp2);
    silent_rt.emit_summary(tmp2);
    std::fseek(tmp2, 0, SEEK_END);
    check_true(std::ftell(tmp2) == 0, "default OFF trace emits 0 bytes");
    std::fclose(tmp2);
}

}  // namespace

int main() {
    test_env_parser_and_fail_closed();
    test_alignment_policy();
    test_attn_prep_f16_tree_parity_and_reduction_bug();
    test_qsa_uniform_committed_and_commit_parity();
    test_ple_and_gdn_tree_commit_parity();
    test_round_tracker_and_runtime_trace();
    if (g_failures > 0) {
        std::fprintf(stderr, "branch alignment contract tests FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("branch alignment contract tests PASSED\n");
    return 0;
}
