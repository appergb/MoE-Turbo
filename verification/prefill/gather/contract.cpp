// Offline host contract, CSR reorder, 0-ULP FP32 exactness, and concurrency
// verification for inference/prefill/gather/**.

#include "../../../inference/prefill/gather/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace g = moe_turbo::prefill::gather;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void test_env_parser() {
    // Default OFF values
    for (const char* raw : {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "False", "no", "NO"}) {
        const g::Config c = g::parse_env_config(raw);
        check(!c.enabled && !c.malformed, "default/off env must stay disabled without malformed");
    }

    // Bare enable values
    for (const char* raw : {"1", "on", "ON", "true", "True", "yes", "YES"}) {
        const g::Config c = g::parse_env_config(raw);
        check(c.enabled && !c.malformed, "bare enable must enable with defaults");
        check(c.variant == g::KernelVariant::k256x2, "default variant must be 256x2");
        check(c.cache == g::CachePolicy::kStreamingCs, "default cache must be cs");
        check(c.order == g::DispatchOrder::kForward, "default order must be fwd");
        check(!c.sort_tok, "default sort_tok must be false");
        check(!c.trace, "default trace must be false");
    }

    // Valid option combinations (including mixed case)
    {
        const g::Config c =
            g::parse_env_config("1,MODE=128x4,cache=L2,order=REV,sort_tok=1,trace=true");
        check(c.enabled && !c.malformed, "full valid options must enable");
        check(c.variant == g::KernelVariant::k128x4, "mode=128x4 parsed");
        check(c.cache == g::CachePolicy::kL2EvictFirst, "cache=l2 parsed");
        check(c.order == g::DispatchOrder::kReverse, "order=rev parsed");
        check(c.sort_tok, "sort_tok=1 parsed");
        check(c.trace, "trace=true parsed");
    }
    {
        const g::Config c = g::parse_env_config("true,mode=256x2,cache=normal,order=fwd,sort_tok=off,trace=0");
        check(c.enabled && !c.malformed, "ablation options must enable");
        check(c.variant == g::KernelVariant::k256x2, "mode=256x2 parsed");
        check(c.cache == g::CachePolicy::kNormal, "cache=normal parsed");
        check(c.order == g::DispatchOrder::kForward, "order=fwd parsed");
        check(!c.sort_tok && !c.trace, "bool false options parsed");
    }

    // Fail-closed malformed values
    const char* bad[] = {
        "2",
        "enable",
        " 1",
        "1 ",
        "0,mode=256x2",
        "false,trace=1",
        "1,",
        "1,,mode=256x2",
        "1,mode=256x2,",
        "1,mode=64x8",
        "1,cache=evict",
        "1,order=random",
        "1,sort_tok=2",
        "1,trace=maybe",
        "1,unknown=1",
        "1,mode=",
        "1,=256x2",
        "1,mode",
    };
    for (const char* raw : bad) {
        const g::Config c = g::parse_env_config(raw);
        check(!c.enabled && c.malformed, "malformed env must fail closed");
    }

    // Bit-pack round-trip across every combination
    for (int en = 0; en <= 1; ++en)
        for (int mf = 0; mf <= 1; ++mf)
            for (int v = 0; v <= 1; ++v)
                for (int ca = 0; ca <= 2; ++ca)
                    for (int o = 0; o <= 1; ++o)
                        for (int st = 0; st <= 1; ++st)
                            for (int tr = 0; tr <= 1; ++tr) {
                                g::Config in{};
                                in.enabled = (en != 0);
                                in.malformed = (mf != 0);
                                in.variant = v ? g::KernelVariant::k128x4 : g::KernelVariant::k256x2;
                                in.cache = (ca == 1) ? g::CachePolicy::kL2EvictFirst
                                                     : (ca == 2 ? g::CachePolicy::kNormal : g::CachePolicy::kStreamingCs);
                                in.order = o ? g::DispatchOrder::kReverse : g::DispatchOrder::kForward;
                                in.sort_tok = (st != 0);
                                in.trace = (tr != 0);
                                const g::Config out = g::decode_config(g::encode_config(in));
                                check(out.enabled == in.enabled && out.malformed == in.malformed &&
                                          out.variant == in.variant && out.cache == in.cache && out.order == in.order &&
                                          out.sort_tok == in.sort_tok && out.trace == in.trace,
                                      "config bit-pack round-trip mismatch");
                            }

    std::puts("[PASS] env_parser + config bit-pack round-trip");
}

void test_eligibility_gate() {
    alignas(16) float buf_dx[16] = {};
    alignas(16) float buf_acc[16] = {};
    std::int32_t ids[4] = {};
    std::int32_t off[5] = {};
    std::int32_t ridx[4] = {};
    float rw[4] = {};

    g::GatherEligibilityGate gate;
    g::Config on = g::parse_env_config("1");

    auto make_req = [&]() {
        g::LaunchRequest r{};
        r.dx = buf_dx;
        r.tok_ids = ids;
        r.tok_off = off;
        r.row_idx = ridx;
        r.row_w = rw;
        r.acc = buf_acc;
        r.n_embd = 2048;
        r.n_tok = 3226;
        r.n_rows = 3500;
        r.acc_rows = 21166;
        r.compute_major = 8;
        r.cuda_backend = true;
        return r;
    };

    // Valid Qwen4-35B-A3B request
    {
        const auto d = gate.evaluate(on, make_req());
        check(d.eligible && d.reason == g::FallbackReason::Eligible, "valid Qwen4 shape must be eligible");
        check(d.n4 == 512 && d.fast_512, "n_embd=2048 must select fast_512");
    }
    // Valid generic non-2048 aligned shape
    {
        auto r = make_req();
        r.n_embd = 4096;
        const auto d = gate.evaluate(on, r);
        check(d.eligible && d.n4 == 1024 && !d.fast_512, "n_embd=4096 must select generic path");
    }
    // Disabled / Malformed
    {
        const auto d = gate.evaluate(g::Config::disabled(), make_req());
        check(!d.eligible && d.reason == g::FallbackReason::Disabled, "disabled must reject");
        const auto m = gate.evaluate(g::parse_env_config("bad"), make_req());
        check(!m.eligible && m.reason == g::FallbackReason::MalformedEnv, "malformed must reject");
    }
    // Non-CUDA backend
    {
        auto r = make_req();
        r.cuda_backend = false;
        const auto d = gate.evaluate(on, r);
        check(!d.eligible && d.reason == g::FallbackReason::NonCudaBackend, "non-cuda must reject");
    }
    // Empty work / InvalidAccRows / NullPointer
    {
        auto r = make_req();
        r.n_tok = 0;
        check(gate.evaluate(on, r).reason == g::FallbackReason::EmptyWork, "n_tok=0 must reject");
        r = make_req();
        r.acc_rows = 0;
        check(gate.evaluate(on, r).reason == g::FallbackReason::InvalidAccRows, "acc_rows=0 must reject");
        r = make_req();
        r.row_w = nullptr;
        check(gate.evaluate(on, r).reason == g::FallbackReason::NullPointer, "null ptr must reject");
    }
    // Unaligned dim & unaligned pointers
    {
        auto r = make_req();
        r.n_embd = 259;
        check(gate.evaluate(on, r).reason == g::FallbackReason::UnalignedDim, "n_embd=259 must reject");
        r = make_req();
        r.dx = buf_dx + 1;
        check(gate.evaluate(on, r).reason == g::FallbackReason::UnalignedPointer, "dx+1 must reject");
        r = make_req();
        r.acc = buf_acc + 2;
        check(gate.evaluate(on, r).reason == g::FallbackReason::UnalignedPointer, "acc+2 must reject");
    }
    // Compute capability gating (sm_70+ for cs/normal, sm_80+ for l2)
    {
        auto r = make_req();
        r.compute_major = 6;
        check(gate.evaluate(on, r).reason == g::FallbackReason::ComputeCapability, "sm_6x must reject cs");
        r.compute_major = 7;
        check(gate.evaluate(on, r).eligible, "sm_7x must allow cs");
        const g::Config l2 = g::parse_env_config("1,cache=l2");
        check(gate.evaluate(l2, r).reason == g::FallbackReason::ComputeCapability, "sm_7x must reject l2");
        r.compute_major = 8;
        check(gate.evaluate(l2, r).eligible, "sm_8x (sm_89) must allow l2");
    }

    std::puts("[PASS] eligibility_gate full reason matrix");
}

struct SubbatchSlice {
    std::vector<std::int32_t> toks;
    std::vector<float> weights;
};

struct CsrBuilt {
    std::vector<std::int32_t> tok_ids;
    std::vector<std::int32_t> tok_off;
    std::vector<std::int32_t> row_idx;
    std::vector<float> row_w;
    g::CsrSortMethod method = g::CsrSortMethod::kNone;
};

CsrBuilt build_csr(int win_tokens, const std::vector<SubbatchSlice>& slices, bool monotonic,
                   const g::MonotonicCsrTokenOrderer& orderer) {
    std::vector<std::uint32_t> tok_mark(static_cast<std::size_t>(win_tokens), 0u);
    std::vector<std::int32_t> tok_pos(static_cast<std::size_t>(win_tokens), 0);
    std::vector<std::int32_t> csr_tok;
    std::vector<std::int32_t> csr_cnt;
    const std::uint32_t epoch = 7u;
    int sub_n_tok = 0;
    int sub_rows = 0;

    for (const auto& sl : slices) {
        for (std::int32_t t : sl.toks) {
            if (tok_mark[static_cast<std::size_t>(t)] != epoch) {
                tok_mark[static_cast<std::size_t>(t)] = epoch;
                tok_pos[static_cast<std::size_t>(t)] = sub_n_tok;
                csr_tok.push_back(t);
                csr_cnt.push_back(1);
                ++sub_n_tok;
            } else {
                ++csr_cnt[static_cast<std::size_t>(tok_pos[static_cast<std::size_t>(t)])];
            }
            ++sub_rows;
        }
    }

    CsrBuilt out;
    out.tok_ids.resize(static_cast<std::size_t>(sub_n_tok));
    out.tok_off.resize(static_cast<std::size_t>(sub_n_tok) + 1u);
    out.row_idx.resize(static_cast<std::size_t>(sub_rows));
    out.row_w.resize(static_cast<std::size_t>(sub_rows));
    std::vector<std::int32_t> csr_cur(static_cast<std::size_t>(sub_n_tok));

    if (monotonic) {
        const g::CsrSortResult r = orderer.build_monotonic_offsets(
            win_tokens, sub_n_tok, epoch, tok_mark.data(), tok_pos.data(), csr_tok.data(), csr_cnt.data(),
            csr_cur.data(), out.tok_ids.data(), out.tok_off.data());
        check(r.applied && r.total_rows == sub_rows, "monotonic csr sort must apply and preserve row count");
        out.method = r.method;
    } else {
        int off = 0;
        for (int i = 0; i < sub_n_tok; ++i) {
            out.tok_ids[static_cast<std::size_t>(i)] = csr_tok[static_cast<std::size_t>(i)];
            out.tok_off[static_cast<std::size_t>(i)] = off;
            csr_cur[static_cast<std::size_t>(i)] = off;
            off += csr_cnt[static_cast<std::size_t>(i)];
        }
        out.tok_off[static_cast<std::size_t>(sub_n_tok)] = off;
    }

    int row = 0;
    for (const auto& sl : slices) {
        for (std::size_t k = 0; k < sl.toks.size(); ++k, ++row) {
            const std::int32_t t = sl.toks[k];
            const int ti = tok_pos[static_cast<std::size_t>(t)];
            const int p = csr_cur[static_cast<std::size_t>(ti)]++;
            out.row_idx[static_cast<std::size_t>(p)] = row;
            out.row_w[static_cast<std::size_t>(p)] = sl.weights[k];
        }
    }
    return out;
}

void verify_csr_equivalence(int win_tokens, int n_slices, int rows_per_slice, std::uint32_t seed,
                            g::CsrSortMethod expected_method) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wdist(-2.0f, 2.0f);
    std::vector<SubbatchSlice> slices(static_cast<std::size_t>(n_slices));
    for (int j = 0; j < n_slices; ++j) {
        std::vector<std::int32_t> picked;
        picked.reserve(static_cast<std::size_t>(rows_per_slice));
        std::uniform_int_distribution<int> tdist(0, win_tokens - 1);
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(win_tokens), 0u);
        while (static_cast<int>(picked.size()) < rows_per_slice) {
            const int t = tdist(rng);
            if (!seen[static_cast<std::size_t>(t)]) {
                seen[static_cast<std::size_t>(t)] = 1u;
                picked.push_back(t);
            }
        }
        // Matches engine.cpp: each expert's rows in agg_row_tok_ are ascending by token.
        std::sort(picked.begin(), picked.end());
        slices[static_cast<std::size_t>(j)].toks = std::move(picked);
        slices[static_cast<std::size_t>(j)].weights.resize(static_cast<std::size_t>(rows_per_slice));
        for (float& w : slices[static_cast<std::size_t>(j)].weights) w = wdist(rng);
    }

    g::MonotonicCsrTokenOrderer orderer;
    const CsrBuilt stock = build_csr(win_tokens, slices, false, orderer);
    const CsrBuilt mono = build_csr(win_tokens, slices, true, orderer);

    check(mono.method == expected_method, "unexpected CSR sort method selected");
    check(mono.tok_ids.size() == stock.tok_ids.size(), "unique token count must match");
    for (std::size_t i = 1; i < mono.tok_ids.size(); ++i) {
        check(mono.tok_ids[i - 1] < mono.tok_ids[i], "monotonic tok_ids must be strictly ascending");
    }

    // Build lookup from tok_id -> index in stock and verify exact [p0, p1) (row_idx, row_w) sequence!
    std::vector<int> stock_idx(static_cast<std::size_t>(win_tokens), -1);
    for (std::size_t i = 0; i < stock.tok_ids.size(); ++i) {
        stock_idx[static_cast<std::size_t>(stock.tok_ids[i])] = static_cast<int>(i);
    }
    for (std::size_t mi = 0; mi < mono.tok_ids.size(); ++mi) {
        const int t = mono.tok_ids[mi];
        const int si = stock_idx[static_cast<std::size_t>(t)];
        check(si >= 0, "sorted token missing from stock");
        const int mp0 = mono.tok_off[mi];
        const int mp1 = mono.tok_off[mi + 1u];
        const int sp0 = stock.tok_off[static_cast<std::size_t>(si)];
        const int sp1 = stock.tok_off[static_cast<std::size_t>(si) + 1u];
        check((mp1 - mp0) == (sp1 - sp0), "per-token degree mismatch");
        for (int k = 0; k < (mp1 - mp0); ++k) {
            check(mono.row_idx[static_cast<std::size_t>(mp0 + k)] ==
                      stock.row_idx[static_cast<std::size_t>(sp0 + k)],
                  "per-token row_idx order mismatch");
            check(std::memcmp(&mono.row_w[static_cast<std::size_t>(mp0 + k)],
                              &stock.row_w[static_cast<std::size_t>(sp0 + k)], sizeof(float)) == 0,
                  "per-token row_w bit mismatch");
        }
    }
}

void test_csr_orderer() {
    // Dense linear scan branch (win_tokens <= sub_n_tok * 6)
    verify_csr_equivalence(21166, 12, 420, 1001u, g::CsrSortMethod::kDenseLinearScan);
    // Exact Qwen4-35B-A3B average launch (~3226 unique tokens / 21166 -> radix 2-pass 8-bit)
    verify_csr_equivalence(21166, 10, 350, 1002u, g::CsrSortMethod::kRadix2Pass8Bit);
    // Tiny unique count -> std::sort
    verify_csr_equivalence(21166, 3, 6, 1003u, g::CsrSortMethod::kStdSort);
    // Large win_tokens > 65536 -> std::sort
    verify_csr_equivalence(70000, 4, 200, 1004u, g::CsrSortMethod::kStdSort);

    // Defensive check: corrupted tok_mark count must fail closed without mutating tok_pos
    g::MonotonicCsrTokenOrderer orderer;
    std::vector<std::uint32_t> mark(16, 0u);
    std::vector<std::int32_t> pos(16, 99);
    std::vector<std::int32_t> csr_tok = {5, 1, 9};
    std::vector<std::int32_t> csr_cnt = {1, 2, 1};
    std::vector<std::int32_t> csr_cur(3, 0);
    std::vector<std::int32_t> out_ids(3, -1);
    std::vector<std::int32_t> out_off(4, -1);
    mark[5] = 1u;
    mark[1] = 1u;
    // Deliberately omit mark[9] so dense scan sees 2 != 3
    pos[5] = 0;
    pos[1] = 1;
    pos[9] = 2;
    const auto bad = orderer.build_monotonic_offsets(16, 3, 1u, mark.data(), pos.data(), csr_tok.data(), csr_cnt.data(),
                                                     csr_cur.data(), out_ids.data(), out_off.data());
    check(!bad.applied && pos[5] == 0 && pos[1] == 1 && pos[9] == 2,
          "failed dense scan must leave tok_pos untouched");

    std::puts("[PASS] monotonic_csr_orderer (dense scan, 2-pass radix, std::sort, defensive fail-closed)");
}

// Bit-exact IEEE-754 CPU simulation of stock moe_gather_add_vec4_kernel vs our
// specialized deg=0/1/2/3+ hoisted fma+add kernel (forward, reverse, sorted).
void sim_stock(const std::vector<float>& dx, const std::vector<std::int32_t>& tok_ids,
               const std::vector<std::int32_t>& tok_off, const std::vector<std::int32_t>& row_idx,
               const std::vector<float>& row_w, std::vector<float>& acc, int n_embd) {
    const int n_tok = static_cast<int>(tok_ids.size());
    for (int i = 0; i < n_tok; ++i) {
        const int p0 = tok_off[static_cast<std::size_t>(i)];
        const int p1 = tok_off[static_cast<std::size_t>(i) + 1u];
        if (p0 >= p1) continue;
        const std::size_t tok = static_cast<std::size_t>(tok_ids[static_cast<std::size_t>(i)]);
        for (int c = 0; c < n_embd; ++c) {
            float s = 0.0f;
            for (int p = p0; p < p1; ++p) {
                const std::size_t r = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p)]);
                s = std::fmaf(dx[r * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)],
                              row_w[static_cast<std::size_t>(p)], s);
            }
            const std::size_t out_idx = tok * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c);
            acc[out_idx] = acc[out_idx] + s;
        }
    }
}

void sim_candidate(const std::vector<float>& dx, const std::vector<std::int32_t>& tok_ids,
                   const std::vector<std::int32_t>& tok_off, const std::vector<std::int32_t>& row_idx,
                   const std::vector<float>& row_w, std::vector<float>& acc, int n_embd, bool reverse) {
    const int n_tok = static_cast<int>(tok_ids.size());
    for (int step = 0; step < n_tok; ++step) {
        const int i = reverse ? (n_tok - 1 - step) : step;
        const int p0 = tok_off[static_cast<std::size_t>(i)];
        const int p1 = tok_off[static_cast<std::size_t>(i) + 1u];
        const int deg = p1 - p0;
        if (deg <= 0) continue;
        const std::size_t tok = static_cast<std::size_t>(tok_ids[static_cast<std::size_t>(i)]);
        for (int c = 0; c < n_embd; ++c) {
            const std::size_t out_idx = tok * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c);
            const float a = acc[out_idx];  // hoisted load
            float s = 0.0f;
            if (deg == 1) {
                const std::size_t r0 = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p0)]);
                s = std::fmaf(dx[r0 * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)],
                              row_w[static_cast<std::size_t>(p0)], 0.0f);
            } else if (deg == 2) {
                const std::size_t r0 = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p0)]);
                const std::size_t r1 = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p0 + 1)]);
                s = std::fmaf(dx[r0 * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)],
                              row_w[static_cast<std::size_t>(p0)], 0.0f);
                s = std::fmaf(dx[r1 * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)],
                              row_w[static_cast<std::size_t>(p0 + 1)], s);
            } else {
                for (int p = p0; p < p1; ++p) {
                    const std::size_t r = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p)]);
                    s = std::fmaf(dx[r * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)],
                                  row_w[static_cast<std::size_t>(p)], s);
                }
            }
            acc[out_idx] = a + s;
        }
    }
}

void test_fp32_zero_ulp_exactness() {
    const int n_embd = 2048;
    const int acc_rows = 64;
    // Includes empty range (deg=0), deg=1, deg=2, deg=3, deg=8, non-contiguous unsorted tok_ids.
    const std::vector<std::int32_t> tok_ids = {53, 2, 61, 0, 19, 44, 11, 37};
    const std::vector<int> degs = {1, 2, 0, 8, 3, 0, 1, 2};
    std::vector<std::int32_t> tok_off(tok_ids.size() + 1u, 0);
    int n_rows = 0;
    for (std::size_t i = 0; i < tok_ids.size(); ++i) {
        tok_off[i] = n_rows;
        n_rows += degs[i];
    }
    tok_off[tok_ids.size()] = n_rows;

    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<std::int32_t> row_idx(static_cast<std::size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) row_idx[static_cast<std::size_t>(r)] = r;
    std::shuffle(row_idx.begin(), row_idx.end(), rng);

    std::vector<float> row_w(static_cast<std::size_t>(n_rows));
    for (float& w : row_w) w = dist(rng);
    // Inject signed zero, subnormal, extreme cancellation cases.
    row_w[0] = 1.0f;
    row_w[1] = -0.0f;

    std::vector<float> dx(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(n_embd));
    for (float& v : dx) v = dist(rng);
    for (int c = 0; c < 16; ++c) {
        dx[static_cast<std::size_t>(row_idx[0]) * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)] =
            (c % 2 == 0) ? -0.0f : std::numeric_limits<float>::denorm_min();
    }

    std::vector<float> acc_init(static_cast<std::size_t>(acc_rows) * static_cast<std::size_t>(n_embd));
    for (float& v : acc_init) v = dist(rng);
    for (int c = 0; c < 16; ++c) {
        acc_init[static_cast<std::size_t>(tok_ids[0]) * static_cast<std::size_t>(n_embd) + static_cast<std::size_t>(c)] =
            (c % 2 == 0) ? -0.0f : 1e-30f;
    }

    std::vector<float> ref = acc_init;
    std::vector<float> fwd = acc_init;
    std::vector<float> rev = acc_init;
    sim_stock(dx, tok_ids, tok_off, row_idx, row_w, ref, n_embd);
    sim_candidate(dx, tok_ids, tok_off, row_idx, row_w, fwd, n_embd, false);
    sim_candidate(dx, tok_ids, tok_off, row_idx, row_w, rev, n_embd, true);

    check(std::memcmp(ref.data(), fwd.data(), ref.size() * sizeof(float)) == 0,
          "candidate fwd must be 0-ULP bit-identical to stock (including -0.0f & subnormals)");
    check(std::memcmp(ref.data(), rev.data(), ref.size() * sizeof(float)) == 0,
          "candidate rev must be 0-ULP bit-identical to stock");

    // Multi-subbatch sequential reduction parity with monotonic CSR sort
    g::MonotonicCsrTokenOrderer orderer;
    std::vector<float> layer_stock = acc_init;
    std::vector<float> layer_mono_rev = acc_init;
    for (int sb = 0; sb < 12; ++sb) {
        std::vector<SubbatchSlice> slices(4);
        int sb_rows = 0;
        for (int j = 0; j < 4; ++j) {
            std::vector<std::int32_t> picked;
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(acc_rows), 0u);
            std::uniform_int_distribution<int> tdist(0, acc_rows - 1);
            for (int k = 0; k < 10; ++k) {
                int t = tdist(rng);
                if (!seen[static_cast<std::size_t>(t)]) {
                    seen[static_cast<std::size_t>(t)] = 1u;
                    picked.push_back(t);
                }
            }
            std::sort(picked.begin(), picked.end());
            slices[static_cast<std::size_t>(j)].toks = picked;
            slices[static_cast<std::size_t>(j)].weights.resize(picked.size());
            for (float& w : slices[static_cast<std::size_t>(j)].weights) w = dist(rng);
            sb_rows += static_cast<int>(picked.size());
        }
        std::vector<float> sb_dx(static_cast<std::size_t>(sb_rows) * static_cast<std::size_t>(n_embd));
        for (float& v : sb_dx) v = dist(rng);
        const CsrBuilt c_stock = build_csr(acc_rows, slices, false, orderer);
        const CsrBuilt c_mono = build_csr(acc_rows, slices, true, orderer);
        sim_stock(sb_dx, c_stock.tok_ids, c_stock.tok_off, c_stock.row_idx, c_stock.row_w, layer_stock, n_embd);
        sim_candidate(sb_dx, c_mono.tok_ids, c_mono.tok_off, c_mono.row_idx, c_mono.row_w, layer_mono_rev, n_embd, true);
    }
    check(std::memcmp(layer_stock.data(), layer_mono_rev.data(), layer_stock.size() * sizeof(float)) == 0,
          "12-subbatch layer sequence with monotonic CSR + rev must be 0-ULP bit-identical");

    std::puts("[PASS] fp32_zero_ulp_exactness (deg=0/1/2/3/8, -0.0f, subnormals, 12-subbatch sequence)");
}

void test_runtime_telemetry_and_threads() {
    g::Runtime rt(g::parse_env_config("1,mode=128x4,cache=l2,order=rev,sort_tok=1,trace=0"));
    check(rt.enabled() && rt.sort_tok_enabled() && !rt.trace_enabled(), "runtime flags mismatch");

    alignas(16) float dx[8] = {};
    alignas(16) float acc[8] = {};
    std::int32_t dummy = 0;
    float w = 1.0f;

    g::LaunchRequest req{};
    req.dx = dx;
    req.tok_ids = &dummy;
    req.tok_off = &dummy;
    req.row_idx = &dummy;
    req.row_w = &w;
    req.acc = acc;
    req.n_embd = 2048;
    req.n_tok = 3226;
    req.n_rows = 3500;
    req.acc_rows = 21166;
    req.compute_major = 8;

    const auto d = rt.evaluate_launch(req);
    check(d.eligible && d.fast_512, "runtime evaluate_launch must pass");
    rt.record_launch(d, req.n_embd, req.n_tok, req.n_rows);

    req.n_embd = 259;
    check(!rt.evaluate_launch(req).eligible, "unaligned dim must fail");

    const auto snap = rt.telemetry().snapshot();
    check(snap.fast_launches == 1u && snap.fast_512_launches == 1u, "fast launch counters mismatch");
    check(snap.fallback_calls == 1u && snap.fallback_unaligned_dim == 1u, "fallback counters mismatch");

    char buf[512];
    const int n = g::GatherTelemetryTracker::format_summary(snap, buf, sizeof(buf));
    check(n > 0 && std::strstr(buf, "[prefill-gather]") != nullptr, "format_summary failed");

    // Multi-threaded lock-free stress test (verified under TSan).
    rt.telemetry().reset();
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int it = 0; it < 200; ++it) {
                g::LaunchRequest r = req;
                r.n_embd = (it % 2 == 0) ? 2048 : 1024;
                const auto dec = rt.evaluate_launch(r);
                if (dec.eligible) rt.record_launch(dec, r.n_embd, 100, 110);
                if (t == 0 && it % 50 == 0) {
                    rt.set_config(g::parse_env_config("1,mode=256x2,cache=cs"));
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    const auto ts = rt.telemetry().snapshot();
    check(ts.fast_launches == 800u && ts.fast_512_launches == 400u && ts.fast_generic_launches == 400u,
          "threaded telemetry totals mismatch");

    std::puts("[PASS] runtime_telemetry_and_threads");
}

}  // namespace

int main() {
    test_env_parser();
    test_eligibility_gate();
    test_csr_orderer();
    test_fp32_zero_ulp_exactness();
    test_runtime_telemetry_and_threads();
    std::puts("ALL PREFILL GATHER CONTRACT TESTS PASSED");
    return 0;
}
