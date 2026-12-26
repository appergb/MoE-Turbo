#include "inference/speculation/commit/runtime.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace moe_turbo::speculation::commit;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_env_config_fail_closed() {
    {
        const CommitConfig d = parse_commit_config(nullptr);
        expect(d.valid, "null env valid");
        expect(d.validate_commit_path, "default validate=true");
        expect(d.qsa_f16_uniform, "default qsa_f16_uniform=true");
        expect(d.conv_fma == ConvFmaMode::Tree, "default conv_fma=tree");
        expect(!d.trace, "default trace=false");
        expect(!d.audit, "default audit=false");
        expect(!d.audit_all, "default audit_all=false");
        expect(!d.audit_fail_fast, "default audit_fail_fast=false");
        expect(d.audit_max == 8, "default audit_max=8");
        expect(d.trace_max == 64, "default trace_max=64");
    }
    {
        const CommitConfig c = parse_commit_config("1");
        expect(c.valid && c.trace && !c.audit, "1 enables trace only (no hot-path sync)");
    }
    {
        const CommitConfig c =
            parse_commit_config("trace=1,trace_max=128,audit=1,audit_all=1,audit_max=16,audit_fail_fast=1,"
                                "conv_fma=all,qsa_f16_u=0,validate=0");
        expect(c.valid, "full valid config");
        expect(c.trace && c.trace_max == 128, "trace_max=128");
        expect(c.audit && c.audit_all && c.audit_fail_fast && c.audit_max == 16, "audit flags");
        expect(c.conv_fma == ConvFmaMode::All, "conv_fma=all");
        expect(!c.qsa_f16_uniform, "qsa_f16_u=0");
        expect(!c.validate_commit_path, "validate=0");
    }
    {
        const CommitConfig c = parse_commit_config("conv_fma=off");
        expect(c.valid && c.conv_fma == ConvFmaMode::Off, "conv_fma=off");
    }
    const char* bad_inputs[] = {
        "unknown=1",
        "audit_max=0",
        "audit_max=65",
        "trace_max=999",
        "trace_max=-1",
        "conv_fma=bogus",
        "audit=",
        "=1",
        "audit=maybe",
        "garbage_token",
    };
    for (const char* bad : bad_inputs) {
        const CommitConfig c = parse_commit_config(bad);
        expect(!c.valid, "malformed env marks valid=false");
        expect(!c.trace && !c.audit, "malformed env fails closed (trace=0, audit=0)");
        expect(c.validate_commit_path && c.qsa_f16_uniform && c.conv_fma == ConvFmaMode::Tree,
               "malformed env restores safe defaults");
    }
}

void test_commit_validator_invariants() {
    CommitValidator validator;

    // 1. Valid 3-node alt_hit tree: [0(root), 1(spine), 2(alt)], cpath=[0, 2]
    {
        CommitValidationInput in{};
        in.window_n = 3;
        in.n_keep = 2;
        in.tree_is_linear = false;
        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 0, -1, -1, -1, -1, -1};
        in.tree_depth = {0, 1, 1, 0, 0, 0, 0, 0};
        in.path_idx = {0, 2, 0, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(r.ok && r.need_compact && r.violation == CommitViolation::None, "3-node alt_hit valid");
    }

    // 2. Valid 8-node multi-step alt_hit: spine 0->1->2->3->4, alt 1->5->6->7, cpath=[0,1,5,6,7]
    {
        CommitValidationInput in{};
        in.window_n = 8;
        in.n_keep = 5;
        in.tree_is_linear = false;
        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 1, 2, 3, 1, 5, 6};
        in.tree_depth = {0, 1, 2, 3, 4, 2, 3, 4};
        in.path_idx = {0, 1, 5, 6, 7, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(r.ok && r.need_compact && r.violation == CommitViolation::None, "8-node multi-step alt_hit valid");
    }

    // 3. Valid spine-only commit: cpath=[0, 1, 2], need_compact=false (even without compact table)
    {
        CommitValidationInput in{};
        in.window_n = 5;
        in.n_keep = 3;
        in.tree_is_linear = false;
        in.has_kv_compact_table = false;
        in.has_qsa_ro_stash = false;
        in.tree_parent = {-1, 0, 1, 0, 3, -1, -1, -1};
        in.tree_depth = {0, 1, 2, 1, 2, 0, 0, 0};
        in.path_idx = {0, 1, 2, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(r.ok && !r.need_compact, "spine-only commit valid without compaction");
    }

    // 4. Reject non-monotonic path (would cause in-place forward-copy overwrite corruption)
    {
        CommitValidationInput in{};
        in.window_n = 4;
        in.n_keep = 3;
        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 0, 2, -1, -1, -1, -1};
        in.tree_depth = {0, 1, 1, 2, 0, 0, 0, 0};
        in.path_idx = {0, 2, 1, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(!r.ok && r.violation == CommitViolation::PathNotStrictlyIncreasing && r.failing_step == 2,
               "non-monotonic path rejected");
    }

    // 5. Reject broken tree parent edge (node 3 has parent 0, not 1)
    {
        CommitValidationInput in{};
        in.window_n = 4;
        in.n_keep = 3;
        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 1, 0, -1, -1, -1, -1};
        in.tree_depth = {0, 1, 2, 1, 0, 0, 0, 0};
        in.path_idx = {0, 1, 3, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(!r.ok && r.violation == CommitViolation::InvalidTreeParentEdge && r.failing_step == 2,
               "invalid tree parent edge rejected");
    }

    // 6. Reject missing KV compact table or QSA stash when need_compact=true
    {
        CommitValidationInput in{};
        in.window_n = 3;
        in.n_keep = 2;
        in.has_kv_compact_table = false;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 0, -1, -1, -1, -1, -1};
        in.tree_depth = {0, 1, 1, 0, 0, 0, 0, 0};
        in.path_idx = {0, 2, 0, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(!r.ok && r.violation == CommitViolation::MissingCompactTable, "missing KV compact table rejected");

        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = false;
        const auto r2 = validator.validate(in);
        expect(!r2.ok && r2.violation == CommitViolation::MissingQsaStash, "missing QSA RO stash rejected");
    }

    // 7. Reject root != 0 and out-of-window index
    {
        CommitValidationInput in{};
        in.window_n = 3;
        in.n_keep = 2;
        in.has_kv_compact_table = true;
        in.has_qsa_ro_stash = true;
        in.tree_parent = {-1, 0, 0, -1, -1, -1, -1, -1};
        in.tree_depth = {0, 1, 1, 0, 0, 0, 0, 0};
        in.path_idx = {1, 2, 0, 0, 0, 0, 0, 0};
        const auto r = validator.validate(in);
        expect(!r.ok && r.violation == CommitViolation::RootNotZero, "root != 0 rejected");

        in.path_idx = {0, 3, 0, 0, 0, 0, 0, 0};
        const auto r2 = validator.validate(in);
        expect(!r2.ok && r2.violation == CommitViolation::PathExceedsWindow, "idx >= window_n rejected");
    }
}

void test_commit_policy() {
    CommitPolicy pol;
    CommitConfig cfg{};
    expect(pol.ordered_conv_fma_for_tree(cfg), "default conv_fma=tree enables tree ordered FMA");
    expect(!pol.ordered_conv_fma_for_linear(cfg), "default conv_fma=tree keeps linear unchanged");
    expect(pol.qsa_f16_uniform_committed(cfg, true), "default qsa_f16_uniform active on tree");
    expect(!pol.qsa_f16_uniform_committed(cfg, false), "qsa_f16_uniform inactive on linear");
    expect(!pol.should_audit_commit(cfg, true, 0), "default audit=false never syncs hot path");

    cfg.conv_fma = ConvFmaMode::All;
    expect(pol.ordered_conv_fma_for_tree(cfg) && pol.ordered_conv_fma_for_linear(cfg), "conv_fma=all enables both");

    cfg.conv_fma = ConvFmaMode::Off;
    expect(!pol.ordered_conv_fma_for_tree(cfg) && !pol.ordered_conv_fma_for_linear(cfg), "conv_fma=off disables both");

    cfg.audit = true;
    cfg.audit_max = 2;
    expect(pol.should_audit_commit(cfg, true, 0), "audit=1 audits compacted alt_hit");
    expect(!pol.should_audit_commit(cfg, false, 0), "audit_all=0 skips spine-only commit");
    expect(!pol.should_audit_commit(cfg, true, 2), "audit_max cap honored");
    cfg.audit_all = true;
    expect(pol.should_audit_commit(cfg, false, 1), "audit_all=1 audits spine-only commit");
}

void test_slot_audit_compaction_and_states() {
    SlotAuditEngine eng;

    // 1. In-place forward KV/DF2/kraw compaction parity on cpath=[0, 1, 5, 6]
    {
        constexpr int kWin = 8;
        constexpr int kKeep = 4;
        constexpr std::size_t kRowB = 64;
        const std::int8_t path[kKeep] = {0, 1, 5, 6};
        std::vector<std::uint8_t> pre(kWin * kRowB);
        for (std::size_t i = 0; i < pre.size(); ++i) pre[i] = static_cast<std::uint8_t>((i * 37u + 13u) & 0xffu);
        std::vector<std::uint8_t> buf = pre;
        // Exact forward in-place copy as in q4_kv_compact_all_layers_kernel / q4_compact_rows_f32_kernel:
        for (int step = 1; step < kKeep; ++step) {
            const int src = path[step];
            if (src == step) continue;
            std::memcpy(buf.data() + static_cast<std::size_t>(step) * kRowB,
                        buf.data() + static_cast<std::size_t>(src) * kRowB, kRowB);
        }
        expect(eng.count_compacted_byte_mismatches(pre.data(), buf.data(), kRowB, kKeep, path) == 0,
               "in-place forward compaction matches pre-commit source rows bit-exact");
        buf[2 * kRowB + 7] ^= 0x01u;
        expect(eng.count_compacted_byte_mismatches(pre.data(), buf.data(), kRowB, kKeep, path) == 1,
               "1-bit corruption in compacted row is detected");
    }

    // 2. GDN conv1d 3-tap shift on cpath=[0, 2]
    {
        constexpr int kConvDim = 32;
        constexpr int kWin = 3;
        constexpr int kKeep = 2;
        const std::int8_t path[kKeep] = {0, 2};
        std::vector<float> pre_past(kConvDim * 3), raw_qkv(kWin * kConvDim);
        for (int i = 0; i < kConvDim * 3; ++i) pre_past[i] = 0.1f * static_cast<float>(i + 1);
        for (int i = 0; i < kWin * kConvDim; ++i) raw_qkv[i] = -0.25f * static_cast<float>(i + 3);
        std::vector<float> post_past = pre_past;
        for (int c = 0; c < kConvDim; ++c) {
            float s0 = post_past[c * 3 + 0], s1 = post_past[c * 3 + 1], s2 = post_past[c * 3 + 2];
            for (int step = 0; step < kKeep; ++step) {
                const float v = raw_qkv[static_cast<std::size_t>(path[step]) * kConvDim + c];
                s0 = s1;
                s1 = s2;
                s2 = v;
            }
            post_past[c * 3 + 0] = s0;
            post_past[c * 3 + 1] = s1;
            post_past[c * 3 + 2] = s2;
        }
        expect(eng.count_gdn_conv_shift_mismatches(pre_past.data(), post_past.data(), raw_qkv.data(),
                                                   kConvDim, kKeep, path) == 0,
               "GDN conv1d shift bit-exact");
        const std::int8_t wrong_path[kKeep] = {0, 1};
        expect(eng.count_gdn_conv_shift_mismatches(pre_past.data(), post_past.data(), raw_qkv.data(),
                                                   kConvDim, kKeep, wrong_path) == kConvDim,
               "GDN conv1d detects spine-vs-alt row mismatch");
    }

    // 3. GDN recurrent state column update (exact 0-ULP warp_sum + fmaf parity)
    {
        constexpr int kVHeads = 4;
        constexpr int kKHeads = 2;
        constexpr int kWin = 3;
        constexpr int kKeep = 2;
        const std::int8_t path[kKeep] = {0, 2};
        const std::size_t keys = static_cast<std::size_t>(kGdnSdim) * kKHeads;
        const std::size_t d_inner = static_cast<std::size_t>(kGdnSdim) * kVHeads;
        const std::size_t row_n = 2u * keys + d_inner;

        std::vector<float> pre_col(kGdnSdim), qkv(kWin * row_n), alpha(kWin * kVHeads), beta(kWin * kVHeads);
        for (int i = 0; i < kGdnSdim; ++i) pre_col[i] = std::sin(0.07f * static_cast<float>(i + 1)) * 0.25f;
        for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::cos(0.03f * static_cast<float>(i + 1)) * 0.125f;
        for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.85f + 0.02f * static_cast<float>(i % 5);
        for (std::size_t i = 0; i < beta.size(); ++i) beta[i] = 0.15f + 0.03f * static_cast<float>(i % 7);

        // Simulate exact q4_gdn_commit_all_layers_kernel for h=3, j=77
        const int h = 3, hk = h % kKHeads, j = 77;
        std::vector<float> post_col = pre_col;
        for (int step = 0; step < kKeep; ++step) {
            const int row = path[step];
            const float* x = qkv.data() + static_cast<std::size_t>(row) * row_n;
            float lane_sk[32];
            for (int lane = 0; lane < 32; ++lane) {
                float sk = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int idx = lane + k * 32;
                    sk = std::fmaf(alpha[row * kVHeads + h] * post_col[idx], x[keys + hk * kGdnSdim + idx], sk);
                }
                lane_sk[lane] = sk;
            }
            const float sk_tot = detail::warp_sum_32(lane_sk);
            const float delta = (x[2 * keys + h * kGdnSdim + j] - sk_tot) * beta[row * kVHeads + h];
            for (int i = 0; i < kGdnSdim; ++i) {
                post_col[i] = std::fmaf(alpha[row * kVHeads + h], post_col[i], x[keys + hk * kGdnSdim + i] * delta);
            }
        }
        float max_err = 0.0f;
        std::uint32_t max_ulp = 999u;
        const auto mm = eng.count_gdn_rec_column_mismatches(pre_col.data(), post_col.data(), qkv.data(),
                                                            alpha.data(), beta.data(), kVHeads, kKHeads,
                                                            h, j, kKeep, path, max_err, max_ulp);
        expect(mm == 0 && max_ulp == 0u && max_err == 0.0f, "GDN recurrent column 0-ULP parity");

        const std::int8_t wrong_path[kKeep] = {0, 1};
        const auto mm_bad = eng.count_gdn_rec_column_mismatches(pre_col.data(), post_col.data(), qkv.data(),
                                                                alpha.data(), beta.data(), kVHeads, kKHeads,
                                                                h, j, kKeep, wrong_path, max_err, max_ulp);
        expect(mm_bad > 0, "GDN recurrent audit detects wrong branch path");
    }

    // 4. PLE hist shift (conv_k=4, dil=3 -> hlen=9)
    {
        constexpr int kChan = 16;
        constexpr int kHlen = 9;
        constexpr int kWin = 3;
        constexpr int kKeep = 2;
        const std::int8_t path[kKeep] = {0, 2};
        std::vector<float> pre_hist(kChan * kHlen), ro_in(kWin * kChan);
        for (std::size_t i = 0; i < pre_hist.size(); ++i) pre_hist[i] = 0.05f * static_cast<float>(i);
        for (std::size_t i = 0; i < ro_in.size(); ++i) ro_in[i] = -0.3f * static_cast<float>(i + 1);
        std::vector<float> post_hist = pre_hist;
        for (int c = 0; c < kChan; ++c) {
            float* hp = post_hist.data() + c * kHlen;
            for (int step = 0; step < kKeep; ++step) {
                for (int r = 0; r < kHlen - 1; ++r) hp[r] = hp[r + 1];
                hp[kHlen - 1] = ro_in[static_cast<std::size_t>(path[step]) * kChan + c];
            }
        }
        expect(eng.count_ple_hist_shift_mismatches(pre_hist.data(), post_hist.data(), ro_in.data(),
                                                   kChan, kHlen, kKeep, path) == 0,
               "PLE hist shift bit-exact");
        post_hist[kHlen - 1] += 0.01f;
        expect(eng.count_ple_hist_shift_mismatches(pre_hist.data(), post_hist.data(), ro_in.data(),
                                                   kChan, kHlen, kKeep, path) == 1,
               "PLE hist mismatch detected");
    }

    // 5. QSA idx_pool block commit across ALL 4 remainders pos0 % 4 in {0, 1, 2, 3} (FP32 and FP16)
    {
        constexpr int kIdxDim = 128;
        constexpr int kIdxBlk = 4;
        constexpr int kNRot = 64;
        constexpr float kTheta = 0.72f;
        constexpr float kEps = 1e-6f;
        std::vector<float> ring(kIdxRawRingSize * kIdxDim);
        std::vector<float> kraw(4 * kIdxDim);
        std::vector<float> knorm(kIdxDim);
        for (std::size_t i = 0; i < ring.size(); ++i) ring[i] = std::sin(0.019f * static_cast<float>(i + 1));
        for (std::size_t i = 0; i < kraw.size(); ++i) kraw[i] = std::cos(0.023f * static_cast<float>(i + 5));
        for (int d = 0; d < kIdxDim; ++d) knorm[d] = 0.8f + 0.005f * static_cast<float>(d);

        for (std::int64_t pos0 : {std::int64_t(16520), std::int64_t(16521), std::int64_t(16522), std::int64_t(16523)}) {
            const std::int64_t p_end = pos0 + (kIdxBlk - 1 - (pos0 % kIdxBlk));
            for (bool is_f16 : {false, true}) {
                // Compute exact reference pool block
                std::vector<float> pool(kIdxDim, 0.0f);
                float mv[kIdxDim];
                for (int d = 0; d < kIdxDim; ++d) {
                    float sum = 0.0f;
                    for (int k = 0; k < kIdxBlk; ++k) {
                        const std::int64_t pk = p_end - (kIdxBlk - 1 - k);
                        const float* src = (pk >= pos0)
                            ? (kraw.data() + static_cast<std::size_t>(pk - pos0) * kIdxDim)
                            : (ring.data() + static_cast<std::size_t>(pk & (kIdxRawRingSize - 1)) * kIdxDim);
                        sum += src[d];
                    }
                    mv[d] = sum * 0.25f;
                }
                float total_ss = 0.0f;
                for (int w = 0; w < 4; ++w) {
                    float lsq[32];
                    for (int l = 0; l < 32; ++l) lsq[l] = mv[w * 32 + l] * mv[w * 32 + l];
                    total_ss += detail::warp_sum_32(lsq);
                }
                const float inv = 1.0f / std::sqrt(total_ss / 128.0f + kEps);
                float sv[kIdxDim];
                for (int d = 0; d < kIdxDim; ++d) sv[d] = mv[d] * inv * knorm[d];
                const std::int64_t tf = pos0 + (p_end - pos0) - (kIdxBlk - 1);
                for (int d = 0; d < 32; ++d) {
                    const float th = static_cast<float>(tf) * std::pow(kTheta, static_cast<float>(d));
                    const float c = std::cos(th), s = std::sin(th);
                    float v0 = sv[d] * c - sv[d + 32] * s;
                    float v1 = sv[d] * s + sv[d + 32] * c;
                    if (is_f16) {
                        v0 = detail::round_f32_via_f16_clamped(v0);
                        v1 = detail::round_f32_via_f16_clamped(v1);
                    }
                    pool[d] = v0;
                    pool[d + 32] = v1;
                }
                for (int d = 64; d < kIdxDim; ++d) {
                    pool[d] = is_f16 ? detail::round_f32_via_f16_clamped(sv[d]) : sv[d];
                }
                float err = 0.0f;
                const auto mm = eng.count_qsa_pool_block_mismatches(
                    ring.data(), kraw.data(), knorm.data(), pool.data(),
                    kIdxDim, kIdxBlk, kNRot, kTheta, kEps, pos0, pos0, p_end, is_f16, 1e-5f, err);
                expect(mm == 0 && err == 0.0f, "QSA idx_pool block matches across all pos0%4 and fp32/fp16");

                pool[5] += 0.05f;
                const auto mm_bad = eng.count_qsa_pool_block_mismatches(
                    ring.data(), kraw.data(), knorm.data(), pool.data(),
                    kIdxDim, kIdxBlk, kNRot, kTheta, kEps, pos0, pos0, p_end, is_f16, 1e-5f, err);
                expect(mm_bad == 1, "QSA idx_pool mismatch detected");
            }
        }
    }
}

void test_conv4_ordered_fma_sensitivity() {
    // Prove explicit left-to-right fmaf order is distinct from swapped pairing on sensitive values.
    const float s0 = 1.0000001f, w0 = 1.0000002f;
    const float s1 = -1.0000003f, w1 = 1.0000004f;
    const float s2 = 0.33333334f, w2 = 0.7777778f;
    const float v = -0.33333337f, w3 = 0.7777779f;
    const float ltr = std::fmaf(v, w3, std::fmaf(s2, w2, std::fmaf(s1, w1, s0 * w0)));
    const float swapped = std::fmaf(s0, w0, s1 * w1) + std::fmaf(s2, w2, v * w3);
    expect(std::isfinite(ltr) && std::isfinite(swapped), "conv4 FMA terms finite");
    expect(detail::float_bits(ltr) != detail::float_bits(swapped),
           "left-to-right ordered FMA differs from tree-contracted pairing on adversarial inputs");
}

void test_runtime_tracker_and_bounds() {
    CommitConfig cfg{};
    cfg.trace = true;
    cfg.trace_max = 1;
    cfg.audit = true;
    Runtime rt(cfg);
    rt.reset_request();

    CommitRoundRecord lin{};
    lin.round_idx = 1;
    lin.pos0 = 16384;
    lin.window_n = 4;
    lin.n_acc = 2;
    lin.branched = false;
    rt.observe_and_maybe_log_round(lin, nullptr);

    CommitRoundRecord br1{};
    br1.round_idx = 2;
    br1.pos0 = 16523;
    br1.window_n = 3;
    br1.n_acc = 2;
    br1.branched = true;
    br1.took_alt = true;
    br1.need_compact = true;
    br1.cpath = {0, 2, 0, 0, 0, 0, 0, 0};
    rt.observe_and_maybe_log_round(br1, nullptr);

    CommitRoundRecord br2 = br1;
    br2.round_idx = 3;
    br2.pos0 = 16530;
    rt.observe_and_maybe_log_round(br2, nullptr);

    CommitSlotAuditResult pass_audit{};
    pass_audit.pos0 = 16523;
    pass_audit.n_keep = 2;
    pass_audit.need_compact = true;
    record_engine_audit(pass_audit, nullptr);

    CommitSlotAuditResult fail_audit = pass_audit;
    fail_audit.pos0 = 16530;
    fail_audit.kv_mismatches = 1;
    record_engine_audit(fail_audit, nullptr);

    const CommitStats s = rt.stats();
    expect(s.total_rounds == 3, "total_rounds == 3");
    expect(s.branched_rounds == 2, "branched_rounds == 2");
    expect(s.alt_hit_rounds == 2, "alt_hit_rounds == 2");
    expect(s.compacted_commits == 2, "compacted_commits == 2");
    expect(s.trace_lines_emitted == 1, "trace_max=1 bounded emission");
    expect(s.first_branched_pos == 16523, "first_branched_pos == 16523");
    expect(s.first_alt_hit_pos == 16523, "first_alt_hit_pos == 16523");
    expect(s.audits_run == 2 && s.audits_passed == 1 && s.audits_failed == 1, "audit counters accurate");
    expect(s.first_audit_fail_pos == 16530, "first_audit_fail_pos == 16530");

    // Reset test overrides cleanly
    clear_commit_config_for_test();
}

}  // namespace

int main() {
    test_env_config_fail_closed();
    test_commit_validator_invariants();
    test_commit_policy();
    test_slot_audit_compaction_and_states();
    test_conv4_ordered_fma_sensitivity();
    test_runtime_tracker_and_bounds();

    if (g_failures > 0) {
        std::fprintf(stderr, "branch-commit contract suite FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("branch-commit contract suite PASSED (all checks)\n");
    return 0;
}
