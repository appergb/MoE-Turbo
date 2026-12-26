#include "inference/speculation/divergence/adapters/env_config.hpp"
#include "inference/speculation/divergence/adapters/jsonl_writer.hpp"
#include "inference/speculation/divergence/diagnostics/round_recorder.hpp"
#include "inference/speculation/divergence/policy/comparator.hpp"
#include "inference/speculation/divergence/policy/diverge_policy.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace divg = moe_turbo::speculation::divergence;

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

class FakeConfigSource final : public divg::IConfigSource {
public:
    explicit FakeConfigSource(std::optional<std::string> val) : val_(std::move(val)) {}
    std::optional<std::string> get(const char* name) const override {
        if (std::string(name) == "MOE_TURBO_BRANCH_DIVERGE") return val_;
        return std::nullopt;
    }

private:
    std::optional<std::string> val_;
};

class MemorySink final : public divg::IRoundSink {
public:
    bool write_line(const std::string& line) override {
        lines.push_back(line);
        return true;
    }
    std::vector<std::string> lines;
};

class FailingSink final : public divg::IRoundSink {
public:
    explicit FailingSink(int fail_after) : fail_after_(fail_after) {}
    bool write_line(const std::string& line) override {
        ++attempts;
        if (attempts > fail_after_) return false;
        lines.push_back(line);
        return true;
    }
    int fail_after_ = 0;
    int attempts = 0;
    std::vector<std::string> lines;
};

void test_default_off_and_env_parsing() {
    {
        FakeConfigSource empty(std::nullopt);
        const auto cfg = divg::load_diverge_config(empty);
        expect(!cfg.any_active(), "default config must be completely off");
        expect(!cfg.conv_fma_sym, "conv_fma_sym defaults false");
        expect(cfg.q80_mma == divg::Q80MmaMode::Off, "q80_mma defaults off");
        expect(!cfg.capture_enabled(), "capture defaults off");
        expect(!divg::should_capture_window(cfg, 16384, 0, 0, false, false),
               "should_capture_window false when capture off");
    }
    {
        FakeConfigSource full(
            "conv_fma_sym=1,q80_mma=mma,capture=/tmp/d.jsonl,pos_min=16384,pos_max=16600,max_rounds=999,max_layers=40,main_only=1");
        const auto cfg = divg::load_diverge_config(full);
        expect(cfg.conv_fma_sym, "conv_fma_sym parsed");
        expect(cfg.q80_mma == divg::Q80MmaMode::Mma, "q80_mma=mma parsed");
        expect(cfg.capture_enabled(), "capture enabled");
        expect(cfg.pos_min == 16384 && cfg.pos_max == 16600, "pos bounds parsed");
        expect(cfg.max_rounds == divg::kHardMaxRounds, "max_rounds clamped to hard cap");
        expect(cfg.max_layers == 40, "max_layers parsed");
        expect(cfg.main_only, "main_only parsed");
        expect(!divg::should_capture_window(cfg, 16383, 0, 0, false, false), "below pos_min skipped");
        expect(divg::should_capture_window(cfg, 16384, 0, 0, false, false), "inside bounds captured");
        expect(!divg::should_capture_window(cfg, 16384, 0, 1, false, false), "non-zero seq skipped");
        expect(!divg::should_capture_window(cfg, 16384, 0, 0, true, false), "split skipped");
        expect(!divg::should_capture_window(cfg, 16384, 0, 0, false, true), "recording skipped");
        expect(!divg::should_capture_window(cfg, 16384, divg::kHardMaxRounds, 0, false, false),
               "max_rounds bound stops capture");
    }
}

void test_parity_policies() {
    expect(divg::resolve_conv_fma_tree_ordered(false, true, false) == true, "sym=0 keeps tree=true");
    expect(divg::resolve_conv_fma_tree_ordered(false, true, true) == false, "sym=1 matches linear=false");
    expect(divg::resolve_conv_fma_tree_ordered(true, false, true) == true, "sym=1 matches linear=true");

    expect(!divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Off, true, 8, 3, 2048, 256), "off: ncols=3 -> native");
    expect(divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Off, true, 8, 4, 2048, 256), "off: ncols=4 -> mma");
    expect(divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Mma, true, 8, 1, 2048, 256), "mma: ncols=1 -> mma");
    expect(divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Mma, true, 8, 3, 2048, 256), "mma: ncols=3 -> mma");
    expect(!divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Native, true, 8, 8, 2048, 256), "native: ncols=8 -> native");
    expect(!divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Mma, true, 12, 4, 2048, 256), "non-Q8_0 untouched");
    expect(!divg::resolve_q80_mma_narrow(divg::Q80MmaMode::Mma, false, 8, 4, 2048, 256), "allow_narrow=false honored");
}

void test_qsa_logical_normalization_and_prefix_tracker() {
    const int32_t lin_sel[4] = {100, 101, 16384, 16385};
    const int32_t tree_sel[4] = {100, 101, 16384, 16387};
    const int32_t bad_tree_sel[4] = {100, 101, 16384, 16386};
    const int8_t anc_u3[8] = {0, 3, 0, 0, 0, 0, 0, 0};

    const auto d_lin = divg::hash_qsa_sel_logical(lin_sel, 4, 16384, false, 1, nullptr);
    const auto d_tree = divg::hash_qsa_sel_logical(tree_sel, 4, 16384, true, 1, anc_u3);
    const auto d_bad = divg::hash_qsa_sel_logical(bad_tree_sel, 4, 16384, true, 1, anc_u3);
    expect(divg::qsa_sel_digest_equal(d_lin, d_tree), "valid alt-branch physical cells normalize equal to linear");
    expect(d_bad.invalid_remap == 1 && !divg::qsa_sel_digest_equal(d_lin, d_bad),
           "invalid tree remap flagged as invalid_remap");

    divg::PrefixHashTracker pt;
    const int32_t prompt[4] = {11, 22, 33, 44};
    pt.commit_at(0, prompt, 4);
    expect(pt.committed_len() == 4 && pt.synced(), "prompt committed");

    const int32_t lin_win[2] = {55, 77};
    const int32_t tree_win[4] = {55, 66, 88, 77};
    const auto [h_lin_5, ok1] = pt.hash_window_node(4, lin_win, 2, false, 1, 1, nullptr);
    const auto [h_tree_5, ok2] = pt.hash_window_node(4, tree_win, 4, true, 3, 1, anc_u3);
    expect(ok1 && ok2 && h_lin_5 == h_tree_5, "same logical_pos + same ancestor tokens yield identical prefix_hash");

    const int8_t anc_u1[8] = {0, 1, 0, 0, 0, 0, 0, 0};
    const auto [h_tree_spine, ok3] = pt.hash_window_node(4, tree_win, 4, true, 1, 1, anc_u1);
    expect(ok3 && h_tree_spine != h_lin_5, "different token produces different prefix_hash");

    pt.commit_at(4, lin_win, 2);
    expect(pt.committed_len() == 6, "advanced to 6");
    const int32_t redo[1] = {99};
    pt.commit_at(4, redo, 1);
    expect(pt.committed_len() == 5 && pt.synced(), "rewind truncates cleanly");
    pt.commit_at(10, redo, 1);
    expect(!pt.synced(), "pos gap marks unsynced instead of silently faking prefix match");
    pt.reset();
    expect(pt.committed_len() == 0 && pt.synced(), "reset restores clean synced state");
}

divg::NodeCapture make_sample_node(int64_t pos, uint64_t ph, int32_t tok, int32_t win_n, bool branched,
                                   bool committed, int64_t run_seq = 0, int64_t round_seq = 1,
                                   int64_t pos0 = -1, int32_t win_row = 0,
                                   int32_t n_layers = divg::kDefaultExpectedLayers) {
    divg::NodeCapture nc{};
    nc.run_seq = run_seq;
    nc.round_seq = round_seq;
    nc.pos0 = pos0 >= 0 ? pos0 : pos;
    nc.win_n = win_n;
    nc.win_row = win_row;
    nc.logical_pos = pos;
    nc.token_id = tok;
    nc.prefix_hash = ph;
    nc.prefix_synced = true;
    nc.branched = branched;
    nc.committed = committed;
    nc.has_pick = true;
    nc.argmax_tok = 500;
    nc.top1_logit_bits = 0x3f666666u;

    const float v_attn[4] = {1.0f, -0.5f, 0.25f, 0.75f};
    const float v_ffn[4] = {0.5f, 0.25f, -0.75f, 1.25f};
    const float v_out[4] = {2.0f, -1.0f, 0.5f, 0.125f};
    const int32_t ids[8] = {1, 5, 12, 33, 44, 99, 120, 200};
    const float wts[8] = {0.20f, 0.18f, 0.15f, 0.12f, 0.11f, 0.10f, 0.08f, 0.06f};
    const uint16_t kvk[4] = {0x3c00, 0x4000, 0x3800, 0xbc00};
    const int32_t qsa[4] = {0, 1, 2, 3};

    const auto d_attn = divg::hash_f32_vector(v_attn, 4);
    const auto d_ffn = divg::hash_f32_vector(v_ffn, 4);
    const auto d_out = divg::hash_f32_vector(v_out, 4);
    const auto d_route = divg::hash_route(ids, wts, 8);
    const auto d_kvk = divg::hash_f16_kv_row(kvk, 4);
    const auto d_qsa = divg::hash_qsa_sel_logical(qsa, 4, pos, false, 0, nullptr);

    nc.layers.reserve(static_cast<size_t>(n_layers));
    for (int32_t il = 0; il < n_layers; ++il) {
        divg::LayerDigest ld{};
        ld.layer = il;
        ld.is_gdn = ((il % 4) != 3);
        if (!ld.is_gdn) {
            ld.kv_key = d_kvk;
            ld.qsa_sel = d_qsa;
        }
        ld.has_attn = true;
        ld.attn_out = d_attn;
        ld.has_ffn_in = true;
        ld.ffn_in = d_ffn;
        ld.route = d_route;
        ld.has_layer_out = true;
        ld.layer_out = d_out;
        nc.layers.push_back(ld);
    }
    return nc;
}

std::vector<divg::NodeCapture> make_four_step_stream(bool is_tree) {
    std::vector<divg::NodeCapture> out;
    const int32_t wn = is_tree ? 4 : 2;
    for (int i = 0; i < 4; ++i) {
        const int64_t p0 = 3 + 2 * (i / 2);
        const int32_t wr = is_tree ? ((i % 2) == 0 ? 0 : 3) : (i % 2);
        auto nc = make_sample_node(3 + i, 0x11ULL + static_cast<uint64_t>(i), 40 + i, wn, is_tree, true, 0,
                                   i / 2 + 1, p0, wr, 40);
        nc.argmax_tok = 41 + i;
        out.push_back(std::move(nc));
    }
    return out;
}

void test_routing_vs_numeric_classification() {
    const auto base = make_sample_node(16384, 0x12345678ULL, 42, 5, false, true);

    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Pass && !rep.found && rep.comparable_positions == 1 &&
                   rep.exact_positions == 1,
               "exact 40-layer pair passes");
    }
    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        const int32_t alt_ids[8] = {1, 5, 12, 33, 44, 99, 120, 201};
        const float wts[8] = {0.20f, 0.18f, 0.15f, 0.12f, 0.11f, 0.10f, 0.08f, 0.06f};
        tr.layers[0].route = divg::hash_route(alt_ids, wts, 8);
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Divergence && rep.found &&
                   rep.kind == divg::DivergenceKind::RouteIdsDiff && divg::is_routing_divergence(rep.kind) &&
                   rep.layer == 0 && rep.upstream_ffn_in_equal && rep.route_id_mismatches == 1,
               "MoE route flip classified as routing diff on equal ffn_in");
    }
    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        const float drifted[4] = {2.001f, -1.0f, 0.5f, 0.125f};
        tr.layers[0].layer_out = divg::hash_f32_vector(drifted, 4);
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Divergence && rep.found &&
                   rep.kind == divg::DivergenceKind::LayerOutNumericDiff &&
                   !divg::is_routing_divergence(rep.kind) && rep.layer == 0 && rep.delta_l2 > 0.0,
               "post-MoE drift classified as LayerOutNumericDiff");
    }
    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        const int32_t alt_qsa[4] = {0, 1, 2, 7};
        tr.layers[3].qsa_sel = divg::hash_qsa_sel_logical(alt_qsa, 4, 16384, false, 0, nullptr);
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Divergence && rep.found &&
                   rep.kind == divg::DivergenceKind::QsaSelDiff && divg::is_routing_divergence(rep.kind) &&
                   rep.layer == 3,
               "QSA sel diff classified as QsaSelDiff on layer 3");
    }
    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        tr.argmax_tok = 501;
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Divergence && rep.found &&
                   rep.kind == divg::DivergenceKind::LogitArgmaxDiff && rep.linear_argmax == 500 &&
                   rep.tree_argmax == 501,
               "argmax diff classified as LogitArgmaxDiff");
    }
    {
        auto tr = make_sample_node(16384, 0x12345678ULL, 42, 4, true, true);
        tr.top1_logit_bits = 0x00000000u;
        const auto rep = divg::find_first_divergence({base}, {tr}, true);
        expect(rep.verdict == divg::Verdict::Divergence && rep.found &&
                   rep.kind == divg::DivergenceKind::LogitTop1BitsDiff &&
                   rep.linear_top1_logit_bits == 0x3f666666u && rep.tree_top1_logit_bits == 0x00000000u,
               "top1_logit_bits diff classified as LogitTop1BitsDiff");
    }
}

void test_negative_soundness_and_dual_side_gaps() {
    const auto lin = make_four_step_stream(false);
    const auto tree = make_four_step_stream(true);
    const auto t_spec = make_sample_node(4, 0x9999ULL, 50, 4, true, false, 0, 1, 3, 1, 40);

    // Dual-side missing layers (tail layer 39, single pair layer 39, middle layer 7)
    {
        auto a = lin;
        auto b = tree;
        for (auto& n : a) n.layers.pop_back();
        for (auto& n : b) n.layers.pop_back();
        const auto r = divg::find_first_divergence(a, b, true);
        expect(r.verdict == divg::Verdict::Inconclusive && r.kind == divg::DivergenceKind::MissingLayers &&
                   r.layer == 39,
               "missing-layer-39-both must be Inconclusive(MissingLayers, layer=39)");
    }
    {
        auto a = lin;
        auto b = tree;
        a.back().layers.pop_back();
        b.back().layers.pop_back();
        const auto r = divg::find_first_divergence(a, b, true);
        expect(r.verdict == divg::Verdict::Inconclusive && r.kind == divg::DivergenceKind::MissingLayers &&
                   r.logical_pos == 6 && r.layer == 39,
               "missing-same-39-one-pair must be Inconclusive(MissingLayers, pos=6, layer=39)");
    }
    {
        auto a = lin;
        auto b = tree;
        for (auto& n : a) n.layers.erase(n.layers.begin() + 7);
        for (auto& n : b) n.layers.erase(n.layers.begin() + 7);
        const auto r = divg::find_first_divergence(a, b, true);
        expect(r.verdict == divg::Verdict::Inconclusive && r.kind == divg::DivergenceKind::MissingLayers &&
                   r.layer == 7,
               "missing-layer-7-both must be Inconclusive(MissingLayers, layer=7)");
    }

    // Dual-side missing route (default Qwen4 requires route; explicit dense fixture allows it)
    {
        auto a = lin;
        auto b = tree;
        for (auto& n : a) n.layers[0].route.valid = false;
        for (auto& n : b) n.layers[0].route.valid = false;
        const auto r_def = divg::find_first_divergence(a, b, true);
        expect(r_def.verdict == divg::Verdict::Inconclusive && r_def.kind == divg::DivergenceKind::MissingField &&
                   r_def.layer == 0,
               "missing-route-both must be Inconclusive(MissingField) by default");

        divg::CompareOptions dense_opts{};
        dense_opts.require_route = false;
        const auto r_dense = divg::find_first_divergence(a, b, dense_opts);
        expect(r_dense.verdict == divg::Verdict::Pass && r_dense.exact_positions == 4,
               "explicit require_route=false allows symmetric dense layer");
    }

    // Dual-side position gap, uncommitted-both gap, and no crossing gap for later divergence
    {
        auto a = lin;
        auto b = tree;
        a.erase(a.begin() + 1);
        b.erase(b.begin() + 1);
        const auto r_gap = divg::find_first_divergence(a, b, true);
        expect(r_gap.verdict == divg::Verdict::Inconclusive && r_gap.kind == divg::DivergenceKind::MissingRow &&
                   r_gap.logical_pos == 4,
               "missing-pos-4-both must be Inconclusive(MissingRow, pos=4)");

        auto b_prefix = b;
        b_prefix[1].prefix_hash = 0xdeadbeefULL;
        const auto r_wp = divg::find_first_divergence(a, b_prefix, true);
        expect(r_wp.verdict == divg::Verdict::Inconclusive && r_wp.kind == divg::DivergenceKind::MissingRow &&
                   r_wp.logical_pos == 4,
               "wrong-prefix-after-gap must not cross gap at pos 4");

        auto b_num = b;
        b_num[1].layers[0].attn_out.fnv64 ^= 1ULL;
        const auto r_num = divg::find_first_divergence(a, b_num, true);
        expect(r_num.verdict == divg::Verdict::Inconclusive && r_num.kind == divg::DivergenceKind::MissingRow &&
                   r_num.logical_pos == 4,
               "numeric-after-gap must not cross gap at pos 4");
    }
    {
        auto a = lin;
        auto b = tree;
        a[1].committed = false;
        b[1].committed = false;
        const auto r = divg::find_first_divergence(a, b, true);
        expect(r.verdict == divg::Verdict::Inconclusive && r.kind == divg::DivergenceKind::MissingRow &&
                   r.logical_pos == 4,
               "uncommitted-both at pos 4 must fail as committed gap");
    }

    // Explicit half-open [pos_min, pos_max) completeness (leading, trailing, and partial)
    {
        auto a = lin;
        auto b = tree;
        a.erase(a.begin());
        b.erase(b.begin());
        const auto r_first = divg::find_first_divergence(a, b, true, 3, 7);
        expect(r_first.verdict == divg::Verdict::Inconclusive && r_first.kind == divg::DivergenceKind::MissingRow &&
                   r_first.logical_pos == 3,
               "missing-first-range must fail at pos 3");

        auto a2 = lin;
        auto b2 = tree;
        a2.pop_back();
        b2.pop_back();
        const auto r_last = divg::find_first_divergence(a2, b2, true, 3, 7);
        expect(r_last.verdict == divg::Verdict::Inconclusive && r_last.kind == divg::DivergenceKind::MissingRow &&
                   r_last.logical_pos == 6,
               "missing-last-range must fail at pos 6");

        auto a3 = lin;
        auto b3 = tree;
        a3.resize(1);
        b3.resize(1);
        const auto r_part = divg::find_first_divergence(a3, b3, true, 3, 7);
        expect(r_part.verdict == divg::Verdict::Inconclusive && r_part.kind == divg::DivergenceKind::MissingRow &&
                   r_part.logical_pos == 4,
               "partial range must fail at pos 4");
    }

    // Run alignment, run regression 0->1->0 / 1->0->1, cross-duplicate, position-reversed, invalid win_row
    {
        auto a = lin;
        auto b = tree;
        a[2].run_seq = 1;
        a[3].run_seq = 1;
        b[2].run_seq = 1;
        b[3].run_seq = 1;
        const auto r_ok = divg::find_first_divergence(a, b, true);
        expect(r_ok.verdict == divg::Verdict::Pass && r_ok.exact_positions == 4, "two-runs-aligned passes");

        auto a010 = lin;
        auto b010 = tree;
        a010[1].run_seq = 1;
        b010[1].run_seq = 1;
        const auto r_010 = divg::find_first_divergence(a010, b010, true);
        expect(r_010.verdict == divg::Verdict::Inconclusive && r_010.kind == divg::DivergenceKind::RunMismatch,
               "run-010 regression rejected");

        auto a101 = lin;
        auto b101 = tree;
        a101[0].run_seq = 1;
        a101[2].run_seq = 1;
        a101[3].run_seq = 1;
        b101[0].run_seq = 1;
        b101[2].run_seq = 1;
        b101[3].run_seq = 1;
        const auto r_101 = divg::find_first_divergence(a101, b101, true);
        expect(r_101.verdict == divg::Verdict::Inconclusive && r_101.kind == divg::DivergenceKind::RunMismatch,
               "run-101 regression rejected");

        auto ax = lin;
        auto bx = tree;
        for (int i = 0; i < 4; ++i) {
            auto ra = lin[static_cast<size_t>(i)];
            ra.run_seq = 1;
            ax.push_back(ra);
            auto rb = tree[static_cast<size_t>(i)];
            rb.run_seq = 1;
            bx.push_back(rb);
        }
        const auto r_xdup = divg::find_first_divergence(ax, bx, true);
        expect(r_xdup.verdict == divg::Verdict::Inconclusive &&
                   r_xdup.kind == divg::DivergenceKind::DuplicateConflict,
               "cross-duplicate round reuse across runs rejected");

        auto brev = tree;
        std::reverse(brev.begin(), brev.end());
        const auto r_rev = divg::find_first_divergence(lin, brev, true);
        expect(r_rev.verdict == divg::Verdict::Inconclusive && r_rev.kind == divg::DivergenceKind::MalformedRecord,
               "position-reversed rejected");

        auto binv = tree;
        binv[1].win_row = binv[1].win_n + 1;
        const auto r_inv = divg::find_first_divergence(lin, binv, true);
        expect(r_inv.verdict == divg::Verdict::Inconclusive && r_inv.kind == divg::DivergenceKind::MalformedRecord,
               "invalid-branch-row rejected");
    }

    // Short fixture via explicit expected_layers=2 + diagnostic uncommitted speculative nodes
    {
        const auto sl0 = make_sample_node(3, 0x11ULL, 40, 2, false, true, 0, 1, 3, 0, 2);
        const auto sl1 = make_sample_node(4, 0x12ULL, 70, 2, false, true, 0, 1, 3, 1, 2);
        const auto st0 = make_sample_node(3, 0x11ULL, 40, 4, true, true, 0, 1, 3, 0, 2);
        const auto st_spec = make_sample_node(4, 0x99ULL, 50, 4, true, false, 0, 1, 3, 1, 2);
        const auto st1 = make_sample_node(4, 0x12ULL, 70, 4, true, true, 0, 1, 3, 3, 2);

        const auto r_def = divg::find_first_divergence({sl0, sl1}, {st0, st_spec, st1}, true);
        expect(r_def.verdict == divg::Verdict::Inconclusive && r_def.kind == divg::DivergenceKind::MissingLayers &&
                   r_def.layer == 2,
               "2-layer fixture fails under default 40-layer Qwen4 requirement");

        divg::CompareOptions short_opts{};
        short_opts.expected_layers = 2;
        const auto r_short = divg::find_first_divergence({sl0, sl1}, {st0, st_spec, st1}, short_opts);
        expect(r_short.verdict == divg::Verdict::Pass && r_short.exact_positions == 2,
               "2-layer fixture passes with explicit expected_layers=2");

        short_opts.main_path_only = false;
        const auto r_all = divg::find_first_divergence({sl0, sl1}, {st0, st_spec, st1}, short_opts);
        expect(r_all.verdict == divg::Verdict::Pass && r_all.unpaired_speculative_nodes == 1,
               "all-nodes mode tracks unpaired speculative node cleanly");
    }

    // Earlier divergence still wins over later missing tail row (no gap before pos 3)
    {
        auto b_div = tree;
        b_div[0].argmax_tok = 999;
        b_div.pop_back();
        const auto r = divg::find_first_divergence(lin, b_div, true);
        expect(r.verdict == divg::Verdict::Divergence && r.found &&
                   r.kind == divg::DivergenceKind::LogitArgmaxDiff && r.logical_pos == 3 &&
                   r.missing_tree_positions == 1,
               "earlier measured divergence takes precedence over trailing missing row");
    }

    // Uncommitted speculative node embedded inside valid 40-layer stream
    {
        std::vector<divg::NodeCapture> tree_with_spec = {tree[0], t_spec, tree[1], tree[2], tree[3]};
        const auto r = divg::find_first_divergence(lin, tree_with_spec, true);
        expect(r.verdict == divg::Verdict::Pass && r.exact_positions == 4,
               "40-layer stream with uncommitted branch node passes");
    }
}

void test_single_token_between_windows() {
    divg::DivergeConfig cfg{};
    cfg.capture_path = "mem";
    cfg.pos_min = 3;
    cfg.max_rounds = 3;
    MemorySink sink;
    divg::RoundRecorder rec(cfg, &sink);
    const int32_t tokens[] = {1, 2, 3, 4, 5, 6, 7};
    rec.on_commit_tokens(0, tokens, 3);
    rec.begin_window(3, tokens + 3, 2, false, nullptr, nullptr);
    rec.finish_keep(3, 1, nullptr, tokens + 3);
    bool active = false;
    {
        divg::SingleTokenCapture skip(active);
        skip.begin(rec, 4, tokens[4], 0, false, true);
        expect(!active && !rec.staged_active(), "no capture during graph recording");
    }
    {
        divg::SingleTokenCapture aborted(active);
        aborted.begin(rec, 4, tokens[4], 0, false, false);
        expect(active && rec.staged_active(), "scalar evaluation is staged before running layers");
    }
    expect(!active && !rec.staged_active() && sink.lines.size() == 2 &&
               rec.committed_prefix_len() == 4 && rec.captured_rounds() == 1,
           "aborting a single step publishes no partial record and advances no prefix");
    {
        divg::SingleTokenCapture one(active);
        one.begin(rec, 4, tokens[4], 0, false, false);
        one.commit(6, 1.5f);
        expect(!active && !rec.staged_active(), "scalar capture closes before the next layer");
    }
    expect(sink.lines.size() == 3 && sink.lines.back().find("\"win_n\":1") != std::string::npos &&
               sink.lines.back().find("\"logical_pos\":4") != std::string::npos &&
               sink.lines.back().find("\"token\":5") != std::string::npos &&
               sink.lines.back().find("\"top1_logit_bits\":\"3fc00000\"") != std::string::npos,
           "single step records the original token and raw selected score");
    expect(rec.committed_prefix_len() == 5 && rec.prefix_synced(), "scalar commit counted exactly once");
    rec.begin_window(5, tokens + 5, 2, false, nullptr, nullptr);
    rec.finish_keep(5, 2, nullptr, tokens + 5);
    expect(rec.captured_rounds() == 3 && rec.committed_prefix_len() == 7 && rec.prefix_synced(),
           "window after single token stays prefix aligned");
    divg::SingleTokenCapture exhausted(active);
    exhausted.begin(rec, 7, 8, 0, false, false);
    expect(!active && !rec.staged_active(), "single step respects exhausted capture budget");
}

void test_sink_write_and_commit_path_validation(const std::string& out_dir) {
    divg::DivergeConfig cfg{};
    cfg.capture_path = "mem";
    cfg.max_rounds = 4;
    cfg.max_layers = 40;

    // 1. Mid-round sink write failure
    {
        FailingSink bad_sink(/*fail_after=*/1);
        divg::RoundRecorder rec(cfg, &bad_sink);
        const int32_t prompt[3] = {10, 20, 30};
        rec.on_commit_tokens(0, prompt, 3);
        const int32_t w[2] = {40, 50};
        rec.begin_window(3, w, 2, false, nullptr, nullptr);
        rec.finish_keep(3, 2, nullptr, w);

        expect(rec.write_failures() == 1 && !rec.sink_healthy() && rec.captured_rounds() == 0,
               "mid-round write failure counted and stops capture");
        expect(!rec.should_capture_now(5, 0, false, false), "unhealthy sink disables further captures");
        expect(!rec.staged_active() && rec.committed_prefix_len() == 5,
               "prefix advances cleanly and no staged state remains after sink failure");
        rec.on_reset();
        expect(!rec.sink_healthy() && rec.write_failures() == 1, "on_reset preserves observed sink failure state");
    }

    // 2. Reversed commit path wrong_path={3, 0} must be rejected (depth, order, ancestry, token mismatch)
    {
        MemorySink sink;
        divg::RoundRecorder rec(cfg, &sink);
        const int32_t prompt[3] = {10, 20, 30};
        rec.on_commit_tokens(0, prompt, 3);
        const int32_t tw[4] = {40, 50, 60, 70};
        const int32_t acc[2] = {40, 70};
        const int8_t dep[4] = {0, 1, 2, 1};
        const int8_t anc[4][8] = {{0}, {0, 1}, {0, 1, 2}, {0, 3}};
        const int8_t wrong_path[2] = {3, 0};
        rec.begin_window(3, tw, 4, true, dep, anc);
        rec.finish_keep(3, 2, wrong_path, acc);
        expect(sink.lines.empty() && rec.captured_rounds() == 0 && rec.write_failures() == 1 && !rec.sink_healthy(),
               "reversed commit path {3,0} rejected without emitting lines");
        expect(rec.committed_prefix_len() == 5, "prefix tracker still advances cleanly after rejected commit path");
    }

    // 3. Disconnected ancestry jump {0, 1, 4} where anc[4] = {0, 3, 4} must be rejected
    {
        MemorySink sink;
        divg::RoundRecorder rec(cfg, &sink);
        const int32_t prompt[3] = {10, 20, 30};
        rec.on_commit_tokens(0, prompt, 3);
        const int32_t tw[5] = {40, 50, 60, 70, 80};
        const int32_t acc[3] = {40, 50, 80};
        const int8_t dep[5] = {0, 1, 2, 1, 2};
        const int8_t anc[5][8] = {{0}, {0, 1}, {0, 1, 2}, {0, 3}, {0, 3, 4}};
        const int8_t bad_anc_path[3] = {0, 1, 4};
        rec.begin_window(3, tw, 5, true, dep, anc);
        rec.finish_keep(3, 3, bad_anc_path, acc);
        expect(sink.lines.empty() && rec.write_failures() == 1 && !rec.sink_healthy(),
               "disconnected ancestry commit path rejected");
    }

    // 4. Committed token mismatch against staged node must be rejected
    {
        MemorySink sink;
        divg::RoundRecorder rec(cfg, &sink);
        const int32_t prompt[3] = {10, 20, 30};
        rec.on_commit_tokens(0, prompt, 3);
        const int32_t tw[4] = {40, 50, 60, 70};
        const int32_t bad_acc[2] = {40, 999};
        const int8_t dep[4] = {0, 1, 2, 1};
        const int8_t anc[4][8] = {{0}, {0, 1}, {0, 1, 2}, {0, 3}};
        const int8_t good_path[2] = {0, 3};
        rec.begin_window(3, tw, 4, true, dep, anc);
        rec.finish_keep(3, 2, good_path, bad_acc);
        expect(sink.lines.empty() && rec.write_failures() == 1 && !rec.sink_healthy(),
               "accepted_tokens mismatch against staged commit path rejected");
    }

    // 5. Duplicate commit path index and null sink
    {
        MemorySink sink;
        divg::RoundRecorder rec(cfg, &sink);
        const int32_t prompt[2] = {1, 2};
        rec.on_commit_tokens(0, prompt, 2);
        const int32_t w[2] = {3, 4};
        rec.begin_window(2, w, 2, true, nullptr, nullptr);
        const int8_t dup_path[2] = {0, 0};
        rec.finish_keep(2, 2, dup_path, w);
        expect(sink.lines.empty() && rec.write_failures() == 1, "duplicate commit path index rejected");

        divg::RoundRecorder rec_null(cfg, nullptr);
        rec_null.on_commit_tokens(0, prompt, 2);
        rec_null.begin_window(2, w, 1, false, nullptr, nullptr);
        rec_null.finish_keep(2, 1, nullptr, w);
        expect(rec_null.write_failures() == 1 && !rec_null.sink_healthy(), "null sink flagged as failure");
    }

    // 6. FileJsonlSink to unwritable path
    if (!out_dir.empty()) {
        const std::string bad_path = out_dir + "/no_such_subdir/trace.jsonl";
        divg::FileJsonlSink fsink(bad_path);
        expect(!fsink.write_line("{\"test\":1}") && !fsink.healthy() && fsink.write_failures() == 1,
               "FileJsonlSink detects fopen/write failure on invalid path");
    }
}

void test_recorder_fallback_and_jsonl_emission(const std::string& out_dir) {
    divg::DivergeConfig cfg{};
    cfg.capture_path = "mem";
    cfg.max_rounds = 4;
    cfg.max_layers = 40;

    MemorySink sink;
    divg::RoundRecorder rec(cfg, &sink);
    const int32_t prompt[3] = {10, 20, 30};
    rec.on_commit_tokens(0, prompt, 3);

    const int32_t w_abort[2] = {40, 50};
    rec.begin_window(3, w_abort, 2, false, nullptr, nullptr);
    expect(rec.staged_active(), "staged active during window");
    rec.discard_staged();
    expect(!rec.staged_active() && sink.lines.empty() && rec.captured_rounds() == 0 && rec.committed_prefix_len() == 3,
           "discard_staged leaves zero emitted lines and exact prefix length");

    if (!out_dir.empty()) {
        auto write_scenario = [&](const std::string& lin_file, const std::string& tree_file, bool inject_route_flip) {
            divg::DivergeConfig c_lin = cfg;
            c_lin.capture_path = lin_file;
            divg::FileJsonlSink s_lin(lin_file);
            divg::RoundRecorder r_lin(c_lin, &s_lin);

            divg::DivergeConfig c_tr = cfg;
            c_tr.capture_path = tree_file;
            divg::FileJsonlSink s_tr(tree_file);
            divg::RoundRecorder r_tr(c_tr, &s_tr);

            r_lin.on_commit_tokens(0, prompt, 3);
            r_tr.on_commit_tokens(0, prompt, 3);

            const int32_t lw[2] = {40, 70};
            const int32_t tw[4] = {40, 50, 60, 70};
            const int8_t tdep[4] = {0, 1, 2, 1};
            const int8_t tanc[4][8] = {
                {0, 0, 0, 0, 0, 0, 0, 0},
                {0, 1, 0, 0, 0, 0, 0, 0},
                {0, 1, 2, 0, 0, 0, 0, 0},
                {0, 3, 0, 0, 0, 0, 0, 0},
            };
            r_lin.begin_window(3, lw, 2, false, nullptr, nullptr);
            r_tr.begin_window(3, tw, 4, true, tdep, tanc);

            const float ao[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            const float xn[4] = {0.25f, 0.5f, 0.75f, 1.0f};
            const float outv[4] = {-1.0f, 0.5f, 0.25f, 2.0f};
            const int32_t ids_ok[8] = {2, 4, 6, 8, 10, 12, 14, 16};
            const int32_t ids_flip[8] = {2, 4, 6, 8, 10, 12, 14, 99};
            const float wts[8] = {0.2f, 0.15f, 0.15f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
            const uint16_t kvk[4] = {0x3c00, 0x4000, 0x3800, 0xbc00};
            const int32_t qsa[4] = {0, 1, 2, 3};
            const auto d_ao = divg::hash_f32_vector(ao, 4);
            const auto d_xn = divg::hash_f32_vector(xn, 4);
            const auto d_out = divg::hash_f32_vector(outv, 4);
            const auto d_kvk = divg::hash_f16_kv_row(kvk, 4);
            const auto d_qsa = divg::hash_qsa_sel_logical(qsa, 4, 3, false, 0, nullptr);

            for (int u = 0; u < 2; ++u) {
                for (int il = 0; il < 40; ++il) {
                    const bool is_gdn = ((il % 4) != 3);
                    r_lin.record_layer_attn(il, is_gdn, u, d_ao, is_gdn ? divg::KvKeyDigest{} : d_kvk,
                                            is_gdn ? divg::QsaSelDigest{} : d_qsa);
                    r_lin.record_layer_ffn_in(il, is_gdn, u, d_xn);
                    r_lin.record_layer_tail(il, is_gdn, u, divg::hash_route(ids_ok, wts, 8), d_out);
                }
                r_lin.record_row_pick(u, u == 0 ? 70 : 80, 0.9f);
            }
            for (int u = 0; u < 4; ++u) {
                for (int il = 0; il < 40; ++il) {
                    const bool is_gdn = ((il % 4) != 3);
                    r_tr.record_layer_attn(il, is_gdn, u, d_ao, is_gdn ? divg::KvKeyDigest{} : d_kvk,
                                           is_gdn ? divg::QsaSelDigest{} : d_qsa);
                    r_tr.record_layer_ffn_in(il, is_gdn, u, d_xn);
                    const int32_t* use_ids = (inject_route_flip && u == 3 && il == 0) ? ids_flip : ids_ok;
                    r_tr.record_layer_tail(il, is_gdn, u, divg::hash_route(use_ids, wts, 8), d_out);
                }
                r_tr.record_row_pick(u, u == 0 ? 70 : 80, 0.9f);
            }
            const int8_t cpath[2] = {0, 3};
            const int32_t acc[2] = {40, 70};
            r_lin.finish_keep(3, 2, nullptr, lw);
            r_tr.finish_keep(3, 2, cpath, acc);
            expect(r_lin.sink_healthy() && r_tr.sink_healthy(), "scenario sinks healthy");
            s_lin.close();
            s_tr.close();
        };

        write_scenario(out_dir + "/lin_exact.jsonl", out_dir + "/tree_exact.jsonl", false);
        write_scenario(out_dir + "/lin_diff.jsonl", out_dir + "/tree_diff.jsonl", true);

        // Emit a 1:1 C++ <-> Python parity manifest across PASS, DIVERGENCE, and INCONCLUSIVE cases.
        auto emit_parity_case = [&](std::FILE* mf, const std::string& name,
                                    const std::vector<divg::NodeCapture>& lnodes,
                                    const std::vector<divg::NodeCapture>& tnodes,
                                    const divg::CompareOptions& opts) {
            const std::string lf = out_dir + "/parity_" + name + "_lin.jsonl";
            const std::string tf = out_dir + "/parity_" + name + "_tree.jsonl";
            for (const auto& [path, vec] : std::vector<std::pair<std::string, const std::vector<divg::NodeCapture>*>>{
                     {lf, &lnodes}, {tf, &tnodes}}) {
                if (vec->empty()) {
                    std::FILE* empty_f = std::fopen(path.c_str(), "wb");
                    expect(empty_f != nullptr && std::fclose(empty_f) == 0, "parity empty create");
                } else {
                    divg::FileJsonlSink s(path);
                    for (const auto& n : *vec) {
                        expect(s.write_line(divg::serialize_node_capture_jsonl(n.run_seq, n)), "parity write");
                    }
                    expect(s.close(), "parity close");
                }
            }
            const auto rep = divg::find_first_divergence(lnodes, tnodes, opts);
            std::fprintf(
                mf,
                "{\"name\":\"%s\",\"main_only\":%d,\"expected_layers\":%d,\"require_route\":%d,"
                "\"require_tree\":%d,\"pos_min\":%s,\"pos_max\":%s,\"lin\":\"%s\",\"tree\":\"%s\","
                "\"verdict\":\"%s\",\"kind\":\"%s\",\"category\":\"%s\","
                "\"run\":%lld,\"logical_pos\":%lld,\"layer\":%d,"
                "\"comparable_positions\":%d,\"exact_positions\":%d,\"tree_branched_positions\":%d,"
                "\"prefix_mismatched_positions\":%d,\"missing_linear_positions\":%d,"
                "\"missing_tree_positions\":%d,\"unsynced_positions\":%d,"
                "\"duplicate_conflicts\":%d,\"unpaired_speculative_nodes\":%d}\n",
                name.c_str(), opts.main_path_only ? 1 : 0, opts.expected_layers, opts.require_route ? 1 : 0,
                opts.require_tree ? 1 : 0,
                opts.pos_min.has_value() ? std::to_string(*opts.pos_min).c_str() : "null",
                opts.pos_max.has_value() ? std::to_string(*opts.pos_max).c_str() : "null", lf.c_str(), tf.c_str(),
                divg::verdict_name(rep.verdict), divg::divergence_kind_name(rep.kind),
                divg::divergence_category_name(rep.verdict, rep.kind),
                static_cast<long long>(rep.run_seq), static_cast<long long>(rep.logical_pos), rep.layer,
                rep.comparable_positions, rep.exact_positions, rep.tree_branched_positions,
                rep.prefix_mismatched_positions, rep.missing_linear_positions, rep.missing_tree_positions,
                rep.unsynced_positions, rep.duplicate_conflicts, rep.unpaired_speculative_nodes);
        };

        std::FILE* mf = std::fopen((out_dir + "/parity_manifest.jsonl").c_str(), "wb");
        expect(mf != nullptr, "open parity_manifest.jsonl");
        if (mf) {
            const auto lin = make_four_step_stream(false);
            const auto tree = make_four_step_stream(true);
            const auto t_spec = make_sample_node(4, 0x9999ULL, 50, 4, true, false, 0, 1, 3, 1, 40);
            const std::vector<divg::NodeCapture> tree_spec = {tree[0], t_spec, tree[1], tree[2], tree[3]};
            divg::CompareOptions def{};
            divg::CompareOptions all_opts{};
            all_opts.main_path_only = false;

            emit_parity_case(mf, "ok", lin, tree_spec, def);
            emit_parity_case(mf, "ok_all_nodes", lin, tree_spec, all_opts);
            emit_parity_case(mf, "empty_tree", lin, {}, def);

            auto a39 = lin;
            auto b39 = tree;
            for (auto& n : a39) n.layers.pop_back();
            for (auto& n : b39) n.layers.pop_back();
            emit_parity_case(mf, "missing_layer_39_both", a39, b39, def);

            auto a7 = lin;
            auto b7 = tree;
            for (auto& n : a7) n.layers.erase(n.layers.begin() + 7);
            for (auto& n : b7) n.layers.erase(n.layers.begin() + 7);
            emit_parity_case(mf, "missing_layer_7_both", a7, b7, def);

            auto ar = lin;
            auto br = tree;
            for (auto& n : ar) n.layers[0].route.valid = false;
            for (auto& n : br) n.layers[0].route.valid = false;
            emit_parity_case(mf, "missing_route_both", ar, br, def);

            divg::CompareOptions dense_opts{};
            dense_opts.require_route = false;
            emit_parity_case(mf, "dense_explicit_ok", ar, br, dense_opts);

            auto agap = lin;
            auto bgap = tree;
            agap.erase(agap.begin() + 1);
            bgap.erase(bgap.begin() + 1);
            emit_parity_case(mf, "missing_pos_4_both", agap, bgap, def);

            auto bgap_num = bgap;
            bgap_num[1].layers[0].attn_out.fnv64 ^= 1ULL;
            emit_parity_case(mf, "numeric_after_gap", agap, bgap_num, def);

            divg::CompareOptions range_opts{};
            range_opts.pos_min = 3;
            range_opts.pos_max = 7;
            auto af = lin;
            auto bf = tree;
            af.erase(af.begin());
            bf.erase(bf.begin());
            emit_parity_case(mf, "missing_first_range", af, bf, range_opts);

            auto al = lin;
            auto bl = tree;
            al.pop_back();
            bl.pop_back();
            emit_parity_case(mf, "missing_last_range", al, bl, range_opts);

            auto a2r = lin;
            auto b2r = tree;
            a2r[2].run_seq = 1;
            a2r[3].run_seq = 1;
            b2r[2].run_seq = 1;
            b2r[3].run_seq = 1;
            emit_parity_case(mf, "two_runs_aligned", a2r, b2r, def);

            auto a010 = lin;
            auto b010 = tree;
            a010[1].run_seq = 1;
            b010[1].run_seq = 1;
            emit_parity_case(mf, "run_010", a010, b010, def);

            auto ax = lin;
            auto bx = tree;
            for (int i = 0; i < 4; ++i) {
                auto ra = lin[static_cast<size_t>(i)];
                ra.run_seq = 1;
                ax.push_back(ra);
                auto rb = tree[static_cast<size_t>(i)];
                rb.run_seq = 1;
                bx.push_back(rb);
            }
            emit_parity_case(mf, "cross_duplicate", ax, bx, def);

            auto brev = tree;
            std::reverse(brev.begin(), brev.end());
            emit_parity_case(mf, "position_reversed", lin, brev, def);

            auto binv = tree;
            binv[1].win_row = binv[1].win_n + 1;
            emit_parity_case(mf, "invalid_branch_row", lin, binv, def);

            auto bpb = tree;
            bpb[0].top1_logit_bits = 0x3f800000u;
            emit_parity_case(mf, "pick_bits", lin, bpb, def);

            auto bdiv = tree;
            bdiv[0].argmax_tok = 999;
            bdiv.pop_back();
            emit_parity_case(mf, "div_before_missing_tail", lin, bdiv, def);

            const auto sl0 = make_sample_node(3, 0x11ULL, 40, 2, false, true, 0, 1, 3, 0, 2);
            const auto sl1 = make_sample_node(4, 0x12ULL, 70, 2, false, true, 0, 1, 3, 1, 2);
            const auto st0 = make_sample_node(3, 0x11ULL, 40, 4, true, true, 0, 1, 3, 0, 2);
            const auto st1 = make_sample_node(4, 0x12ULL, 70, 4, true, true, 0, 1, 3, 3, 2);
            divg::CompareOptions short_opts{};
            short_opts.expected_layers = 2;
            emit_parity_case(mf, "short_fixture_explicit", {sl0, sl1}, {st0, st1}, short_opts);

            // r4 parity cases: self-compare, strict tree mode, per-run branch check, QSA invalid remap vs routing diff.
            divg::CompareOptions strict_opts{};
            strict_opts.require_tree = true;
            strict_opts.pos_min = 3;
            strict_opts.pos_max = 7;

            divg::CompareOptions strict_unbounded{};
            strict_unbounded.require_tree = true;

            emit_parity_case(mf, "self_both_linear", lin, lin, def);
            emit_parity_case(mf, "strict_tree_ok", lin, tree_spec, strict_opts);
            emit_parity_case(mf, "strict_unbounded_rejected", lin, tree_spec, strict_unbounded);
            emit_parity_case(mf, "strict_both_linear_rejected", lin, lin, strict_opts);
            emit_parity_case(mf, "strict_both_tree_rejected", tree, tree, strict_opts);

            auto b_one_run_lin = b2r;
            b_one_run_lin[2].branched = false;
            b_one_run_lin[2].win_n = 2;
            b_one_run_lin[2].win_row = 0;
            b_one_run_lin[3].branched = false;
            b_one_run_lin[3].win_n = 2;
            b_one_run_lin[3].win_row = 1;
            divg::CompareOptions strict_2r_unbounded{};
            strict_2r_unbounded.require_tree = true;
            emit_parity_case(mf, "strict_second_run_no_tree", a2r, b_one_run_lin, strict_2r_unbounded);

            auto a_uncomm_tail = lin;
            auto b_uncomm_tail = tree;
            a_uncomm_tail[2].committed = false;
            a_uncomm_tail[3].committed = false;
            b_uncomm_tail[2].committed = false;
            b_uncomm_tail[3].committed = false;
            emit_parity_case(mf, "last_window_uncommitted", a_uncomm_tail, b_uncomm_tail, def);

            auto b_qsa_bad = tree;
            const int32_t bad_sel[4] = {0, 1, 2, 4};
            const int8_t anc0[8] = {0};
            b_qsa_bad[0].layers[3].qsa_sel = divg::hash_qsa_sel_logical(bad_sel, 4, 3, true, 0, anc0);
            emit_parity_case(mf, "qsa_bad_one", lin, b_qsa_bad, def);
            emit_parity_case(mf, "qsa_bad_one_strict", lin, b_qsa_bad, strict_opts);

            auto a_qsa_bad = lin;
            a_qsa_bad[0].layers[3].qsa_sel = b_qsa_bad[0].layers[3].qsa_sel;
            emit_parity_case(mf, "qsa_bad_both", a_qsa_bad, b_qsa_bad, def);

            auto b_qsa_legit = tree;
            const int32_t legit_sel[4] = {0, 1, 2, 7};
            b_qsa_legit[0].layers[3].qsa_sel = divg::hash_qsa_sel_logical(legit_sel, 4, 3, false, 0, nullptr);
            emit_parity_case(mf, "qsa_legitimate_strict", lin, b_qsa_legit, strict_opts);

            auto b_partial_branch = tree;
            b_partial_branch[0].branched = false;
            b_partial_branch[0].win_n = 2;
            b_partial_branch[0].win_row = 0;
            b_partial_branch[1].branched = false;
            b_partial_branch[1].win_n = 2;
            b_partial_branch[1].win_row = 1;
            emit_parity_case(mf, "strict_partial_branch_ok", lin, b_partial_branch, strict_opts);

            expect(std::fclose(mf) == 0, "close parity_manifest.jsonl");
        }
    }
}

void test_strict_tree_and_qsa_remap_soundness() {
    const auto lin = make_four_step_stream(false);
    const auto tree = make_four_step_stream(true);

    // 1. Self-comparison mode preserved: linear vs linear passes with tree_branched_positions=0.
    {
        const auto rep = divg::find_first_divergence(lin, lin, true, 3, 7);
        expect(rep.verdict == divg::Verdict::Pass && rep.exact_positions == 4 && rep.tree_branched_positions == 0,
               "self-compare linear vs linear passes with 0 tree_branched_positions");
    }

    // 2. Strict tree mode: requires linear ref, >=1 committed branched comparable row per run, explicit [pos_min, pos_max).
    {
        divg::CompareOptions strict{};
        strict.require_tree = true;
        strict.pos_min = 3;
        strict.pos_max = 7;

        const auto r_ok = divg::find_first_divergence(lin, tree, strict);
        expect(r_ok.verdict == divg::Verdict::Pass && r_ok.exact_positions == 4 && r_ok.tree_branched_positions == 4,
               "strict tree mode passes valid linear vs tree over explicit [3,7)");

        const auto r_lin = divg::find_first_divergence(lin, lin, strict);
        expect(r_lin.verdict == divg::Verdict::Inconclusive && r_lin.kind == divg::DivergenceKind::MissingTreeBranch &&
                   r_lin.tree_branched_positions == 0,
               "strict tree mode rejects linear vs linear as MissingTreeBranch");

        const auto r_tt = divg::find_first_divergence(tree, tree, strict);
        expect(r_tt.verdict == divg::Verdict::Inconclusive && r_tt.kind == divg::DivergenceKind::NonLinearReference,
               "strict tree mode rejects branched reference side as NonLinearReference");

        divg::CompareOptions strict_unbounded{};
        strict_unbounded.require_tree = true;
        const auto r_unb = divg::find_first_divergence(lin, tree, strict_unbounded);
        expect(r_unb.verdict == divg::Verdict::Inconclusive && r_unb.kind == divg::DivergenceKind::MissingRange,
               "strict tree mode rejects unbounded call as MissingRange");

        auto l_trunc = lin;
        auto t_trunc = tree;
        l_trunc.resize(2);
        t_trunc.resize(2);
        const auto r_trunc = divg::find_first_divergence(l_trunc, t_trunc, strict);
        expect(r_trunc.verdict == divg::Verdict::Inconclusive && r_trunc.kind == divg::DivergenceKind::MissingRow &&
                   r_trunc.logical_pos == 5,
               "strict tree mode rejects dual-side tail truncation at pos 5");

        // Linear-vs-linear diff in strict mode still reports MissingTreeBranch (never claims tree divergence).
        auto lin_diff = lin;
        lin_diff[0].argmax_tok = 999;
        const auto r_ld = divg::find_first_divergence(lin, lin_diff, strict);
        expect(r_ld.verdict == divg::Verdict::Inconclusive && r_ld.kind == divg::DivergenceKind::MissingTreeBranch,
               "strict tree mode rejects linear-only diff as MissingTreeBranch");
    }

    // 3. Per-run branched verification: run 0 branched + run 1 linear fails run 1; both runs branched passes.
    {
        auto a2 = lin;
        auto b2 = tree;
        for (int i = 0; i < 2; ++i) {
            auto la = lin[static_cast<size_t>(i)];
            la.run_seq = 1;
            la.round_seq = 3;
            a2.push_back(la);
            auto tb = tree[static_cast<size_t>(i)];
            tb.run_seq = 1;
            tb.round_seq = 3;
            b2.push_back(tb);
        }
        // Keep only [3, 5) on both run 0 and run 1
        std::vector<divg::NodeCapture> a2_short = {lin[0], lin[1], a2[4], a2[5]};
        std::vector<divg::NodeCapture> b2_short = {tree[0], tree[1], b2[4], b2[5]};

        divg::CompareOptions strict_2r{};
        strict_2r.require_tree = true;
        strict_2r.pos_min = 3;
        strict_2r.pos_max = 5;
        const auto r_both = divg::find_first_divergence(a2_short, b2_short, strict_2r);
        expect(r_both.verdict == divg::Verdict::Pass && r_both.tree_branched_positions == 4,
               "two-run strict tree check passes when every run has committed branched rows");

        b2_short[2].branched = false;
        b2_short[2].win_n = 2;
        b2_short[2].win_row = 0;
        b2_short[3].branched = false;
        b2_short[3].win_n = 2;
        b2_short[3].win_row = 1;
        const auto r_miss_r1 = divg::find_first_divergence(a2_short, b2_short, strict_2r);
        expect(r_miss_r1.verdict == divg::Verdict::Inconclusive &&
                   r_miss_r1.kind == divg::DivergenceKind::MissingTreeBranch && r_miss_r1.run_seq == 1 &&
                   r_miss_r1.tree_branched_positions == 2,
               "per-run strict tree check rejects run 1 lacking committed branched rows");
    }

    // 4. QSA invalid remap (single-side AND both-sides) -> Inconclusive(InvalidQsaRemap), NOT QsaSelDiff.
    {
        auto b_bad = tree;
        const int32_t bad_sel[4] = {0, 1, 2, 4};
        const int8_t anc0[8] = {0};
        b_bad[0].layers[3].qsa_sel = divg::hash_qsa_sel_logical(bad_sel, 4, 3, true, 0, anc0);
        expect(b_bad[0].layers[3].qsa_sel.invalid_remap == 1, "invalid_remap populated");

        const auto r_one = divg::find_first_divergence(lin, b_bad, true, 3, 7);
        expect(r_one.verdict == divg::Verdict::Inconclusive && !r_one.found &&
                   r_one.kind == divg::DivergenceKind::InvalidQsaRemap && r_one.layer == 3,
               "single-side QSA invalid remap is Inconclusive(InvalidQsaRemap), not routing divergence");

        auto a_bad = lin;
        a_bad[0].layers[3].qsa_sel = b_bad[0].layers[3].qsa_sel;
        const auto r_both = divg::find_first_divergence(a_bad, b_bad, true, 3, 7);
        expect(r_both.verdict == divg::Verdict::Inconclusive && r_both.kind == divg::DivergenceKind::InvalidQsaRemap &&
                   r_both.layer == 3,
               "both-side QSA invalid remap is Inconclusive(InvalidQsaRemap)");

        auto b_legit = tree;
        const int32_t legit_sel[4] = {0, 1, 2, 7};
        b_legit[0].layers[3].qsa_sel = divg::hash_qsa_sel_logical(legit_sel, 4, 3, false, 0, nullptr);
        const auto r_legit = divg::find_first_divergence(lin, b_legit, true, 3, 7, 40, true, true);
        expect(r_legit.verdict == divg::Verdict::Divergence && r_legit.found &&
                   r_legit.kind == divg::DivergenceKind::QsaSelDiff && r_legit.layer == 3,
               "valid QSA selection mismatch with invalid_remap=0 remains Divergence(QsaSelDiff)");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string out_dir = (argc >= 2 && argv[1]) ? std::string(argv[1]) : std::string();
    test_default_off_and_env_parsing();
    test_parity_policies();
    test_qsa_logical_normalization_and_prefix_tracker();
    test_routing_vs_numeric_classification();
    test_negative_soundness_and_dual_side_gaps();
    test_strict_tree_and_qsa_remap_soundness();
    test_single_token_between_windows();
    test_sink_write_and_commit_path_validation(out_dir);
    test_recorder_fallback_and_jsonl_emission(out_dir);
    if (g_failures > 0) {
        std::cerr << "divergence contract failures: " << g_failures << "\n";
        return 1;
    }
    std::cout << "divergence C++20 contracts: PASS\n";
    return 0;
}
