#pragma once

#include "inference/speculation/divergence/domain/types.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace moe_turbo::speculation::divergence {

inline bool vec_digest_equal(const VecDigest& a, const VecDigest& b) noexcept {
    return a.count == b.count && a.fnv64 == b.fnv64 && a.nonfinite == b.nonfinite;
}

inline bool kv_key_digest_equal(const KvKeyDigest& a, const KvKeyDigest& b) noexcept {
    return a.valid == b.valid && a.count == b.count && a.fnv64 == b.fnv64;
}

inline bool qsa_sel_digest_equal(const QsaSelDigest& a, const QsaSelDigest& b) noexcept {
    return a.valid == b.valid && a.count == b.count && a.logical_fnv64 == b.logical_fnv64 &&
           a.invalid_remap == b.invalid_remap;
}

inline int32_t count_route_id_diffs(const RouteSnapshot& a, const RouteSnapshot& b) noexcept {
    const int32_t k = std::min(a.n_used, b.n_used);
    int32_t diff = std::abs(a.n_used - b.n_used);
    for (int32_t i = 0; i < k; ++i) {
        if (a.ids[i] != b.ids[i]) ++diff;
    }
    return diff;
}

namespace detail {

inline bool route_snapshot_equal(const RouteSnapshot& a, const RouteSnapshot& b) noexcept {
    if (a.valid != b.valid) return false;
    if (!a.valid) return true;
    return a.n_used == b.n_used && a.exact_ids_hash == b.exact_ids_hash &&
           a.exact_wts_hash == b.exact_wts_hash && count_route_id_diffs(a, b) == 0;
}

inline bool layer_digest_equal(const LayerDigest& a, const LayerDigest& b) noexcept {
    return a.layer == b.layer && a.is_gdn == b.is_gdn && a.has_attn == b.has_attn &&
           (!a.has_attn || vec_digest_equal(a.attn_out, b.attn_out)) &&
           kv_key_digest_equal(a.kv_key, b.kv_key) && qsa_sel_digest_equal(a.qsa_sel, b.qsa_sel) &&
           a.has_ffn_in == b.has_ffn_in && (!a.has_ffn_in || vec_digest_equal(a.ffn_in, b.ffn_in)) &&
           route_snapshot_equal(a.route, b.route) && a.has_layer_out == b.has_layer_out &&
           (!a.has_layer_out || vec_digest_equal(a.layer_out, b.layer_out));
}

inline bool node_semantics_equal(const NodeCapture& a, const NodeCapture& b) noexcept {
    if (a.run_seq != b.run_seq || a.logical_pos != b.logical_pos || a.token_id != b.token_id ||
        a.prefix_hash != b.prefix_hash || a.prefix_synced != b.prefix_synced || a.has_pick != b.has_pick ||
        a.argmax_tok != b.argmax_tok || a.top1_logit_bits != b.top1_logit_bits ||
        a.layers.size() != b.layers.size()) {
        return false;
    }
    std::map<int32_t, const LayerDigest*> ma;
    std::map<int32_t, const LayerDigest*> mb;
    for (const auto& l : a.layers) {
        if (!ma.emplace(l.layer, &l).second) return false;
    }
    for (const auto& l : b.layers) {
        if (!mb.emplace(l.layer, &l).second) return false;
    }
    if (ma.size() != mb.size()) return false;
    auto ita = ma.begin();
    auto itb = mb.begin();
    for (; ita != ma.end(); ++ita, ++itb) {
        if (ita->first != itb->first || !layer_digest_equal(*ita->second, *itb->second)) return false;
    }
    return true;
}

inline FirstDivergenceReport make_inconclusive(DivergenceKind kind, int64_t run_seq, int64_t pos, uint64_t ph,
                                               int32_t layer, std::string detail) {
    FirstDivergenceReport r{};
    r.verdict = Verdict::Inconclusive;
    r.found = false;
    r.kind = kind;
    r.run_seq = run_seq;
    r.logical_pos = pos;
    r.prefix_hash = ph;
    r.layer = layer;
    r.detail = std::move(detail);
    return r;
}

inline void copy_pair_meta(FirstDivergenceReport& r, const NodeCapture& lin, const NodeCapture& tr) noexcept {
    r.run_seq = lin.run_seq;
    r.logical_pos = lin.logical_pos;
    r.prefix_hash = lin.prefix_hash;
    r.linear_win_n = lin.win_n;
    r.tree_win_n = tr.win_n;
    r.linear_row = lin.win_row;
    r.tree_row = tr.win_row;
    r.tree_branched = tr.branched;
    r.main_path_pair = lin.committed && tr.committed;
}

inline int32_t clamp_add_i32(int32_t cur, int64_t delta) noexcept {
    if (delta <= 0) return cur;
    const int64_t sum = static_cast<int64_t>(cur) + delta;
    return sum > INT32_MAX ? INT32_MAX : static_cast<int32_t>(sum);
}

// Validates per-stream header bounds, window metadata, and run/round/position monotonicity.
inline std::optional<FirstDivergenceReport> validate_capture_stream(const std::vector<NodeCapture>& nodes,
                                                                    const char* side) {
    using RunPosKey = std::pair<int64_t, int64_t>;
    using RunRoundKey = std::pair<int64_t, int64_t>;
    struct RoundMeta {
        int64_t pos0 = 0;
        int32_t win_n = 0;
        bool branched = false;
        int32_t last_win_row = -1;
        std::set<int32_t> seen_rows;
    };

    bool has_prev = false;
    int64_t prev_run = 0;
    int64_t prev_round = 0;
    std::set<RunPosKey> seen_committed;
    std::map<int64_t, int64_t> seen_round_run;
    std::map<int64_t, int64_t> last_committed_pos_in_run;
    std::map<int64_t, int64_t> last_pos0_in_run;
    std::map<RunRoundKey, RoundMeta> round_meta;

    for (const auto& n : nodes) {
        if (n.run_seq < 0 || n.round_seq < 1 || n.pos0 < 0 || n.win_n < 1 || n.win_n > kMaxWindowNodes ||
            n.win_row < 0 || n.win_row >= n.win_n || n.logical_pos < n.pos0 ||
            n.logical_pos >= n.pos0 + static_cast<int64_t>(n.win_n)) {
            return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                     std::string("out-of-bounds node metadata on ") + side);
        }
        if (!n.branched && n.logical_pos != n.pos0 + static_cast<int64_t>(n.win_row)) {
            return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                     std::string("linear logical_pos != pos0 + win_row on ") + side);
        }

        if (has_prev && n.run_seq < prev_run) {
            return make_inconclusive(DivergenceKind::RunMismatch, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                     std::string("run regressed in stream order on ") + side);
        }

        const RunPosKey rp{n.run_seq, n.logical_pos};
        if (n.committed && !seen_committed.insert(rp).second) {
            FirstDivergenceReport ev =
                make_inconclusive(DivergenceKind::DuplicateConflict, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                  std::string("duplicate committed (run, logical_pos) on ") + side);
            ev.duplicate_conflicts = 1;
            return ev;
        }

        const auto it_rr = seen_round_run.find(n.round_seq);
        if (has_prev && n.run_seq > prev_run && n.round_seq == prev_round) {
            return make_inconclusive(DivergenceKind::RunMismatch, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                     std::string("round split across different runs on ") + side);
        }
        if (it_rr != seen_round_run.end() && it_rr->second != n.run_seq) {
            FirstDivergenceReport ev =
                make_inconclusive(DivergenceKind::DuplicateConflict, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                  std::string("round reused across runs on ") + side);
            ev.duplicate_conflicts = 1;
            return ev;
        }
        if (has_prev && n.round_seq < prev_round) {
            return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                     std::string("round regressed in stream order on ") + side);
        }

        if (n.committed) {
            const auto it_lp = last_committed_pos_in_run.find(n.run_seq);
            if (it_lp != last_committed_pos_in_run.end() && n.logical_pos <= it_lp->second) {
                return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                         std::string("committed logical_pos not strictly increasing on ") + side);
            }
            last_committed_pos_in_run[n.run_seq] = n.logical_pos;
        }

        const RunRoundKey rk{n.run_seq, n.round_seq};
        auto it_rm = round_meta.find(rk);
        if (it_rm != round_meta.end()) {
            RoundMeta& rm = it_rm->second;
            if (rm.pos0 != n.pos0 || rm.win_n != n.win_n || rm.branched != n.branched) {
                return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                         std::string("inconsistent window metadata within round on ") + side);
            }
            if (!rm.seen_rows.insert(n.win_row).second) {
                FirstDivergenceReport ev =
                    make_inconclusive(DivergenceKind::DuplicateConflict, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                      std::string("duplicate win_row within round on ") + side);
                ev.duplicate_conflicts = 1;
                return ev;
            }
            if (n.win_row < rm.last_win_row) {
                return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                         std::string("win_row regressed within round on ") + side);
            }
            rm.last_win_row = n.win_row;
        } else {
            const auto it_p0 = last_pos0_in_run.find(n.run_seq);
            if (it_p0 != last_pos0_in_run.end() && n.pos0 <= it_p0->second) {
                return make_inconclusive(DivergenceKind::MalformedRecord, n.run_seq, n.logical_pos, n.prefix_hash, -1,
                                         std::string("window pos0 did not advance across rounds on ") + side);
            }
            last_pos0_in_run[n.run_seq] = n.pos0;
            RoundMeta fresh{};
            fresh.pos0 = n.pos0;
            fresh.win_n = n.win_n;
            fresh.branched = n.branched;
            fresh.last_win_row = n.win_row;
            fresh.seen_rows.insert(n.win_row);
            round_meta.emplace(rk, std::move(fresh));
        }

        seen_round_run[n.round_seq] = n.run_seq;
        prev_run = n.run_seq;
        prev_round = n.round_seq;
        has_prev = true;
    }

    return std::nullopt;
}

}  // namespace detail

// Strictly compares two NodeCapture records at the same (run_seq, logical_pos, prefix_hash, token_id).
// Requires complete coverage of layers 0..expected_layers-1 (default 40 for Qwen4) and route when require_route=true.
inline FirstDivergenceReport compare_node_pair(const NodeCapture& lin, const NodeCapture& tr,
                                               int32_t expected_layers = kDefaultExpectedLayers,
                                               bool require_route = true) {
    FirstDivergenceReport r{};
    detail::copy_pair_meta(r, lin, tr);

    if (expected_layers <= 0) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::MalformedRecord;
        r.detail = "expected_layers must be positive";
        return r;
    }
    if (lin.run_seq != tr.run_seq) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::RunMismatch;
        r.detail = "run_seq mismatch between linear and tree";
        return r;
    }
    if (!lin.prefix_synced || !tr.prefix_synced) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::UnsyncedPrefix;
        r.detail = "prefix_synced=0 on linear or tree";
        return r;
    }
    if (lin.logical_pos != tr.logical_pos || lin.prefix_hash != tr.prefix_hash || lin.token_id != tr.token_id) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::PrefixMismatch;
        r.detail = "logical_pos, prefix_hash, or token mismatch";
        return r;
    }

    std::map<int32_t, const LayerDigest*> lin_layers;
    std::map<int32_t, const LayerDigest*> tr_layers;

    for (const auto& dl : lin.layers) {
        if (dl.layer < 0 || dl.layer >= expected_layers) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MalformedRecord;
            r.layer = dl.layer;
            r.detail = "out-of-range layer index on linear";
            return r;
        }
        if (!lin_layers.emplace(dl.layer, &dl).second) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::DuplicateConflict;
            r.layer = dl.layer;
            r.detail = "duplicate layer index on linear";
            return r;
        }
    }
    for (const auto& dt : tr.layers) {
        if (dt.layer < 0 || dt.layer >= expected_layers) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MalformedRecord;
            r.layer = dt.layer;
            r.detail = "out-of-range layer index on tree";
            return r;
        }
        if (!tr_layers.emplace(dt.layer, &dt).second) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::DuplicateConflict;
            r.layer = dt.layer;
            r.detail = "duplicate layer index on tree";
            return r;
        }
    }

    if (lin_layers.empty() || tr_layers.empty()) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::MissingLayers;
        r.detail = "empty layers list on linear or tree";
        return r;
    }

    for (int32_t layer_id = 0; layer_id < expected_layers; ++layer_id) {
        const auto itl = lin_layers.find(layer_id);
        const auto itt = tr_layers.find(layer_id);
        if (itl == lin_layers.end() || itt == tr_layers.end()) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingLayers;
            r.layer = layer_id;
            r.detail = (itl == lin_layers.end() && itt == tr_layers.end())
                           ? "layer missing on both linear and tree"
                           : (itl == lin_layers.end() ? "layer missing on linear" : "layer missing on tree");
            return r;
        }
        const LayerDigest& dl = *itl->second;
        const LayerDigest& dt = *itt->second;
        if (dl.is_gdn != dt.is_gdn) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingLayers;
            r.layer = layer_id;
            r.detail = "layer is_gdn flag mismatch";
            return r;
        }

        // Stage 1: KV key digest (optional symmetric).
        if (dl.kv_key.valid != dt.kv_key.valid) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = dl.kv_key.valid ? "kvk missing on tree" : "kvk missing on linear";
            return r;
        }
        if (dl.kv_key.valid) {
            if (dl.kv_key.count == 0 || dt.kv_key.count == 0) {
                r.verdict = Verdict::Inconclusive;
                r.kind = DivergenceKind::MissingField;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.detail = "zero-length kvk digest";
                return r;
            }
            if (!kv_key_digest_equal(dl.kv_key, dt.kv_key)) {
                r.verdict = Verdict::Divergence;
                r.found = true;
                r.kind = DivergenceKind::KvKeyNumericDiff;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                return r;
            }
        }

        // Stage 2: QSA selection digest (optional symmetric).
        if (dl.qsa_sel.valid != dt.qsa_sel.valid) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = dl.qsa_sel.valid ? "qsa missing on tree" : "qsa missing on linear";
            return r;
        }
        if (dl.qsa_sel.valid) {
            if (dl.qsa_sel.count < 0 || dt.qsa_sel.count < 0) {
                r.verdict = Verdict::Inconclusive;
                r.kind = DivergenceKind::MissingField;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.detail = "negative qsa count";
                return r;
            }
            if (dl.qsa_sel.invalid_remap > 0 || dt.qsa_sel.invalid_remap > 0) {
                r.verdict = Verdict::Inconclusive;
                r.kind = DivergenceKind::InvalidQsaRemap;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.detail = (dl.qsa_sel.invalid_remap > 0 && dt.qsa_sel.invalid_remap > 0)
                               ? "invalid qsa remap on both linear and tree"
                               : (dl.qsa_sel.invalid_remap > 0 ? "invalid qsa remap on linear"
                                                               : "invalid qsa remap on tree");
                return r;
            }
            if (!qsa_sel_digest_equal(dl.qsa_sel, dt.qsa_sel)) {
                r.verdict = Verdict::Divergence;
                r.found = true;
                r.kind = DivergenceKind::QsaSelDiff;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                return r;
            }
        }

        // Stage 3: Attention / GDN output (required on both sides).
        if (!dl.has_attn || !dt.has_attn || dl.attn_out.count == 0 || dt.attn_out.count == 0) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = "missing attn digest on linear or tree";
            return r;
        }
        if (!vec_digest_equal(dl.attn_out, dt.attn_out)) {
            r.verdict = Verdict::Divergence;
            r.found = true;
            r.kind = DivergenceKind::AttnNumericDiff;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.delta_l2 = std::fabs(dl.attn_out.l2 - dt.attn_out.l2);
            r.delta_sum = std::fabs(dl.attn_out.sum - dt.attn_out.sum);
            r.delta_abs_max =
                std::fabs(static_cast<double>(dl.attn_out.abs_max) - static_cast<double>(dt.attn_out.abs_max));
            return r;
        }

        // Stage 4: FFN / router input (required on both sides).
        if (!dl.has_ffn_in || !dt.has_ffn_in || dl.ffn_in.count == 0 || dt.ffn_in.count == 0) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = "missing ffn_in digest on linear or tree";
            return r;
        }
        if (!vec_digest_equal(dl.ffn_in, dt.ffn_in)) {
            r.verdict = Verdict::Divergence;
            r.found = true;
            r.kind = DivergenceKind::FfnInNumericDiff;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.delta_l2 = std::fabs(dl.ffn_in.l2 - dt.ffn_in.l2);
            r.delta_sum = std::fabs(dl.ffn_in.sum - dt.ffn_in.sum);
            r.delta_abs_max =
                std::fabs(static_cast<double>(dl.ffn_in.abs_max) - static_cast<double>(dt.ffn_in.abs_max));
            if (dl.route.valid && dt.route.valid) {
                r.route_id_mismatches = count_route_id_diffs(dl.route, dt.route);
                r.n_used = std::min(dl.route.n_used, dt.route.n_used);
                for (int32_t k = 0; k < r.n_used; ++k) {
                    r.linear_ids[k] = dl.route.ids[k];
                    r.tree_ids[k] = dt.route.ids[k];
                }
            }
            return r;
        }

        // Stage 5: MoE routing snapshot (required on both sides by default for Qwen4; symmetric if require_route=false).
        if (dl.route.valid != dt.route.valid || (require_route && (!dl.route.valid || !dt.route.valid))) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = (!dl.route.valid && !dt.route.valid) ? "route missing on both linear and tree"
                       : dl.route.valid                     ? "route missing on tree"
                                                            : "route missing on linear";
            return r;
        }
        if (dl.route.valid) {
            if (dl.route.n_used <= 0 || dt.route.n_used <= 0 || dl.route.n_used > kMaxRouteExperts ||
                dt.route.n_used > kMaxRouteExperts) {
                r.verdict = Verdict::Inconclusive;
                r.kind = DivergenceKind::MissingField;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.detail = "invalid route n_used";
                return r;
            }
            const int32_t id_mm = count_route_id_diffs(dl.route, dt.route);
            if (dl.route.n_used != dt.route.n_used || dl.route.exact_ids_hash != dt.route.exact_ids_hash ||
                id_mm != 0) {
                r.verdict = Verdict::Divergence;
                r.found = true;
                r.kind = DivergenceKind::RouteIdsDiff;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.upstream_ffn_in_equal = true;
                r.route_id_mismatches = id_mm;
                r.n_used = std::min(dl.route.n_used, dt.route.n_used);
                for (int32_t k = 0; k < r.n_used; ++k) {
                    r.linear_ids[k] = dl.route.ids[k];
                    r.tree_ids[k] = dt.route.ids[k];
                }
                return r;
            }
            if (dl.route.exact_wts_hash != dt.route.exact_wts_hash) {
                r.verdict = Verdict::Divergence;
                r.found = true;
                r.kind = DivergenceKind::RouteWeightsDiff;
                r.layer = layer_id;
                r.is_gdn = dl.is_gdn;
                r.upstream_ffn_in_equal = true;
                r.n_used = dl.route.n_used;
                for (int32_t k = 0; k < r.n_used; ++k) {
                    r.linear_ids[k] = dl.route.ids[k];
                    r.tree_ids[k] = dt.route.ids[k];
                }
                return r;
            }
        }

        // Stage 6: Layer residual output (required on both sides).
        if (!dl.has_layer_out || !dt.has_layer_out || dl.layer_out.count == 0 || dt.layer_out.count == 0) {
            r.verdict = Verdict::Inconclusive;
            r.kind = DivergenceKind::MissingField;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.detail = "missing out digest on linear or tree";
            return r;
        }
        if (!vec_digest_equal(dl.layer_out, dt.layer_out)) {
            r.verdict = Verdict::Divergence;
            r.found = true;
            r.kind = DivergenceKind::LayerOutNumericDiff;
            r.layer = layer_id;
            r.is_gdn = dl.is_gdn;
            r.upstream_ffn_in_equal = true;
            r.delta_l2 = std::fabs(dl.layer_out.l2 - dt.layer_out.l2);
            r.delta_sum = std::fabs(dl.layer_out.sum - dt.layer_out.sum);
            r.delta_abs_max =
                std::fabs(static_cast<double>(dl.layer_out.abs_max) - static_cast<double>(dt.layer_out.abs_max));
            return r;
        }
    }

    // Stage 7: Output token & top-1 logit bits pick (required on both sides).
    if (!lin.has_pick || !tr.has_pick) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::MissingPick;
        r.detail = !lin.has_pick && !tr.has_pick ? "has_pick=0 on both linear and tree"
                   : !lin.has_pick               ? "has_pick=0 on linear"
                                                 : "has_pick=0 on tree";
        return r;
    }
    if (lin.argmax_tok < 0 || tr.argmax_tok < 0) {
        r.verdict = Verdict::Inconclusive;
        r.kind = DivergenceKind::MissingPick;
        r.detail = "negative argmax_tok with has_pick=1";
        return r;
    }
    if (lin.argmax_tok != tr.argmax_tok) {
        r.verdict = Verdict::Divergence;
        r.found = true;
        r.kind = DivergenceKind::LogitArgmaxDiff;
        r.linear_argmax = lin.argmax_tok;
        r.tree_argmax = tr.argmax_tok;
        r.linear_top1_logit_bits = lin.top1_logit_bits;
        r.tree_top1_logit_bits = tr.top1_logit_bits;
        return r;
    }
    if (lin.top1_logit_bits != tr.top1_logit_bits) {
        r.verdict = Verdict::Divergence;
        r.found = true;
        r.kind = DivergenceKind::LogitTop1BitsDiff;
        r.linear_argmax = lin.argmax_tok;
        r.tree_argmax = tr.argmax_tok;
        r.linear_top1_logit_bits = lin.top1_logit_bits;
        r.tree_top1_logit_bits = tr.top1_logit_bits;
        return r;
    }

    r.verdict = Verdict::Pass;
    r.found = false;
    r.kind = DivergenceKind::None;
    return r;
}

// Fail-closed causal comparison over all committed positions (plus shared speculative nodes if main_path_only=false).
// Enforces stream order, per-run contiguous coverage without common-path gaps, complete explicit [pos_min, pos_max),
// and complete 0..expected_layers-1 layer coverage (default 40 for Qwen4).
inline FirstDivergenceReport find_first_divergence(const std::vector<NodeCapture>& linear_nodes,
                                                   const std::vector<NodeCapture>& tree_nodes,
                                                   const CompareOptions& opts = {}) {
    if (opts.expected_layers <= 0) {
        return detail::make_inconclusive(DivergenceKind::MalformedRecord, -1, -1, 0ULL, -1,
                                         "expected_layers must be positive");
    }
    if (opts.pos_min.has_value() && *opts.pos_min < 0) {
        return detail::make_inconclusive(DivergenceKind::EmptyCapture, -1, -1, 0ULL, -1, "negative pos_min");
    }
    if (opts.pos_max.has_value() && *opts.pos_max <= 0) {
        return detail::make_inconclusive(DivergenceKind::EmptyCapture, -1, -1, 0ULL, -1, "non-positive pos_max");
    }
    if (opts.pos_min.has_value() && opts.pos_max.has_value() && *opts.pos_min >= *opts.pos_max) {
        return detail::make_inconclusive(DivergenceKind::EmptyCapture, -1, -1, 0ULL, -1, "invalid position range");
    }

    if (auto err = detail::validate_capture_stream(linear_nodes, "linear"); err.has_value()) {
        return std::move(*err);
    }
    if (auto err = detail::validate_capture_stream(tree_nodes, "tree"); err.has_value()) {
        return std::move(*err);
    }

    using RunPosKey = std::pair<int64_t, int64_t>;
    using SpecKey = std::tuple<int64_t, int64_t, uint64_t>;

    std::map<RunPosKey, const NodeCapture*> lin_committed;
    std::map<RunPosKey, const NodeCapture*> tree_committed;
    std::map<SpecKey, std::vector<const NodeCapture*>> lin_spec;
    std::map<SpecKey, std::vector<const NodeCapture*>> tree_spec;
    std::set<int64_t> lin_runs;
    std::set<int64_t> tree_runs;
    std::map<int64_t, std::set<int64_t>> obs_pos_by_run;

    auto in_range = [&](int64_t pos) noexcept {
        if (opts.pos_min.has_value() && pos < *opts.pos_min) return false;
        if (opts.pos_max.has_value() && pos >= *opts.pos_max) return false;
        return true;
    };

    std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, bool>> lin_rounds;
    std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, bool>> tree_rounds;

    for (const auto& n : linear_nodes) {
        auto [it_r, inserted] = lin_rounds.try_emplace(std::make_pair(n.run_seq, n.round_seq), n.pos0, false);
        (void) inserted;
        if (n.committed) it_r->second.second = true;
        if (!in_range(n.logical_pos)) continue;
        if (n.committed) {
            lin_committed[RunPosKey{n.run_seq, n.logical_pos}] = &n;
            lin_runs.insert(n.run_seq);
            obs_pos_by_run[n.run_seq].insert(n.logical_pos);
        } else if (!opts.main_path_only) {
            lin_spec[SpecKey{n.run_seq, n.logical_pos, n.prefix_hash}].push_back(&n);
        }
    }
    for (const auto& n : tree_nodes) {
        auto [it_r, inserted] = tree_rounds.try_emplace(std::make_pair(n.run_seq, n.round_seq), n.pos0, false);
        (void) inserted;
        if (n.committed) it_r->second.second = true;
        if (!in_range(n.logical_pos)) continue;
        if (n.committed) {
            tree_committed[RunPosKey{n.run_seq, n.logical_pos}] = &n;
            tree_runs.insert(n.run_seq);
            obs_pos_by_run[n.run_seq].insert(n.logical_pos);
        } else if (!opts.main_path_only) {
            tree_spec[SpecKey{n.run_seq, n.logical_pos, n.prefix_hash}].push_back(&n);
        }
    }

    if (lin_committed.empty() || tree_committed.empty()) {
        return detail::make_inconclusive(DivergenceKind::EmptyCapture, -1, -1, 0ULL, -1,
                                         lin_committed.empty() && tree_committed.empty()
                                             ? "no committed records on linear or tree"
                                             : (lin_committed.empty() ? "no committed records on linear"
                                                                      : "no committed records on tree"));
    }

    bool runs_overlap = false;
    for (const int64_t r : lin_runs) {
        if (tree_runs.find(r) != tree_runs.end()) {
            runs_overlap = true;
            break;
        }
    }
    if (!runs_overlap) {
        return detail::make_inconclusive(DivergenceKind::RunMismatch, *lin_runs.begin(), -1, 0ULL, -1,
                                         "disjoint run sets between linear and tree");
    }

    int32_t comparable = 0;
    int32_t exact = 0;
    int32_t tree_branched_pos = 0;
    int32_t prefix_mm = 0;
    int32_t missing_lin = 0;
    int32_t missing_tree = 0;
    int32_t unsynced = 0;
    int32_t dup_conflicts = 0;
    int32_t unpaired_spec = 0;
    std::map<int64_t, int32_t> exact_in_run;
    std::map<int64_t, int32_t> branched_in_run;

    bool has_event = false;
    FirstDivergenceReport first_event{};
    auto record_event = [&](FirstDivergenceReport ev) {
        if (!has_event) {
            first_event = std::move(ev);
            has_event = true;
        } else if (std::make_pair(ev.run_seq, ev.logical_pos) <
                   std::make_pair(first_event.run_seq, first_event.logical_pos)) {
            first_event = std::move(ev);
        }
    };

    for (const auto& [rk, info] : lin_rounds) {
        if (!info.second && in_range(info.first)) {
            ++missing_lin;
            record_event(detail::make_inconclusive(DivergenceKind::MissingRow, rk.first, info.first, 0ULL, -1,
                                                   "emitted round has no committed rows on linear"));
        }
    }
    for (const auto& [rk, info] : tree_rounds) {
        if (!info.second && in_range(info.first)) {
            ++missing_tree;
            record_event(detail::make_inconclusive(DivergenceKind::MissingRow, rk.first, info.first, 0ULL, -1,
                                                   "emitted round has no committed rows on tree"));
        }
    }

    for (const auto& [run_id, obs_positions] : obs_pos_by_run) {
        const int64_t obs_min = *obs_positions.begin();
        const int64_t obs_max = *obs_positions.rbegin();
        const int64_t req_start = opts.pos_min.has_value() ? *opts.pos_min : obs_min;
        const int64_t req_end = opts.pos_max.has_value() ? (*opts.pos_max - 1) : obs_max;
        int64_t expected_pos = req_start;

        for (const int64_t pos : obs_positions) {
            if (pos > expected_pos) {
                const int64_t gap_len = pos - expected_pos;
                missing_lin = detail::clamp_add_i32(missing_lin, gap_len);
                missing_tree = detail::clamp_add_i32(missing_tree, gap_len);
                record_event(detail::make_inconclusive(
                    DivergenceKind::MissingRow, run_id, expected_pos, 0ULL, -1,
                    "committed position gap (missing on both linear and tree)"));
            }

            const RunPosKey key{run_id, pos};
            const auto itl = lin_committed.find(key);
            const auto itt = tree_committed.find(key);
            const bool has_l = (itl != lin_committed.end());
            const bool has_t = (itt != tree_committed.end());

            if (!has_l || !has_t) {
                if (!has_l) {
                    ++missing_lin;
                    if (!itt->second->prefix_synced) ++unsynced;
                    const bool run_skew = (lin_runs.find(run_id) == lin_runs.end());
                    record_event(detail::make_inconclusive(
                        run_skew ? DivergenceKind::RunMismatch : DivergenceKind::MissingRow, run_id, pos,
                        itt->second->prefix_hash, -1,
                        run_skew ? "tree run absent from linear" : "committed position missing on linear"));
                } else {
                    ++missing_tree;
                    if (!itl->second->prefix_synced) ++unsynced;
                    if (opts.require_tree && itl->second->branched) {
                        record_event(detail::make_inconclusive(
                            DivergenceKind::NonLinearReference, run_id, pos, itl->second->prefix_hash, -1,
                            "reference linear capture contains branched row"));
                    } else {
                        const bool run_skew = (tree_runs.find(run_id) == tree_runs.end());
                        record_event(detail::make_inconclusive(
                            run_skew ? DivergenceKind::RunMismatch : DivergenceKind::MissingRow, run_id, pos,
                            itl->second->prefix_hash, -1,
                            run_skew ? "linear run absent from tree" : "committed position missing on tree"));
                    }
                }
            } else {
                const NodeCapture& lin = *itl->second;
                const NodeCapture& tr = *itt->second;
                if (opts.require_tree && lin.branched) {
                    FirstDivergenceReport ev = detail::make_inconclusive(
                        DivergenceKind::NonLinearReference, run_id, pos, lin.prefix_hash, -1,
                        "reference linear capture contains branched row");
                    detail::copy_pair_meta(ev, lin, tr);
                    record_event(std::move(ev));
                } else if (!lin.prefix_synced || !tr.prefix_synced) {
                    ++unsynced;
                    FirstDivergenceReport ev = detail::make_inconclusive(
                        DivergenceKind::UnsyncedPrefix, run_id, pos, lin.prefix_hash, -1,
                        !lin.prefix_synced && !tr.prefix_synced ? "prefix_synced=0 on both linear and tree"
                        : !lin.prefix_synced                    ? "prefix_synced=0 on linear"
                                                                : "prefix_synced=0 on tree");
                    detail::copy_pair_meta(ev, lin, tr);
                    record_event(std::move(ev));
                } else if (lin.prefix_hash != tr.prefix_hash) {
                    ++prefix_mm;
                    FirstDivergenceReport ev{};
                    detail::copy_pair_meta(ev, lin, tr);
                    ev.kind = DivergenceKind::PrefixMismatch;
                    if (exact_in_run[run_id] > 0) {
                        ev.verdict = Verdict::Divergence;
                        ev.found = true;
                        ev.detail = "committed prefix forked after verified common prefix";
                    } else {
                        ev.verdict = Verdict::Inconclusive;
                        ev.found = false;
                        ev.detail = "prefix_hash mismatch with no established common prefix";
                    }
                    record_event(std::move(ev));
                } else if (lin.token_id != tr.token_id) {
                    ++prefix_mm;
                    FirstDivergenceReport ev = detail::make_inconclusive(
                        DivergenceKind::PrefixMismatch, run_id, pos, lin.prefix_hash, -1,
                        "token mismatch despite identical prefix_hash");
                    detail::copy_pair_meta(ev, lin, tr);
                    record_event(std::move(ev));
                } else {
                    ++comparable;
                    if (tr.branched) {
                        ++tree_branched_pos;
                        ++branched_in_run[run_id];
                    }
                    FirstDivergenceReport cur = compare_node_pair(lin, tr, opts.expected_layers, opts.require_route);
                    if (cur.verdict == Verdict::Pass) {
                        ++exact;
                        ++exact_in_run[run_id];
                    } else {
                        record_event(std::move(cur));
                    }
                }
            }
            expected_pos = pos + 1;
        }

        if (expected_pos <= req_end) {
            const int64_t gap_len = req_end - expected_pos + 1;
            missing_lin = detail::clamp_add_i32(missing_lin, gap_len);
            missing_tree = detail::clamp_add_i32(missing_tree, gap_len);
            record_event(detail::make_inconclusive(
                DivergenceKind::MissingRow, run_id, expected_pos, 0ULL, -1,
                "requested range missing trailing positions on both linear and tree"));
        }

        if (opts.require_tree && branched_in_run[run_id] == 0) {
            FirstDivergenceReport ev = detail::make_inconclusive(
                DivergenceKind::MissingTreeBranch, run_id, req_start, 0ULL, -1,
                "strict tree mode requires >=1 committed branched comparable row per run");
            if (!has_event ||
                std::make_pair(ev.run_seq, ev.logical_pos) <
                    std::make_pair(first_event.run_seq, first_event.logical_pos) ||
                (first_event.run_seq == run_id && first_event.verdict == Verdict::Divergence)) {
                first_event = std::move(ev);
                has_event = true;
            }
        }
    }

    if (!opts.main_path_only) {
        std::set<SpecKey> all_spec_keys;
        for (const auto& kv : lin_spec) all_spec_keys.insert(kv.first);
        for (const auto& kv : tree_spec) all_spec_keys.insert(kv.first);

        auto pick_unique_spec = [&](const std::vector<const NodeCapture*>& vec, const char* side, int64_t run_id,
                                    int64_t pos, uint64_t ph) -> const NodeCapture* {
            for (const NodeCapture* p : vec) {
                if (!p->prefix_synced) {
                    ++unsynced;
                    record_event(detail::make_inconclusive(DivergenceKind::UnsyncedPrefix, run_id, pos, ph, -1,
                                                           std::string("unsynced speculative node on ") + side));
                    return nullptr;
                }
            }
            const NodeCapture* first = vec.front();
            for (size_t i = 1; i < vec.size(); ++i) {
                if (!detail::node_semantics_equal(*first, *vec[i])) {
                    ++dup_conflicts;
                    record_event(detail::make_inconclusive(DivergenceKind::DuplicateConflict, run_id, pos, ph, -1,
                                                           std::string("conflicting duplicate speculative node on ") +
                                                               side));
                    return nullptr;
                }
            }
            return first;
        };

        for (const SpecKey& sk : all_spec_keys) {
            const int64_t run_id = std::get<0>(sk);
            const int64_t pos = std::get<1>(sk);
            const uint64_t ph = std::get<2>(sk);
            const auto itl = lin_spec.find(sk);
            const auto itt = tree_spec.find(sk);

            if (lin_runs.find(run_id) == lin_runs.end() || tree_runs.find(run_id) == tree_runs.end()) {
                record_event(detail::make_inconclusive(DivergenceKind::RunMismatch, run_id, pos, ph, -1,
                                                       "speculative node belongs to unmatched run"));
                continue;
            }

            const NodeCapture* lnode =
                (itl != lin_spec.end()) ? pick_unique_spec(itl->second, "linear", run_id, pos, ph) : nullptr;
            const NodeCapture* tnode =
                (itt != tree_spec.end()) ? pick_unique_spec(itt->second, "tree", run_id, pos, ph) : nullptr;

            if (!lnode) {
                const auto itlc = lin_committed.find(RunPosKey{run_id, pos});
                if (itlc != lin_committed.end() && itlc->second->prefix_hash == ph && itlc->second->prefix_synced) {
                    lnode = itlc->second;
                }
            }
            if (!tnode) {
                const auto ittc = tree_committed.find(RunPosKey{run_id, pos});
                if (ittc != tree_committed.end() && ittc->second->prefix_hash == ph && ittc->second->prefix_synced) {
                    tnode = ittc->second;
                }
            }

            if (lnode && tnode) {
                ++comparable;
                FirstDivergenceReport cur = compare_node_pair(*lnode, *tnode, opts.expected_layers, opts.require_route);
                if (cur.verdict == Verdict::Pass) {
                    ++exact;
                } else {
                    record_event(std::move(cur));
                }
            } else if ((itl != lin_spec.end()) || (itt != tree_spec.end())) {
                ++unpaired_spec;
            }
        }
    }

    FirstDivergenceReport result{};
    if (has_event) {
        result = std::move(first_event);
    } else if (opts.require_tree && (!opts.pos_min.has_value() || !opts.pos_max.has_value())) {
        result = detail::make_inconclusive(
            DivergenceKind::MissingRange, obs_pos_by_run.begin()->first,
            *obs_pos_by_run.begin()->second.begin(), 0ULL, -1,
            "strict tree mode requires explicit [pos_min, pos_max) range");
    } else if (comparable > 0 && exact == comparable && missing_lin == 0 && missing_tree == 0 && unsynced == 0 &&
               dup_conflicts == 0 && prefix_mm == 0) {
        result.verdict = Verdict::Pass;
        result.found = false;
        result.kind = DivergenceKind::None;
        result.upstream_ffn_in_equal = true;
    } else {
        result = detail::make_inconclusive(DivergenceKind::EmptyCapture, -1, -1, 0ULL, -1,
                                           "no complete comparable committed evidence");
    }

    result.comparable_positions = comparable;
    result.exact_positions = exact;
    result.tree_branched_positions = tree_branched_pos;
    result.prefix_mismatched_positions = prefix_mm;
    result.missing_linear_positions = missing_lin;
    result.missing_tree_positions = missing_tree;
    result.unsynced_positions = unsynced;
    result.duplicate_conflicts = dup_conflicts;
    result.unpaired_speculative_nodes = unpaired_spec;
    return result;
}

inline FirstDivergenceReport find_first_divergence(const std::vector<NodeCapture>& linear_nodes,
                                                   const std::vector<NodeCapture>& tree_nodes, bool main_path_only) {
    CompareOptions opts{};
    opts.main_path_only = main_path_only;
    return find_first_divergence(linear_nodes, tree_nodes, opts);
}

inline FirstDivergenceReport find_first_divergence(const std::vector<NodeCapture>& linear_nodes,
                                                   const std::vector<NodeCapture>& tree_nodes, bool main_path_only,
                                                   int64_t pos_min, int64_t pos_max,
                                                   int32_t expected_layers = kDefaultExpectedLayers,
                                                   bool require_route = true, bool require_tree = false) {
    CompareOptions opts{};
    opts.main_path_only = main_path_only;
    opts.expected_layers = expected_layers;
    opts.require_route = require_route;
    opts.require_tree = require_tree;
    opts.pos_min = pos_min;
    opts.pos_max = pos_max;
    return find_first_divergence(linear_nodes, tree_nodes, opts);
}

}  // namespace moe_turbo::speculation::divergence
