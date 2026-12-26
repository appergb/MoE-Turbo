#pragma once

#include "inference/speculation/divergence/domain/ports.hpp"
#include "inference/speculation/divergence/domain/types.hpp"
#include "inference/speculation/divergence/policy/diverge_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace moe_turbo::speculation::divergence {

inline std::string serialize_node_capture_jsonl(int64_t run_seq, const NodeCapture& n) {
    char buf[512];
    std::string out;
    out.reserve(4096);
    std::snprintf(
        buf, sizeof(buf),
        "{\"run\":%lld,\"round\":%lld,\"pos0\":%lld,\"win_n\":%d,\"win_row\":%d,"
        "\"logical_pos\":%lld,\"token\":%d,\"prefix_hash\":\"%016llx\",\"prefix_synced\":%d,"
        "\"branched\":%d,\"committed\":%d,\"has_pick\":%d,\"argmax_tok\":%d,\"top1_logit_bits\":\"%08x\","
        "\"layers\":[",
        static_cast<long long>(run_seq), static_cast<long long>(n.round_seq),
        static_cast<long long>(n.pos0), n.win_n, n.win_row,
        static_cast<long long>(n.logical_pos), n.token_id,
        static_cast<unsigned long long>(n.prefix_hash), n.prefix_synced ? 1 : 0,
        n.branched ? 1 : 0, n.committed ? 1 : 0, n.has_pick ? 1 : 0, n.argmax_tok,
        static_cast<unsigned>(n.top1_logit_bits));
    out += buf;

    for (size_t i = 0; i < n.layers.size(); ++i) {
        const LayerDigest& ld = n.layers[i];
        if (i > 0) out += ',';
        std::snprintf(buf, sizeof(buf), "{\"l\":%d,\"gdn\":%d", ld.layer, ld.is_gdn ? 1 : 0);
        out += buf;

        if (ld.kv_key.valid) {
            std::snprintf(buf, sizeof(buf), ",\"kvk\":{\"n\":%u,\"h\":\"%016llx\"}",
                          ld.kv_key.count, static_cast<unsigned long long>(ld.kv_key.fnv64));
            out += buf;
        }
        if (ld.qsa_sel.valid) {
            std::snprintf(
                buf, sizeof(buf),
                ",\"qsa\":{\"n\":%d,\"h\":\"%016llx\",\"min\":%d,\"max\":%d,\"bad\":%d}",
                ld.qsa_sel.count, static_cast<unsigned long long>(ld.qsa_sel.logical_fnv64),
                ld.qsa_sel.min_cell, ld.qsa_sel.max_cell, ld.qsa_sel.invalid_remap);
            out += buf;
        }
        if (ld.has_attn) {
            std::snprintf(
                buf, sizeof(buf),
                ",\"attn\":{\"n\":%u,\"h\":\"%016llx\",\"l2\":%.9g,\"sum\":%.9g,\"max\":%.9g,\"nf\":%u}",
                ld.attn_out.count, static_cast<unsigned long long>(ld.attn_out.fnv64),
                ld.attn_out.l2, ld.attn_out.sum, static_cast<double>(ld.attn_out.abs_max),
                ld.attn_out.nonfinite);
            out += buf;
        }
        if (ld.has_ffn_in) {
            std::snprintf(
                buf, sizeof(buf),
                ",\"ffn_in\":{\"n\":%u,\"h\":\"%016llx\",\"l2\":%.9g,\"sum\":%.9g,\"max\":%.9g,\"nf\":%u}",
                ld.ffn_in.count, static_cast<unsigned long long>(ld.ffn_in.fnv64),
                ld.ffn_in.l2, ld.ffn_in.sum, static_cast<double>(ld.ffn_in.abs_max),
                ld.ffn_in.nonfinite);
            out += buf;
        }
        if (ld.route.valid) {
            std::snprintf(
                buf, sizeof(buf),
                ",\"route\":{\"k\":%d,\"ih\":\"%016llx\",\"sh\":\"%016llx\",\"wh\":\"%016llx\",\"ids\":[",
                ld.route.n_used,
                static_cast<unsigned long long>(ld.route.exact_ids_hash),
                static_cast<unsigned long long>(ld.route.sorted_ids_hash),
                static_cast<unsigned long long>(ld.route.exact_wts_hash));
            out += buf;
            for (int k = 0; k < ld.route.n_used; ++k) {
                if (k > 0) out += ',';
                std::snprintf(buf, sizeof(buf), "%d", ld.route.ids[k]);
                out += buf;
            }
            out += "]}";
        }
        if (ld.has_layer_out) {
            std::snprintf(
                buf, sizeof(buf),
                ",\"out\":{\"n\":%u,\"h\":\"%016llx\",\"l2\":%.9g,\"sum\":%.9g,\"max\":%.9g,\"nf\":%u}",
                ld.layer_out.count, static_cast<unsigned long long>(ld.layer_out.fnv64),
                ld.layer_out.l2, ld.layer_out.sum, static_cast<double>(ld.layer_out.abs_max),
                ld.layer_out.nonfinite);
            out += buf;
        }
        out += '}';
    }
    out += "]}";
    return out;
}

// Owns per-round staging buffers and prefix hash history; holds zero raw pointers into Engine/GPU memory.
class RoundRecorder {
public:
    RoundRecorder(DivergeConfig cfg, IRoundSink* sink) noexcept : cfg_(std::move(cfg)), sink_(sink) {}

    const DivergeConfig& config() const noexcept { return cfg_; }
    int captured_rounds() const noexcept { return captured_rounds_; }
    int64_t run_seq() const noexcept { return run_seq_; }
    bool staged_active() const noexcept { return staged_active_; }
    int64_t committed_prefix_len() const noexcept { return prefix_.committed_len(); }
    bool prefix_synced() const noexcept { return prefix_.synced(); }
    int64_t write_failures() const noexcept { return write_failures_; }
    bool sink_healthy() const noexcept { return !sink_failed_; }

    void on_reset() noexcept {
        discard_staged();
        prefix_.reset();
        ++run_seq_;
    }

    void on_commit_tokens(int64_t pos0, const int32_t* tokens, int n) {
        if (!cfg_.capture_enabled()) return;
        discard_staged();
        prefix_.commit_at(pos0, tokens, n);
    }

    bool should_capture_now(int64_t pos0, int bound_seq, bool is_split, bool is_recording) const noexcept {
        if (sink_failed_) return false;
        return should_capture_window(cfg_, pos0, captured_rounds_, bound_seq, is_split, is_recording);
    }

    void begin_window(int64_t pos0, const int32_t* tokens, int n, bool is_tree,
                      const int8_t* tree_depth, const int8_t (*tree_anc)[8]) {
        discard_staged();
        if (!cfg_.capture_enabled() || sink_failed_ || !tokens || n <= 0 || n > kMaxWindowNodes) return;
        staged_pos0_ = pos0;
        staged_win_n_ = n;
        staged_is_tree_ = is_tree;
        staged_has_anc_ = (is_tree && tree_anc != nullptr);
        staged_round_seq_ = ++round_counter_;
        staged_nodes_.clear();
        staged_nodes_.resize(static_cast<size_t>(n));
        for (int u = 0; u < n; ++u) {
            NodeCapture& nc = staged_nodes_[static_cast<size_t>(u)];
            nc.run_seq = run_seq_;
            nc.round_seq = staged_round_seq_;
            nc.pos0 = pos0;
            nc.win_n = n;
            nc.win_row = u;
            const int dep = (is_tree && tree_depth) ? static_cast<int>(tree_depth[u]) : u;
            nc.logical_pos = pos0 + static_cast<int64_t>(dep);
            nc.token_id = tokens[u];
            nc.branched = is_tree;
            const int8_t* anc_row = (is_tree && tree_anc && u < 8) ? tree_anc[u] : nullptr;
            const auto [ph, ok] = prefix_.hash_window_node(pos0, tokens, n, is_tree, u, dep, anc_row);
            nc.prefix_hash = ph;
            nc.prefix_synced = ok;
            staged_depth_[static_cast<size_t>(u)] = static_cast<int8_t>(dep);
            for (int d = 0; d < 8; ++d) {
                staged_anc_[static_cast<size_t>(u)][static_cast<size_t>(d)] = anc_row ? anc_row[d] : static_cast<int8_t>(d);
            }
        }
        staged_active_ = true;
    }

    void record_layer_attn(int layer, bool is_gdn, int row, const VecDigest& attn_out,
                           const KvKeyDigest& kv_key, const QsaSelDigest& qsa_sel) {
        if (!staged_active_ || layer < 0 || layer >= cfg_.max_layers || row < 0 || row >= staged_win_n_) return;
        LayerDigest& ld = find_or_add_layer(staged_nodes_[static_cast<size_t>(row)], layer, is_gdn);
        ld.has_attn = true;
        ld.attn_out = attn_out;
        if (kv_key.valid) ld.kv_key = kv_key;
        if (qsa_sel.valid) ld.qsa_sel = qsa_sel;
    }

    void record_layer_ffn_in(int layer, bool is_gdn, int row, const VecDigest& ffn_in) {
        if (!staged_active_ || layer < 0 || layer >= cfg_.max_layers || row < 0 || row >= staged_win_n_) return;
        LayerDigest& ld = find_or_add_layer(staged_nodes_[static_cast<size_t>(row)], layer, is_gdn);
        ld.has_ffn_in = true;
        ld.ffn_in = ffn_in;
    }

    void record_layer_tail(int layer, bool is_gdn, int row, const RouteSnapshot& route, const VecDigest& layer_out) {
        if (!staged_active_ || layer < 0 || layer >= cfg_.max_layers || row < 0 || row >= staged_win_n_) return;
        LayerDigest& ld = find_or_add_layer(staged_nodes_[static_cast<size_t>(row)], layer, is_gdn);
        if (route.valid) ld.route = route;
        ld.has_layer_out = true;
        ld.layer_out = layer_out;
    }

    void record_row_pick(int row, int32_t argmax_tok, float top1_logit) noexcept {
        if (!staged_active_ || row < 0 || row >= staged_win_n_) return;
        NodeCapture& nc = staged_nodes_[static_cast<size_t>(row)];
        nc.has_pick = true;
        nc.argmax_tok = argmax_tok;
        uint32_t bits = 0;
        std::memcpy(&bits, &top1_logit, sizeof(bits));
        nc.top1_logit_bits = bits;
    }

    int staged_depth(int row) const noexcept {
        return (row >= 0 && row < staged_win_n_) ? static_cast<int>(staged_depth_[static_cast<size_t>(row)]) : 0;
    }

    const int8_t* staged_anc_row(int row) const noexcept {
        return (row >= 0 && row < staged_win_n_) ? staged_anc_[static_cast<size_t>(row)] : nullptr;
    }

    // Commits the accepted path (or linear 0..n_acc-1), validates depth/order/ancestry/accepted tokens,
    // tags committed main-path rows, writes summary JSONL, tracks sink failures explicitly,
    // and advances the prefix tracker with accepted tokens.
    void finish_keep(int64_t pos0, int n_acc, const int8_t* cpath_idx, const int32_t* accepted_tokens) {
        if (!cfg_.capture_enabled()) return;
        if (staged_active_ && pos0 == staged_pos0_ && n_acc > 0) {
            if (n_acc > staged_win_n_) {
                record_sink_failure("commit count exceeds staged window", pos0);
            } else {
                const char* path_err = nullptr;
                bool seen_row[kMaxWindowNodes]{};
                int path_rows[kMaxWindowNodes]{};
                for (int step = 0; step < n_acc; ++step) {
                    const int row = cpath_idx ? static_cast<int>(cpath_idx[step]) : step;
                    if (row < 0 || row >= staged_win_n_ || seen_row[row]) {
                        path_err = "invalid or duplicate commit path index";
                        break;
                    }
                    seen_row[row] = true;
                    path_rows[step] = row;

                    const NodeCapture& nc = staged_nodes_[static_cast<size_t>(row)];
                    if (static_cast<int>(staged_depth_[static_cast<size_t>(row)]) != step ||
                        nc.logical_pos != pos0 + static_cast<int64_t>(step)) {
                        path_err = "commit path depth/order mismatch";
                        break;
                    }
                    if (staged_is_tree_ && staged_has_anc_ && row < 8 && step < 8) {
                        bool anc_ok = true;
                        for (int k = 0; k <= step; ++k) {
                            if (static_cast<int>(staged_anc_[static_cast<size_t>(row)][static_cast<size_t>(k)]) !=
                                path_rows[k]) {
                                anc_ok = false;
                                break;
                            }
                        }
                        if (!anc_ok) {
                            path_err = "commit path ancestry mismatch";
                            break;
                        }
                    }
                    if (accepted_tokens && nc.token_id != accepted_tokens[step]) {
                        path_err = "commit path token mismatch";
                        break;
                    }
                }
                if (path_err != nullptr) {
                    record_sink_failure(path_err, pos0);
                } else if (!sink_) {
                    record_sink_failure("capture enabled without round sink", pos0);
                } else {
                    for (int step = 0; step < n_acc; ++step) {
                        staged_nodes_[static_cast<size_t>(path_rows[step])].committed = true;
                    }
                    bool round_ok = true;
                    for (int u = 0; u < staged_win_n_; ++u) {
                        const NodeCapture& nc = staged_nodes_[static_cast<size_t>(u)];
                        if (cfg_.main_only && !nc.committed) continue;
                        if (!sink_->write_line(serialize_node_capture_jsonl(run_seq_, nc))) {
                            record_sink_failure("sink write_line failed", pos0);
                            round_ok = false;
                            break;
                        }
                    }
                    if (round_ok) ++captured_rounds_;
                }
            }
        }
        discard_staged();
        if (accepted_tokens && n_acc > 0) {
            prefix_.commit_at(pos0, accepted_tokens, n_acc);
        }
    }

    void discard_staged() noexcept {
        staged_active_ = false;
        staged_pos0_ = -1;
        staged_win_n_ = 0;
        staged_is_tree_ = false;
        staged_has_anc_ = false;
        staged_nodes_.clear();
    }

private:
    void record_sink_failure(const char* reason, int64_t pos0) noexcept {
        ++write_failures_;
        if (!sink_failed_) {
            sink_failed_ = true;
            std::fprintf(
                stderr,
                "moe-turbo: branch-diverge: ERROR %s (run=%lld round=%lld pos0=%lld); capture aborted\n",
                reason ? reason : "sink failure", static_cast<long long>(run_seq_),
                static_cast<long long>(staged_round_seq_), static_cast<long long>(pos0));
        }
    }

    static LayerDigest& find_or_add_layer(NodeCapture& nc, int layer, bool is_gdn) {
        if (!nc.layers.empty() && nc.layers.back().layer == layer) return nc.layers.back();
        for (auto& ld : nc.layers) {
            if (ld.layer == layer) return ld;
        }
        LayerDigest fresh{};
        fresh.layer = layer;
        fresh.is_gdn = is_gdn;
        nc.layers.push_back(fresh);
        return nc.layers.back();
    }

    DivergeConfig cfg_;
    IRoundSink* sink_ = nullptr;
    PrefixHashTracker prefix_;
    int64_t run_seq_ = 0;
    int64_t round_counter_ = 0;
    int captured_rounds_ = 0;
    int64_t write_failures_ = 0;
    bool sink_failed_ = false;

    bool staged_active_ = false;
    int64_t staged_pos0_ = -1;
    int staged_win_n_ = 0;
    bool staged_is_tree_ = false;
    bool staged_has_anc_ = false;
    int64_t staged_round_seq_ = 0;
    int8_t staged_depth_[kMaxWindowNodes]{};
    int8_t staged_anc_[kMaxWindowNodes][8]{};
    std::vector<NodeCapture> staged_nodes_;
};

// A one-token verification uses eval() and has no matching keep() callback.
// Stage the same layer records and advance the shared prefix exactly once.
class SingleTokenCapture {
public:
    explicit SingleTokenCapture(bool& active) noexcept : active_(active) {}
    SingleTokenCapture(const SingleTokenCapture&) = delete;
    SingleTokenCapture& operator=(const SingleTokenCapture&) = delete;

    void begin(RoundRecorder& recorder, int64_t position, int32_t token,
               int sequence, bool split, bool recording) {
        if (active_ || recorder.staged_active() ||
            !recorder.should_capture_now(position, sequence, split, recording)) return;
        position_ = position;
        token_ = token;
        recorder.begin_window(position, &token_, 1, false, nullptr, nullptr);
        if (recorder.staged_active()) {
            recorder_ = &recorder;
            active_ = true;
        }
    }

    bool armed() const noexcept { return recorder_ != nullptr; }

    void commit(int32_t pick, float score) {
        if (!armed()) return;
        recorder_->record_row_pick(0, pick, score);
        recorder_->finish_keep(position_, 1, nullptr, &token_);
        recorder_ = nullptr;
        active_ = false;
    }

    ~SingleTokenCapture() {
        if (!armed()) return;
        recorder_->discard_staged();
        active_ = false;
    }

private:
    bool& active_;
    RoundRecorder* recorder_ = nullptr;
    int64_t position_ = 0;
    int32_t token_ = 0;
};

}  // namespace moe_turbo::speculation::divergence
