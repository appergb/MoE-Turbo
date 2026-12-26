#pragma once

#include "adapters/env_config.hpp"
#include "diagnostics/commit_tracker.hpp"
#include "diagnostics/slot_audit.hpp"
#include "domain/ports.hpp"
#include "domain/types.hpp"
#include "policy/commit_policy.hpp"
#include "policy/commit_validator.hpp"

#include <atomic>
#include <cstdio>

namespace moe_turbo::speculation::commit {

inline const CommitPolicy& default_policy() noexcept {
    static const CommitPolicy p{};
    return p;
}

inline const CommitValidator& default_validator() noexcept {
    static const CommitValidator v{};
    return v;
}

inline const SlotAuditEngine& default_audit_engine() noexcept {
    static const SlotAuditEngine e{};
    return e;
}

inline bool active_conv_fma_for_tree() noexcept {
    const ICommitPolicy& pol = default_policy();
    return pol.ordered_conv_fma_for_tree(active_commit_config());
}

inline bool active_conv_fma_for_linear() noexcept {
    const ICommitPolicy& pol = default_policy();
    return pol.ordered_conv_fma_for_linear(active_commit_config());
}

inline bool active_qsa_f16_uniform_committed(bool is_tree_verify) noexcept {
    const ICommitPolicy& pol = default_policy();
    return pol.qsa_f16_uniform_committed(active_commit_config(), is_tree_verify);
}

inline CommitValidationResult validate_tree_commit(const CommitValidationInput& input) noexcept {
    const ICommitValidator& validator = default_validator();
    return validator.validate(input);
}

/// Process-wide counters for engine-side audits invoked inside Qwen4::commit_ro_verify_tree().
struct AtomicAuditCounters {
    std::atomic<std::uint64_t> audits_run{0};
    std::atomic<std::uint64_t> audits_passed{0};
    std::atomic<std::uint64_t> audits_failed{0};
    std::atomic<std::int64_t> first_fail_pos{-1};

    void reset() noexcept {
        audits_run.store(0, std::memory_order_relaxed);
        audits_passed.store(0, std::memory_order_relaxed);
        audits_failed.store(0, std::memory_order_relaxed);
        first_fail_pos.store(-1, std::memory_order_relaxed);
    }
};

inline AtomicAuditCounters& global_audit_counters() noexcept {
    static AtomicAuditCounters c{};
    return c;
}

inline bool should_run_engine_audit(bool need_compact) noexcept {
    const CommitConfig& cfg = active_commit_config();
    const ICommitPolicy& pol = default_policy();
    return pol.should_audit_commit(cfg, need_compact, global_audit_counters().audits_run.load(std::memory_order_relaxed));
}

inline void emit_audit_line(const CommitSlotAuditResult& res, FILE* out = stderr) noexcept {
    if (!out) return;
    char path_buf[48];
    int p_off = 0;
    const int lim = (res.n_keep < kMaxCommitNodes) ? res.n_keep : kMaxCommitNodes;
    for (int i = 0; i < lim && p_off < 40; ++i) {
        const int w = std::snprintf(path_buf + p_off, sizeof(path_buf) - static_cast<std::size_t>(p_off),
                                    "%s%d", (i > 0) ? ">" : "", static_cast<int>(res.path_idx[static_cast<std::size_t>(i)]));
        if (w > 0) p_off += w;
    }
    path_buf[p_off] = '\0';
    std::fprintf(
        out,
        "moe-turbo: branch-commit-audit: pos=%lld n=%d win=%d compact=%d path=%s "
        "layers[kv=%d qsa=%d gdn=%d pool_blk=%d] "
        "mm[kv=%llu df2=%llu kraw=%llu ring=%llu pool=%llu gdn_conv=%llu gdn_rec=%llu ple_hist=%llu ple_ring=%llu] "
        "err[pool=%.3e rec=%.3e rec_ulp=%u] verdict=%s\n",
        static_cast<long long>(res.pos0),
        res.n_keep,
        res.window_n,
        res.need_compact ? 1 : 0,
        path_buf,
        res.kv_layers_checked,
        res.qsa_layers_checked,
        res.gdn_layers_checked,
        res.idx_pool_blocks_checked,
        static_cast<unsigned long long>(res.kv_mismatches),
        static_cast<unsigned long long>(res.df2_mismatches),
        static_cast<unsigned long long>(res.kraw_mismatches),
        static_cast<unsigned long long>(res.idx_ring_mismatches),
        static_cast<unsigned long long>(res.idx_pool_mismatches),
        static_cast<unsigned long long>(res.gdn_conv_mismatches),
        static_cast<unsigned long long>(res.gdn_rec_mismatches),
        static_cast<unsigned long long>(res.ple_hist_mismatches),
        static_cast<unsigned long long>(res.ple_ring_mismatches),
        static_cast<double>(res.idx_pool_max_abs_err),
        static_cast<double>(res.gdn_rec_max_abs_err),
        static_cast<unsigned>(res.gdn_rec_max_ulp),
        res.passed() ? "PASS" : "FAIL");
}

inline void record_engine_audit(const CommitSlotAuditResult& res, FILE* out = stderr) noexcept {
    auto& c = global_audit_counters();
    c.audits_run.fetch_add(1, std::memory_order_relaxed);
    if (res.passed()) {
        c.audits_passed.fetch_add(1, std::memory_order_relaxed);
    } else {
        c.audits_failed.fetch_add(1, std::memory_order_relaxed);
        std::int64_t expected = -1;
        c.first_fail_pos.compare_exchange_strong(expected, res.pos0, std::memory_order_relaxed);
    }
    emit_audit_line(res, out);
}

/// Single Composition Root for per-request commit tracing and summary reporting.
class Runtime {
public:
    Runtime() noexcept : Runtime(active_commit_config()) {}
    explicit Runtime(const CommitConfig& cfg) noexcept : cfg_(cfg) {}

    const CommitConfig& config() const noexcept { return cfg_; }
    bool trace_enabled() const noexcept { return cfg_.trace; }
    bool audit_enabled() const noexcept { return cfg_.audit; }

    void reset_request() noexcept {
        ICommitObserver& obs = tracker_;
        obs.reset();
        if (cfg_.audit) global_audit_counters().reset();
    }

    void observe_and_maybe_log_round(const CommitRoundRecord& rec, FILE* out = stderr) noexcept {
        ICommitObserver& obs = tracker_;
        const bool emit = obs.observe_round(cfg_, rec);
        if (!emit || !out) return;

        char path_buf[48];
        char tok_buf[128];
        int p_off = 0;
        int t_off = 0;
        const int lim = (rec.n_acc < kMaxCommitNodes) ? rec.n_acc : kMaxCommitNodes;
        for (int i = 0; i < lim && p_off < 40 && t_off < 110; ++i) {
            const int pw = std::snprintf(path_buf + p_off, sizeof(path_buf) - static_cast<std::size_t>(p_off),
                                         "%s%d", (i > 0) ? ">" : "",
                                         static_cast<int>(rec.cpath[static_cast<std::size_t>(i)]));
            if (pw > 0) p_off += pw;
            const int tw = std::snprintf(tok_buf + t_off, sizeof(tok_buf) - static_cast<std::size_t>(t_off),
                                         "%s%d", (i > 0) ? "," : "",
                                         static_cast<int>(rec.acc_tokens[static_cast<std::size_t>(i)]));
            if (tw > 0) t_off += tw;
        }
        path_buf[p_off] = '\0';
        tok_buf[t_off] = '\0';

        const int ib = rec.idx_block > 0 ? rec.idx_block : 4;
        const std::int64_t n_comm = rec.pos0 / static_cast<std::int64_t>(ib);
        const int rem = static_cast<int>(rec.pos0 % static_cast<std::int64_t>(ib));
        const std::int64_t nv_cap = (rec.pos0 + static_cast<std::int64_t>(rec.window_n)) / static_cast<std::int64_t>(ib);
        const int spec_span = (nv_cap > n_comm) ? static_cast<int>(nv_cap - n_comm) : 0;

        std::fprintf(
            out,
            "moe-turbo: branch-commit-round: r=%llu pos=%lld n=%d acc=%d alt=%d compact=%d "
            "path=%s tok=[%s] next=%d qsa[blk=%lld rem=%d span=%d] conv_fma=%s\n",
            static_cast<unsigned long long>(rec.round_idx),
            static_cast<long long>(rec.pos0),
            rec.window_n,
            rec.n_acc,
            rec.took_alt ? 1 : 0,
            rec.need_compact ? 1 : 0,
            path_buf,
            tok_buf,
            static_cast<int>(rec.next_token),
            static_cast<long long>(n_comm),
            rem,
            spec_span,
            conv_fma_mode_name(cfg_.conv_fma));
    }

    CommitStats stats() const noexcept {
        const ICommitObserver& obs = tracker_;
        CommitStats s = obs.snapshot();
        if (cfg_.audit) {
            const auto& c = global_audit_counters();
            s.audits_run = c.audits_run.load(std::memory_order_relaxed);
            s.audits_passed = c.audits_passed.load(std::memory_order_relaxed);
            s.audits_failed = c.audits_failed.load(std::memory_order_relaxed);
            s.first_audit_fail_pos = c.first_fail_pos.load(std::memory_order_relaxed);
        }
        return s;
    }

    void emit_summary(FILE* out = stderr) const noexcept {
        if ((!cfg_.trace && !cfg_.audit) || !out) return;
        const CommitStats s = stats();
        std::fprintf(
            out,
            "moe-turbo: branch-commit: cfg[val=%d qsa_f16_u=%d conv_fma=%s trace=%d audit=%d all=%d] "
            "rounds=%llu(br=%llu alt=%llu compact=%llu) first_pos[br=%lld alt=%lld] "
            "audits[run=%llu pass=%llu fail=%llu first_fail=%lld]\n",
            cfg_.validate_commit_path ? 1 : 0,
            cfg_.qsa_f16_uniform ? 1 : 0,
            conv_fma_mode_name(cfg_.conv_fma),
            cfg_.trace ? 1 : 0,
            cfg_.audit ? 1 : 0,
            cfg_.audit_all ? 1 : 0,
            static_cast<unsigned long long>(s.total_rounds),
            static_cast<unsigned long long>(s.branched_rounds),
            static_cast<unsigned long long>(s.alt_hit_rounds),
            static_cast<unsigned long long>(s.compacted_commits),
            static_cast<long long>(s.first_branched_pos),
            static_cast<long long>(s.first_alt_hit_pos),
            static_cast<unsigned long long>(s.audits_run),
            static_cast<unsigned long long>(s.audits_passed),
            static_cast<unsigned long long>(s.audits_failed),
            static_cast<long long>(s.first_audit_fail_pos));
    }

private:
    CommitConfig cfg_{};
    CommitTracker tracker_{};
};

}  // namespace moe_turbo::speculation::commit
