#pragma once

#include "../domain/ports.hpp"

namespace moe_turbo::speculation::commit {

/// Bounded, allocation-free observer for branched commit telemetry and opt-in slot audits.
class CommitTracker final : public ICommitObserver {
public:
    void reset() noexcept override { stats_ = CommitStats{}; }

    bool observe_round(const CommitConfig& cfg, const CommitRoundRecord& rec) noexcept override {
        ++stats_.total_rounds;
        if (rec.branched) {
            ++stats_.branched_rounds;
            if (stats_.first_branched_pos < 0) stats_.first_branched_pos = rec.pos0;
        }
        if (rec.took_alt) {
            ++stats_.alt_hit_rounds;
            if (stats_.first_alt_hit_pos < 0) stats_.first_alt_hit_pos = rec.pos0;
        }
        if (rec.need_compact) {
            ++stats_.compacted_commits;
        }
        if (!cfg.trace || !rec.branched) return false;
        if (cfg.trace_max <= 0 || stats_.trace_lines_emitted >= static_cast<std::uint64_t>(cfg.trace_max)) {
            return false;
        }
        ++stats_.trace_lines_emitted;
        return true;
    }

    void observe_audit(const CommitSlotAuditResult& res) noexcept override {
        ++stats_.audits_run;
        if (res.passed()) {
            ++stats_.audits_passed;
        } else {
            ++stats_.audits_failed;
            if (stats_.first_audit_fail_pos < 0) stats_.first_audit_fail_pos = res.pos0;
        }
    }

    CommitStats snapshot() const noexcept override { return stats_; }

private:
    CommitStats stats_{};
};

}  // namespace moe_turbo::speculation::commit
