#pragma once

// Single Composition Root for Decode expert residency VRAM reclaim.
// Injects concrete TraceSink and orchestrates policy decisions, ledger tracking, and telemetry.
// Pure C++17 host code; zero CUDA/OS headers; main-thread lifecycle hooks.

#include "adapters/env_config.hpp"
#include "adapters/file_trace.hpp"
#include "domain/types.hpp"
#include "observe/ledger_report.hpp"
#include "policy/reclaim_policy.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

namespace moe_turbo::residency::reclaim {

class ResidencyReclaimRuntime {
public:
    explicit ResidencyReclaimRuntime(Config cfg = active_config(),
                                     std::unique_ptr<TraceSink> sink = nullptr)
        : cfg_(cfg), sink_(std::move(sink)) {
        if (!sink_ && cfg_.trace) sink_ = std::make_unique<FileTraceSink>(stderr);
    }

    const Config& config() const noexcept { return cfg_; }
    const VramLedger& ledger() const noexcept { return ledger_; }
    const Telemetry& telemetry() const noexcept { return telemetry_; }
    bool enabled() const noexcept { return cfg_.enabled(); }
    bool active() const noexcept { return cfg_.active(); }
    bool audit_only() const noexcept { return cfg_.audit_only(); }
    bool trace_enabled() const noexcept { return cfg_.trace; }

    SnapElideDecision evaluate_snap_elide(SnapElideInput in) noexcept {
        in.feature_on = cfg_.audits(kSnapElide);
        in.audit_only = cfg_.audit_only();
        const SnapElideDecision d = plan_snap_elide(in);
        ledger_.snap_baseline_bytes = d.baseline_bytes;
        ledger_.snap_reclaimable_bytes = d.reclaimable_bytes;
        ledger_.snap_applied_bytes = d.apply ? d.reclaimable_bytes : 0u;
        note_bypass(d.bypass);
        return d;
    }

    ScoreSplitPlan evaluate_score_split(ScoreSplitInput in) noexcept {
        in.feature_on = cfg_.audits(kScoreSplit);
        in.audit_only = cfg_.audit_only();
        const ScoreSplitPlan p = plan_score_split(in);
        ledger_.score_baseline_bytes = p.baseline_bytes;
        ledger_.score_decode_bytes = p.few_bytes;
        ledger_.score_reclaimable_bytes = p.reclaimable_bytes;
        ledger_.score_applied_bytes = p.apply ? p.reclaimable_bytes : 0u;
        note_bypass(p.bypass);
        return p;
    }

    XqQ8SplitPlan evaluate_xq_q8_split(XqQ8SplitInput in) noexcept {
        in.feature_on = cfg_.audits(kXqQ8Split);
        in.audit_only = cfg_.audit_only();
        const XqQ8SplitPlan p = plan_xq_q8_split(in);
        ledger_.xq_q8_baseline_bytes = p.baseline_bytes;
        ledger_.xq_q8_decode_bytes = p.few_total_bytes;
        ledger_.xq_q8_reclaimable_bytes = p.reclaimable_bytes;
        ledger_.xq_q8_applied_bytes = p.apply ? p.reclaimable_bytes : 0u;
        note_bypass(p.bypass);
        return p;
    }

    DenseTcPromptPlan evaluate_dense_tc_prompt(DenseTcPromptInput in) noexcept {
        in.feature_on = cfg_.audits(kDenseTcPrompt);
        in.audit_only = cfg_.audit_only();
        const DenseTcPromptPlan p = plan_dense_tc_prompt(in);
        ledger_.dense_tc_baseline_bytes = p.total_bytes;
        ledger_.dense_tc_reclaimable_bytes = p.reclaimable_bytes;
        ledger_.dense_tc_applied_bytes = p.apply ? p.reclaimable_bytes : 0u;
        note_bypass(p.bypass);
        return p;
    }

    QsaSelectPromptPlan evaluate_qsa_select_prompt(QsaSelectPromptInput in) noexcept {
        in.feature_on = cfg_.audits(kQsaSelectPrompt);
        in.audit_only = cfg_.audit_only();
        const QsaSelectPromptPlan p = plan_qsa_select_prompt(in);
        ledger_.qsa_select_baseline_bytes = p.scratch_bytes;
        ledger_.qsa_select_decode_bytes = p.few_bytes;
        ledger_.qsa_select_reclaimable_bytes = p.reclaimable_bytes;
        ledger_.qsa_select_applied_bytes = p.apply ? p.reclaimable_bytes : 0u;
        note_bypass(p.bypass);
        return p;
    }

    StageZeroDecision evaluate_stage_zero(StageZeroInput in) noexcept {
        in.feature_on = cfg_.audits(kStageZeroFloor);
        in.audit_only = cfg_.audit_only();
        const StageZeroDecision d = plan_stage_zero_floor(in);
        record_stage_floor_estimate(in.baseline_floor_mapped, d.eligible);
        note_bypass(d.bypass);
        return d;
    }

    PoolSlackDecision evaluate_pool_slack(PoolSlackInput in) noexcept {
        in.feature_on = cfg_.audits(kPoolSlack);
        in.audit_only = cfg_.audit_only();
        const PoolSlackDecision d = plan_pool_slack(in);
        ledger_.pool_slack_baseline_bytes = d.baseline_slack_bytes;
        ledger_.pool_slack_effective_bytes = d.effective_slack_bytes;
        if (d.reclaimable_bytes > ledger_.pool_slack_reclaimable_bytes) {
            ledger_.pool_slack_reclaimable_bytes = d.reclaimable_bytes;
        }
        if (d.apply) {
            if (d.reclaimable_bytes > ledger_.pool_slack_applied_bytes) {
                ledger_.pool_slack_applied_bytes = d.reclaimable_bytes;
            }
            ++telemetry_.pool_slack_hits;
        } else if (cfg_.audits(kPoolSlack)) {
            ++telemetry_.pool_slack_bypasses;
        }
        note_bypass(d.bypass);
        return d;
    }

    void record_kept_context(std::size_t gdn_ro_bytes, std::size_t wlogits_bytes, std::size_t reserve_bytes,
                             std::size_t post_cache_bytes, std::size_t expert_slot_bytes) noexcept {
        if (gdn_ro_bytes > 0u) ledger_.kept_gdn_ro_bytes = gdn_ro_bytes;
        if (wlogits_bytes > 0u) ledger_.kept_wlogits_bytes = wlogits_bytes;
        if (reserve_bytes > 0u) ledger_.kept_reserve_bytes = reserve_bytes;
        if (post_cache_bytes > 0u) ledger_.kept_post_cache_bytes = post_cache_bytes;
        if (expert_slot_bytes > 0u) ledger_.expert_slot_bytes = expert_slot_bytes;
    }

    void record_stage_floor_estimate(std::size_t floor_mapped_bytes, bool feature_eligible) noexcept {
        ledger_.stage_floor_baseline_bytes = floor_mapped_bytes;
        if (feature_eligible && cfg_.audits(kStageZeroFloor)) {
            ledger_.stage_floor_reclaimable_bytes = floor_mapped_bytes;
        }
    }

    void on_use_scratch(bool batch) noexcept {
        if (batch) ++telemetry_.scratch_to_batch;
        else ++telemetry_.scratch_to_few;
    }
    void on_stage_zero_lend(std::size_t bytes) noexcept {
        ledger_.stage_floor_applied_bytes = bytes;
        ++telemetry_.stage_zero_lends;
    }
    void on_stage_zero_restore() noexcept {
        ledger_.stage_floor_applied_bytes = 0;
        ++telemetry_.stage_zero_restores;
    }

    void on_snap_fallback(const char* reason) noexcept {
        ++telemetry_.snap_fallbacks;
        ledger_.snap_applied_bytes = 0u;
        report_fallback("snap", reason);
    }

    void on_score_fallback(const char* reason) noexcept {
        ++telemetry_.score_fallbacks;
        ledger_.score_applied_bytes = 0u;
        report_fallback("score", reason);
    }

    void on_qsa_select_fallback(const char* reason) noexcept {
        ++telemetry_.qsa_select_fallbacks;
        ledger_.qsa_select_applied_bytes = 0u;
        report_fallback("qsa_select", reason);
    }

    void emit_ledger() noexcept {
        emit([&] { return format_ledger_line(cfg_, ledger_); });
    }

    void emit_summary() noexcept {
        emit([&] { return format_summary_line(cfg_, ledger_, telemetry_); });
    }

private:
    template<class Format>
    void emit(Format format) noexcept {
        if (!cfg_.trace || !sink_) return;
        try {
            sink_->write_line(format());
        } catch (...) {
            // Diagnostics must not throw during low-memory rollback or destruction.
        }
    }

    void report_fallback(const char* component, const char* reason) noexcept {
        note_bypass(BypassReason::RuntimeFallbackMaterialized);
        emit([&] {
            return std::string("moe-turbo: residency_reclaim fallback component=") + component +
                   " reason=" + (reason ? reason : "unknown");
        });
    }

    void note_bypass(BypassReason r) noexcept {
        if (r == BypassReason::None) return;
        const std::size_t idx = static_cast<std::size_t>(r);
        if (idx < static_cast<std::size_t>(BypassReason::Count)) {
            ++telemetry_.bypass_counts[idx];
        }
    }

    Config cfg_{};
    VramLedger ledger_{};
    Telemetry telemetry_{};
    std::unique_ptr<TraceSink> sink_;
};

}  // namespace moe_turbo::residency::reclaim
