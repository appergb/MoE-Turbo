#pragma once

// Structured diagnostic ledger and summary formatter for Decode expert residency VRAM reclaim.

#include "../domain/types.hpp"

#include <cstdio>
#include <string>

namespace moe_turbo::residency::reclaim {

inline double to_mib(std::size_t bytes) noexcept {
    return static_cast<double>(bytes) / 1048576.0;
}

inline std::string format_ledger_line(const Config& cfg, const VramLedger& led) {
    char buf[768];
    const std::size_t ws_rec = led.workspace_reclaimable_bytes();
    const std::size_t ws_app = led.workspace_applied_bytes();
    const std::size_t tot_rec = led.total_reclaimable_bytes();
    const std::size_t tot_app = led.total_applied_bytes();
    std::snprintf(
        buf, sizeof(buf),
        "moe-turbo: residency_reclaim ledger mode=%s mask=0x%02x estimate=selected/potential "
        "snap=%.2f/%.2fMiB score=%.2f/%.2fMiB dense_tc=%.2f/%.2fMiB "
        "xq_q8=%.2f/%.2fMiB qsa_sel=%.2f/%.2fMiB stage0=%.2f/%.2fMiB "
        "pool_slack=%.2f/%.2fMiB "
        "workspace=%.2f/%.2fMiB total=%.2f/%.2fMiB est_experts=+%zu/+%zu "
        "kept_margin(reserve=%.0fMiB post_cache=%.0fMiB gdn_ro=%.2fMiB wlogits=%.2fMiB)",
        mode_name(cfg.mode), static_cast<unsigned>(cfg.features),
        to_mib(led.snap_applied_bytes), to_mib(led.snap_reclaimable_bytes),
        to_mib(led.score_applied_bytes), to_mib(led.score_reclaimable_bytes),
        to_mib(led.dense_tc_applied_bytes), to_mib(led.dense_tc_reclaimable_bytes),
        to_mib(led.xq_q8_applied_bytes), to_mib(led.xq_q8_reclaimable_bytes),
        to_mib(led.qsa_select_applied_bytes), to_mib(led.qsa_select_reclaimable_bytes),
        to_mib(led.stage_floor_applied_bytes), to_mib(led.stage_floor_reclaimable_bytes),
        to_mib(led.pool_slack_applied_bytes), to_mib(led.pool_slack_reclaimable_bytes),
        to_mib(ws_app), to_mib(ws_rec),
        to_mib(tot_app), to_mib(tot_rec),
        led.estimated_extra_experts(tot_app), led.estimated_extra_experts(tot_rec),
        to_mib(led.kept_reserve_bytes), to_mib(led.kept_post_cache_bytes),
        to_mib(led.kept_gdn_ro_bytes), to_mib(led.kept_wlogits_bytes));
    return std::string(buf);
}

inline std::string format_summary_line(const Config& cfg, const VramLedger& led, const Telemetry& t) {
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "moe-turbo: residency_reclaim summary mode=%s estimated=%.2fMiB workspace=%.2fMiB "
        "to_batch=%llu to_few=%llu "
        "stage0_lends=%llu stage0_restores=%llu "
        "pool_slack_hits=%llu pool_slack_bypasses=%llu "
        "fallbacks(snap=%llu score=%llu qsa_sel=%llu)",
        mode_name(cfg.mode),
        to_mib(led.total_applied_bytes()),
        to_mib(led.workspace_applied_bytes()),
        static_cast<unsigned long long>(t.scratch_to_batch),
        static_cast<unsigned long long>(t.scratch_to_few),
        static_cast<unsigned long long>(t.stage_zero_lends),
        static_cast<unsigned long long>(t.stage_zero_restores),
        static_cast<unsigned long long>(t.pool_slack_hits),
        static_cast<unsigned long long>(t.pool_slack_bypasses),
        static_cast<unsigned long long>(t.snap_fallbacks),
        static_cast<unsigned long long>(t.score_fallbacks),
        static_cast<unsigned long long>(t.qsa_select_fallbacks));
    return std::string(buf);
}

}  // namespace moe_turbo::residency::reclaim
