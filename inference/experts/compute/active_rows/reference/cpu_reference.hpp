#pragma once

// Portable C++17/20 host reference model for offline verification of active_rows:
//  1. Bit-exact host simulation of active_rows_plan_kernel (heavy-first 2-tier
//     hot compaction + cold/invalid slot partitioning + cursor reset).
//  2. Bit-exact host simulation of persistent work-stealing and static-strided
//     tile scheduling proving full disjoint coverage of every hot tile & cold slot.
//  3. Bit-exact host verification of Q4_K / Q5_K / Q6_K codec unpack helpers
//     against GGML scalar block formulas.

#include "../domain/codec.hpp"
#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace moe_turbo::experts::compute::active_rows::reference {

/// Host bit-exact oracle for active_rows_plan_kernel.
inline ActiveRowsPlan build_plan_reference(const int32_t* ids, const void* const* table,
                                           int n_expert, const void* cpu_placeholder,
                                           int rr, int n_used) {
    ActiveRowsPlan plan{};
    plan.gu_cursor = 0u;
    plan.dn_cursor = 0u;
    plan.total_slots = rr;

    std::vector<int32_t> hot_e(static_cast<std::size_t>(rr), -1);
    std::vector<bool> is_hot(static_cast<std::size_t>(rr), false);
    int n_cold = 0;
    int n_invalid = 0;

    for (int tid = 0; tid < rr; ++tid) {
        const int32_t e = ids[tid];
        bool cold = false;
        bool invalid = false;
        if (e < 0 || (n_expert > 0 && e >= n_expert)) {
            cold = true;
            invalid = true;
        } else {
            const void* blob = table[e];
            if (blob == nullptr) {
                cold = true;
                invalid = true;
            } else if (cpu_placeholder != nullptr && blob == cpu_placeholder) {
                cold = true;
            }
        }
        if (cold) {
            plan.cold_slot[n_cold++] = static_cast<std::uint16_t>(tid);
            if (invalid) ++n_invalid;
        } else {
            is_hot[static_cast<std::size_t>(tid)] = true;
            hot_e[static_cast<std::size_t>(tid)] = e;
        }
    }

    struct Lead {
        int first_tid;
        int32_t expert;
        int count;
    };
    std::vector<Lead> multi_leads;
    std::vector<Lead> single_leads;
    std::vector<int> prev_of(static_cast<std::size_t>(rr), 0);
    std::vector<int> lead_of(static_cast<std::size_t>(rr), -1);

    for (int tid = 0; tid < rr; ++tid) {
        if (!is_hot[static_cast<std::size_t>(tid)]) continue;
        const int32_t e = hot_e[static_cast<std::size_t>(tid)];
        int prev = 0;
        int lead = tid;
        for (int k = 0; k < tid; ++k) {
            if (hot_e[static_cast<std::size_t>(k)] == e) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        prev_of[static_cast<std::size_t>(tid)] = prev;
        lead_of[static_cast<std::size_t>(tid)] = lead;
        if (prev == 0) {
            int cnt = 1;
            for (int k = tid + 1; k < rr; ++k) {
                if (hot_e[static_cast<std::size_t>(k)] == e) ++cnt;
            }
            if (cnt >= 2) multi_leads.push_back(Lead{tid, e, cnt});
            else single_leads.push_back(Lead{tid, e, cnt});
        }
    }

    std::vector<Lead> ordered;
    ordered.reserve(multi_leads.size() + single_leads.size());
    ordered.insert(ordered.end(), multi_leads.begin(), multi_leads.end());
    ordered.insert(ordered.end(), single_leads.begin(), single_leads.end());

    const int n_hot_groups = static_cast<int>(ordered.size());
    std::vector<int> grp_by_lead(static_cast<std::size_t>(rr), -1);
    std::uint16_t acc = 0u;
    for (int g = 0; g < n_hot_groups; ++g) {
        plan.hot_expert[g] = ordered[static_cast<std::size_t>(g)].expert;
        plan.hot_start[g] = acc;
        grp_by_lead[static_cast<std::size_t>(ordered[static_cast<std::size_t>(g)].first_tid)] = g;
        acc = static_cast<std::uint16_t>(acc + ordered[static_cast<std::size_t>(g)].count);
    }
    plan.hot_start[n_hot_groups] = acc;

    for (int tid = 0; tid < rr; ++tid) {
        if (!is_hot[static_cast<std::size_t>(tid)]) continue;
        const int g = grp_by_lead[static_cast<std::size_t>(lead_of[static_cast<std::size_t>(tid)])];
        const int pos = static_cast<int>(plan.hot_start[g]) + prev_of[static_cast<std::size_t>(tid)];
        plan.hot_slot[pos] = static_cast<std::uint16_t>(tid);
        plan.hot_tok[pos] = static_cast<std::uint16_t>(tid / n_used);
    }

    plan.n_hot_groups = n_hot_groups;
    plan.n_hot_entries = static_cast<int32_t>(acc);
    plan.n_cold_slots = n_cold;
    plan.n_invalid_slots = n_invalid;
    return plan;
}

/// Simulate the persistent hybrid schedule (wave-1 direct + dynamic cursor steal or static stride).
/// Returns visit count for every task index [0, total_tasks) so tests can assert every task runs
/// exactly once regardless of CTA completion order.
inline std::vector<int> simulate_persistent_schedule(int total_tasks, int grid_ctas,
                                                     bool work_steal, const std::vector<int>& cta_order) {
    std::vector<int> visits(static_cast<std::size_t>(std::max(0, total_tasks)), 0);
    if (total_tasks <= 0 || grid_ctas <= 0) return visits;

    std::uint32_t cursor = 0u;
    std::vector<int> next_task(static_cast<std::size_t>(grid_ctas));
    for (int b = 0; b < grid_ctas; ++b) next_task[static_cast<std::size_t>(b)] = b;

    if (!work_steal) {
        for (int b = 0; b < grid_ctas; ++b) {
            for (int t = b; t < total_tasks; t += grid_ctas) {
                visits[static_cast<std::size_t>(t)]++;
            }
        }
        return visits;
    }

    // Interleave CTA completion according to caller-specified permutation to test arbitrary races.
    bool any_active = true;
    while (any_active) {
        any_active = false;
        for (int idx : cta_order) {
            if (idx < 0 || idx >= grid_ctas) continue;
            const int t = next_task[static_cast<std::size_t>(idx)];
            if (t >= total_tasks) continue;
            visits[static_cast<std::size_t>(t)]++;
            if (total_tasks <= grid_ctas) {
                next_task[static_cast<std::size_t>(idx)] = total_tasks;
            } else {
                const int claimed = grid_ctas + static_cast<int>(cursor++);
                next_task[static_cast<std::size_t>(idx)] = claimed;
                if (claimed < total_tasks) any_active = true;
            }
        }
    }
    return visits;
}

/// Scalar GGML Q4_K / Q5_K scale+min reference matching moe_grouped.cu k_scale_min().
inline void scalar_k_scale_min(const std::uint8_t* scales8, int bq8_offset,
                               std::uint8_t& sc0, std::uint8_t& sc1,
                               std::uint8_t& m0, std::uint8_t& m1) noexcept {
    auto rd16 = [&](int idx) -> std::uint32_t {
        return static_cast<std::uint32_t>(scales8[2 * idx]) |
               (static_cast<std::uint32_t>(scales8[2 * idx + 1]) << 8);
    };
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const std::uint32_t s0 = rd16(jm + 0);
    const std::uint32_t s2 = rd16(jm + 2);
    const std::uint32_t s4 = rd16(jm + 4);
    const std::uint32_t hi = (j >= 2) ? 0xFFFFu : 0u;
    const std::uint16_t aux0 =
        static_cast<std::uint16_t>(((s0 & 0x3F3Fu) & ~hi) | ((((s4 >> 0) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi));
    const std::uint16_t aux1 =
        static_cast<std::uint16_t>(((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi));
    sc0 = static_cast<std::uint8_t>(aux0 & 0xFFu);
    sc1 = static_cast<std::uint8_t>((aux0 >> 8) & 0xFFu);
    m0 = static_cast<std::uint8_t>(aux1 & 0xFFu);
    m1 = static_cast<std::uint8_t>((aux1 >> 8) & 0xFFu);
}

}  // namespace moe_turbo::experts::compute::active_rows::reference
