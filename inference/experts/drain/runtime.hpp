#pragma once

// Composition root for the drain slice: cached P/E topology classification,
// telemetry sinks and the worker claim loop used by cpu_experts() when
// MOE_TURBO_COLD_DRAIN is active on the Wave path.

#include "plan.hpp"
#include "policy.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace moe_turbo::drain {

class CoreTopology {
public:
    static const CoreTopology& get() noexcept {
        static const CoreTopology topology;
        return topology;
    }

    bool hybrid() const noexcept {
#if defined(_WIN32)
        return hybrid_;
#else
        return false;
#endif
    }

    bool slow_current() const noexcept {
#if defined(_WIN32)
        if (!hybrid_) return false;
        PROCESSOR_NUMBER current{};
        GetCurrentProcessorNumberEx(&current);
        const size_t group = current.Group;
        if (group + 1 >= offsets_.size()) return false;
        const size_t number = offsets_[group] + current.Number;
        if (number >= slow_.size()) return false;
        return slow_[number] != 0;
#else
        return false;
#endif
    }

private:
    CoreTopology() {
#if defined(_WIN32)
        DWORD bytes = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
        if (bytes == 0) return;
        std::vector<std::uint8_t> buf(bytes);
        if (!GetLogicalProcessorInformationEx(
                RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &bytes)) {
            return;
        }
        const WORD groups = GetActiveProcessorGroupCount();
        size_t total = 0;
        for (WORD g = 0; g < groups; ++g) {
            offsets_.push_back(total);
            total += GetActiveProcessorCount(g);
        }
        offsets_.push_back(total);
        BYTE min_eff = 255, max_eff = 0;
        for (DWORD off = 0; off < bytes;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            if (info->Size == 0) break;
            if (info->Relationship == RelationProcessorCore) {
                const BYTE ec = info->Processor.EfficiencyClass;
                if (ec < min_eff) min_eff = ec;
                if (ec > max_eff) max_eff = ec;
            }
            off += info->Size;
        }
        if (!(max_eff > min_eff)) return;
        slow_.assign(total, 0);
        std::vector<std::size_t> group_off(groups + 1, 0);
        for (WORD g = 0; g < groups; ++g) group_off[g + 1] = group_off[g] + GetActiveProcessorCount(g);
        unsigned slow_count = 0, fast_count = 0;
        for (DWORD off = 0; off < bytes;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            if (info->Size == 0) break;
            if (info->Relationship == RelationProcessorCore &&
                info->Processor.EfficiencyClass < max_eff) {
                for (WORD gi = 0; gi < info->Processor.GroupCount; ++gi) {
                    const GROUP_AFFINITY& ga = info->Processor.GroupMask[gi];
                    if (ga.Group >= groups) continue;
                    const KAFFINITY m = ga.Mask;
                    for (int bit = 0; bit < 64; ++bit) {
                        if ((m & (static_cast<KAFFINITY>(1ull) << bit)) == 0) continue;
                        const size_t cpu = group_off[ga.Group] + static_cast<size_t>(bit);
                        if (cpu < slow_.size()) {
                            slow_[cpu] = 1;
                            ++slow_count;
                        }
                    }
                }
            }
            off += info->Size;
        }
        for (std::uint8_t v : slow_)
            if (!v) ++fast_count;
        hybrid_ = slow_count != 0 && fast_count != 0;
#endif
    }

#if defined(_WIN32)
    std::vector<size_t> offsets_;
    std::vector<std::uint8_t> slow_;
    bool hybrid_ = false;
#endif
};

inline bool current_core_slow() noexcept { return CoreTopology::get().slow_current(); }
inline bool hybrid_topology() noexcept { return CoreTopology::get().hybrid(); }

inline void note_plan(const Plan& plan, bool active) noexcept {
    Telemetry& t = telemetry();
    t.calls.fetch_add(1, std::memory_order_relaxed);
    if (active) t.active_calls.fetch_add(1, std::memory_order_relaxed);
    if (!plan.valid) {
        t.invalid_plans.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    t.gu_units.fetch_add(static_cast<std::uint64_t>(plan.gu.total_units), std::memory_order_relaxed);
    t.down_units.fetch_add(static_cast<std::uint64_t>(plan.down.total_units), std::memory_order_relaxed);
    t.gu_fast_chunk.fetch_add(static_cast<std::uint64_t>(plan.gu.fast_chunk), std::memory_order_relaxed);
    t.gu_slow_chunk.fetch_add(static_cast<std::uint64_t>(plan.gu.slow_chunk), std::memory_order_relaxed);
    t.gu_tail_units.fetch_add(static_cast<std::uint64_t>(plan.gu.tail_units), std::memory_order_relaxed);
    t.down_fast_chunk.fetch_add(static_cast<std::uint64_t>(plan.down.fast_chunk), std::memory_order_relaxed);
    t.down_slow_chunk.fetch_add(static_cast<std::uint64_t>(plan.down.slow_chunk), std::memory_order_relaxed);
    t.down_tail_units.fetch_add(static_cast<std::uint64_t>(plan.down.tail_units), std::memory_order_relaxed);
}

inline void note_worker(bool slow) noexcept {
    if (slow)
        telemetry().slow_workers.fetch_add(1, std::memory_order_relaxed);
    else
        telemetry().fast_workers.fetch_add(1, std::memory_order_relaxed);
}

inline void note_claim(bool gu, bool slow, int units) noexcept {
    Telemetry& t = telemetry();
    if (gu) {
        t.gu_claims.fetch_add(1, std::memory_order_relaxed);
        t.gu_units_done.fetch_add(static_cast<std::uint64_t>(units), std::memory_order_relaxed);
    } else {
        t.down_claims.fetch_add(1, std::memory_order_relaxed);
        t.down_units_done.fetch_add(static_cast<std::uint64_t>(units), std::memory_order_relaxed);
    }
    if (slow) {
        t.slow_claims.fetch_add(1, std::memory_order_relaxed);
        t.slow_units_done.fetch_add(static_cast<std::uint64_t>(units), std::memory_order_relaxed);
    } else {
        t.fast_claims.fetch_add(1, std::memory_order_relaxed);
        t.fast_units_done.fetch_add(static_cast<std::uint64_t>(units), std::memory_order_relaxed);
    }
}

// Execute claimed GU units then claimed Down units on one worker.  GU segments
// never cross a run boundary; each segment carries its exact unit count so the
// run's hidden-ready counter can be decremented with acq_rel ordering exactly
// once per unit by its completing worker.
template <class GuFn, class DownFn>
inline void run_worker(const Plan& plan, std::atomic<int>& gu_next, std::atomic<int>& down_next, bool slow,
                       GuFn&& gu_fn, DownFn&& down_fn) noexcept {
    for (;;) {
        int begin = 0, count = 0;
        if (!claim_units(gu_next, plan.gu, slow, begin, count)) break;
        if (plan.trace) note_claim(true, slow, count);
        int pos = begin;
        const int end = begin + count;
        while (pos < end) {
            const int slot = pos / plan.gu.units_per_run;
            const int run_end = (slot + 1) * plan.gu.units_per_run;
            const int seg_end = std::min(end, run_end);
            const int r0 = (pos - slot * plan.gu.units_per_run) * plan.gu.unit_rows;
            const int r1 = (seg_end - slot * plan.gu.units_per_run) * plan.gu.unit_rows;
            gu_fn(slot, r0, r1, seg_end - pos);
            pos = seg_end;
        }
    }
    for (;;) {
        int begin = 0, count = 0;
        if (!claim_units(down_next, plan.down, slow, begin, count)) break;
        if (plan.trace) note_claim(false, slow, count);
        int r0 = 0, r1 = 0;
        down_unit_span(plan, begin, begin + count, r0, r1);
        if (r1 > r0) down_fn(r0, r1);
    }
}

template <class Pool, class GuFn, class DownFn, class SlowFn>
inline void run_units(Pool& workers, const Plan& plan, GuFn&& gu_fn, DownFn&& down_fn, SlowFn&& slow_fn) {
    std::atomic<int> gu_next{0};
    std::atomic<int> down_next{0};
    const int participants = std::max(workers.threads(), 1);
    const auto body = [&](int) {
        const bool slow = slow_fn();
        if (plan.trace) note_worker(slow);
        run_worker(plan, gu_next, down_next, slow, gu_fn, down_fn);
    };
    if (participants <= 1) {
        body(0);
        return;
    }
    workers.run(participants, body);
}

template <class Pool, class GuFn, class DownFn>
inline void run_units(Pool& workers, const Plan& plan, GuFn&& gu_fn, DownFn&& down_fn) {
    run_units(workers, plan, std::forward<GuFn>(gu_fn), std::forward<DownFn>(down_fn),
              []() noexcept { return current_core_slow(); });
}

}  // namespace moe_turbo::drain
