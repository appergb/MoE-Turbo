#pragma once

#include "../domain/ports.hpp"
#include "../domain/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace moe_turbo::runahead {

namespace channel_detail {

inline void cpu_relax() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield" ::: "memory");
#endif
#else
    std::this_thread::yield();
#endif
}

}  // namespace channel_detail

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

/// Lock-free, wait-free-for-producer, preemptible quad-buffered runahead channel.
///
/// Embedded directly in the expert worker pool (`Workers`) with zero dynamic
/// allocation, zero mutexes, and zero foreground synchronization:
///   - `publish()`: drop-on-busy if all 4 slots are momentarily held (never blocks!).
///   - `cancel()`: single atomic `fetch_and` (~5 ns, never waits!).
///   - `quiesce()`: cancels and waits for active micro-chunks (<1 us) at step exit /
///     reset / teardown so no worker can hold weight pointers past Engine's lifetime.
///   - `worker_help()`: called only during idle spin gaps; uses Dekker seq_cst
///     handshake with `active_readers`, hybrid P-core priority admission, disjoint
///     4 KiB chunk work-stealing, and preemption checks every 16 cache lines (~30 ns).
class RunaheadChannel {
public:
    RunaheadChannel() noexcept = default;
    RunaheadChannel(const RunaheadChannel&) = delete;
    RunaheadChannel& operator=(const RunaheadChannel&) = delete;

    /// Single-load fast check used in Workers::loop idle spin.
    /// Costs 1 relaxed load when OFF or idle.
    bool has_work(uint64_t last_gen) const noexcept {
        const uint64_t state = published_state_.load(std::memory_order_relaxed);
        return (state & 1ull) != 0 && (state >> 3) != last_gen;
    }

    /// Publish a validated runahead plan into a free ring slot without blocking.
    /// Returns false if the plan is empty or all ring slots still have active readers.
    bool publish(const Plan& plan) noexcept {
        if (plan.empty()) {
            cancel();
            return false;
        }
        cancel();

        int chosen = -1;
        for (int attempt = 0; attempt < kRingSlots; ++attempt) {
            const int s = (next_slot_ + attempt) & (kRingSlots - 1);
            if (slots_[static_cast<std::size_t>(s)].active_readers.load(std::memory_order_seq_cst) == 0) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) return false;

        Slot& dst = slots_[static_cast<std::size_t>(chosen)];
        dst.plan = plan;
        dst.next_chunk.store(0, std::memory_order_relaxed);

        const uint64_t gen = ++producer_gen_;
        const uint64_t state = (gen << 3) | (static_cast<uint64_t>(chosen & 3) << 1) | 1ull;
        published_state_.exchange(state, std::memory_order_seq_cst);
        next_slot_ = (chosen + 1) & (kRingSlots - 1);
        return true;
    }

    /// Non-blocking immediate cancellation (workers bail out within <=16 cache lines).
    void cancel() noexcept {
        if ((published_state_.load(std::memory_order_relaxed) & 1ull) != 0) {
            published_state_.fetch_and(~1ull, std::memory_order_seq_cst);
        }
    }

    /// Cancel and drain all active readers. Call at bell_serve exit, reset, and teardown
    /// before Engine can mutate mirrors/views or free weight mappings.
    void quiesce() noexcept {
        cancel();
        for (int s = 0; s < kRingSlots; ++s) {
            auto& ar = slots_[static_cast<std::size_t>(s)].active_readers;
            int spins = 0;
            while (ar.load(std::memory_order_seq_cst) != 0) {
                if (spins < 256) {
                    ++spins;
                    channel_detail::cpu_relax();
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }

    /// Drain worker-issued prefetch byte counter (relaxed exchange).
    uint64_t drain_bytes_issued() noexcept {
        return bytes_issued_.exchange(0, std::memory_order_relaxed);
    }

    /// Drain worker preemption counter (relaxed exchange).
    uint64_t drain_preemptions() noexcept {
        return preemptions_.exchange(0, std::memory_order_relaxed);
    }

    /// Execute disjoint chunks of the active idle-gap runahead plan on an idle worker.
    /// Returns the exact number of bytes covered by issued prefetch hints.
    template <PrefetchSink Sink, PreemptSignal PreemptFn>
    uint64_t worker_help(uint64_t& last_gen, bool is_efficient_core,
                         const Sink& sink, const PreemptFn& should_preempt) noexcept {
        const uint64_t state = published_state_.load(std::memory_order_acquire);
        if ((state & 1ull) == 0) return 0;
        const uint64_t gen = state >> 3;
        if (gen == last_gen) return 0;

        const int idx = static_cast<int>((state >> 1) & 3ull);
        Slot& slot = slots_[static_cast<std::size_t>(idx)];

        // Dekker seq_cst handshake: either producer sees active_readers > 0 or we see state changed.
        const int prev_readers = slot.active_readers.fetch_add(1, std::memory_order_seq_cst);
        if (published_state_.load(std::memory_order_seq_cst) != state) {
            slot.active_readers.fetch_sub(1, std::memory_order_release);
            return 0;
        }

        const Plan& plan = slot.plan;
        const int cap = plan.max_readers > 0 ? static_cast<int>(plan.max_readers) : 1;
        const int eff_cap = (plan.p_core_priority && is_efficient_core) ? (std::max)(1, cap / 2) : cap;
        if (prev_readers >= eff_cap) {
            last_gen = gen;
            slot.active_readers.fetch_sub(1, std::memory_order_release);
            return 0;
        }

        uint64_t local_bytes = 0;
        bool preempted = false;
        int seg_idx = 0;
        const int total_chunks = static_cast<int>(plan.total_chunks);
        const int n_segments = static_cast<int>(plan.n_segments);

        for (;;) {
            if (should_preempt() || published_state_.load(std::memory_order_relaxed) != state) {
                preempted = true;
                break;
            }
            const int chunk = slot.next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk >= total_chunks) break;

            while (seg_idx < n_segments &&
                   chunk >= static_cast<int>(plan.segments[static_cast<std::size_t>(seg_idx)].chunk_start) +
                                static_cast<int>(plan.segments[static_cast<std::size_t>(seg_idx)].chunk_count)) {
                ++seg_idx;
            }
            if (seg_idx >= n_segments) break;

            const Segment& seg = plan.segments[static_cast<std::size_t>(seg_idx)];
            const uint32_t local_c = static_cast<uint32_t>(chunk - static_cast<int>(seg.chunk_start));
            const uint32_t off = local_c * plan.chunk_bytes;
            if (off >= seg.bytes) continue;
            const uint32_t end = (std::min)(off + plan.chunk_bytes, seg.bytes);

            std::size_t burst = 0;
            for (uint32_t pos = off; pos < end; pos += static_cast<uint32_t>(kCacheLine)) {
                sink.prefetch(seg.base + pos, plan.hint);
                const uint32_t rem = end - pos;
                local_bytes += rem < kCacheLine ? rem : kCacheLine;
                if (++burst >= kPreemptBurstLines) {
                    burst = 0;
                    if (should_preempt() || published_state_.load(std::memory_order_relaxed) != state) {
                        preempted = true;
                        break;
                    }
                }
            }
            if (preempted) break;
        }

        if (local_bytes > 0) bytes_issued_.fetch_add(local_bytes, std::memory_order_relaxed);
        if (preempted) preemptions_.fetch_add(1, std::memory_order_relaxed);
        last_gen = gen;
        slot.active_readers.fetch_sub(1, std::memory_order_release);
        return local_bytes;
    }

private:
    struct alignas(64) Slot {
        Plan plan{};
        alignas(64) std::atomic<int> next_chunk{0};
        alignas(64) std::atomic<int> active_readers{0};
    };

    std::array<Slot, kRingSlots> slots_{};
    alignas(64) std::atomic<uint64_t> published_state_{0};
    alignas(64) std::atomic<uint64_t> bytes_issued_{0};
    alignas(64) std::atomic<uint64_t> preemptions_{0};
    uint64_t producer_gen_ = 0;
    int next_slot_ = 0;
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace moe_turbo::runahead
