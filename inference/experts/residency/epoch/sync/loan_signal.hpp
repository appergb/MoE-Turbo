#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace moe_turbo::residency::epoch {

/// Portable leaf-lock progress signal for asynchronous post-prefill loan batches.
///
/// Lock discipline:
///   - `mu_` is strictly a leaf lock (never nests with `swap_m_`, `async_rank_->mu`, or `pool_m_`).
///   - Fast path skips mutex acquisition completely when `get_recorded() >= target_batches || get_done()`.
///   - Slow path takes `mu_` before checking the predicate in `cv_.wait(...)`, while `notify()` acquires
///     `mu_` after updating the worker's atomic `recorded`/`done` state, making lost wakeups impossible.
class LoanProgressSignal {
public:
    void notify() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
    }

    /// Blocks until `get_recorded() >= target_batches || get_done()`.
    /// Returns true iff the slow-path wait actually entered the condition variable wait.
    template <class GetRecorded, class GetDone>
    bool wait_until(std::size_t target_batches, GetRecorded&& get_recorded, GetDone&& get_done) noexcept {
        if (target_batches == 0 || get_recorded() >= target_batches || get_done()) {
            return false;
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (get_recorded() >= target_batches || get_done()) {
            return false;
        }
        cv_.wait(lk, [&] { return get_recorded() >= target_batches || get_done(); });
        return true;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace moe_turbo::residency::epoch
