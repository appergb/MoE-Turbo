#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace moe_turbo::windows {

// Match the upstream CPU list's numbering across Windows processor groups.
// An unavailable or homogeneous topology always keeps ordinary work stealing.
class WorkerTail {
public:
    template<class GetSlots>
    explicit WorkerTail(GetSlots get_slots) {
#if defined(_WIN32)
        const char* value = std::getenv("MOE_TURBO_WORKER_TAIL");
        int reserve = 0;
        if (value) {
            char* end = nullptr;
            const auto count = std::strtol(value, &end, 10);
            if (!*end && count >= 1 && count <= 64) reserve = static_cast<int>(count);
        }
        if (!reserve && !std::getenv("MOE_TURBO_COLD_RUNAHEAD")) return;
        const WORD groups = GetActiveProcessorGroupCount();
        size_t total = 0;
        for (WORD g = 0; g < groups; ++g) {
            offsets_.push_back(total);
            total += GetActiveProcessorCount(g);
        }
        offsets_.push_back(total);
        slow_.resize(total, 0);
        unsigned slow = 0, fast = 0;
        for (const auto& slot : get_slots()) {
            if (static_cast<size_t>(slot.cpu) >= total) continue;
            slow_[slot.cpu] = slot.efficient;
            if (slot.efficient) ++slow;
            else ++fast;
        }
        hybrid_ = slow && fast;
        if (hybrid_) limit_ = reserve;
        std::fprintf(stderr, "moe-turbo: worker tail=%d logical_fast=%u logical_slow=%u\n",
                     limit_, fast, slow);
#else
        (void)get_slots;
#endif
    }

    bool efficient_core() const noexcept {
#if defined(_WIN32)
        if (hybrid_) {
            PROCESSOR_NUMBER current{};
            GetCurrentProcessorNumberEx(&current);
            const size_t group = current.Group;
            if (group + 1 < offsets_.size()) {
                const size_t number = offsets_[group] + current.Number;
                return number < offsets_[group + 1] && slow_[number];
            }
        }
#endif
        return false;
    }

    int reserve() const noexcept {
        return limit_ && efficient_core() ? limit_ : 0;
    }

private:
    std::vector<size_t> offsets_;
    std::vector<uint8_t> slow_;
    bool hybrid_ = false;
    int limit_ = 0;
};

} // namespace moe_turbo::windows
