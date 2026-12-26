#pragma once

#include <atomic>
#include <cstdlib>

namespace moe_turbo::scheduling {

inline std::atomic<int> wave_override{-1};
inline std::atomic<unsigned long long> wave_dispatches{0};

inline bool wave_enabled() noexcept {
    const int test = wave_override.load(std::memory_order_relaxed);
    if (test >= 0) return test != 0;
    static const bool active = [] {
        const char* value = std::getenv("MOE_TURBO_COLD_WAVE");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return active;
}

constexpr bool wave_eligible(int width, int hidden, int rows, int groups, bool dependent,
                             int gate, int up, int down) noexcept {
    return !dependent && width == 2048 && hidden == 512 && rows > 0 && rows <= 16 &&
           groups >= 2 && groups <= rows * 8 && (gate == 12 || gate == 13) && gate == up &&
           (down == 12 || down == 13 || down == 14);
}

// Each producer decrements the existing counter after writing its share
// of the hidden row. Zero still belongs to the producer that quantizes it.
// Only a negative count publishes all quantized rows for this expert.
inline void publish_hidden(std::atomic<int>& left) noexcept {
    left.store(-1, std::memory_order_release);
}

template<class Pause>
inline void wait_hidden(const std::atomic<int>& left, Pause pause) noexcept {
    while (left.load(std::memory_order_acquire) != -1) pause();
}

// Workers claim ascending indices, so a down task can only depend on tasks
// already claimed by another worker or completed earlier on this worker.
template<class Pool, class Up, class Down>
inline void run_wave(Pool& workers, int up_jobs, int down_jobs, Up& up, Down& down) {
    workers.run(up_jobs + down_jobs, [&](int task) {
        if (task < up_jobs) up(task);
        else down(task - up_jobs);
    });
    wave_dispatches.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace moe_turbo::scheduling
