#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace moe_turbo::prefill {

constexpr std::size_t MiB = 1u << 20;
constexpr int ring_limit = 32768;

// Only weight pages are read. The working set is released in bounded spans
// so the OS can reuse standby memory as soon as KV or expert pressure rises.
inline std::size_t standby_bytes(const char* value, std::size_t table, std::size_t ram,
                                 std::size_t available) noexcept {
    if (!value || !*value || available < 2048 * MiB) return 0;
    unsigned int mib = 0;
    for (auto* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        mib = 10 * mib + static_cast<unsigned int>(*p - '0');
        if (mib > 16384) return 0;
    }
    return std::min({mib * MiB, table, (ram / 8) * 3});
}

template<class Warmer, class Release>
bool before_ready(Warmer& worker, const std::uint8_t* start, std::size_t bytes,
                  std::size_t page, Release release) {
    if (!bytes || !start || !page) return false;
    if (!worker.start(start, bytes, page, 128 * MiB, nullptr, release)) return false;
    worker.wait();
    return true;
}

} // namespace moe_turbo::prefill
