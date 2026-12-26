#pragma once

// Pure, allocation-free planner for deterministic 4 KiB page-entry weight
// prefetch.  No hardware intrinsics or engine types live here: tests count and
// validate every emitted line through a custom sink.
//
// For one task's contiguous row slice [r0, r1) of a raw matrix:
//   * the first full 64 B line owned by that byte range is emitted;
//   * every 4 KiB page boundary whose first line lies in the range emits the
//     first `lines_per_page` 64 B lines of that page (line 0 is not repeated if
//     it was already the entry line);
//   * every emitted line start lies in [start, end) and its full 64 B line lies
//     inside the matrix [base, base + matrix_bytes);
//   * task ranges partition rows, so emitted line starts are unique across
//     tasks (no two workers prefetch the same page-entry line); and
//   * total emitted lines per matrix per task never exceeds max_lines.
//
// Multiplicity depth: lines_per_page = lines + (uses >= multi_min ?
// multi_lines : 0).  Order is ascending address; no timers, atomics or
// allocations.

#include "policy.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace moe_turbo::prefetch::pages {

constexpr std::size_t kPrefetchLineBytes = 64;
constexpr std::size_t kPrefetchPageBytes = 4096;

struct RangeView {
    const std::uint8_t* base = nullptr;
    std::size_t matrix_bytes = 0;
    std::size_t row_bytes = 0;
    int r0 = 0;
    int r1 = 0;
};

struct NullSink {
    void operator()(const std::uint8_t*) const noexcept {}
};

inline bool valid_range(const RangeView& v) noexcept {
    if (!v.base || v.matrix_bytes == 0 || v.row_bytes == 0 || v.r0 < 0 || v.r1 <= v.r0) return false;
    const std::size_t r0 = static_cast<std::size_t>(v.r0);
    const std::size_t r1 = static_cast<std::size_t>(v.r1);
    if (r0 > std::numeric_limits<std::size_t>::max() / v.row_bytes) return false;
    if (r1 > std::numeric_limits<std::size_t>::max() / v.row_bytes) return false;
    const std::size_t start_off = r0 * v.row_bytes;
    const std::size_t end_off = r1 * v.row_bytes;
    if (end_off < start_off || end_off > v.matrix_bytes) return false;
    const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(v.base);
    if (v.matrix_bytes > std::numeric_limits<std::uintptr_t>::max() - b) return false;
    return true;
}

inline int lines_for_uses(const Config& cfg, int uses) noexcept {
    int depth = static_cast<int>(cfg.lines);
    if (uses >= static_cast<int>(cfg.multi_min)) depth += static_cast<int>(cfg.multi_lines);
    if (depth < 0) depth = 0;
    if (depth > 16) depth = 16;
    return depth;
}

inline int max_lines_for(const Config& cfg) noexcept {
    return static_cast<int>(cfg.budget_kib) * 16;  // 1 KiB = 16 lines of 64 B
}

// Deterministic exactly-once lookahead assignment for a sequence of runs:
//   index 0 assigns targets 1..min(window, n_run-1); every later index i
//   assigns only target i + window when < n_run.  Thus each target >= 1 is
//   owned by exactly one earlier index and window is the fixed lookahead in
//   runs.  No target is prefetched by two slots/iterations.
inline int window_targets(int index, int n_run, int window, int out[3]) noexcept {
    if (index < 0 || index >= n_run || window < 1 || window > 3) return 0;
    int n = 0;
    if (index == 0) {
        for (int t = 1; t < n_run && t <= window; ++t) out[n++] = t;
    } else {
        const int t = index + window;
        if (t < n_run) out[n++] = t;
    }
    return n;
}

template <class Sink>
inline std::uint32_t prefetch_page_entries(const RangeView& v, int lines_per_page, int max_lines,
                                           const Sink& sink) noexcept {
    if (lines_per_page <= 0 || max_lines <= 0 || !valid_range(v)) return 0;
    if (lines_per_page > 16) lines_per_page = 16;
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(v.base);
    const std::uintptr_t start =
        base + static_cast<std::size_t>(v.r0) * v.row_bytes;
    const std::uintptr_t end = base + static_cast<std::size_t>(v.r1) * v.row_bytes;
    const std::uintptr_t matrix_end = base + v.matrix_bytes;
    const std::uintptr_t max_addr = std::numeric_limits<std::uintptr_t>::max();

    if (start > max_addr - (kPrefetchLineBytes - 1)) return 0;
    const std::uintptr_t line = (start + (kPrefetchLineBytes - 1)) & ~(kPrefetchLineBytes - 1);
    if (line < start || line >= end) return 0;
    if (matrix_end < base || matrix_end - base < kPrefetchLineBytes) return 0;
    const std::uintptr_t last_line = matrix_end - kPrefetchLineBytes;
    if (line > last_line) return 0;

    const std::uint32_t cap = static_cast<std::uint32_t>(max_lines);
    std::uint32_t issued = 0;
    auto emit = [&](std::uintptr_t q) {
        if (issued >= cap) return;
        if (q < start || q >= end || q < base || q > last_line) return;
        sink(reinterpret_cast<const std::uint8_t*>(q));
        ++issued;
    };

    emit(line);

    if (line > max_addr - (kPrefetchPageBytes - 1)) return issued;
    std::uintptr_t page = (line + (kPrefetchPageBytes - 1)) & ~(kPrefetchPageBytes - 1);
    if (page < line) return issued;
    while (issued < cap && page < end) {
        const int first = (page == line) ? 1 : 0;
        for (int k = first; k < lines_per_page && issued < cap; ++k) {
            const std::size_t delta = static_cast<std::size_t>(k) * kPrefetchLineBytes;
            if (page > max_addr - delta) return issued;
            const std::uintptr_t q = page + delta;
            if (q >= end || q > last_line) break;
            sink(reinterpret_cast<const std::uint8_t*>(q));
            ++issued;
        }
        if (page > max_addr - kPrefetchPageBytes) break;
        page += kPrefetchPageBytes;
    }
    return issued;
}

inline std::uint64_t bytes_for_lines(std::uint32_t lines) noexcept {
    return static_cast<std::uint64_t>(lines) * kPrefetchLineBytes;
}

}  // namespace moe_turbo::prefetch::pages
