#include "inference/kv/advance/policy.hpp"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

int main() {
    using namespace moe::kv;
    static_assert(!immutable_block(-1, 4096, 1024));
    static_assert(!immutable_block(1020, 4096, 1023));
    static_assert(immutable_block(1020, 4096, 1024));
    static_assert(!immutable_block(1021, 1023, 2048));
    static_assert(!may_replace(0, 0, false) && !may_replace(0, 1, false));
    static_assert(may_replace(0, 2, true));
    static_assert(!may_replace(8, 20, true) && may_replace(7, 20, true));
    static_assert(!may_replace(19, 20, false) && may_replace(18, 20, false));
    constexpr auto max_age = std::numeric_limits<uint32_t>::max();
    for (uint32_t now : {2u, 17u, 1000000u, max_age}) {
        for (uint32_t tag : {1u, 2u, 1u << 20, max_age}) {
            const auto request = stamp(now, tag);
            if (may_replace(now - 1, now, true) || may_replace(now - 1, now, false)) return 1;
            if (consumed(request, request, request)) return 2;
            if (consumed(stamp(now - 1, tag), stamp(now, tag ^ (1u << 20)), request)) return 3;
            if (!consumed(stamp(now - 1, tag), request, request)) return 4;
        }
    }

    static_assert(hint_count(0, 2048, 4) == 0 && hint_count(512, 0, 2) == 0);
    static_assert(hint_count(128, 9, 0) == 0 && hint_count(128, 9, 4) == 12);
    static_assert(hint_count(512, 1048576, 32768) == 512);
    for (int cap : {1, 3, 4, 5, 13, 63, 1024, 8192, 16384, 1048576}) {
        for (int rows : {1, 2, 3, 4, 7, 16, 128, 257, 512, 1024}) {
            for (int budget : {1, 7, 32, 127, 128, 256, 511, 512}) {
                const int jobs = hint_count(budget, cap, rows);
                std::vector<int> previous(rows, -1), counts(rows);
                for (int i = 0; i < jobs; ++i) {
                    const int row = hint_row(i, jobs, rows);
                    const int col = hint_column(i, jobs, cap);
                    if (row < 0 || row >= rows || col < 0 || col >= cap || col % 4) return 5;
                    if (col <= previous[row]) return 6;
                    ++counts[row];
                    previous[row] = col;
                }
                const auto [low, high] = std::minmax_element(counts.begin(), counts.end());
                if (*high - *low > 1 || (jobs >= rows && *low == 0)) return 7;
                if (jobs < rows && hint_row(jobs - 1, jobs, rows) < rows - (rows + jobs - 1) / jobs) return 8;
            }
        }
    }
}
