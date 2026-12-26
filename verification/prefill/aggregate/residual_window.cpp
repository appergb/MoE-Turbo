#include "inference/prefill/aggregate/pipeline/residual_window.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace moe_turbo::prefill::aggregate;

constexpr bool eligible = spill_allowed(true, false, 1, 16, 16384, 32768, 32768, 1536u << 20, 1u << 30);
static_assert(eligible);
static_assert(!spill_allowed(true, false, 1, 16, 16385, 32768, 32768, 1536u << 20, 1u << 30));
static_assert(!spill_allowed(false, false, 1, 16, 100, 100, 1, 1000, 0));
static_assert(!spill_allowed(true, true, 1, 16, 100, 100, 1, 1000, 0));
static_assert(!spill_allowed(true, false, 2, 16, 100, 100, 1, 1000, 0));
static_assert(!spill_allowed(true, false, 1, 2, 100, 100, 1, 1000, 0));
static_assert(!spill_allowed(true, false, 1, 16, 100, 99, 1, 1000, 0));
static_assert(!spill_allowed(true, false, 1, 16, 100, 100, SIZE_MAX, SIZE_MAX, 0));
static_assert(compact_slots(16, 32, 0) == 0);
static_assert(compact_slots(16, 32, 1) == 15);
static_assert(compact_slots(16, 32, 288) == 7);
static_assert(compact_slots(16, 32, 289) == 6);
static_assert(compact_slots(16, 32, 448) == 2);
static_assert(compact_slots(16, 32, 449) == 0);
static_assert(compact_slots(16, 1, SIZE_MAX) == 0);

using Row = std::array<std::uint32_t, 31>;

void verify(int packs, int slots) {
    ResidualWindow plan;
    if (slots < packs) plan.use_slots(slots);
    std::vector<Row> device(slots), host(packs), expected(packs);
    const auto words = [packs](int p) { return p + 1 == packs ? 5 : 31; };
    const auto store = [&](int p, int s) {
        std::copy_n(device.at(s).begin(), words(p), host.at(p).begin());
        return words(p) * sizeof(std::uint32_t);
    };
    const auto fetch = [&](int p, int s) {
        std::copy_n(host.at(p).begin(), words(p), device.at(s).begin());
        return words(p) * sizeof(std::uint32_t);
    };
    for (int phase = 0; phase < 83; ++phase) {
        for (int j = 0; j < packs; ++j) {
            // Cover a deferred tail, back-to-back accesses and the final short pack.
            const int p = phase && phase % 3 == 0 ? packs - 1 - j : j;
            const int s = plan.visit(p, phase == 0, store, fetch);
            if (s != plan.visit(p, false, store, fetch)) throw std::runtime_error("unstable slot");
            auto& dst = device.at(s);
            for (int i = 0; i < words(p); ++i) {
                if (phase && dst[i] != expected[p][i]) throw std::runtime_error("stale residual");
                const auto v = static_cast<std::uint32_t>(p * 100000 + phase * 100 + i);
                expected[p][i] = dst[i] = v;
            }
        }
    }
    if ((plan.written() > 0) != (slots < packs) || (plan.restored() > 0) != (slots < packs)) {
        throw std::runtime_error("incorrect transfer counters");
    }
    if (host.back()[6] != 0) throw std::runtime_error("copied the tail padding");
}
} // namespace

int main() {
    for (const int packs : {3, 5, 6, 7, 16, 17, 32, 97}) {
        verify(packs, packs);
        for (int slots = 2; slots < packs; ++slots) verify(packs, slots);
    }
    std::cout << "Full logical window survived repeated residual evictions\n";
}
