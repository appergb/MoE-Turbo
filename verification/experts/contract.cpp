#include "inference/experts/pipeline.hpp"
#include "inference/experts/host_tiles.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void trace_replay() {
    std::mt19937 rng(41435);
    std::array<int32_t, 256> pool{};
    std::array<int32_t, 256> cold{};
    std::array<bool, 256> pinned{};
    for (int i = 0; i < 256; ++i) pool[i] = i;
    int transfers = 0;
    for (int trial = 0; trial < 10000; ++trial) {
        const int rows = 1 + int(rng() % 32);
        std::array<int, 256> counts{};
        for (auto&& p : pinned) p = (rng() % 4) != 0;
        int n = 0;
        for (int row = 0; row < rows; ++row) {
            for (int rank = 0; rank < 8; ++rank) {
                std::swap(pool[rank], pool[rank + (rng() % (256 - rank))]);
                const int id = pool[rank];
                if (id % 4 != 0) {
                    cold[n++] = id;
                    if (pinned[id]) ++counts[id];
                }
            }
        }
        auto original = cold;
        const auto winner = std::max_element(counts.begin(), counts.end());
        const int expected = *winner < 2 ? -1 : int(winner - counts.begin());
        const auto pick = moe_turbo::most_reused(cold.data(), n, 2,
            [&](int, int id) { return pinned[id]; });
        check(cold == original, "the schedule mutated the target route");
        check(pick.expert == expected, "multiplicity, tie, or eligibility mismatch");
        check(pick.uses == (expected < 0 ? 0 : *winner), "wrong number of shared jobs");
        if (pick) ++transfers;
    }
    check(transfers > 0 && transfers < 10000, "missing path coverage");
    std::printf("10000 route batches, %d DMA candidates\n", transfers);
}

void stripes() {
    using Hint = moe_turbo::ExpertLookahead;
    std::array<uint8_t, 66001> bytes{};
    int rounds = 0;
    for (std::size_t size : {0, 1, 63, 64, 65, 127, 4096, 65007, 65536, 66001}) {
        for (int tasks : {1, 2, 7, 16, 23, 64, 128, 2048}) {
            std::size_t consumed = 0;
            auto read = [&](const uint8_t* p, std::size_t n) {
                check(p == bytes.data() + consumed && consumed % 64 == 0, "stripe overlap or hole");
                check(n > 0 && n <= size - consumed, "stripe span");
                consumed += n;
            };
            for (int t = -1; t <= tasks; ++t)
                Hint::stripe(bytes.data(), size, 65536, t, tasks, read);
            Hint::stripe(nullptr, size, 65536, 0, tasks, read);
            Hint::stripe(bytes.data(), size, 65536, 0, 0, read);
            check(consumed == std::min<std::size_t>(65536, size), "incorrect prefetch budget");
            ++rounds;
        }
    }
    std::printf("%d disjoint prefetch partitions\n", rounds);
}

void predictions() {
    using namespace moe_turbo;
    constexpr auto accept = [](int) { return true; };
    const int lengths[] = {2, 2, 2};
    const int32_t top[] = {3, 7, 7, 3, 0, 5};
    check(forecast_dma(top, lengths, 3, 2, 7, accept) == 7, "same-layer tie break");
    check(forecast_dma(top, lengths, 3, 2, 3, accept) == 3, "same-layer tie break");
    check(forecast_dma(top, lengths, 3, 2, 7, [](int e) {return e != 7;}) == 3, "cached");
    check(forecast_dma(top, lengths, 1, 2, 7, accept) == -1, "no low confidence upload");
    int32_t bad[] = {3, 3, 256};
    check(!most_reused(bad, 3, 2, [](int,int) {return true;}), "out-of-range id");
    Window window;
    check(!window.permits(1024, 12., false), "no measurement");
    window.observe(200.);
    check(window.permits(1'600'000, 12., false), "transfer should fit");
    check(!window.permits(1'900'000, 12., false), "oversized transfer");
    check(!window.permits(4096, 12., true), "busy DMA");
    ColdHistory cache;
    check(cache.advance(0, 4) == -1, "no previous observation");
    cache.advance(1, 20);
    check(cache.advance(0, 4) == -1, "low confidence");
    cache.advance(1, 20);
    check(cache.advance(0, 4) == 20, "warm successor");
    check(cache.advance(39, 4) == -1 && cache.advance(40, 3) == -1, "last layer");
}
}

int main() {
    trace_replay();
    predictions();
    stripes();
}
