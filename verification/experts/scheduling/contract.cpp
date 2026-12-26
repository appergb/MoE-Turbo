#include "inference/experts/scheduling/reserve.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using namespace moe_turbo::scheduling;

int main() {
    static_assert(tail_limit(3, 64) == 3);
    static_assert(tail_limit(16, 8) == 12);
    static_assert(tail_limit(1024, 32) == 992);
    static_assert(tail_limit(20, 0) == 20);
    for (int n : {1, 4, 13, 64, 129, 1089, 32768}) {
        for (int reserve : {1, 4, 7, 16, 64}) {
            std::atomic<int> next{0};
            std::atomic<bool> bad{false};
            std::vector<std::atomic<int>> visits(n);
            auto drain = [&](int tail) {
                for (;;) {
                    const int i = claim(next,n,tail);
                    if (i >= n) break;
                    if (i >= tail_limit(n,tail)) bad.store(true);
                    ++visits[i];
                }
            };
            std::vector<std::thread> workers;
            for (int i = 0; i < 8; ++i) workers.emplace_back(drain,reserve);
            if (reserve % 2) for (int i = 0; i < 2; ++i) workers.emplace_back(drain,0);
            for (auto& worker : workers) worker.join();
            if (!(reserve % 2) && next != tail_limit(n,reserve)) return 1;
            drain(0);
            for (const auto& v : visits) if (v != 1) return 2;
            if (bad.load()) return 3;
        }
    }
    std::puts("Hybrid tail reservation: 35 mixed and caller-only completion checks passed");
}
