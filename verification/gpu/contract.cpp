#include "timing.hpp"
#include <cstdio>

int main() {
    moe_turbo::gpu::Ledger ledger;
    ledger.note("a", 10, 20, true);
    ledger.note("b", 3, 12, false);
    ledger.note("a", 22, 30, true);
    ledger.note("b", 14, 16, false);
    ledger.note("c", 33, 11, false);
    ledger.note(nullptr, 3, 8, false);
    const auto& a = ledger.kernels.at("a");
    if (ledger.busy() != 25 || ledger.missing != 2 || a.calls != 2 ||
        a.graph_calls != 2 || a.longest != 10 || a.sum != 18 ||
        ledger.kernels.size() != 2 || ledger.intervals.size() != 4) return 1;
    std::puts("CUPTI interval union and invalid-sample accounting passed");
}
