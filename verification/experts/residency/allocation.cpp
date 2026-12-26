#include "inference/experts/residency/allocation.hpp"
#include <stdexcept>

using namespace moe_turbo::residency;

struct Entry { int il, e; size_t bytes; double value; };

int main() {
    const std::vector<Entry> initial{
        {0,0,180, 90./180}, {0,1,180, 80./180}, {0,2,180, 75./180},
        {1,0,252, 99./252}, {1,1,252, 77./252}, {1,2,252, 12./252}
    };
    auto order = [](std::vector<Entry> candidates, Priority mode) {
        prioritize(candidates, 3, mode, [](const Entry& e) { return e.bytes; });
        std::stable_sort(candidates.begin(), candidates.end(),
                        [](auto a, auto b) {return a.value != b.value ? a.value > b.value : a.e < b.e;});
        std::vector<int> ids;
        for (auto& c : candidates) ids.push_back(c.il*3 + c.e);
        auto all = ids;
        std::sort(all.begin(),all.end());
        if (std::adjacent_find(all.begin(),all.end()) != all.end()) throw std::logic_error("duplicate");
        return ids;
    };
    if (order(initial,Priority::per_byte) != std::vector<int>{0,1,2,3,4,5}) return 1;
    if (order(initial,Priority::frequency) != std::vector<int>{3,0,1,4,2,5}) return 2;
    if (order(initial,Priority::transfer) != std::vector<int>{3,4,0,1,2,5}) return 3;
    if (order(initial,Priority::balanced) != std::vector<int>{0,3,1,4,2,5}) return 4;
    auto grow = initial;
    grow.erase(grow.begin(),grow.begin()+2);
    if (order(grow,Priority::balanced) != std::vector<int>{3,4,2,5}) return 5;
    for (auto& c : grow) c.value = 0;
    auto zero = order(grow,Priority::balanced);
    if (zero.size()!=4 || zero[0]!=3 || zero[1]!=4) return 6;
    return 0;
}
