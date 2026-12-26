#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace {
struct Features {
    bool avx2 = false;
    bool vnni = false;
    bool avx512 = false;
    bool avx512vnni = false;
};

Features features() {
    Features cpu;
#if defined(_MSC_VER) && defined(_M_X64)
    int r[4] = {};
    __cpuid(r, 0);
    if (r[0] < 7) return cpu;
    __cpuid(r, 1);
    if ((r[2] & (3 << 27)) != (3 << 27)) return cpu;
    const auto state = _xgetbv(0);
    if ((state & 6) != 6) return cpu;
    __cpuidex(r, 7, 0);
    cpu.avx2 = (r[1] & (1 << 5)) != 0;
    cpu.avx512 = (state & 0xe6) == 0xe6 && (r[1] & (1 << 16));
    cpu.avx512vnni = cpu.avx512 && (r[2] & (1 << 11));
    if (r[0] >= 1) {
        __cpuidex(r, 7, 1);
        cpu.vnni = cpu.avx2 && (r[0] & (1 << 4));
    }
#endif
    return cpu;
}

struct alignas(64) Partial {
    uint64_t sum = 0;
};

uint64_t scan(const uint64_t* first, const uint64_t* last) {
    uint64_t lane[8] = {};
    for (; first < last; first += 8)
        for (int i = 0; i < 8; ++i) lane[i] += first[i];
    uint64_t value = 0;
    for (const auto x : lane) value += x;
    return value;
}

double bandwidth(int nthreads, const std::vector<uint64_t>& memory) {
    std::barrier phase(nthreads + 1);
    std::vector<Partial> checks(nthreads);
    std::vector<std::thread> workers;
    std::array<double, 7> times{};
    for (int i = 0; i < nthreads; ++i) {
        workers.emplace_back([&, i] {
            const auto begin = memory.data() + (memory.size() / 8 * i / nthreads) * 8;
            const auto end = memory.data() + (memory.size() / 8 * (i + 1) / nthreads) * 8;
            for (size_t r = 0; r < times.size(); ++r) {
                phase.arrive_and_wait();
                checks[i].sum = scan(begin, end);
                phase.arrive_and_wait();
            }
        });
    }
    for (auto& t : times) {
        const auto start = std::chrono::steady_clock::now();
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        uint64_t sum = 0;
        for (const auto& x : checks) sum += x.sum;
        if (sum != memory.size() * (memory.size() - 1) / 2) std::abort();
    }
    for (auto& worker : workers) worker.join();
    std::sort(times.begin(), times.end());
    return memory.size() * sizeof(uint64_t) / times[times.size() / 2] / 1.0e9;
}
}  // namespace

int main() {
    const auto cpu = features();
    std::vector<uint64_t> memory(384u * 1024u * 1024u / sizeof(uint64_t));
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = i;
    std::printf("{\"avx2\":%d,\"vnni\":%d,\"avx512\":%d,\"avx512vnni\":%d,\"read_gb_s\":{",
                cpu.avx2, cpu.vnni, cpu.avx512, cpu.avx512vnni);
    const int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 64);
    int prev = 0;
    for (int n : {1, 4, 8, 12, 16, 20, 24, 32, 48, 64}) {
        const int workers = std::min(threads, n);
        std::printf("%s\"%d\":%.3f", prev ? "," : "", workers, bandwidth(workers, memory));
        prev = workers;
        if (workers == threads) break;
    }
    std::puts("}}");
}
