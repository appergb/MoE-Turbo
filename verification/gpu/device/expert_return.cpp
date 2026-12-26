#include "fixture.hpp"
#include "moe_turbo_returned.hpp"
#include "strata/poly/kernels.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace {
using namespace moe::check;
using moe_turbo::dispatch::ReturnPath;
namespace poly = strata::poly;

template<class T>
struct SharedBuffer {
    T* host = nullptr;
    T* device = nullptr;

    explicit SharedBuffer(size_t n) {
        check(cudaHostAlloc(reinterpret_cast<void**>(&host), n * sizeof(T), cudaHostAllocMapped));
        try {
            check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0));
        } catch (...) {
            cudaFreeHost(host);
            throw;
        }
    }
    ~SharedBuffer() { cudaFreeHost(host); }
    SharedBuffer(const SharedBuffer&) = delete;
    SharedBuffer& operator=(const SharedBuffer&) = delete;
};

struct Captured {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};

    template<class Record>
    Captured(const Stream& stream, Record record, int repetitions = 1) {
        check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < repetitions; ++i) record();
        check(cudaStreamEndCapture(stream.value, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
    }
    void launch(const Stream& stream) const { check(cudaGraphLaunch(exec, stream.value)); }
    ~Captured() {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    Captured(const Captured&) = delete;
    Captured& operator=(const Captured&) = delete;
};

struct Trial {
    int n;
    Stream stream;
    Device<uint32_t> seq{2};
    SharedBuffer<poly::ExpertBell> bell{1};
    SharedBuffer<float> result;
    Device<float> acc;
    std::mt19937 rng{10707};

    explicit Trial(int count) : n(count), result(n + 1), acc(n + 2) {
        std::memset(bell.host, 0, sizeof(poly::ExpertBell));
    }
    void add(ReturnPath path) {
        poly::launch_bell_return(path, bell.device, seq.ptr, result.device + 1, acc.ptr + 1, n, stream.value);
        check(cudaGetLastError());
    }
    void verify(ReturnPath path) {
        Captured exec(stream, [=, this] { add(path); });
        // Reuse the same graph with different mailbox generations and payloads.
        for (uint32_t ticket : {0u, 1u, 77u, 0xffffffffu, 1u}) {
            const uint32_t words[] = {ticket, ticket};
            seq.put(words, 2);
            const bool delayed = ticket == 77;
            bell.host->abort = 0;
            bell.host->ack = delayed ? ticket - 1 : ticket;

            const auto cpu = random_values(n, rng);
            auto expected = random_values(n + 2, rng);
            acc.put(expected.data(), expected.size());
            if (ticket) {
                for (int j = 0; j < n; ++j) expected[j + 1] += cpu[j];
            }
            auto publish = [&] {
                std::memcpy(result.host + 1, cpu.data(), n * sizeof(float));
                std::atomic_thread_fence(std::memory_order_release);
                bell.host->ack = ticket;
            };
            if (delayed) {
                std::fill_n(result.host + 1, n, -15.0f);
                std::jthread answer([&] {
                    std::this_thread::sleep_for(std::chrono::microseconds(250));
                    publish();
                });
                exec.launch(stream);
                stream.sync();
            } else {
                publish();
                exec.launch(stream);
                stream.sync();
            }
            const auto got = acc.get(expected.size());
            if (std::memcmp(expected.data(), got.data(), expected.size() * sizeof(float)))
                throw std::runtime_error("CPU return changed payload or wrote past its bounds");
        }
    }
    void benchmark() {
        constexpr int batch = 16;
        Captured baseline(stream, [this] { add(ReturnPath::original); }, batch);
        Captured fan(stream, [this] { add(ReturnPath::fan); }, batch);
        Captured staged(stream, [this] { add(ReturnPath::staged); }, batch);
        const Captured* choices[] = {&baseline, &fan, &staged};
        std::array<std::vector<double>, 3> results;
        cudaEvent_t start{}, stop{};
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        for (int i = 0; i < 48; ++i) {
            for (int j = 0; j < 3; ++j) {
                const int index = (i + j) % 3;
                check(cudaEventRecord(start, stream.value));
                choices[index]->launch(stream);
                check(cudaEventRecord(stop, stream.value));
                check(cudaEventSynchronize(stop));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, start, stop));
                if (i >= 17) results[index].push_back(ms * 1000 / batch);
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        for (auto& values : results) std::sort(values.begin(), values.end());
        std::printf("ack_ready elements=%d original_us=%.3f fan_us=%.3f staged_us=%.3f\n",
                    n, results[0][15], results[1][15], results[2][15]);
    }
};
}

int main() {
    try {
        for (int n : {7, 2048, 4095, 4096, 6144, 8192, 10240, 16384, 32768, 32769}) {
            Trial test(n);
            for (auto path : {ReturnPath::original, ReturnPath::profile, ReturnPath::fan, ReturnPath::staged})
                test.verify(path);
            if (n >= 4096 && n % 2048 == 0) test.benchmark();
        }
        std::puts("CPU expert return graphs matched across zero, wrap, delayed ACK and tails");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
