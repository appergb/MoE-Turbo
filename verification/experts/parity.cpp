#include "cpu_experts.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;

namespace {
std::vector<uint8_t> matrix(int rows, int cols, Type type, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(int(type));
    std::vector<uint8_t> bytes(rows * strata::quant::row_bytes(int(type), cols));
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < bytes.size(); off += info.bytes) {
        const uint16_t scale = 0x1800u + (rng() % 1024u);
        const size_t pos = type == Type::Q6_K ? 208 : 0;
        std::memcpy(bytes.data() + off + pos, &scale, 2);
        if (type == Type::Q4_K) std::memcpy(bytes.data() + off + 2, &scale, 2);
    }
    return bytes;
}

void compare(Workers& workers, Type gu, Type down, int rows, bool pending) {
    constexpr int embd = 2048, ffn = 512;
    std::mt19937 rng(229 + rows);
    struct Expert { std::vector<uint8_t> g, u, d; };
    std::vector<Expert> weights;
    for (int i = 0; i < 12; ++i)
        weights.push_back({matrix(ffn, embd, gu, rng), matrix(ffn, embd, gu, rng),
                           matrix(embd, ffn, down, rng)});
    std::vector<CpuExpert> jobs;
    std::vector<uint8_t> late;
    std::vector<float> x(rows * embd), a(x.size()), b(x.size());
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < 8; ++k) {
            const int id = (row + 5 * k) % 12;
            const auto& w = weights[id];
            jobs.push_back({w.g.data(), w.u.data(), w.d.data(), float(8-k)/36.f, row});
            late.push_back(pending && id % 3 == 0);
        }
    }
    std::atomic<int> waits{0};
    const std::function<void(int)> wait = [&](int) { ++waits; };
    auto run = [&](bool prefetch, float* out) {
        cpu_experts(workers, jobs.data(), int(jobs.size()), rows, int(gu), int(gu), int(down),
                    embd, ffn, x.data(), 10.f, false, out, nullptr, pending ? late.data() : nullptr,
                    &wait, 0.f, 0.f, false, prefetch);
    };
    run(false, a.data());
    run(true, b.data());
    if (pending && waits == 0) throw std::runtime_error("late path not exercised");
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
        throw std::runtime_error("expert result changed with prefetch");
    bool nonzero = false;
    for (float v : a) {
        if (!std::isfinite(v)) throw std::runtime_error("non-finite reference");
        nonzero |= v != 0.f;
    }
    if (!nonzero) throw std::runtime_error("invalid zero reference");
}
}

int main() {
    Workers workers(4);
    for (int rows : {1, 2, 6, 8})
        for (bool pending : {false, true}) {
            compare(workers, Type::Q4_K, Type::Q6_K, rows, pending);
            compare(workers, Type::Q8_0, Type::Q8_0, rows, pending);
        }
    std::puts("16 exact cold-expert comparisons passed");
}
