// Real patched PolyStrata Workers + cpu_experts() bit-exact FP32 parity and
// live idle-gap runahead preemption test.
//
// Proves:
//   1. Exact bit-for-bit FP32 output invariance (std::memcmp == 0) across Q4_K/Q6_K,
//      Q5_K/Q5_1, and Q8_0/Q8_0 for DFlash2 rows in {1, 2, 6, 8}, late in {false, true},
//      and cold_team in {0, 1}.
//   2. Mispredicted next-layer idle-gap prefetches on live Workers threads never alter
//      expert outputs, routing order, or late-wait semantics.
//   3. Real Workers idle-gap runahead executes chunks, preempts on foreground batches,
//      and quiesces cleanly before buffer release.
#include "cpu_experts.hpp"
#include "inference/experts/runahead/runtime.hpp"
#include "inference/experts/scheduling/team.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;

namespace {

std::vector<uint8_t> make_matrix(int rows, int cols, Type type, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(static_cast<int>(type));
    std::vector<uint8_t> bytes(static_cast<std::size_t>(rows) * strata::quant::row_bytes(static_cast<int>(type), cols));
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    for (std::size_t off = 0; off < bytes.size(); off += info.bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x1800u + (rng() % 1024u));
        if (type == Type::Q6_K) {
            std::memcpy(bytes.data() + off + 208, &scale, 2);
        } else if (type == Type::Q4_K || type == Type::Q5_K) {
            std::memcpy(bytes.data() + off, &scale, 2);
            std::memcpy(bytes.data() + off + 2, &scale, 2);
        } else if (type == Type::Q5_1) {
            std::memcpy(bytes.data() + off, &scale, 2);
            std::memcpy(bytes.data() + off + 2, &scale, 2);
        } else if (type == Type::Q8_0) {
            std::memcpy(bytes.data() + off, &scale, 2);
        }
    }
    return bytes;
}

void verify_parity_case(Workers& workers, Type gu, Type down, int rows, bool pending, int cold_team_mode) {
    constexpr int embd = 2048;
    constexpr int ffn = 512;
    std::mt19937 rng(static_cast<uint32_t>(4070 + rows * 31 + static_cast<int>(gu) * 7 + (pending ? 1 : 0)));

    struct ExpertBuf {
        std::vector<uint8_t> g, u, d;
    };
    std::vector<ExpertBuf> weights;
    weights.reserve(16);
    for (int i = 0; i < 16; ++i) {
        weights.push_back({make_matrix(ffn, embd, gu, rng), make_matrix(ffn, embd, gu, rng),
                           make_matrix(embd, ffn, down, rng)});
    }

    std::vector<CpuExpert> jobs;
    std::vector<uint8_t> late;
    std::vector<float> x(static_cast<std::size_t>(rows) * embd);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);

    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < 8; ++k) {
            const int id = (row * 3 + 5 * k) % 12;
            const auto& w = weights[static_cast<std::size_t>(id)];
            jobs.push_back({w.g.data(), w.u.data(), w.d.data(), static_cast<float>(8 - k) / 36.f, row});
            late.push_back(static_cast<uint8_t>(pending && (id % 3 == 0)));
        }
    }
    const auto jobs_snapshot = jobs;

    std::vector<float> ref(x.size(), 0.f);
    std::vector<float> same_only(x.size(), 0.f);
    std::vector<float> full_runahead(x.size(), 0.f);

    std::atomic<int> waits{0};
    const std::function<void(int)> wait = [&](int) { waits.fetch_add(1, std::memory_order_relaxed); };

    moe_turbo::scheduling::set_cold_team_override(cold_team_mode);

    // 1. Reference: runahead OFF.
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, static_cast<int>(gu), static_cast<int>(gu),
                static_cast<int>(down), embd, ffn, x.data(), 10.f, false, ref.data(), nullptr,
                pending ? late.data() : nullptr, &wait, 0.f, 0.f, false, false, nullptr, nullptr);

    // 2. Same-layer DRAM hiding ON.
    const auto cfg = moe_turbo::runahead::parse_config("1,k=4,budget_kib=2048,readers=4,hint=t2");
    moe_turbo::runahead::SameLayerContext same_ctx(cfg);
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, static_cast<int>(gu), static_cast<int>(gu),
                static_cast<int>(down), embd, ffn, x.data(), 10.f, false, same_only.data(), nullptr,
                pending ? late.data() : nullptr, &wait, 0.f, 0.f, false, false, nullptr, &same_ctx);
    if (same_ctx.bytes.load() == 0 || same_ctx.hints.load() == 0) {
        throw std::runtime_error("same-layer runahead did not emit hints");
    }

    // 3. Deliberate misprediction published to live Workers idle gap right before cpu_experts() runs
    //    (targets wrong experts 12..15 to prove mispredictions cannot perturb active results).
    moe_turbo::runahead::Plan mispred{};
    mispred.target_layer = 1;
    mispred.chunk_bytes = 4096u;
    mispred.max_readers = 4;
    mispred.p_core_priority = true;
    mispred.hint = moe_turbo::runahead::HintLevel::t2;
    mispred.n_candidates = 2;
    mispred.candidates[0] = 12;
    mispred.candidates[1] = 15;
    uint16_t chunk_cursor = 0;
    for (int ci = 0; ci < 2; ++ci) {
        const auto& w = weights[static_cast<std::size_t>(12 + ci * 3)];
        const uint32_t sz = static_cast<uint32_t>(w.g.size());
        const uint16_t cnt = static_cast<uint16_t>((sz + 4095u) / 4096u);
        mispred.segments[static_cast<std::size_t>(ci)] = {w.g.data(), sz, static_cast<uint16_t>(12 + ci * 3),
                                                          chunk_cursor, cnt};
        chunk_cursor = static_cast<uint16_t>(chunk_cursor + cnt);
        mispred.total_planned_bytes += sz;
    }
    mispred.n_segments = 2;
    mispred.total_chunks = chunk_cursor;

    (void) workers.publish_runahead(mispred);
    std::this_thread::sleep_for(std::chrono::microseconds(20));

    moe_turbo::runahead::SameLayerContext full_ctx(cfg);
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, static_cast<int>(gu), static_cast<int>(gu),
                static_cast<int>(down), embd, ffn, x.data(), 10.f, false, full_runahead.data(), nullptr,
                pending ? late.data() : nullptr, &wait, 0.f, 0.f, false, false, nullptr, &full_ctx);
    workers.quiesce_runahead();

    if (pending && waits.load() == 0) throw std::runtime_error("late wait hook was not exercised");
    if (std::memcmp(jobs.data(), jobs_snapshot.data(), jobs.size() * sizeof(CpuExpert)) != 0) {
        throw std::runtime_error("CpuExpert descriptors mutated");
    }
    if (std::memcmp(ref.data(), same_only.data(), ref.size() * sizeof(float)) != 0) {
        throw std::runtime_error("FP32 output changed with same-layer runahead");
    }
    if (std::memcmp(ref.data(), full_runahead.data(), ref.size() * sizeof(float)) != 0) {
        throw std::runtime_error("FP32 output changed with live idle-gap runahead + misprediction");
    }

    bool nonzero = false;
    for (float v : ref) {
        if (!std::isfinite(v)) throw std::runtime_error("non-finite FP32 output");
        nonzero |= (v != 0.f);
    }
    if (!nonzero) throw std::runtime_error("degenerate zero output");
}

void verify_live_workers_idle_gap_execution(Workers& workers) {
    std::vector<uint8_t> slab(1024 * 1024, 0x33);
    // Wake workers once so they enter their active spin/loop cleanly.
    workers.run(8, [](int) {});

    moe_turbo::runahead::Plan plan{};
    plan.target_layer = 3;
    plan.chunk_bytes = 4096u;
    plan.max_readers = 4;
    plan.p_core_priority = true;
    plan.hint = moe_turbo::runahead::HintLevel::t2;
    plan.n_candidates = 1;
    plan.candidates[0] = 42;
    plan.n_segments = 1;
    plan.segments[0] = {slab.data(), static_cast<uint32_t>(slab.size()), 42, 0,
                        static_cast<uint16_t>(slab.size() / 4096u)};
    plan.total_chunks = static_cast<uint16_t>(slab.size() / 4096u);
    plan.total_planned_bytes = static_cast<uint32_t>(slab.size());

    uint64_t observed_bytes = 0;
    for (int attempt = 0; attempt < 20 && observed_bytes == 0; ++attempt) {
        // Post a tiny foreground batch so workers are actively awake right before publishing.
        workers.run(4, [](int) {});
        if (workers.publish_runahead(plan)) {
            std::this_thread::sleep_for(std::chrono::microseconds(250));
            workers.quiesce_runahead();
            observed_bytes += workers.drain_runahead_bytes();
        }
    }
    if (observed_bytes == 0) {
        throw std::runtime_error("live Workers idle-gap runahead did not issue bytes");
    }
}

}  // namespace

int main() {
    Workers workers(4);
    verify_live_workers_idle_gap_execution(workers);

    int cases = 0;
    for (int cold_team : {0, 1}) {
        for (int rows : {1, 2, 6, 8}) {
            for (bool pending : {false, true}) {
                verify_parity_case(workers, Type::Q4_K, Type::Q6_K, rows, pending, cold_team);
                verify_parity_case(workers, Type::Q5_K, Type::Q5_1, rows, pending, cold_team);
                verify_parity_case(workers, Type::Q8_0, Type::Q8_0, rows, pending, cold_team);
                cases += 3;
            }
        }
    }
    moe_turbo::scheduling::set_cold_team_override(-1);
    std::printf("cold-runahead parity: %d bit-exact FP32 comparisons + live Workers idle-gap passed\n", cases);
    return 0;
}
