// parity.cpp - Windows-runnable bitwise consistency and activation validation for
// the exact-m2 row-range batch dispatch.  Builds against the staged engine's
// cpu_experts() and quant kernels (like scheduling/team_parity.cpp).  All
// weight buffers are allocated by their actual GGML format: Q4_K/Q5_K gate/up
// (144/176 B blocks) and Q6_K down (210 B blocks); the Q4_K-layer case uses a
// Q6_K down buffer as in the real UD-Q4_K_XL model.
#include "cpu_experts.hpp"
#include "inference/experts/compute/pairs/policy.hpp"
#include "strata/quant/types.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
using Type = strata::quant::Type;
namespace mp = moe_turbo::pairs;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::vector<uint8_t> make_matrix(int rows, int cols, Type type, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(int(type));
    const size_t rb = strata::quant::row_bytes(int(type), cols);
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * rb);
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < bytes.size(); off += info.bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x1800u + (rng() % 1024u));
        const size_t pos = type == Type::Q6_K ? 208 : 0;
        std::memcpy(bytes.data() + off + pos, &scale, 2);
        if (type == Type::Q4_K || type == Type::Q5_K || type == Type::Q5_1)
            std::memcpy(bytes.data() + off + 2, &scale, 2);
    }
    return bytes;
}

struct ExpertBuf {
    std::vector<uint8_t> g, u, d;
};

struct RunResult {
    std::vector<float> out;
    uint32_t posts = 0;
};

RunResult run_batch(Workers& workers, const std::vector<CpuExpert>& jobs, int rows, Type gtype, Type utype,
                    Type dtype, const std::vector<float>& x, const std::function<void(int)>* wait = nullptr,
                    const uint8_t* late = nullptr) {
    const uint32_t p0 = workers.posted();
    RunResult r;
    r.out.assign(static_cast<size_t>(rows) * 2048, -9.5f);
    cpu_experts(workers, jobs.data(), static_cast<int>(jobs.size()), rows, int(gtype), int(utype), int(dtype),
                2048, 512, x.data(), 10.f, false, r.out.data(), nullptr, late, wait);
    r.posts = workers.posted() - p0;
    for (float v : r.out) check(std::isfinite(v), "non-finite output");
    bool any = false;
    for (float v : r.out) any |= (v != 0.f);
    check(any, "all-zero output");
    return r;
}

void check_bitwise(const RunResult& a, const RunResult& b, const char* label) {
    if (std::memcmp(a.out.data(), b.out.data(), a.out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: bitwise mismatch: %s\n", label);
        std::exit(1);
    }
    if (a.posts != b.posts) {
        std::fprintf(stderr, "FAIL: posted mismatch: %s (%u vs %u)\n", label, a.posts, b.posts);
        std::exit(1);
    }
}

void run_case(Workers& workers, Type gtype, Type dtype, int rows, int n_pool, uint32_t seed, int* cases) {
    std::mt19937 rng(seed);
    std::vector<ExpertBuf> pool;
    pool.reserve(static_cast<size_t>(n_pool));
    for (int i = 0; i < n_pool; ++i) {
        pool.push_back({make_matrix(512, 2048, gtype, rng), make_matrix(512, 2048, gtype, rng),
                        make_matrix(2048, 512, dtype, rng)});
    }
    // Token-major job order expected by cpu_experts(): row 0 jobs, row 1 jobs, ...
    std::vector<CpuExpert> jobs;
    std::vector<uint8_t> late;
    std::vector<float> x(static_cast<size_t>(rows) * 2048);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float& v : x) v = dist(rng);
    for (int row = 0; row < rows; ++row) {
        // For rows == 3 use all experts on rows 0/1 and only the first two on row 2,
        // yielding m=3 fallback groups and exact-m2 pair groups in one call.
        const int count = (rows == 3 && row == 2) ? 2 : n_pool;
        for (int k = 0; k < count; ++k) {
            const auto& e = pool[static_cast<size_t>(k)];
            jobs.push_back({e.g.data(), e.u.data(), e.d.data(), 0.5f + 0.125f * k, row, 1.f, 1.f});
            late.push_back(0);
        }
    }

    mp::Config off;
    off.mode = mp::Mode::Off;
    mp::set_override(off);
    const RunResult base = run_batch(workers, jobs, rows, gtype, gtype, dtype, x);

    mp::Config on;
    on.mode = mp::Mode::On;
    mp::set_override(on);
    mp::reset_telemetry();
    char label[128];
    std::snprintf(label, sizeof(label), "on g=%d d=%d rows=%d pool=%d", int(gtype), int(dtype), rows, n_pool);
    const RunResult got = run_batch(workers, jobs, rows, gtype, gtype, dtype, x);
    check_bitwise(base, got, label);
    const mp::Counters c = mp::snapshot();
    const bool has_m2 = rows == 2 || rows == 3;
    const bool down14 = dtype == Type::Q6_K;
    if (has_m2) {
        check(c.gu_calls > 0, "m2 GU pair activation counters");
        check(down14 ? c.down_calls > 0 : c.down_calls == 0, "m2 Q6_K down pair activation");
    } else {
        check(c.gu_calls == 0 && c.down_calls == 0, "m1/m4 fallback must not activate pairs");
    }

    // Observe leaves output/posted unchanged and records would-be activations.
    mp::Config obs;
    obs.mode = mp::Mode::Observe;
    mp::set_override(obs);
    mp::reset_telemetry();
    std::snprintf(label, sizeof(label), "observe g=%d d=%d rows=%d", int(gtype), int(dtype), rows);
    check_bitwise(base, run_batch(workers, jobs, rows, gtype, gtype, dtype, x), label);
    const mp::Counters oc = mp::snapshot();
    if (has_m2) {
        check(oc.would_gu_calls > 0, "observe would GU counters");
        check(down14 ? oc.would_down_calls > 0 : oc.would_down_calls == 0, "observe would down counters");
    }

    // Phase isolation variants.
    mp::Config v = on;
    v.gu = false;
    mp::set_override(v);
    std::snprintf(label, sizeof(label), "gu off g=%d d=%d rows=%d", int(gtype), int(dtype), rows);
    check_bitwise(base, run_batch(workers, jobs, rows, gtype, gtype, dtype, x), label);
    v = on;
    v.down = false;
    mp::set_override(v);
    std::snprintf(label, sizeof(label), "down off g=%d d=%d rows=%d", int(gtype), int(dtype), rows);
    check_bitwise(base, run_batch(workers, jobs, rows, gtype, gtype, dtype, x), label);

    // Late callback path must stay bit-exact even though pairs runs only on m2 raw rows.
    if (rows == 2) {
        std::fill(late.begin(), late.end(), 0);
        late[1] = 1;
        late[late.size() - 2] = 1;
        std::atomic<int> waits{0};
        const std::function<void(int)> wait = [&](int) { waits.fetch_add(1, std::memory_order_relaxed); };
        mp::set_override(off);
        const RunResult lb = run_batch(workers, jobs, rows, gtype, gtype, dtype, x, &wait, late.data());
        const int wb = waits.exchange(0);
        mp::set_override(on);
        const RunResult lo = run_batch(workers, jobs, rows, gtype, gtype, dtype, x, &wait, late.data());
        const int wo = waits.exchange(0);
        check_bitwise(lb, lo, "late m2 parity");
        check(wb == wo && wb > 0, "late wait count");
    }

    mp::set_override(off);
    ++*cases;
}

}  // namespace

int main() {
    struct Guard {
        ~Guard() { mp::reset_override(); }
    } guard;
    Workers workers(4);
    int cases = 0;
    // Real mixed UD-Q4_K_XL: Q4_K gate/up with Q6_K down.
    run_case(workers, Type::Q4_K, Type::Q6_K, 2, 4, 0x50415231u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 1, 4, 0x50415232u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 3, 4, 0x50415233u, &cases);
    run_case(workers, Type::Q4_K, Type::Q6_K, 4, 3, 0x50415234u, &cases);
    // Q5_K gate/up with Q6_K down and with Q5_K down (down pair path falls back on non-14).
    run_case(workers, Type::Q5_K, Type::Q6_K, 2, 4, 0x50415245u, &cases);
    run_case(workers, Type::Q5_K, Type::Q5_K, 2, 3, 0x50415255u, &cases);
    run_case(workers, Type::Q4_K, Type::Q4_K, 2, 3, 0x50415244u, &cases);
    std::printf("cold_pairs_parity: PASS (%d bitwise cases)\n", cases);
    return 0;
}
