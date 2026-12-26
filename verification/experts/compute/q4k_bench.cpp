// q4k_bench.cpp - real-CPU microbenchmark for the MoE Turbo CPU cold-expert
// kernels (Q4_K/Q5_K gate+up, Q5_1/Q8_0 down) against the existing baseline kernels
// at engine-shaped task granularity (gate/up 32 rows, down 16 rows), single- or
// multi-threaded, on a cold DRAM-sized weight pool and a warm 2 MiB buffer.  Decode
// shapes sweep prefetch modes 0..5 (MOE_TURBO_Q4K_PREFETCH); multi-token Q4_K/Q5_K
// shapes run the default 2 vs the bounded cross-row rolling mode 5 by default, and
// --pf-all sweeps 0..5 for every shape.
//
// Build against the patched engine on x86 (see README.md).  Example:
//   q4k_bench --threads 15 --pool-mb 256 --min-ms 120
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"
#include "cpu_q4k_compute.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;
namespace mt = strata::poly::moe_turbo_q4k;

namespace {

using Clock = std::chrono::steady_clock;

struct TaskSpec {
    const char* name;
    int type;
    int n;
    int rows;
    int m;
    int chunk;
};

size_t wblock_bytes(int type) { return type == 12 ? 144u : type == 13 ? 176u : type == 7 ? 24u : 34u; }

void fill_pool(int type, uint8_t* pool, size_t bytes) {
    const size_t bb = wblock_bytes(type);
    const size_t nb = bytes / bb;
    std::memset(pool, 0x5a, bytes);
    const uint16_t s = 0x3a3a;  // finite positive fp16 scale (~0.568)
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = pool + i * bb;
        std::memcpy(b, &s, 2);
        if (type == 12 || type == 13 || type == 7) std::memcpy(b + 2, &s, 2);
    }
    // keep the last partial block zeroed if any
}

inline float mix(float acc, float v) noexcept { return acc + v; }

struct Runner {
    const TaskSpec spec;
    const uint8_t* pool;
    size_t pool_bytes;
    std::vector<std::vector<uint8_t>> acts;
    std::vector<const void*> act_ptrs;
    const P::CpuDotX4 x4;
    const Q::DotKernel* dot1;
    bool use_x4 = false;
    size_t row_bytes = 0;
    size_t act_row_bytes = 0;

    Runner(const TaskSpec& s, const uint8_t* p, size_t pb)
        : spec(s), pool(p), pool_bytes(pb), acts(static_cast<size_t>(s.m)), x4(P::cpu_dot_x4(s.type)),
          dot1(Q::dot_kernel(Q::Type(s.type), Q::default_arith())) {
        // cpu_experts() takes the four-row kernel only when its ISA equals the
        // one-row kernel's ISA (Rows::rows_of): on an AVX-VNNI host Q8_0's dot is
        // AvxVnni while its x4 is Avx2, so the baseline uses the one-row dot.
        const Q::DotX4Kernel* kx =
            Q::dot_x4_kernel(Q::Type(s.type), Q::default_arith(), dot1 ? dot1->isa : Q::Isa::Scalar);
        use_x4 = kx != nullptr && dot1 != nullptr && kx->isa == dot1->isa;
        const Q::TypeInfo* ti = Q::type_info(s.type);
        const int blck = (s.type == 12 || s.type == 13) ? 256 : 32;
        row_bytes = static_cast<size_t>(s.n / blck) * wblock_bytes(s.type);
        const Q::TypeInfo* ai = Q::type_info((int) ti->act);
        act_row_bytes = Q::row_bytes((int) ti->act, s.n);
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::vector<float> x(static_cast<size_t>(s.n));
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int k = 0; k < s.m; ++k) {
            acts[static_cast<size_t>(k)].resize(act_row_bytes);
            for (float& v : x) v = nd(rng);
            if (act && act->fn)
                act->fn(x.data(), acts[static_cast<size_t>(k)].data(), s.n);
            else
                std::fill(acts[static_cast<size_t>(k)].begin(), acts[static_cast<size_t>(k)].end(), uint8_t{0});
            (void)ai;
        }
        act_ptrs.resize(static_cast<size_t>(s.m));
        for (int k = 0; k < s.m; ++k) act_ptrs[static_cast<size_t>(k)] = acts[static_cast<size_t>(k)].data();
    }
    size_t task_bytes() const { return static_cast<size_t>(spec.rows) * row_bytes; }

    size_t run_base(float& sink, size_t cursor) const {
        const size_t rb = row_bytes;
        const uint8_t* base = pool + ((cursor % (pool_bytes - task_bytes() + 1)) / rb) * rb;
        float out[16 * 16] = {};
        if ((spec.type == 12 || spec.type == 13) && spec.m > 1) {
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
            for (int r = 0; r < spec.rows; ++r) {
                P::cpu_iq8_dot_rows(spec.type, spec.n, spec.m, out, base + static_cast<size_t>(r) * rb, act_ptrs.data());
                sink = mix(sink, out[0]);
            }
#else
            (void)out;
#endif
            return static_cast<size_t>(spec.rows) * rb;
        }
        if (spec.m == 1) {
            for (int r = 0; r < spec.rows;) {
                const int nr = (spec.chunk == 4 && r + 4 <= spec.rows) ? 4 : 1;
                const uint8_t* w = base + static_cast<size_t>(r) * rb;
                if (nr == 4 && use_x4 && x4.four) {
                    float o[4];
                    x4.four(spec.n, o, w, rb, act_ptrs[0]);
                    sink = mix(sink, o[0]);
                } else if (dot1) {
                    for (int q = 0; q < nr; ++q) {
                        float o = 0.f;
                        dot1->fn(spec.n, &o, w + static_cast<size_t>(q) * rb, act_ptrs[0]);
                        sink = mix(sink, o);
                    }
                }
                r += nr;
            }
        } else {
            // Types 7/8 multi-token baseline: per token, rows in chunks (x4 when the
            // format has one, else the one-row dot).
            for (int r = 0; r < spec.rows; r += spec.chunk) {
                const int nr = std::min(spec.chunk, spec.rows - r);
                const uint8_t* w = base + static_cast<size_t>(r) * rb;
                for (int k = 0; k < spec.m; ++k) {
                    if (nr == 4 && use_x4 && x4.four) {
                        float o[4];
                        x4.four(spec.n, o, w, rb, act_ptrs[static_cast<size_t>(k)]);
                        sink = mix(sink, o[0]);
                    } else if (dot1) {
                        for (int q = 0; q < nr; ++q) {
                            float o = 0.f;
                            dot1->fn(spec.n, &o, w + static_cast<size_t>(q) * rb, act_ptrs[static_cast<size_t>(k)]);
                            sink = mix(sink, o);
                        }
                    }
                }
            }
        }
        return static_cast<size_t>(spec.rows) * rb;
    }

    size_t run_new(float& sink, size_t cursor, bool vnni) const {
        const size_t rb = row_bytes;
        const uint8_t* base = pool + ((cursor % (pool_bytes - task_bytes() + 1)) / rb) * rb;
        float out[4 * 16] = {};
        for (int r = 0; r < spec.rows; r += spec.chunk) {
            const int nr = std::min(spec.chunk, spec.rows - r);
            const uint8_t* w = base + static_cast<size_t>(r) * rb;
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
            if (vnni)
                mt::q4k_products_avxvnni(spec.type, spec.n, nr, spec.m, out, 16, w, rb, act_ptrs.data());
            else
#endif
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                mt::q4k_products_avx2(spec.type, spec.n, nr, spec.m, out, 16, w, rb, act_ptrs.data());
#else
            (void)vnni;
#endif
            sink = mix(sink, out[0]);
        }
        return static_cast<size_t>(spec.rows) * rb;
    }
};

struct Stats {
    double ns = 0.;
    double bytes = 0.;
    double macs = 0.;
};

Stats measure(const std::function<size_t(float&, size_t)>& run, const TaskSpec& spec, size_t pool_bytes, int threads,
              double min_ms) {
    const int rounds = 3;
    std::vector<double> times;
    const size_t rb = static_cast<size_t>(spec.n / ((spec.type == 12 || spec.type == 13) ? 256 : 32)) * wblock_bytes(spec.type);
    const size_t task_bytes = static_cast<size_t>(spec.rows) * rb;
    for (int round = 0; round < rounds; ++round) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false}, stop{false};
        std::atomic<long long> iters{0};
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            th.emplace_back([&, t]() {
                const size_t span = std::max<size_t>(1, pool_bytes - task_bytes + 1);
                size_t cursor = (static_cast<size_t>(t) * (pool_bytes / static_cast<size_t>(threads))) % span;
                float sink = 0.f;
                for (int w = 0; w < 2; ++w) {
                    run(sink, cursor);
                    cursor = (cursor + task_bytes) % span;
                }
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) {}
                long long local = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    run(sink, cursor);
                    cursor = (cursor + task_bytes) % span;
                    ++local;
                }
                iters.fetch_add(local, std::memory_order_relaxed);
                volatile float v = sink;
                (void)v;
            });
        }
        while (ready.load() < threads) std::this_thread::yield();
        const auto t0 = Clock::now();
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(min_ms));
        stop.store(true, std::memory_order_release);
        for (auto& x : th) x.join();
        const auto t1 = Clock::now();
        const double elapsed = std::chrono::duration<double, std::nano>(t1 - t0).count();
        const double total_iters = std::max<long long>(1, iters.load());
        times.push_back(elapsed / total_iters);
    }
    std::sort(times.begin(), times.end());
    Stats s;
    s.ns = times[times.size() / 2];
    s.bytes = double(task_bytes);
    s.macs = double(spec.rows) * double(spec.n) * double(spec.m);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 4;
    size_t pool_mb = 256;
    double min_ms = 150.;
    bool quick = false;
    bool pf_all = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--pool-mb" && i + 1 < argc) pool_mb = static_cast<size_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--min-ms" && i + 1 < argc) min_ms = std::atof(argv[++i]);
        else if (a == "--quick") { pool_mb = 64; min_ms = 80.; quick = true; }
        else if (a == "--pf-all") pf_all = true;
        else if (a == "--help") {
            std::printf("usage: q4k_bench [--threads N] [--pool-mb M] [--min-ms ms] [--quick] [--pf-all]\n");
            return 0;
        }
    }
    if (!Q::isa_ok(Q::Isa::Avx2)) {
        std::printf("q4k_bench: host has no AVX2\n");
        return 77;
    }
    const size_t pool_bytes = std::max<size_t>(pool_mb, 8) << 20;
    std::vector<uint8_t> pool(pool_bytes);
    const bool have_vnni =
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
        Q::isa_ok(Q::Isa::AvxVnni);
#else
        false;
#endif
    std::printf("q4k_bench: threads=%d pool=%zuMiB isa=%s vnni=%d min_ms=%.0f%s%s\n", threads, pool_mb,
                Q::isa_name(Q::best_isa()), have_vnni ? 1 : 0, min_ms, quick ? " quick" : "", pf_all ? " pf-all" : "");

    const TaskSpec specs[] = {
        {"decode_gate_q4k", 12, 2048, 32, 1, 4},
        {"decode_gate_q5k", 13, 2048, 32, 1, 4},
        {"decode_down_q4k", 12, 512, 16, 1, 4},
        {"decode_down_q5k", 13, 512, 16, 1, 4},
        {"decode_down_q51", 7, 512, 16, 1, 4},
        {"decode_down_q80", 8, 512, 16, 1, 4},
        {"prefill_gate_q4k_m8", 12, 2048, 32, 8, 4},
        {"prefill_gate_q4k_m16", 12, 2048, 32, 16, 4},
        {"prefill_gate_q5k_m8", 13, 2048, 32, 8, 4},
        {"prefill_down_q4k_m8", 12, 512, 16, 8, 4},
        {"prefill_down_q51_m8", 7, 512, 16, 8, 4},
        {"prefill_down_q51_m16", 7, 512, 16, 16, 4},
        {"prefill_down_q80_m8", 8, 512, 16, 8, 4},
        {"prefill_down_q80_m16", 8, 512, 16, 16, 4},
    };
    const size_t warm_bytes = 2u << 20;
    int filled_type = -1;
    for (const TaskSpec& spec : specs) {
        if (spec.type != filled_type) {
            fill_pool(spec.type, pool.data(), pool_bytes);
            filled_type = spec.type;
        }
        for (int hot = 0; hot < 2; ++hot) {
            const size_t pb = hot ? warm_bytes : pool_bytes;
            const size_t rb = static_cast<size_t>(spec.n / ((spec.type == 12 || spec.type == 13) ? 256 : 32)) *
                              wblock_bytes(spec.type);
            if (hot && static_cast<size_t>(spec.rows) * rb > pb) continue;
            Runner runner(spec, pool.data(), pb);
            auto base_fn = [&](float& sink, size_t cur) { return runner.run_base(sink, cur); };
            Stats base = measure(base_fn, spec, pb, threads, min_ms);
            auto report = [&](const char* name, const Stats& s, bool with_macs) {
                const double gbs = s.bytes / s.ns;
                const double base_gbs = base.bytes / base.ns;
                std::printf("%-22s %-4s %-14s %9.1f ns/task  %7.2f GB/s  x%5.2f", spec.name, hot ? "warm" : "cold",
                            name, s.ns, gbs, gbs / base_gbs);
                if (with_macs) std::printf("  %7.1f GMAC/s", s.macs / s.ns);
                std::printf("\n");
            };
            report("baseline", base, spec.m > 1);
            const char* knames[2] = {"new_avx2", "new_vnni"};
            for (int kind = 0; kind < 2; ++kind) {
                if (kind == 1 && !have_vnni) continue;
                // Prefetch sweep: decode and --pf-all cover 0..5; Q4_K/Q5_K
                // multi-token shapes default to the A/B pair {2, 5}; other
                // multi-token formats do not read MOE_TURBO_Q4K_PREFETCH.
                int pfs[6];
                int npf = 0;
                if (spec.m == 1 || pf_all) {
                    for (int pf = 0; pf <= 5; ++pf) pfs[npf++] = pf;
                } else if (spec.type == 12 || spec.type == 13) {
                    pfs[npf++] = 2;
                    pfs[npf++] = 5;
                } else {
                    pfs[npf++] = 2;
                }
                for (int pi = 0; pi < npf; ++pi) {
                    mt::override_prefetch(pfs[pi]);
                    auto fn = [&](float& sink, size_t cur) { return runner.run_new(sink, cur, kind == 1); };
                    Stats s = measure(fn, spec, pb, threads, min_ms);
                    char nm[48];
                    if (npf > 1)
                        std::snprintf(nm, sizeof nm, "%s/pf%d", knames[kind], pfs[pi]);
                    else
                        std::snprintf(nm, sizeof nm, "%s", knames[kind]);
                    report(nm, s, spec.m > 1);
                }
                mt::override_prefetch(-1);
            }
            std::fflush(stdout);
        }
    }
    mt::override_mode(-1);
    mt::override_prefetch(-1);
    return 0;
}
