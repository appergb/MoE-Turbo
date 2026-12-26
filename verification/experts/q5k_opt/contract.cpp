// Host contract tests for the Q5_K Opt-min slice policy/runtime, compiled both
// without CPU-IQ8 macros (unsupported-ISA fallback) and with stub ISA/kernels
// (dispatch routing, Observe shadow counters, fallback paths, thread safety).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(STRATA_POLY_HAVE_CPU_IQ8)
namespace strata::poly::moe_turbo_q4k {
bool use_vnni() noexcept;
bool use_avx2() noexcept;
}  // namespace strata::poly::moe_turbo_q4k
#endif

#include "inference/experts/compute/q5k_opt/runtime.hpp"

#if defined(STRATA_POLY_HAVE_CPU_IQ8)
namespace strata::poly::moe_turbo_q4k {
namespace {
std::atomic<int> g_stub_isa{1};   // 1 VNNI, 2 AVX2, 0 none
std::atomic<int> g_stub_calls_vnni{0}, g_stub_calls_avx2{0};
}  // namespace
bool use_vnni() noexcept { return g_stub_isa.load(std::memory_order_relaxed) == 1; }
bool use_avx2() noexcept {
    const int m = g_stub_isa.load(std::memory_order_relaxed);
    return m == 1 || m == 2;
}
void q5k_opt_products_avxvnni(int n, int nr, int m, float* out, int out_stride, const std::uint8_t*,
                              std::size_t, const void* const*) noexcept {
    g_stub_calls_vnni.fetch_add(1, std::memory_order_relaxed);
    for (int r = 0; r < nr; ++r)
        for (int t = 0; t < m; ++t) out[static_cast<std::size_t>(r) * out_stride + t] = 1000.f + n + t;
}
void q5k_opt_products_avx2(int n, int nr, int m, float* out, int out_stride, const std::uint8_t*,
                           std::size_t, const void* const*) noexcept {
    g_stub_calls_avx2.fetch_add(1, std::memory_order_relaxed);
    for (int r = 0; r < nr; ++r)
        for (int t = 0; t < m; ++t) out[static_cast<std::size_t>(r) * out_stride + t] = 2000.f + n + t;
}
}  // namespace strata::poly::moe_turbo_q4k
#endif

namespace q = moe_turbo::q5k_opt;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int env_probe() {
    const q::Config c = q::active_config();
    const q::LayerPlan p = q::make_layer_plan(true);
    std::printf("env_probe mode=%d valid=%d on=%d observing=%d count=%d probe=%d trace=%d\n",
                static_cast<int>(c.mode), p.valid ? 1 : 0, p.on() ? 1 : 0, p.observing() ? 1 : 0,
                p.count ? 1 : 0, q::probe_enabled() ? 1 : 0, q::trace_enabled() ? 1 : 0);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--env-probe") == 0) return env_probe();

    // Strict parser (fail-closed) and whitespace/case handling.
    {
        bool ok = false;
        CHECK(q::parse_config(nullptr, &ok).mode == q::Mode::Off && ok);
        CHECK(q::parse_config("", &ok).mode == q::Mode::Off && ok);
        for (const char* s : {"0", "off", "OFF", " false ", "No", "\t0 "}) {
            ok = true;
            CHECK(q::parse_config(s, &ok).mode == q::Mode::Off && ok);
        }
        for (const char* s : {"1", "on", "ON", " q5kopt ", "true", "YES"}) {
            ok = true;
            CHECK(q::parse_config(s, &ok).mode == q::Mode::On && ok);
        }
        for (const char* s : {"observe", "OBS", " shadow ", "Observe"}) {
            ok = true;
            CHECK(q::parse_config(s, &ok).mode == q::Mode::Observe && ok);
        }
        for (const char* s : {" ", "\t", "on off", "on,off", "on=1", "0x1", "2", "enable", "observ"}) {
            ok = true;
            const q::Config c = q::parse_config(s, &ok);
            CHECK(!ok && c.mode == q::Mode::Off);
        }
    }

    q::reset_telemetry();
    q::reset_override();
    CHECK(q::make_layer_plan(false).valid == false);
    {
        q::set_override(q::Config{q::Mode::Off});
        CHECK(!q::probe_enabled());
        CHECK(!q::make_layer_plan(true).valid);
        q::set_override(q::Config{q::Mode::On});
        CHECK(q::probe_enabled());
        const q::LayerPlan p = q::make_layer_plan(true);
        CHECK(p.valid && p.on() && !p.observing());
        CHECK(q::make_layer_plan(false).valid == false);
        CHECK(!q::kernel_isa_available(q::LayerPlan{}));
        q::set_override(q::Config{q::Mode::Observe});
        const q::LayerPlan po = q::make_layer_plan(true);
        CHECK(po.valid && po.observing() && !po.on() && po.count);
    }
    q::reset_override();

    // Shape validation is strict and independent of alignment/type.
    {
        std::vector<float> out(128, -7.f);
        std::vector<std::uint8_t> w(4096, 0);
        const void* acts[16] = {};
        const std::size_t rb2048 = 8u * 176u, rb512 = 2u * 176u;
        CHECK(q::shape_ok(2048, 4, 4, out.data(), 16, w.data(), rb2048, acts));
        CHECK(q::shape_ok(512, 4, 16, out.data(), 16, w.data(), rb512, acts));
        CHECK(!q::shape_ok(0, 4, 4, out.data(), 16, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2049, 4, 4, out.data(), 16, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2048, 0, 4, out.data(), 16, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2048, 4, 0, out.data(), 16, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2048, 4, 4, out.data(), 3, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2048, 4, 4, nullptr, 16, w.data(), rb2048, acts));
        CHECK(!q::shape_ok(2048, 4, 4, out.data(), 16, nullptr, rb2048, acts));
        CHECK(!q::shape_ok(2048, 4, 4, out.data(), 16, w.data(), rb2048, nullptr));
        CHECK(!q::shape_ok(2048, 4, 4, out.data(), 16, w.data(), rb2048 - 1, acts));
    }

    // Valid shape dispatch/fallback matrix without ISA (host arm64 build).
    {
        std::vector<float> out(4 * 16, -99.f);
        std::vector<std::uint8_t> w(4 * 2 * 176, 0);
        const void* acts[16];
        for (int i = 0; i < 16; ++i) acts[i] = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(i + 1));
        const std::size_t rb = 2 * 176;

        q::reset_telemetry();
        {
            q::set_override(q::Config{q::Mode::Observe});
            const q::LayerPlan p = q::make_layer_plan(true);
            CHECK(!q::gu_dispatch(p, 512, 4, 2, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::gu_dispatch(p, 512, 4, 15, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::down_dispatch(p, 512, 4, 9, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::down_dispatch(p, 512, 4, 1, out.data(), 16, w.data(), rb, acts));  // m==1
            CHECK(!q::gu_dispatch(p, 513, 4, 2, out.data(), 16, w.data(), rb, acts));   // shape
            const q::Counters c = q::snapshot();
            CHECK(c.attempts == 5 && c.would_gu_calls == 2 && c.would_gu_rows == 17 && c.would_gu_chunks == 3);
            CHECK(c.would_down_calls == 1 && c.would_down_rows == 9 && c.would_down_chunks == 2);
            CHECK(c.fallback_single == 1 && c.fallback_shape == 1);
            CHECK(c.gu_calls == 0 && c.down_calls == 0);
        }
        for (float v : out) CHECK(v == -99.f);

        q::reset_telemetry();
        {
            q::set_override(q::Config{q::Mode::On});
            const q::LayerPlan p = q::make_layer_plan(true);
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
            // Stub ISA: VNNI path, AVX2 path, then no-ISA fallback.
            {
                // default fake ISA = VNNI
                std::vector<float> got(4 * 16, -1.f);
                CHECK(q::gu_dispatch(p, 512, 4, 3, got.data(), 16, w.data(), rb, acts));
                CHECK(got[0] == 1512.f && got[3 * 16 + 2] == 1514.f);
                CHECK(q::down_dispatch(p, 512, 4, 9, got.data(), 16, w.data(), rb, acts));
                CHECK(got[0] == 1512.f);
                q::Counters c = q::snapshot();
                CHECK(c.gu_calls == 1 && c.gu_rows == 3 && c.gu_chunks == 1);
                CHECK(c.down_calls == 1 && c.down_rows == 9 && c.down_chunks == 2);
                CHECK(c.fallback_disabled == 0);
            }
            // m == 1 declines without writing; shape bad declines without writing.
            {
                std::vector<float> sent(4 * 16, -42.f);
                CHECK(!q::gu_dispatch(p, 512, 4, 1, sent.data(), 16, w.data(), rb, acts));
                CHECK(!q::down_dispatch(p, 512, 4, 1, sent.data(), 16, w.data(), rb, acts));
                CHECK(!q::gu_dispatch(p, 512, 4, 2, sent.data(), 16, w.data(), rb + 1, acts));
                for (float v : sent) CHECK(v == -42.f);
            }
            q::Counters c = q::snapshot();
            CHECK(c.fallback_single == 2 && c.fallback_shape == 1);
#else
            // Unsupported ISA build: m>=2 counts fallback_isa and leaves output untouched.
            CHECK(!q::gu_dispatch(p, 512, 4, 3, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::down_dispatch(p, 512, 4, 9, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::gu_dispatch(p, 512, 4, 1, out.data(), 16, w.data(), rb, acts));
            CHECK(!q::gu_dispatch(p, 512, 4, 2, out.data(), 16, w.data(), rb + 1, acts));
            const q::Counters c = q::snapshot();
            CHECK(c.attempts == 4 && c.fallback_isa == 2 && c.fallback_single == 1 && c.fallback_shape == 1);
            CHECK(c.gu_calls == 0 && c.down_calls == 0 && c.would_gu_calls == 0);
            CHECK(!q::kernel_isa_available(p));
            for (float v : out) CHECK(v == -99.f);
#endif
        }
        q::reset_override();
    }

#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    // Stub AVX2 selection and concurrent telemetry accounting.
    {
        std::vector<float> got(4 * 16, -1.f);
        std::vector<std::uint8_t> w(4 * 2 * 176, 0);
        const void* acts[16];
        for (int i = 0; i < 16; ++i) acts[i] = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(i + 1));
        strata::poly::moe_turbo_q4k::g_stub_isa.store(2);
        q::set_override(q::Config{q::Mode::On});
        q::reset_telemetry();
        const q::LayerPlan p = q::make_layer_plan(true);
        CHECK(p.on() && q::kernel_isa_available(p));
        CHECK(q::gu_dispatch(p, 512, 4, 2, got.data(), 16, w.data(), 2 * 176, acts));
        CHECK(got[0] == 2512.f);
        const q::Counters c0 = q::snapshot();
        CHECK(c0.gu_calls == 1 && c0.gu_rows == 2);
        CHECK(strata::poly::moe_turbo_q4k::g_stub_calls_avx2.load() == 1);

        strata::poly::moe_turbo_q4k::g_stub_isa.store(1);
        q::reset_telemetry();
        constexpr int kThreads = 8, kIters = 400;
        std::atomic<int> g_fail{0};
        std::vector<std::thread> th;
        for (int t = 0; t < kThreads; ++t) {
            th.emplace_back([&, t]() {
                std::vector<float> o(4 * 16);
                const q::LayerPlan lp = q::make_layer_plan(true);
                for (int i = 0; i < kIters; ++i) {
                    const int m = (i % 15) + 2;
                    const bool down = ((i + t) & 1) != 0;
                    const bool ok = down ? q::down_dispatch(lp, 512, 4, m, o.data(), 16, w.data(), 2 * 176, acts)
                                         : q::gu_dispatch(lp, 512, 4, m, o.data(), 16, w.data(), 2 * 176, acts);
                    if (!ok) g_fail.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& x : th) x.join();
        CHECK(g_fail.load() == 0);
        const q::Counters c = q::snapshot();
        std::uint64_t total_chunks = 0, total_rows = 0;
        for (int i = 0; i < kIters; ++i) {
            const int m = (i % 15) + 2;
            total_chunks += static_cast<std::uint64_t>((m + 7) / 8);
            total_rows += static_cast<std::uint64_t>(m);
        }
        const std::uint64_t gu_iters = static_cast<std::uint64_t>(kThreads * kIters) / 2;
        const std::uint64_t dn_iters = static_cast<std::uint64_t>(kThreads * kIters) / 2;
        CHECK(c.gu_calls == gu_iters && c.down_calls == dn_iters);
        CHECK(c.gu_chunks + c.down_chunks ==
              static_cast<std::uint64_t>(kThreads) * total_chunks);
        CHECK(c.gu_rows + c.down_rows == static_cast<std::uint64_t>(kThreads) * total_rows);
        CHECK(c.attempts == c.gu_calls + c.down_calls);
        CHECK(c.fallback_isa == 0);

        // disabled ISA -> fallback_isa + no writes
        strata::poly::moe_turbo_q4k::g_stub_isa.store(0);
        std::vector<float> sent(4 * 16, -5.f);
        CHECK(!q::gu_dispatch(p, 512, 4, 2, sent.data(), 16, w.data(), 2 * 176, acts));
        for (float v : sent) CHECK(v == -5.f);
        const q::Counters cf = q::snapshot();
        CHECK(cf.fallback_isa == 1 && cf.gu_calls == gu_iters);
        q::set_override(q::Config{q::Mode::Observe});
        q::reset_telemetry();
        CHECK(!q::gu_dispatch(q::make_layer_plan(true), 512, 4, 2, sent.data(), 16, w.data(), 2 * 176, acts));
        const q::Counters co = q::snapshot();
        CHECK(co.would_gu_calls == 1 && co.gu_calls == 0 && co.fallback_isa == 0);
        q::reset_override();
        q::reset_telemetry();
    }
#endif

    std::printf("q5k_opt_contract: PASS (%s)\n",
#if defined(STRATA_POLY_HAVE_CPU_IQ8)
                "stub-isa-dispatch"
#else
                "unsupported-isa-fallback"
#endif
    );
    return 0;
}
