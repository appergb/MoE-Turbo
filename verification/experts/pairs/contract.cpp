// contract.cpp - host policy, validation/fallback and concurrency contract for
// inference/experts/compute/pairs (no engine/kernel linkage required on host).
#include "policy.hpp"
#include "runtime.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace mp = moe_turbo::pairs;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

void expect_parse(const char* raw, bool valid, mp::Mode mode, const char* label) {
    bool ok = false;
    const mp::Config c = mp::parse_config(raw, &ok);
    if (ok != valid || (valid && c.mode != mode) || (!valid && c.mode != mp::Mode::Off)) {
        ++failures;
        std::printf("FAIL parse '%s' %s: ok=%d mode=%d\n", raw ? raw : "<null>", label, ok ? 1 : 0,
                    static_cast<int>(c.mode));
    }
}

void test_parser() {
    expect_parse(nullptr, true, mp::Mode::Off, "null");
    expect_parse("", true, mp::Mode::Off, "empty");
    for (const char* s : {"0", "off", "OFF", "false", "No"}) expect_parse(s, true, mp::Mode::Off, "off");
    for (const char* s : {"1", "on", "ON", "pairs", "true", "yes"})
        expect_parse(s, true, mp::Mode::On, "on");
    for (const char* s : {"observe", "OBS", "shadow"}) expect_parse(s, true, mp::Mode::Observe, "obs");
    for (const char* s : {"2", "maybe", "gu=1", "1,", ",1", "1,,gu=1", "1,gu=1,gu=0",
                          "1,down=1,down=0", "1,unknown=1", "1,gu=maybe", "1,on", "on,off",
                          "1,gu=1,extra"}) {
        expect_parse(s, false, mp::Mode::Off, "invalid");
    }
    bool ok = false;
    mp::Config c = mp::parse_config("1,gu=0,down=1", &ok);
    check(ok && c.mode == mp::Mode::On && !c.gu && c.down, "key parse gu=0 down=1");
    c = mp::parse_config("observe, gu=on , down=false", &ok);
    check(ok && c.mode == mp::Mode::Observe && c.gu && !c.down, "observe keys parse");
}

void test_override() {
    for (mp::Mode mode : {mp::Mode::Off, mp::Mode::On, mp::Mode::Observe}) {
        for (bool gu : {false, true}) {
            for (bool down : {false, true}) {
                mp::Config c;
                c.mode = mode;
                c.gu = gu;
                c.down = down;
                mp::set_override(c);
                const mp::Config a = mp::active_config();
                check(a.mode == mode && a.gu == gu && a.down == down, "override roundtrip");
            }
        }
    }
    mp::reset_override();
    const mp::Config env = mp::env_config();
    const mp::Config active = mp::active_config();
    check(active.mode == env.mode && active.gu == env.gu && active.down == env.down,
          "reset follows environment");
}

void test_dispatch() {
    alignas(32) float og[8 * 16], ou[8 * 16];
    alignas(32) float od[8 * 16];
    alignas(32) std::uint8_t g[64] = {}, u[64] = {}, a[64] = {}, dl[64] = {};
    for (float& v : og) v = 123.5f;
    for (float& v : ou) v = -123.5f;
    for (float& v : od) v = 77.25f;
    mp::Config cfg;
    cfg.mode = mp::Mode::Off;
    mp::set_override(cfg);
    mp::reset_telemetry();
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a, a), "off gu false");
    check(!mp::q6k_down_m2_batch_dispatch(512, 4, od, 16, dl, 420, a, a), "off down false");
    mp::Counters c = mp::snapshot();
    check(c.attempts == 0 && c.fallback_disabled == 2, "off disabled counters");

    cfg.mode = mp::Mode::Observe;
    cfg.gu = true;
    cfg.down = true;
    mp::set_override(cfg);
    mp::reset_telemetry();
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a, a), "observe gu false");
    check(!mp::q6k_down_m2_batch_dispatch(512, 4, od, 16, dl, 420, a, a), "observe down false");
    c = mp::snapshot();
    check(c.attempts == 2 && c.would_gu_calls == 1 && c.would_gu_rows == 4 &&
              c.would_down_calls == 1 && c.would_down_rows == 4 &&
              c.gu_calls == 0 && c.down_calls == 0,
          "observe counters");

    cfg.mode = mp::Mode::On;
    cfg.gu = false;
    cfg.down = true;
    mp::set_override(cfg);
    mp::reset_telemetry();
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a, a), "gu disabled");
    c = mp::snapshot();
    check(c.attempts == 1 && c.fallback_type == 1, "gu disabled counter");

    cfg.gu = true;
    mp::set_override(cfg);
    mp::reset_telemetry();
    check(!mp::gu_m2_batch_dispatch(14, 2048, 4, og, ou, 16, g, u, 1152, a, a), "bad gu type");
    check(!mp::gu_m2_batch_dispatch(12, 2000, 4, og, ou, 16, g, u, 1152, a, a), "bad gu n");
    check(!mp::gu_m2_batch_dispatch(12, 2048, 0, og, ou, 16, g, u, 1152, a, a), "bad gu nr");
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 1, g, u, 1152, a, a), "bad gu stride");
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1144, a, a), "bad gu rowbytes");
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a, nullptr), "bad gu act1");
    check(!mp::q6k_down_m2_batch_dispatch(512, 0, od, 16, dl, 420, a, a), "bad down nr");
    check(!mp::q6k_down_m2_batch_dispatch(512, 4, od, 1, dl, 420, a, a), "bad down stride");
    check(!mp::q6k_down_m2_batch_dispatch(512, 4, od, 16, dl, 400, a, a), "bad down rowbytes");
    check(!mp::q6k_down_m2_batch_dispatch(500, 4, od, 16, dl, 420, a, a), "bad down n");
    c = mp::snapshot();
    check(c.attempts == 10 && c.fallback_type == 1 && c.fallback_shape == 9, "shape/type counters");
    // On this arm64 contract build the x86 kernels are absent: valid shapes fall back by ISA.
    mp::reset_telemetry();
    check(!mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a, a), "gu no ISA");
    check(!mp::q6k_down_m2_batch_dispatch(512, 4, od, 16, dl, 420, a, a), "down no ISA");
    c = mp::snapshot();
    check(c.fallback_isa == 2 && c.gu_calls == 0 && c.down_calls == 0, "ISA fallback counters");
    for (float v : og) check(v == 123.5f, "gu output untouched on fallback");
    for (float v : ou) check(v == -123.5f, "up output untouched on fallback");
    for (float v : od) check(v == 77.25f, "down output untouched on fallback");
    mp::reset_override();
}

void test_threads() {
    constexpr int kThreads = 16;
    constexpr int kIters = 20000;
    alignas(32) float og[4], ou[4], od[4];
    alignas(32) std::uint8_t g[64] = {}, u[64] = {}, a[64] = {}, dl[64] = {};
    mp::Config cfg;
    cfg.mode = mp::Mode::Observe;
    mp::set_override(cfg);
    mp::reset_telemetry();
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) (void) mp::snapshot();
    });
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                if (((i + t) & 3) == 0)
                    (void) mp::q6k_down_m2_batch_dispatch(512, 4, od, 16, dl, 420, a, a);
                else if (((i + t) & 3) == 1)
                    (void) mp::gu_m2_batch_dispatch(13, 512, 2, og, ou, 16, g, u, 352, a, a);
                else if (((i + t) & 3) == 2)
                    (void) mp::gu_m2_batch_dispatch(12, 2048, 4, og, ou, 16, g, u, 1144, a, a);
                else
                    (void) mp::gu_m2_batch_dispatch(14, 2048, 4, og, ou, 16, g, u, 1152, a, a);
            }
        });
    }
    for (auto& w : workers) w.join();
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    const mp::Counters c = mp::snapshot();
    const uint64_t total = static_cast<uint64_t>(kThreads) * kIters;
    const uint64_t q = total / 4;
    check(c.attempts == total, "stress attempts");
    check(c.would_down_calls == q && c.would_down_rows == q * 4, "stress observe down");
    check(c.would_gu_calls == q && c.would_gu_rows == q * 2, "stress observe gu");
    check(c.fallback_shape == q && c.fallback_type == q, "stress fallbacks");
    check(c.would_gu_calls + c.would_down_calls + c.fallback_shape + c.fallback_type == c.attempts,
          "stress conservation");
    mp::reset_override();
}

}  // namespace

int main() {
    test_parser();
    test_override();
    test_dispatch();
    test_threads();
    if (failures != 0) {
        std::printf("cold_pairs_contract: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("cold_pairs_contract: PASS\n");
    return 0;
}
