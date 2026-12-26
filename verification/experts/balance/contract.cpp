// contract.cpp - host policy, parser, fallback-conservation and concurrency contract
// for inference/experts/balance (no fused kernel symbols required).
#include "policy.hpp"
#include "runtime.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace mb = moe_turbo::balance;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

void expect_parse(const char* raw, bool valid, mb::Mode mode, bool q4k = true, bool q5k = true,
                  const char* label = "") {
    bool ok = false;
    const mb::Config c = mb::parse_config(raw, &ok);
    if (ok != valid || (valid && (c.mode != mode || c.q4k != q4k || c.q5k != q5k))) {
        ++failures;
        std::printf("FAIL parse '%s' %s: ok=%d mode=%d q4=%d q5=%d\n", raw ? raw : "<null>", label, ok ? 1 : 0,
                    static_cast<int>(c.mode), c.q4k ? 1 : 0, c.q5k ? 1 : 0);
    }
    if (!valid && c.mode != mb::Mode::Off) {
        ++failures;
        std::printf("FAIL parse invalid '%s' did not fail closed: mode=%d\n", raw ? raw : "<null>",
                    static_cast<int>(c.mode));
    }
}

void test_parser() {
    expect_parse(nullptr, true, mb::Mode::Off, true, true, "unset");
    expect_parse("", true, mb::Mode::Off, true, true, "empty");
    for (const char* s : {"0", "off", "OFF", "false", "No"}) expect_parse(s, true, mb::Mode::Off);
    for (const char* s : {"1", "on", "ON", "fused", "true", "yes"})
        expect_parse(s, true, mb::Mode::On, true, true);
    for (const char* s : {"observe", "OBS", "shadow"}) expect_parse(s, true, mb::Mode::Observe);

    expect_parse("1,types=q4k", true, mb::Mode::On, true, false);
    expect_parse("observe,types=q5", true, mb::Mode::Observe, false, true);
    expect_parse("fused, types = q4k", false, mb::Mode::Off);
    expect_parse("fused, types=q4k", true, mb::Mode::On, true, false);
    expect_parse("on,types=12", true, mb::Mode::On, true, false);
    expect_parse("on,types=13", true, mb::Mode::On, false, true);
    expect_parse("on,types=ALL", true, mb::Mode::On, true, true);
    expect_parse("0,types=q4k", true, mb::Mode::Off, true, false);

    for (const char* s : {"2", "maybe", "types=q4k", "1,", ",1", "1,,types=q4k", "1,types=",
                          "1,types=q4k,types=q5k", "1,types=q4k,extra", "1,on", "on,off",
                          "1,foo=bar", "1,types=q2", "1,types=both,q4k", "1,types"}) {
        expect_parse(s, false, mb::Mode::Off, true, true, "invalid");
    }
    // Optional down key and its strict failures.
    auto check_down = [](const char* raw, bool valid, bool down, const char* label) {
        bool ok = false;
        const mb::Config c = mb::parse_config(raw, &ok);
        if (ok != valid || (valid && c.down != down) || (!valid && c.mode != mb::Mode::Off)) {
            ++failures;
            std::printf("FAIL parse down '%s' %s: ok=%d down=%d mode=%d\n", raw, label, ok ? 1 : 0,
                        c.down ? 1 : 0, static_cast<int>(c.mode));
        }
    };
    check_down("1,down=0", true, false, "off");
    check_down("1,down=off", true, false, "off word");
    check_down("1,down=1", true, true, "on");
    check_down("on,types=q4k,down=0", true, false, "both keys");
    check_down("1,down=maybe", false, false, "bad value");
    check_down("1,down=0,down=1", false, false, "duplicate");
    check_down("down=0", false, false, "key before mode");
    check_down("1,types=q4k,types=q5k", false, false, "dup types");
    check_down("1,types=q4k,down=0,extra=1", false, false, "unknown key");

    // Long/garbage token count must fail closed.
    expect_parse("1,a=1,b=2,c=3,d=4,e=5,f=6,g=7,h=8", false, mb::Mode::Off);
}

void test_override() {
    for (mb::Mode mode : {mb::Mode::Off, mb::Mode::On, mb::Mode::Observe}) {
        for (bool q4 : {false, true}) {
            for (bool q5 : {false, true}) {
                for (bool down : {false, true}) {
                    mb::Config c;
                    c.mode = mode;
                    c.q4k = q4;
                    c.q5k = q5;
                    c.down = down;
                    mb::set_override(c);
                    const mb::Config a = mb::active_config();
                    check(a.mode == mode && a.q4k == q4 && a.q5k == q5 && a.down == down,
                          "override roundtrip");
                }
            }
        }
    }
    mb::reset_override();
    const mb::Config env = mb::env_config();
    const mb::Config active = mb::active_config();
    check(active.mode == env.mode && active.q4k == env.q4k && active.q5k == env.q5k,
          "reset follows environment");
}

void test_dispatch_single_thread() {
    alignas(32) float og[8] = {}, ou[8] = {};
    alignas(32) std::uint8_t g[64] = {}, u[64] = {}, a[64] = {};
    mb::Config cfg;
    mb::reset_override();
    mb::reset_telemetry();

    cfg.mode = mb::Mode::Off;
    mb::set_override(cfg);
    check(!mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a), "off returns false");
    mb::Counters c = mb::snapshot();
    check(c.attempts == 0 && c.fallback_disabled == 1, "off disabled counter");

    cfg = {};
    cfg.mode = mb::Mode::On;
    cfg.q4k = false;
    cfg.q5k = true;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(!mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a), "type disabled");
    c = mb::snapshot();
    check(c.attempts == 1 && c.fallback_type == 1, "type fallback counter");

    cfg = {};
    cfg.mode = mb::Mode::Observe;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(!mb::gu_pair_dispatch(13, 2048, 7, og, ou, 16, g, u, 1408, a), "observe returns false");
    c = mb::snapshot();
    check(c.attempts == 1 && c.would_fuse_calls == 1 && c.would_fuse_rows == 7 && c.fused_calls == 0,
          "observe hit counters");

    cfg.mode = mb::Mode::On;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(!mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a), "online shape valid no ISA");
    c = mb::snapshot();
    check(c.attempts == 1 && c.fallback_isa == 1, "isa fallback counter");
    mb::reset_telemetry();
    check(!mb::gu_pair_dispatch(12, 2048, 0, og, ou, 16, g, u, 1152, a), "nr zero shape");
    check(!mb::gu_pair_dispatch(12, 2048, 4, og, ou, 0, g, u, 1152, a), "stride zero shape");
    check(!mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1000, a), "row_bytes shape");
    check(!mb::gu_pair_dispatch(12, 2000, 4, og, ou, 16, g, u, 1152, a), "multiple of 256 shape");
    check(!mb::gu_pair_dispatch(7, 2048, 4, og, ou, 16, g, u, 1152, a), "unsupported type");
    c = mb::snapshot();
    check(c.attempts == 5 && c.fallback_shape == 4 && c.fallback_type == 1, "shape/type counters");
    check(mb::snapshot().fused_calls == 0, "no x86 kernel on this contract build");
}

void test_down_tile_policy() {
    mb::Config cfg;
    cfg.mode = mb::Mode::Observe;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(!mb::down_row_tile_dispatch(12, 1, 16), "observe down returns false");
    check(!mb::down_row_tile_dispatch(13, 1, 16), "observe down q5 returns false");
    check(!mb::down_row_tile_dispatch(12, 2, 16), "multi-use down no candidate");
    check(!mb::down_row_tile_dispatch(12, 1, 4), "small span no candidate");
    mb::Counters c = mb::snapshot();
    check(c.would_down_calls == 2 && c.would_down_rows == 32 && c.down_calls == 0, "observe down counters");

    cfg.mode = mb::Mode::On;
    cfg.down = true;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(mb::down_row_tile_dispatch(12, 1, 16), "on down q4");
    check(mb::down_row_tile_dispatch(13, 1, 8), "on down q5");
    check(!mb::down_row_tile_dispatch(7, 1, 16), "down unsupported type");
    c = mb::snapshot();
    check(c.down_calls == 2 && c.down_rows == 24, "on down counters");

    cfg.q4k = false;
    cfg.q5k = false;
    cfg.down = true;
    mb::set_override(cfg);
    mb::reset_telemetry();
    check(!mb::down_row_tile_dispatch(12, 1, 16), "down type filtered");
    check(mb::snapshot().down_calls == 0, "filtered down no hit");

    cfg.q4k = true;
    cfg.q5k = true;
    cfg.down = false;
    mb::set_override(cfg);
    check(!mb::down_row_tile_dispatch(12, 1, 16), "down disabled");
    mb::reset_override();
}

void test_dispatch_threads() {
    constexpr int kThreads = 16;
    constexpr int kIters = 20000;
    alignas(32) float og[4] = {}, ou[4] = {};
    alignas(32) std::uint8_t g[64] = {}, u[64] = {}, a[64] = {};
    mb::Config cfg;
    cfg.mode = mb::Mode::On;
    mb::set_override(cfg);
    mb::reset_telemetry();
    std::atomic<int> stop_readers{0};
    std::thread reader([&] {
        while (!stop_readers.load(std::memory_order_relaxed)) {
            (void) mb::snapshot();
        }
    });
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                const int slot = i % 4;
                if (slot == 0)
                    (void) mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1152, a);
                else if (slot == 1)
                    (void) mb::gu_pair_dispatch(13, 512, 2, og, ou, 16, g, u, 352, a);
                else if (slot == 2)
                    (void) mb::gu_pair_dispatch(12, 2048, 4, og, ou, 16, g, u, 1144, a);
                else
                    (void) mb::gu_pair_dispatch(7, 2048, 4, og, ou, 16, g, u, 1152, a);
                (void) t;
            }
        });
    }
    for (auto& w : workers) w.join();
    stop_readers.store(1, std::memory_order_relaxed);
    reader.join();
    const mb::Counters c = mb::snapshot();
    const std::uint64_t total = static_cast<std::uint64_t>(kThreads) * kIters;
    check(c.attempts == total, "stress attempt count");
    check(c.fallback_isa == total * 2 / 4, "stress isa count");
    check(c.fallback_shape == total / 4, "stress shape count");
    check(c.fallback_type == total / 4, "stress type count");
    check(c.fused_calls == 0 && c.would_fuse_calls == 0, "stress no fusion");
    check((c.fallback_isa + c.fallback_shape + c.fallback_type + c.fused_calls + c.would_fuse_calls) ==
              c.attempts,
          "exact conservation");

    // Concurrent override writers and readers: config loads must always be well-defined.
    std::atomic<int> stop{0};
    std::atomic<int> bad{0};
    std::vector<std::thread> togglers;
    for (int t = 0; t < 8; ++t) {
        togglers.emplace_back([&, t] {
            for (int i = 0; i < 50000; ++i) {
                mb::Config c;
                c.mode = static_cast<mb::Mode>((i + t) % 3);
                c.q4k = (i & 1) != 0;
                c.q5k = (i & 2) != 0;
                mb::set_override(c);
                const mb::Config seen = mb::active_config();
                if (static_cast<int>(seen.mode) > 2) bad.store(1);
            }
            stop.fetch_add(1);
        });
    }
    while (stop.load() < 8) {
        const bool probe = mb::probe_enabled();
        (void) probe;
    }
    for (auto& th : togglers) th.join();
    check(!bad.load(), "concurrent config loads");
    mb::set_override(cfg);
    mb::reset_override();
}

}  // namespace

int main() {
    test_parser();
    test_override();
    test_dispatch_single_thread();
    test_down_tile_policy();
    test_dispatch_threads();
    if (failures != 0) {
        std::printf("cold_balance_contract: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("cold_balance_contract: PASS\n");
    return 0;
}
