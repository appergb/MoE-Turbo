// contract.cpp - host policy, plan arithmetic, and multi-threaded claim/coverage
// regression for inference/experts/drain (no engine or x86 kernels required).
#include "plan.hpp"
#include "policy.hpp"
#include "runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace md = moe_turbo::drain;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

void expect_parse(const char* raw, bool valid, md::Mode mode, const char* label) {
    bool ok = false;
    const md::Config c = md::parse_config(raw, &ok);
    if (ok != valid || (valid && c.mode != mode) || (!valid && c.mode != md::Mode::Off)) {
        ++failures;
        std::printf("FAIL parse '%s' %s: ok=%d mode=%d\n", raw ? raw : "<null>", label, ok ? 1 : 0,
                    static_cast<int>(c.mode));
    }
}

void test_parser() {
    expect_parse(nullptr, true, md::Mode::Off, "null");
    expect_parse("", true, md::Mode::Off, "empty");
    for (const char* s : {"0", "off", "OFF", "false", "No"}) expect_parse(s, true, md::Mode::Off, "off");
    for (const char* s : {"1", "on", "ON", "drain", "true", "yes"})
        expect_parse(s, true, md::Mode::On, "on");
    for (const char* s : {"observe", "OBS", "shadow"}) expect_parse(s, true, md::Mode::Observe, "obs");
    for (const char* s : {"2", "maybe", "fine=4", "1,", ",1", "1,,gu=1", "1,gu=1,gu=0",
                          "1,unknown=1", "1,fine=12", "1,fine=0", "1,slow=0", "1,slow=5",
                          "1,tail=5", "1,tail=-1", "1,gu=maybe", "1,trace=2", "1,on", "on,off",
                          "1,gu=1,extra"}) {
        expect_parse(s, false, md::Mode::Off, "invalid");
    }
    bool ok = false;
    md::Config c = md::parse_config("1,fine=4,slow=3,tail=2,gu=0,down=1,trace=1", &ok);
    check(ok && c.mode == md::Mode::On && c.fine_rows == 4 && c.slow_div == 3 && c.tail_factor == 2 &&
              !c.gu && c.down && c.trace,
          "full key parse");
    c = md::parse_config("observe, fine=16 , down=off", &ok);
    check(ok && c.mode == md::Mode::Observe && c.fine_rows == 16 && c.slow_div == 2 &&
              c.tail_factor == 1 && c.gu && !c.down && !c.trace,
          "observe keys parse");
    c = md::parse_config("ON, trace=on, gu=false", &ok);
    check(ok && c.mode == md::Mode::On && !c.gu && c.trace, "boolean words parse");
}

void test_override() {
    for (md::Mode mode : {md::Mode::Off, md::Mode::On, md::Mode::Observe}) {
        for (int fine : {4, 8, 16}) {
            for (int slow : {1, 2, 4}) {
                for (int tail : {0, 1, 4}) {
                    for (bool gu : {false, true}) {
                        for (bool down : {false, true}) {
                            for (bool trace : {false, true}) {
                                md::Config c;
                                c.mode = mode;
                                c.fine_rows = fine;
                                c.slow_div = slow;
                                c.tail_factor = tail;
                                c.gu = gu;
                                c.down = down;
                                c.trace = trace;
                                md::set_override(c);
                                const md::Config a = md::active_config();
                                check(a.mode == mode && a.fine_rows == fine && a.slow_div == slow &&
                                          a.tail_factor == tail && a.gu == gu && a.down == down &&
                                          a.trace == trace,
                                      "override roundtrip");
                            }
                        }
                    }
                }
            }
        }
    }
    md::reset_override();
    const md::Config env = md::env_config();
    const md::Config active = md::active_config();
    check(active.mode == env.mode && active.fine_rows == env.fine_rows &&
              active.slow_div == env.slow_div && active.tail_factor == env.tail_factor &&
              active.gu == env.gu && active.down == env.down && active.trace == env.trace,
          "reset follows env");
}

void test_plan() {
    md::Config cfg;
    cfg.mode = md::Mode::On;
    md::Plan p = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    check(p.valid && p.gu.unit_rows == 8 && p.gu.units_per_run == 64 && p.gu.total_units == 256 &&
              p.gu.fast_chunk == 4 && p.gu.slow_chunk == 2 && p.gu.tail_units == 64 &&
              p.down.total_units == 256 && p.down.fast_chunk == 2 && p.down.slow_chunk == 1 &&
              p.down.tail_units == 32,
          "default model plan");

    cfg.fine_rows = 4;
    cfg.slow_div = 4;
    cfg.tail_factor = 0;
    p = md::make_plan(cfg, 7, 512, 2048, 32, 16, 16);
    check(p.valid && p.gu.unit_rows == 4 && p.gu.units_per_run == 128 && p.gu.total_units == 896 &&
              p.gu.fast_chunk == 8 && p.gu.slow_chunk == 2 && p.gu.tail_units == 0 &&
              p.down.total_units == 512 && p.down.fast_chunk == 4 && p.down.slow_chunk == 1 &&
              p.down.tail_units == 0,
          "fine4 slow4 no tail plan");

    cfg.fine_rows = 8;
    cfg.slow_div = 2;
    cfg.tail_factor = 1;
    cfg.gu = false;
    cfg.down = true;
    p = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    check(p.valid && !p.gu.adaptive && p.gu.fast_chunk == 4 && p.gu.slow_chunk == 4 &&
              p.gu.tail_units == 0 && p.down.adaptive && p.down.slow_chunk == 1,
          "gu off fallback phase");

    cfg.gu = true;
    cfg.down = false;
    cfg.tail_factor = 0;
    cfg.slow_div = 1;
    p = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    check(p.valid && p.gu.adaptive && p.gu.fast_chunk == p.gu.slow_chunk && p.gu.tail_units == 0 &&
              !p.down.adaptive && p.down.fast_chunk == p.down.slow_chunk && p.down.tail_units == 0,
          "homogeneous/no-tail plan");

    // Invalid shapes / parts fail closed so the hook keeps the original path.
    cfg = {};
    cfg.mode = md::Mode::On;
    cfg.gu = cfg.down = false;
    check(!md::make_plan(cfg, 4, 512, 2048, 32, 16, 16).valid, "no adapted parts invalid");
    cfg.gu = cfg.down = true;
    cfg.fine_rows = 16;
    check(!md::make_plan(cfg, 4, 512, 2048, 8, 16, 16).valid, "per not multiple unit invalid");
    check(!md::make_plan(cfg, 0, 512, 2048, 32, 16, 16).valid, "zero runs invalid");
    check(!md::make_plan(cfg, 4, 512, 2048, 32, 16, 0).valid, "zero participants invalid");

    // Chunk selection and range arithmetic.
    cfg = {};
    cfg.mode = md::Mode::On;
    cfg.fine_rows = 8;
    p = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    check(md::choose_chunk(p.gu, false, 200) == 4, "fast chunk before tail");
    check(md::choose_chunk(p.gu, true, 200) == 2, "slow chunk before tail");
    check(md::choose_chunk(p.gu, false, p.gu.tail_units) == 1,
          "tail shrink fast");
    check(md::choose_chunk(p.gu, true, p.gu.tail_units) == 1, "tail shrink slow");
    check(md::choose_chunk(p.gu, false, 2) == 1, "tail shrink clamps to remaining");
    check(md::choose_chunk(p.down, false, p.down.tail_units + 1) == 2, "down fast before tail");
    check(md::choose_chunk(p.down, true, p.down.tail_units + 1) == 1, "down slow before tail");
    md::PhasePlan fixed = p.gu;
    fixed.adaptive = false;
    fixed.tail_units = 0;
    check(md::choose_chunk(fixed, true, 200) == fixed.fast_chunk, "nonadaptive ignores slow");

    int slot = 0, r0 = 0, r1 = 0;
    md::gu_unit_span(p, 0, slot, r0, r1);
    check(slot == 0 && r0 == 0 && r1 == 8, "gu unit 0 span");
    md::gu_unit_span(p, 63, slot, r0, r1);
    check(slot == 0 && r0 == 504 && r1 == 512, "gu unit 63 span");
    md::gu_unit_span(p, 64, slot, r0, r1);
    check(slot == 1 && r0 == 0 && r1 == 8, "gu unit 64 span");
    md::down_unit_span(p, 0, 4, r0, r1);
    check(r0 == 0 && r1 == 32, "down unit 0..4 span");
    md::down_unit_span(p, 252, 256, r0, r1);
    check(r0 == 2016 && r1 == 2048, "down tail span");
}

void note_plan_test() {
    md::Config cfg;
    cfg.mode = md::Mode::Observe;
    md::Plan p = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    md::reset_telemetry();
    md::note_plan(p, false);
    md::Counters c = md::snapshot();
    check(c.calls == 1 && c.active_calls == 0 && c.invalid_plans == 0 && c.gu_units == 256 &&
              c.down_units == 256 && c.gu_fast_chunk == 4 && c.gu_slow_chunk == 2 &&
              c.gu_tail_units == 64 && c.down_fast_chunk == 2 && c.down_slow_chunk == 1 &&
              c.down_tail_units == 32,
          "observe plan counters");
    md::note_plan(p, true);
    c = md::snapshot();
    check(c.calls == 2 && c.active_calls == 1, "active plan counters");
    md::Plan bad;
    md::note_plan(bad, false);
    check(md::snapshot().invalid_plans == 1, "invalid plan counter");
}

struct MockPool {
    int n = 1;
    int threads() const noexcept { return n; }
    template <class Fn>
    void run(int count, Fn&& fn) {
        if (count <= 1) {
            fn(0);
            return;
        }
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) ts.emplace_back([&, i] { fn(i); });
        for (auto& t : ts) t.join();
    }
};

struct StressResult {
    bool ok = true;
    const char* why = "";
};

StressResult run_stress_case(const md::Plan& plan, int participants, int slow_every, bool trace,
                             uint32_t seed) {
    StressResult res;
    const int n_run = plan.n_run;
    const int n_ff = plan.n_ff;
    const int n_embd = plan.n_embd;
    const int unit = plan.gu.unit_rows;
    const int down_unit = plan.down.unit_rows;
    std::vector<std::atomic<int>> gu_rows(static_cast<size_t>(n_run) * static_cast<size_t>(n_ff));
    std::vector<std::atomic<int>> down_rows(static_cast<size_t>(n_embd));
    std::vector<std::atomic<int>> left(static_cast<size_t>(n_run));
    std::vector<std::atomic<int>> hidden(static_cast<size_t>(n_run));
    for (auto& v : gu_rows) v.store(0, std::memory_order_relaxed);
    for (auto& v : down_rows) v.store(0, std::memory_order_relaxed);
    for (int u = 0; u < n_run; ++u) {
        left[static_cast<size_t>(u)].store(plan.gu.units_per_run, std::memory_order_relaxed);
        hidden[static_cast<size_t>(u)].store(0, std::memory_order_relaxed);
    }
    std::atomic<int> errors{0};
    std::atomic<uint64_t> segments{0};
    std::atomic<uint64_t> down_segments{0};
    MockPool pool;
    pool.n = participants;
    md::Plan tp = plan;
    tp.trace = trace;
    std::atomic<int> class_counter{0};
    auto slow_fn = [&]() noexcept {
        const int idx = class_counter.fetch_add(1, std::memory_order_relaxed);
        if (slow_every == 0) return false;
        if (slow_every < 0) return true;
        if (slow_every == 1) return idx % 2 == 0;
        return (idx % slow_every) == 0;
    };
    md::run_units(
        pool, tp,
        [&](int slot, int r0, int r1, int units) {
            if (slot < 0 || slot >= n_run || r0 < 0 || r1 > n_ff || r0 >= r1 ||
                ((r1 - r0) % unit) != 0 || (r1 - r0) != units * unit || (r0 % unit) != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            for (int r = r0; r < r1; ++r)
                gu_rows[static_cast<size_t>(slot) * static_cast<size_t>(n_ff) + static_cast<size_t>(r)]
                    .fetch_add(1, std::memory_order_relaxed);
            const int prev = left[static_cast<size_t>(slot)].fetch_sub(units, std::memory_order_acq_rel);
            if (prev == units) {
                hidden[static_cast<size_t>(slot)].store(1, std::memory_order_release);
            } else if (prev < units) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
            segments.fetch_add(1, std::memory_order_relaxed);
        },
        [&](int r0, int r1) {
            if (r0 < 0 || r1 > n_embd || r0 >= r1 || (r0 % down_unit) != 0 || (r1 % down_unit) != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            // Down rows enumerate all experts in order; wait for each expert's hidden
            // rows exactly as the Wave consumer does.
            for (int u = 0; u < n_run; ++u) {
                while (hidden[static_cast<size_t>(u)].load(std::memory_order_acquire) == 0) {
                    std::this_thread::yield();
                }
            }
            for (int r = r0; r < r1; ++r)
                down_rows[static_cast<size_t>(r)].fetch_add(1, std::memory_order_relaxed);
            down_segments.fetch_add(1, std::memory_order_relaxed);
        },
        slow_fn);
    for (int u = 0; u < n_run; ++u) {
        if (left[static_cast<size_t>(u)].load() != 0 || hidden[static_cast<size_t>(u)].load() == 0) {
            res.ok = false;
            res.why = "hidden/left state";
            return res;
        }
    }
    for (int u = 0; u < n_run; ++u)
        for (int r = 0; r < n_ff; ++r)
            if (gu_rows[static_cast<size_t>(u) * static_cast<size_t>(n_ff) + static_cast<size_t>(r)].load() != 1) {
                res.ok = false;
                res.why = "GU row coverage";
                return res;
            }
    for (int r = 0; r < n_embd; ++r)
        if (down_rows[static_cast<size_t>(r)].load() != 1) {
            res.ok = false;
            res.why = "down row coverage";
            return res;
        }
    if (errors.load() != 0) {
        res.ok = false;
        res.why = "callback range/units";
        return res;
    }
    (void) seed;
    return res;
}

void test_plan_stress() {
    const md::Config configs[] = {
        [] { md::Config c; c.mode = md::Mode::On; return c; }(),
        [] { md::Config c; c.mode = md::Mode::On; c.fine_rows = 4; c.slow_div = 4; c.tail_factor = 3; return c; }(),
        [] { md::Config c; c.mode = md::Mode::On; c.fine_rows = 16; c.slow_div = 1; c.tail_factor = 0; return c; }(),
        [] { md::Config c; c.mode = md::Mode::On; c.fine_rows = 8; c.slow_div = 2; c.tail_factor = 2; c.gu = false; return c; }(),
        [] { md::Config c; c.mode = md::Mode::On; c.fine_rows = 8; c.slow_div = 3; c.tail_factor = 1; c.down = false; return c; }(),
    };
    for (int ci = 0; ci < 5; ++ci) {
        const md::Config cfg = configs[ci];
        const int n_run = 2 + ci * 2;
        const md::Plan plan = md::make_plan(cfg, n_run, 512, 2048, 32, 16, 16);
        check(plan.valid, "stress plan valid");
        if (!plan.valid) continue;
        for (int participants : {1, 4, 16, 24}) {
            for (int round = 0; round < 4; ++round) {
                const StressResult r =
                    run_stress_case(plan, participants, 2 + (round & 1), (round & 1) != 0,
                                    static_cast<uint32_t>(ci * 100 + participants * 10 + round));
                if (!r.ok) {
                    ++failures;
                    std::printf("FAIL stress case=%d participants=%d round=%d: %s\n", ci, participants, round,
                                r.why);
                }
            }
        }
    }
    // Verify trace counters conserve units and classify workers.
    md::Config cfg;
    cfg.mode = md::Mode::On;
    cfg.trace = true;
    const md::Plan plan = md::make_plan(cfg, 4, 512, 2048, 32, 16, 16);
    md::reset_telemetry();
    md::note_plan(plan, true);
    const StressResult r = run_stress_case(plan, 16, 2, true, 7);
    check(r.ok, "trace stress coverage");
    md::Counters c = md::snapshot();
    check(c.gu_units_done == static_cast<uint64_t>(plan.gu.total_units) &&
              c.down_units_done == static_cast<uint64_t>(plan.down.total_units),
          "trace unit conservation");
    check(c.gu_claims >= 4 && c.down_claims >= 4, "trace claims counted");
    check(c.slow_workers > 0 && c.fast_workers > 0, "trace worker classes counted");
    check(c.slow_units_done + c.fast_units_done ==
              static_cast<uint64_t>(plan.gu.total_units + plan.down.total_units),
          "trace class unit conservation");

    md::reset_telemetry();
    md::note_plan(plan, true);
    check(run_stress_case(plan, 16, -1, true, 8).ok, "all-slow trace coverage");
    c = md::snapshot();
    check(c.slow_workers == 16 && c.fast_workers == 0 && c.slow_claims > 0 && c.fast_claims == 0 &&
              c.slow_units_done == static_cast<uint64_t>(plan.gu.total_units + plan.down.total_units),
          "all-slow claim accounting");
    md::reset_telemetry();
    md::note_plan(plan, true);
    check(run_stress_case(plan, 16, 0, true, 9).ok, "all-fast trace coverage");
    c = md::snapshot();
    check(c.fast_workers == 16 && c.slow_workers == 0 && c.fast_claims > 0 && c.slow_claims == 0 &&
              c.fast_units_done == static_cast<uint64_t>(plan.gu.total_units + plan.down.total_units),
          "all-fast claim accounting");
    // Invalid plan: no callbacks and no crash.
    md::Plan empty;
    MockPool pool;
    pool.n = 4;
    int called = 0;
    md::run_units(
        pool, empty, [&](int, int, int, int) { ++called; }, [&](int, int) { ++called; },
        []() noexcept { return false; });
    check(called == 0, "invalid plan runs no callbacks");
}

}  // namespace

int main() {
    test_parser();
    test_override();
    test_plan();
    note_plan_test();
    test_plan_stress();
    if (failures != 0) {
        std::printf("cold_drain_contract: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("cold_drain_contract: PASS\n");
    return 0;
}
