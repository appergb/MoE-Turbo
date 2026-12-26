// Offline contract for cold-pages: strict policy, deterministic page planner,
// multiplicity/window target selection, observe-vs-on counters, cross-core
// wait prefetch, concurrent dispatch conservation and read-only data integrity.
#include "plan.hpp"
#include "policy.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace pp = moe_turbo::prefetch::pages;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

struct AlignedBuf {
    std::uint8_t* p = nullptr;
    std::size_t n = 0;
    explicit AlignedBuf(std::size_t bytes) : n(bytes) {
        p = static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t(4096)));
        std::memset(p, 0xA5, bytes);
    }
    ~AlignedBuf() { ::operator delete(p, std::align_val_t(4096)); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

struct RecordingSink {
    std::vector<const std::uint8_t*>* out = nullptr;
    void operator()(const std::uint8_t* p) const {
        if (out) out->push_back(p);
    }
};

void expect_parse(const char* raw, bool valid, pp::Mode mode, const char* label) {
    bool ok = false;
    const pp::Config c = pp::parse_config(raw, &ok);
    if (ok != valid || (valid && c.mode != mode) || (!valid && c.mode != pp::Mode::Off)) {
        ++g_fail;
        std::printf("FAIL parse '%s' %s ok=%d mode=%d\n", raw ? raw : "<null>", label, ok ? 1 : 0,
                    static_cast<int>(c.mode));
    }
}

void test_default_off_and_parser() {
    pp::reset_override();
    const pp::Config env = pp::active_config();
    check(env.mode == pp::Mode::Off, "default env off");
    check(!pp::probe_enabled(), "default probe off");
    check(!pp::trace_enabled(), "default trace off");
    pp::reset_telemetry();
    check(pp::snapshot().tasks == 0, "default no telemetry");

    expect_parse(nullptr, true, pp::Mode::Off, "null");
    expect_parse("", true, pp::Mode::Off, "empty");
    for (const char* s : {"0", "off", "OFF", "false", "No"}) expect_parse(s, true, pp::Mode::Off, "off");
    for (const char* s : {"1", "on", "ON", "true", "yes", "pages"})
        expect_parse(s, true, pp::Mode::On, "on");
    for (const char* s : {"observe", "obs", "shadow", "SHADOW"})
        expect_parse(s, true, pp::Mode::Observe, "observe");
    for (const char* s : {"2", "maybe", "gu=1", "1,", "1;", ",1", "1,,gu=0", "1,gu=1,gu=0",
                          "1,down=1,down=0", "1,wait=0,wait=1", "1,unknown=1", "1,gu=maybe",
                          "1,window=0", "1,window=4", "1,lines=0", "1,lines=9",
                          "1,multi_lines=9", "1,multi_min=1", "1,multi_min=17",
                          "1,budget_kib=0", "1,budget_kib=65", "1,hint=t3", "1,trace=2",
                          "1,on", "on,off", "1,window=2,window=3"}) {
        expect_parse(s, false, pp::Mode::Off, "invalid");
    }

    bool ok = false;
    pp::Config c = pp::parse_config(
        "1, gu=0, down=0, wait=0, window=3, lines=4, multi_lines=3, multi_min=4, budget_kib=64, "
        "hint=t1, trace=1",
        &ok);
    check(ok && c.mode == pp::Mode::On && !c.gu && !c.down && !c.wait && c.window == 3 && c.lines == 4 &&
              c.multi_lines == 3 && c.multi_min == 4 && c.budget_kib == 64 && c.hint == pp::Hint::T1 &&
              c.trace,
          "all keys parse");
    c = pp::parse_config("observe; hint=llc ; multi_lines=0 ; multi_min=2 ; budget_kib=1", &ok);
    check(ok && c.mode == pp::Mode::Observe && c.hint == pp::Hint::T2 && c.multi_lines == 0 &&
              c.budget_kib == 1 && c.window == 1 && c.lines == 2 && c.multi_min == 2,
          "observe keys/defaults");
    c = pp::parse_config("pages,gu=yes,down=no,wait=off,hint=t0,trace=false", &ok);
    check(ok && c.mode == pp::Mode::On && c.gu && !c.down && !c.wait && c.hint == pp::Hint::T0 && !c.trace,
          "alias values");
}

void test_override_trace_and_plan() {
    for (pp::Mode m : {pp::Mode::Off, pp::Mode::On, pp::Mode::Observe}) {
        pp::Config c;
        c.mode = m;
        c.gu = true;
        pp::set_override(c);
        const pp::Config a = pp::active_config();
        check(a.mode == m, "override mode");
        check(pp::trace_enabled() == (m != pp::Mode::Off), "override trace semantics");
        const pp::LayerPlan p = pp::make_layer_plan(true);
        check(p.valid == (m != pp::Mode::Off) && p.count == (m != pp::Mode::Off), "plan validity/count");
        const pp::LayerPlan off = pp::make_layer_plan(false);
        check(!off.valid && !off.gu_requested() && !off.down_requested() && !off.wait_requested(),
              "ineligible plan");
    }
    pp::Config c;
    c.mode = pp::Mode::On;
    pp::set_override(c);
    pp::reset_telemetry();
    check(pp::make_layer_plan(true).gu_owned() && pp::make_layer_plan(true).down_owned(),
          "on ownership");
    check(pp::snapshot().tasks == 0, "plan setup no task counters");

    pp::Config z;
    z.mode = pp::Mode::Observe;
    pp::set_override(z);
    const pp::LayerPlan o = pp::make_layer_plan(true);
    check(o.valid && o.observing() && !o.gu_owned() && !o.down_owned() && o.gu_requested(),
          "observe flags");
    pp::reset_override();
}

void reference_lines(std::uintptr_t base, std::size_t matrix_bytes, std::size_t row_bytes, int r0, int r1,
                     int depth, int cap, std::vector<std::uintptr_t>& out) {
    const std::uintptr_t start = base + static_cast<std::size_t>(r0) * row_bytes;
    const std::uintptr_t end = base + static_cast<std::size_t>(r1) * row_bytes;
    const std::uintptr_t mend = base + matrix_bytes;
    if (cap <= 0 || depth <= 0 || end <= start || mend < start) return;
    const std::uintptr_t line = (start + 63u) & ~std::uintptr_t(63u);
    if (line >= end || line + 64u > mend) return;
    auto push = [&](std::uintptr_t q) -> bool {
        if (static_cast<int>(out.size()) >= cap) return false;
        if (q < start || q >= end || q + 64u > mend) return false;
        out.push_back(q);
        return true;
    };
    push(line);
    std::uintptr_t page = (line + 4095u) & ~std::uintptr_t(4095u);
    while (page < end && static_cast<int>(out.size()) < cap) {
        for (int k = 0; k < depth && static_cast<int>(out.size()) < cap; ++k) {
            if (page == line && k == 0) continue;
            const std::uintptr_t q = page + static_cast<std::size_t>(k) * 64u;
            if (q >= end) break;
            if (!push(q)) break;
        }
        page += 4096u;
    }
}

void test_planner() {
    struct Spec {
        int rows;
        std::size_t row_bytes;
        int step;
    };
    const Spec specs[] = {{512, 1152, 32}, {512, 1152, 16}, {512, 1408, 64}, {2048, 420, 16},
                          {2048, 420, 64}, {2048, 352, 8},  {2048, 288, 4},  {37, 144, 7},
                          {5, 420, 1}};
    const std::size_t offsets[] = {0, 7, 64, 13};
    const int depths[] = {1, 2, 4, 8};
    const int caps[] = {1024, 3, 1};
    int combos = 0;
    for (const Spec& sp : specs) {
        const std::size_t mbytes = static_cast<std::size_t>(sp.rows) * sp.row_bytes;
        for (std::size_t off : offsets) {
            AlignedBuf buf(mbytes + off + 8192);
            const std::uint8_t* base = buf.p + off;
            for (int depth : depths) {
                for (int cap : caps) {
                    std::set<std::uintptr_t> seen;
                    std::size_t total = 0;
                    for (int r0 = 0; r0 < sp.rows; r0 += sp.step) {
                        const int r1 = std::min(sp.rows, r0 + sp.step);
                        const pp::RangeView v{base, mbytes, sp.row_bytes, r0, r1};
                        std::vector<const std::uint8_t*> got;
                        RecordingSink sink{&got};
                        const std::uint32_t n = pp::prefetch_page_entries(v, depth, cap, sink);
                        check(n == got.size(), "planner counts emitted lines");
                        check(static_cast<int>(got.size()) <= cap, "planner cap respected");
                        std::vector<std::uintptr_t> exp;
                        reference_lines(reinterpret_cast<std::uintptr_t>(base), mbytes, sp.row_bytes, r0, r1,
                                        depth, cap, exp);
                        check(got.size() == exp.size(), "planner exact line count");
                        const bool same = got.size() == exp.size() &&
                                          std::equal(got.begin(), got.end(), exp.begin(),
                                                     [](const std::uint8_t* a, std::uintptr_t b) {
                                                         return reinterpret_cast<std::uintptr_t>(a) == b;
                                                     });
                        check(same, "planner exact address order");
                        // Repeat determinism.
                        std::vector<const std::uint8_t*> got2;
                        RecordingSink sink2{&got2};
                        (void) pp::prefetch_page_entries(v, depth, cap, sink2);
                        check(got == got2, "planner deterministic");
                        const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(base) +
                                                     static_cast<std::size_t>(r0) * sp.row_bytes;
                        const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(base) +
                                                   static_cast<std::size_t>(r1) * sp.row_bytes;
                        const std::uintptr_t mend = reinterpret_cast<std::uintptr_t>(base) + mbytes;
                        for (const std::uint8_t* p : got) {
                            const std::uintptr_t q = reinterpret_cast<std::uintptr_t>(p);
                            check((q & 63u) == 0, "line aligned");
                            check(q >= start && q < end, "line owned by task range");
                            check(q + 64u <= mend, "line inside matrix");
                            const auto ins = seen.insert(q);
                            check(ins.second, "no duplicate line across task partition");
                            ++total;
                        }
                        ++combos;
                    }
                    (void) total;
                }
            }
        }
    }
    check(combos > 300, "planner matrix combos exercised");

    // Production shape exact counts for aligned task row slices.
    {
        const int rows = 512;
        const std::size_t rb = 1152;
        const std::size_t mbytes = static_cast<std::size_t>(rows) * rb;
        AlignedBuf buf(mbytes);
        const pp::RangeView v{buf.p, mbytes, rb, 0, 32};
        std::vector<const std::uint8_t*> got;
        RecordingSink sink{&got};
        check(pp::prefetch_page_entries(v, 2, 64, sink) == 18, "Q4K 32-row page lines depth2");
        got.clear();
        check(pp::prefetch_page_entries(v, 4, 64, sink) == 36, "Q4K 32-row page lines depth4");
        got.clear();
        check(pp::prefetch_page_entries(v, 8, 64, sink) == 64, "budget cap 64 lines");
    }
    {
        const int rows = 512;
        const std::size_t rb = 1408;
        const std::size_t mbytes = static_cast<std::size_t>(rows) * rb;
        AlignedBuf buf(mbytes);
        const pp::RangeView v{buf.p, mbytes, rb, 0, 32};
        std::vector<const std::uint8_t*> got;
        RecordingSink sink{&got};
        check(pp::prefetch_page_entries(v, 2, 64, sink) == 22, "Q5K 32-row 11 pages depth2");
    }
    // Invalid ranges / overflow guards emit nothing.
    {
        AlignedBuf buf(8192);
        const pp::RangeView bad1{nullptr, 8192, 144, 0, 2};
        const pp::RangeView bad2{buf.p, 8192, 144, 2, 1};
        const pp::RangeView bad3{buf.p, 8192, 144, 0, 100000000};
        std::vector<const std::uint8_t*> got;
        RecordingSink sink{&got};
        check(pp::prefetch_page_entries(bad1, 2, 64, sink) == 0, "null base");
        check(pp::prefetch_page_entries(bad2, 2, 64, sink) == 0, "empty range");
        check(pp::prefetch_page_entries(bad3, 2, 64, sink) == 0, "out of matrix");
        check(got.empty(), "invalid range no sink");
    }
    {
        pp::Config c;
        check(pp::lines_for_uses(c, 1) == 2, "depth m1 base");
        check(pp::lines_for_uses(c, 2) == 4, "depth m2 multi");
        check(pp::lines_for_uses(c, 16) == 4, "depth m16 multi");
        c.multi_lines = 0;
        check(pp::lines_for_uses(c, 8) == 2, "depth multi zero");
        c.lines = 8;
        c.multi_lines = 8;
        check(pp::lines_for_uses(c, 2) == 16, "depth clamp16");
    }
}

void test_window_targets() {
    int t[3];
    for (int w = 1; w <= 3; ++w) {
        const int n = 7;
        std::vector<int> seen(n, 0);
        for (int s = 0; s < n; ++s) {
            const int nt = pp::window_targets(s, n, w, t);
            if (s == 0) check(nt == std::min(w, n - 1), "slot0 window targets");
            else check(nt == (s + w < n ? 1 : 0), "later slot target count");
            for (int k = 0; k < nt; ++k) {
                check(t[k] > s && t[k] < n, "target forward and in range");
                ++seen[static_cast<std::size_t>(t[k])];
            }
        }
        for (int x = 1; x < n; ++x) check(seen[static_cast<std::size_t>(x)] == 1, "target exactly once");
    }
    check(pp::window_targets(-1, 5, 1, t) == 0 && pp::window_targets(5, 5, 1, t) == 0 &&
              pp::window_targets(0, 5, 0, t) == 0 && pp::window_targets(0, 5, 4, t) == 0,
          "invalid window args");
}

struct FakeExpert {
    const std::uint8_t* gate = nullptr;
    const std::uint8_t* up = nullptr;
    const std::uint8_t* down = nullptr;
    const std::uint8_t* tmac_gate = nullptr;
    const std::uint8_t* tmac_up = nullptr;
    const std::uint8_t* tmac_down = nullptr;
};

struct Fixture {
    static constexpr int kJobs = 6;
    static constexpr int kRuns = 4;
    static constexpr int kNff = 64;
    static constexpr int kNembd = 64;
    static constexpr std::size_t kGRow = 144;
    static constexpr std::size_t kURow = 144;
    static constexpr std::size_t kDRow = 420;
    std::unique_ptr<AlignedBuf> g[kJobs], u[kJobs], d[kJobs];
    FakeExpert ex[kJobs];
    int byp[kJobs] = {4, 1, 5, 0, 3, 2};
    int runp[kRuns + 1] = {0, 1, 3, 5, 6};
    int orderp[kRuns] = {2, 0, 3, 1};
    std::uint8_t late[kJobs] = {};

    Fixture() {
        for (int j = 0; j < kJobs; ++j) {
            g[j] = std::make_unique<AlignedBuf>(static_cast<std::size_t>(kNff) * kGRow + 128);
            u[j] = std::make_unique<AlignedBuf>(static_cast<std::size_t>(kNff) * kURow + 128);
            d[j] = std::make_unique<AlignedBuf>(static_cast<std::size_t>(kNembd) * kDRow + 128);
            ex[j].gate = g[j]->p + (j & 1);
            ex[j].up = u[j]->p + ((j + 1) & 1);
            ex[j].down = d[j]->p + (j % 3);
        }
    }
};

struct ExpectedCounter {
    std::uint64_t tasks = 0, targets = 0, multi = 0, lines = 0, bytes = 0;
    std::uint64_t skip_no_next = 0, skip_late = 0, skip_tmac = 0, skip_null = 0, skip_bounds = 0;
};

void test_gu_targets() {
    Fixture f;
    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.window = 2;
    cfg.lines = 2;
    cfg.multi_lines = 2;
    cfg.multi_min = 2;
    cfg.budget_kib = 4;
    cfg.hint = pp::Hint::T2;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);
    check(plan.valid && plan.gu_owned(), "gu plan valid");
    pp::reset_telemetry();
    const int step = 16;
    std::vector<std::uintptr_t> all;
    ExpectedCounter ec;
    for (int slot = 0; slot < Fixture::kRuns; ++slot) {
        int targets[3];
        const int nt = pp::window_targets(slot, Fixture::kRuns, cfg.window, targets);
        for (int r0 = 0; r0 < Fixture::kNff; r0 += step) {
            const int r1 = std::min(Fixture::kNff, r0 + step);
            std::vector<const std::uint8_t*> task;
            RecordingSink sink{&task};
            pp::gu_task(plan, slot, r0, r1, Fixture::kRuns, f.byp, f.runp, f.orderp, f.ex,
                        f.late, Fixture::kNff, Fixture::kGRow, Fixture::kURow, sink);
            ++ec.tasks;
            if (nt == 0) ++ec.skip_no_next;
            std::vector<std::uintptr_t> exp;
            for (int ti = 0; ti < nt; ++ti) {
                const int u2 = f.orderp[targets[ti]];
                const int b = f.runp[u2], e = f.runp[u2 + 1];
                const int job = f.byp[b];
                const auto& ex = f.ex[job];
                if (ex.tmac_gate || ex.tmac_up) {
                    ++ec.skip_tmac;
                    continue;
                }
                if (!ex.gate || !ex.up) {
                    ++ec.skip_null;
                    continue;
                }
                const int uses = e - b;
                const int depth = pp::lines_for_uses(cfg, uses);
                ++ec.targets;
                if (uses >= cfg.multi_min) ++ec.multi;
                std::vector<std::uintptr_t> gl, ul;
                reference_lines(reinterpret_cast<std::uintptr_t>(ex.gate),
                                static_cast<std::size_t>(Fixture::kNff) * Fixture::kGRow, Fixture::kGRow,
                                r0, r1, depth, pp::max_lines_for(cfg), gl);
                reference_lines(reinterpret_cast<std::uintptr_t>(ex.up),
                                static_cast<std::size_t>(Fixture::kNff) * Fixture::kURow, Fixture::kURow,
                                r0, r1, depth, pp::max_lines_for(cfg), ul);
                exp.insert(exp.end(), gl.begin(), gl.end());
                exp.insert(exp.end(), ul.begin(), ul.end());
                ec.lines += gl.size() + ul.size();
                ec.bytes += (gl.size() + ul.size()) * 64u;
            }
            check(task.size() == exp.size(), "gu task line count vs reference");
            std::vector<std::uintptr_t> got;
            got.reserve(task.size());
            for (const auto* p : task) got.push_back(reinterpret_cast<std::uintptr_t>(p));
            check(got == exp, "gu task exact addresses/order");
            all.insert(all.end(), got.begin(), got.end());
        }
    }
    // Exactly-once window means globally unique weight lines across all GU tasks.
    std::set<std::uintptr_t> unique(all.begin(), all.end());
    check(unique.size() == all.size(), "gu lines unique across runs/tasks (window exactly once)");
    const pp::Counters c = pp::snapshot();
    check(c.tasks == ec.tasks && c.gu_tasks == ec.tasks, "gu task counters");
    check(c.gu_targets == ec.targets && c.gu_multi_targets == ec.multi, "gu target counters");
    check(c.gu_lines == ec.lines && c.gu_bytes == ec.bytes && c.gu_bytes == c.gu_lines * 64, "gu line/byte counters");
    check(c.skip_no_next == ec.skip_no_next && c.skip_tmac == ec.skip_tmac && c.skip_null == ec.skip_null &&
              c.skip_late == ec.skip_late && c.skip_bounds == ec.skip_bounds,
          "gu skip counters");
    check(c.gu_lines > 0 && c.gu_multi_targets > 0, "gu activation nonzero");

    // Observe: no sink writes, identical would-be line set/counters, no issued counts.
    pp::Config obs = cfg;
    obs.mode = pp::Mode::Observe;
    pp::set_override(obs);
    const pp::LayerPlan oplan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> obs_all;
    for (int slot = 0; slot < Fixture::kRuns; ++slot) {
        for (int r0 = 0; r0 < Fixture::kNff; r0 += step) {
            const int r1 = std::min(Fixture::kNff, r0 + step);
            RecordingSink sink{&obs_all};
            pp::gu_task(oplan, slot, r0, r1, Fixture::kRuns, f.byp, f.runp, f.orderp, f.ex,
                        f.late, Fixture::kNff, Fixture::kGRow, Fixture::kURow, sink);
        }
    }
    check(obs_all.empty(), "observe never calls sink");
    const pp::Counters oc = pp::snapshot();
    check(oc.gu_lines == 0 && oc.gu_targets == 0 && oc.gu_bytes == 0, "observe issued zero");
    check(oc.would_gu_targets == ec.targets && oc.would_gu_multi_targets == ec.multi &&
              oc.would_gu_lines == ec.lines && oc.would_gu_bytes == ec.bytes,
          "observe would counters match on");
    check(oc.tasks == ec.tasks && oc.gu_tasks == ec.tasks, "observe task counters");

    // Reuse multiplicity depth: m=2 target gets multi_lines, m=1 gets base.
    check(pp::lines_for_uses(cfg, 2) == 4 && pp::lines_for_uses(cfg, 1) == 2, "gu multi depth");

    // Late/tmac/null target boundaries + skip observability.
    Fixture f2;
    f2.late[4] = 1;           // slot0 target1 -> run0 -> job4
    f2.ex[2].tmac_gate = f2.g[2]->p;  // slot0 target2 -> run3 -> job2
    f2.ex[1].gate = nullptr;  // slot1 target3 -> run1 -> job1
    pp::set_override(cfg);
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> rec2;
    for (int slot = 0; slot < Fixture::kRuns; ++slot) {
        for (int r0 = 0; r0 < Fixture::kNff; r0 += step) {
            const int r1 = std::min(Fixture::kNff, r0 + step);
            RecordingSink sink{&rec2};
            pp::gu_task(plan, slot, r0, r1, Fixture::kRuns, f2.byp, f2.runp, f2.orderp, f2.ex,
                        f2.late, Fixture::kNff, Fixture::kGRow, Fixture::kURow, sink);
        }
    }
    const pp::Counters bc = pp::snapshot();
    check(bc.skip_late > 0 && bc.skip_tmac > 0 && bc.skip_null > 0,
          "gu skip late/tmac/null observed");
    check(bc.skip_no_next > 0, "gu skip no-next observed");
    check(rec2.size() < all.size(), "gu skips reduce prefetch lines");
    // Bounds fallback.
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> empty;
    RecordingSink esink{&empty};
    pp::gu_task(plan, 0, 0, Fixture::kNff + 1, Fixture::kRuns, f2.byp, f2.runp, f2.orderp, f2.ex,
                f2.late, Fixture::kNff, Fixture::kGRow, Fixture::kURow, esink);
    pp::gu_task(plan, -1, 0, 1, Fixture::kRuns, f2.byp, f2.runp, f2.orderp, f2.ex, f2.late,
                Fixture::kNff, Fixture::kGRow, Fixture::kURow, esink);
    const pp::Counters sc = pp::snapshot();
    check(empty.empty() && sc.skip_bounds == 2, "gu bounds fallback no writes");

    // Guard disabled.
    pp::Config nogu = cfg;
    nogu.gu = false;
    pp::set_override(nogu);
    const pp::LayerPlan noplan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    RecordingSink nsink{&empty};
    pp::gu_task(noplan, 0, 0, step, Fixture::kRuns, f2.byp, f2.runp, f2.orderp, f2.ex, f2.late,
                Fixture::kNff, Fixture::kGRow, Fixture::kURow, nsink);
    check(empty.empty() && pp::snapshot().tasks == 0, "gu=0 disables and stays silent");
    pp::reset_override();
}

void test_down_targets() {
    Fixture f;
    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.window = 2;
    cfg.lines = 1;
    cfg.multi_lines = 3;
    cfg.multi_min = 3;
    cfg.budget_kib = 8;
    cfg.hint = pp::Hint::T1;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    const int step = 16;
    std::vector<std::uintptr_t> all;
    ExpectedCounter ec;
    for (int u = 0; u < Fixture::kRuns; ++u) {
        int targets[3];
        const int nt = pp::window_targets(u, Fixture::kRuns, cfg.window, targets);
        for (int r0 = 0; r0 < Fixture::kNembd; r0 += step) {
            const int r1 = std::min(Fixture::kNembd, r0 + step);
            std::vector<const std::uint8_t*> task;
            RecordingSink sink{&task};
            pp::down_task(plan, u, r0, r1, Fixture::kRuns, f.byp, f.runp, f.ex, f.late,
                          Fixture::kNembd, Fixture::kDRow, sink);
            ++ec.tasks;
            if (nt == 0) ++ec.skip_no_next;
            std::vector<std::uintptr_t> exp;
            for (int ti = 0; ti < nt; ++ti) {
                const int t = targets[ti];
                const int b = f.runp[t], e = f.runp[t + 1];
                const int job = f.byp[b];
                const auto& ex = f.ex[job];
                if (ex.tmac_down) {
                    ++ec.skip_tmac;
                    continue;
                }
                if (!ex.down) {
                    ++ec.skip_null;
                    continue;
                }
                const int uses = e - b;
                const int depth = pp::lines_for_uses(cfg, uses);
                ++ec.targets;
                if (uses >= cfg.multi_min) ++ec.multi;
                std::vector<std::uintptr_t> dl;
                reference_lines(reinterpret_cast<std::uintptr_t>(ex.down),
                                static_cast<std::size_t>(Fixture::kNembd) * Fixture::kDRow, Fixture::kDRow,
                                r0, r1, depth, pp::max_lines_for(cfg), dl);
                exp.insert(exp.end(), dl.begin(), dl.end());
                ec.lines += dl.size();
                ec.bytes += dl.size() * 64u;
            }
            check(task.size() == exp.size(), "down task line count vs reference");
            std::vector<std::uintptr_t> got;
            got.reserve(task.size());
            for (const auto* p : task) got.push_back(reinterpret_cast<std::uintptr_t>(p));
            check(got == exp, "down task exact addresses/order");
            all.insert(all.end(), got.begin(), got.end());
        }
    }
    std::set<std::uintptr_t> unique(all.begin(), all.end());
    check(unique.size() == all.size(), "down lines unique across runs/tasks");
    const pp::Counters c = pp::snapshot();
    check(c.tasks == ec.tasks && c.down_tasks == ec.tasks, "down task counters");
    check(c.down_targets == ec.targets && c.down_multi_targets == ec.multi, "down target counters");
    check(c.down_lines == ec.lines && c.down_bytes == ec.bytes && c.down_bytes == c.down_lines * 64,
          "down line/byte counters");
    check(c.down_lines > 0, "down activation nonzero");

    // Observe mirror.
    pp::Config obs = cfg;
    obs.mode = pp::Mode::Observe;
    pp::set_override(obs);
    const pp::LayerPlan oplan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> obs_all;
    for (int u = 0; u < Fixture::kRuns; ++u) {
        for (int r0 = 0; r0 < Fixture::kNembd; r0 += step) {
            const int r1 = std::min(Fixture::kNembd, r0 + step);
            RecordingSink sink{&obs_all};
            pp::down_task(oplan, u, r0, r1, Fixture::kRuns, f.byp, f.runp, f.ex, f.late,
                          Fixture::kNembd, Fixture::kDRow, sink);
        }
    }
    check(obs_all.empty(), "down observe never calls sink");
    const pp::Counters oc = pp::snapshot();
    check(oc.down_lines == 0 && oc.down_targets == 0, "down observe zero issued");
    check(oc.would_down_targets == ec.targets && oc.would_down_multi_targets == ec.multi &&
              oc.would_down_lines == ec.lines && oc.would_down_bytes == ec.bytes,
          "down observe would counters match on");

    // Skips and bounds.
    Fixture f2;
    f2.late[0] = 1;            // u0 target2 -> run2 -> job0
    f2.ex[2].tmac_down = f2.d[2]->p;  // u1 target3 -> run3 -> job2
    f2.ex[1].down = nullptr;   // u0 target1 -> run1 -> job1
    pp::set_override(cfg);
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> rec2;
    for (int u = 0; u < Fixture::kRuns; ++u) {
        for (int r0 = 0; r0 < Fixture::kNembd; r0 += step) {
            const int r1 = std::min(Fixture::kNembd, r0 + step);
            RecordingSink sink{&rec2};
            pp::down_task(plan, u, r0, r1, Fixture::kRuns, f2.byp, f2.runp, f2.ex, f2.late,
                          Fixture::kNembd, Fixture::kDRow, sink);
        }
    }
    const pp::Counters bc = pp::snapshot();
    check(bc.skip_late > 0 && bc.skip_tmac > 0 && bc.skip_null > 0, "down skips late/tmac/null");
    std::vector<const std::uint8_t*> none;
    RecordingSink ns{&none};
    pp::reset_telemetry();
    pp::down_task(plan, 0, 0, Fixture::kNembd + 1, Fixture::kRuns, f2.byp, f2.runp, f2.ex, f2.late,
                  Fixture::kNembd, Fixture::kDRow, ns);
    check(none.empty() && pp::snapshot().skip_bounds == 1, "down bounds fallback");
    pp::reset_override();
}

void test_wait_hidden() {
    Fixture f;
    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.lines = 2;
    cfg.multi_lines = 2;
    cfg.multi_min = 2;
    cfg.budget_kib = 4;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);
    check(plan.wait_requested(), "wait requested");

    // Already ready: no sink, no prefetch.
    {
        std::atomic<int> left{-1};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        int paused = 0;
        pp::wait_hidden(plan, 0, 0, 16, left, f.ex[0].down, true, 1, Fixture::kNembd, Fixture::kDRow,
                        [&] { ++paused; }, sink);
        const pp::Counters c = pp::snapshot();
        check(rec.empty() && paused == 0 && c.wait_ready == 1 && c.wait_events == 0 &&
                  c.wait_prefetched == 0 && c.wait_calls == 1,
              "wait ready path");
    }

    // Pending u=0: prefetch current down stripe once while waiting.
    {
        std::atomic<int> left{0};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        std::atomic<bool> entered{false};
        std::atomic<int> pauses{0};
        std::thread th([&] {
            pp::wait_hidden(plan, 0, 0, 16, left, f.ex[0].down, true, 2, Fixture::kNembd,
                            Fixture::kDRow, [&] {
                                pauses.fetch_add(1, std::memory_order_relaxed);
                                entered.store(true, std::memory_order_release);
                                std::this_thread::yield();
                            },
                            sink);
        });
        while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        th.join();
        const pp::Counters c = pp::snapshot();
        std::vector<std::uintptr_t> exp;
        reference_lines(reinterpret_cast<std::uintptr_t>(f.ex[0].down),
                        static_cast<std::size_t>(Fixture::kNembd) * Fixture::kDRow, Fixture::kDRow, 0, 16, 4,
                        pp::max_lines_for(cfg), exp);
        std::vector<std::uintptr_t> got;
        for (const auto* p : rec) got.push_back(reinterpret_cast<std::uintptr_t>(p));
        check(got == exp, "wait prefetch exact current stripe lines");
        check(c.wait_events == 1 && c.wait_prefetched == 1 && c.wait_lines == exp.size() &&
                  c.wait_bytes == exp.size() * 64 && c.wait_spins >= 1 && pauses.load() >= 1,
              "wait pending counters");
        check(c.wait_ready == 0 && c.wait_calls == 1, "wait pending call counters");
    }

    // u>0 covered by previous down iteration: no duplicate lines.
    {
        std::atomic<int> left{0};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        std::atomic<bool> entered{false};
        std::thread th([&] {
            pp::wait_hidden(plan, 1, 0, 16, left, f.ex[1].down, true, 2, Fixture::kNembd,
                            Fixture::kDRow, [&] {
                                entered.store(true, std::memory_order_release);
                                std::this_thread::yield();
                            },
                            sink);
        });
        while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        th.join();
        const pp::Counters c = pp::snapshot();
        check(rec.empty() && c.skip_wait_covered == 1 && c.wait_prefetched == 0 && c.wait_events == 1,
              "wait covered skips duplicate");
    }

    // cfg.down=false: u>0 is not covered, so wait prefetches current run.
    {
        pp::Config nw = cfg;
        nw.down = false;
        pp::set_override(nw);
        const pp::LayerPlan p2 = pp::make_layer_plan(true);
        std::atomic<int> left{0};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        std::atomic<bool> entered{false};
        std::thread th([&] {
            pp::wait_hidden(p2, 2, 0, 16, left, f.ex[2].down, true, 1, Fixture::kNembd,
                            Fixture::kDRow, [&] {
                                entered.store(true, std::memory_order_release);
                                std::this_thread::yield();
                            },
                            sink);
        });
        while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        th.join();
        const pp::Counters c = pp::snapshot();
        check(!rec.empty() && c.wait_prefetched == 1 && c.wait_lines == rec.size(),
              "wait down disabled prefetches current");
    }

    // Observe: no sink, would lines/events, actual spins counted, loop works.
    {
        pp::Config oc = cfg;
        oc.mode = pp::Mode::Observe;
        pp::set_override(oc);
        const pp::LayerPlan op = pp::make_layer_plan(true);
        std::atomic<int> left{0};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        std::atomic<bool> entered{false};
        std::thread th([&] {
            pp::wait_hidden(op, 0, 0, 16, left, f.ex[0].down, true, 2, Fixture::kNembd,
                            Fixture::kDRow, [&] {
                                entered.store(true, std::memory_order_release);
                                std::this_thread::yield();
                            },
                            sink);
        });
        while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        th.join();
        const pp::Counters c = pp::snapshot();
        check(rec.empty(), "observe wait no sink");
        check(c.would_wait_events == 1 && c.would_wait_lines > 0 &&
                  c.would_wait_bytes == c.would_wait_lines * 64 && c.wait_lines == 0 &&
                  c.wait_prefetched == 0 && c.wait_spins >= 1,
              "observe wait counters");
    }

    // wait=0: no prefetch but original wait behavior remains.
    {
        pp::Config nw = cfg;
        nw.wait = false;
        pp::set_override(nw);
        const pp::LayerPlan p2 = pp::make_layer_plan(true);
        std::atomic<int> left{0};
        pp::reset_telemetry();
        std::vector<const std::uint8_t*> rec;
        RecordingSink sink{&rec};
        std::atomic<bool> entered{false};
        std::thread th([&] {
            pp::wait_hidden(p2, 0, 0, 16, left, f.ex[0].down, true, 1, Fixture::kNembd,
                            Fixture::kDRow, [&] {
                                entered.store(true, std::memory_order_release);
                                std::this_thread::yield();
                            },
                            sink);
        });
        while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        th.join();
        const pp::Counters c = pp::snapshot();
        check(rec.empty() && c.skip_wait_disabled == 1 && c.wait_prefetched == 0,
              "wait disabled fallback");
    }
    pp::reset_override();
}

void test_wait_concurrency() {
    Fixture f;
    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.lines = 2;
    cfg.multi_lines = 2;
    cfg.budget_kib = 4;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);
    pp::reset_telemetry();
    constexpr int kThreads = 8;
    constexpr int kIters = 60;
    std::uint64_t total_sink_lines = 0;
    std::uint64_t calls = 0;
    for (int it = 0; it < kIters; ++it) {
        std::atomic<int> left{0};
        std::vector<std::vector<const std::uint8_t*>> recs(kThreads);
        std::atomic<int> started{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < kThreads; ++t) {
            ths.emplace_back([&, t] {
                RecordingSink sink{&recs[static_cast<std::size_t>(t)]};
                started.fetch_add(1, std::memory_order_release);
                pp::wait_hidden(plan, 0, 0, 16, left, f.ex[0].down, true, 2, Fixture::kNembd,
                                Fixture::kDRow, [] { std::this_thread::yield(); }, sink);
            });
        }
        while (started.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
        std::this_thread::yield();
        left.store(-1, std::memory_order_release);
        for (auto& th : ths) th.join();
        calls += kThreads;
        for (const auto& v : recs) total_sink_lines += v.size();
    }
    const pp::Counters c = pp::snapshot();
    check(c.wait_calls == calls, "wait stress call count");
    check(c.wait_ready + c.wait_events == calls, "wait stress ready/event conservation");
    check(c.wait_prefetched == c.wait_events, "wait stress pending always prefetches u0");
    check(c.wait_lines == total_sink_lines, "wait stress sink line conservation");
    check(c.wait_bytes == c.wait_lines * 64, "wait stress bytes");
    pp::reset_override();
}

void test_dispatch_concurrency_and_integrity() {
    Fixture f;
    pp::Config cfg;
    cfg.mode = pp::Mode::On;
    cfg.window = 2;
    cfg.lines = 2;
    cfg.multi_lines = 2;
    cfg.multi_min = 3;
    cfg.budget_kib = 4;
    cfg.hint = pp::Hint::T1;
    pp::set_override(cfg);
    const pp::LayerPlan plan = pp::make_layer_plan(true);

    // Quantify per-call expected lines once, then run concurrent On calls with
    // NullSink and assert exact conservation.
    pp::reset_telemetry();
    std::vector<const std::uint8_t*> one;
    RecordingSink rs{&one};
    pp::gu_task(plan, 0, 0, 16, Fixture::kRuns, f.byp, f.runp, f.orderp, f.ex, f.late,
                Fixture::kNff, Fixture::kGRow, Fixture::kURow, rs);
    const std::uint64_t gu_per_call = one.size();
    one.clear();
    pp::down_task(plan, 0, 0, 16, Fixture::kRuns, f.byp, f.runp, f.ex, f.late, Fixture::kNembd,
                  Fixture::kDRow, rs);
    const std::uint64_t dn_per_call = one.size();
    check(gu_per_call > 0 && dn_per_call > 0, "stress expected nonzero");

    pp::reset_telemetry();
    constexpr int kThreads = 16;
    constexpr int kIters = 400;
    std::vector<std::thread> ths;
    std::atomic<int> bad{0};
    for (int t = 0; t < kThreads; ++t) {
        ths.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                if (((i + t) & 1) == 0) {
                    pp::gu_task(plan, 0, 0, 16, Fixture::kRuns, f.byp, f.runp, f.orderp, f.ex,
                                f.late, Fixture::kNff, Fixture::kGRow, Fixture::kURow, pp::NullSink{});
                } else {
                    pp::down_task(plan, 0, 0, 16, Fixture::kRuns, f.byp, f.runp, f.ex, f.late,
                                  Fixture::kNembd, Fixture::kDRow, pp::NullSink{});
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    const pp::Counters c = pp::snapshot();
    const std::uint64_t total = static_cast<std::uint64_t>(kThreads) * kIters;
    const std::uint64_t gu_calls = total / 2;
    const std::uint64_t dn_calls = total - gu_calls;
    check(c.gu_tasks == gu_calls && c.down_tasks == dn_calls && c.tasks == total, "concurrent task counts");
    check(c.gu_lines == gu_calls * gu_per_call, "concurrent gu lines exact");
    check(c.down_lines == dn_calls * dn_per_call, "concurrent down lines exact");
    check(c.gu_bytes == c.gu_lines * 64 && c.down_bytes == c.down_lines * 64, "concurrent bytes exact");
    check(c.gu_targets == gu_calls * 2 && c.down_targets == dn_calls * 2,
          "concurrent targets exact");
    check(bad.load() == 0, "concurrent bad sink");

    // Read-only hardware prefetch leaves every weight buffer bit-identical.
    auto checksum = [&]() {
        std::uint64_t h = 1469598103934665603ull;
        auto mix = [&](const std::uint8_t* p, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 1099511628211ull;
            }
        };
        for (int j = 0; j < Fixture::kJobs; ++j) {
            mix(f.g[j]->p, static_cast<std::size_t>(Fixture::kNff) * Fixture::kGRow);
            mix(f.u[j]->p, static_cast<std::size_t>(Fixture::kNff) * Fixture::kURow);
            mix(f.d[j]->p, static_cast<std::size_t>(Fixture::kNembd) * Fixture::kDRow);
        }
        return h;
    };
    pp::reset_telemetry();
    const std::uint64_t before = checksum();
    pp::HardwareSink hw;
    for (int slot = 0; slot < Fixture::kRuns; ++slot) {
        for (int r0 = 0; r0 < Fixture::kNff; r0 += 16) {
            const int r1 = std::min(Fixture::kNff, r0 + 16);
            pp::gu_task(plan, slot, r0, r1, Fixture::kRuns, f.byp, f.runp, f.orderp, f.ex, f.late,
                        Fixture::kNff, Fixture::kGRow, Fixture::kURow, hw);
        }
    }
    for (int u = 0; u < Fixture::kRuns; ++u) {
        for (int r0 = 0; r0 < Fixture::kNembd; r0 += 16) {
            const int r1 = std::min(Fixture::kNembd, r0 + 16);
            pp::down_task(plan, u, r0, r1, Fixture::kRuns, f.byp, f.runp, f.ex, f.late,
                          Fixture::kNembd, Fixture::kDRow, hw);
        }
    }
    const pp::Counters hc = pp::snapshot();
    check(hc.gu_lines > 0 && hc.down_lines > 0, "hardware sink activation");
    check(checksum() == before, "hardware prefetch weight bytes unchanged");
    pp::reset_override();
}

}  // namespace

int main() {
    test_default_off_and_parser();
    test_override_trace_and_plan();
    test_planner();
    test_window_targets();
    test_gu_targets();
    test_down_targets();
    test_wait_hidden();
    test_wait_concurrency();
    test_dispatch_concurrency_and_integrity();
    pp::reset_override();
    if (g_fail != 0) {
        std::printf("cold_pages_contract: FAIL (%d)\n", g_fail);
        return 1;
    }
    std::printf("cold_pages_contract: PASS\n");
    return 0;
}
