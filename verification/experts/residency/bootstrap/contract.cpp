// Standalone host-only contract for the post-prefill expert residency
// bootstrap ordering candidate (inference/experts/residency/bootstrap).
// No CUDA, GPU, model weights, threads, or network required.

#include "inference/experts/residency/bootstrap/runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bs = moe_turbo::residency::bootstrap;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

struct FakeEntry {
    int il = 0;
    int e = 0;
    void* slot = nullptr;
};

void test_policy_parser() {
    {
        const bs::Config c = bs::parse_config(nullptr);
        CHECK(c.valid && !c.enabled() && c.mode == bs::Mode::off);
        CHECK(c.half_rows == 32 && c.min_rows == 1);
        const bs::Config off = bs::parse_config(" 0 ");
        CHECK(off.valid && !off.enabled());
        const bs::Config empty = bs::parse_config("  \t\n ");
        CHECK(empty.valid && !empty.enabled());
    }
    {
        const bs::Config order = bs::parse_config("1");
        CHECK(order.valid && order.ordering() && !order.observe_only());
        const bs::Config on = bs::parse_config("on,window=16,min_rows=4");
        CHECK(on.valid && on.ordering() && on.half_rows == 16 && on.min_rows == 4);
        const bs::Config obs = bs::parse_config("observe,half_rows=64");
        CHECK(obs.valid && obs.observe_only() && !obs.ordering() && obs.half_rows == 64);
        const bs::Config keys = bs::parse_config("window=8");
        CHECK(keys.valid && keys.ordering() && keys.half_rows == 8);
        const bs::Config full = bs::parse_config(" mode = order , half = 4096 , min_rows = 65536 ");
        CHECK(full.valid && full.ordering() && full.half_rows == 4096 && full.min_rows == 65536);
    }
    const char* bad[] = {
        "bogus", "1,bogus", "1,", ",1", "1,,window=8", "1,half_rows=0", "1,half_rows=4097",
        "1,min_rows=65537", "1,min_rows=-1", "1,half_rows=8x", "1,half_rows=999999999999999999999",
        "mode=order,mode=observe", "observe,window=", "1,=2",
    };
    for (const char* raw : bad) {
        const bs::Config c = bs::parse_config(raw);
        CHECK(!c.valid && !c.enabled() && c.mode == bs::Mode::off);
    }
    {
        const bs::Config before = bs::active_config();
        bs::ScopedConfigOverride guard(bs::parse_config("observe,window=12"));
        CHECK(bs::active_config().observe_only() && bs::active_config().half_rows == 12);
        const bs::Config after = bs::active_config();
        CHECK(after.half_rows == 12);
        (void)before;
    }
}

void test_observe_scores_and_reset() {
    bs::Config cfg = bs::parse_config("1,half_rows=4,min_rows=1");
    bs::BootstrapRuntime rt(cfg);
    CHECK(rt.active() && rt.state_bytes() == 0);
    rt.begin_prompt(40, 256);
    CHECK(rt.state_bytes() == 40u * 256u * bs::kCellBytes);
    CHECK(rt.state_bytes() <= bs::kMaxStateBytes);

    // Layer 0: rows 0..3 expert 5 (4 picks, epoch 0); rows 4..7 expert 9 (4 picks, epoch 1).
    const int32_t a[8] = {5, 1, 2, 3, 4, 6, 7, 8};
    const int32_t b[8] = {9, 1, 2, 3, 4, 6, 7, 8};
    for (int r = 0; r < 4; ++r) rt.observe_layer(0, 1, a, 8);
    for (int r = 0; r < 2; ++r) rt.observe_layer(0, 1, b, 8);
    // Further chunked rows append without resetting row coordinates.
    rt.observe_layer(0, 1, b, 8);
    rt.observe_layer(0, 1, b, 8);
    CHECK(rt.score(0, 5) == 4u >> 1);  // epoch 0 decayed once -> 2
    CHECK(rt.score(0, 9) == 4u);       // epoch 1 current -> 4
    // Expert 1 selected in both epochs: count 4 at epoch0, shift to 2 then +4=6 at epoch1.
    CHECK(rt.score(0, 1) == 6u);
    CHECK(rt.score(1, 5) == 0u);
    CHECK(rt.telemetry().requests == 1);

    // Finish without loan: end_prompt records NoLoanPath fallback and clears state.
    rt.end_prompt();
    CHECK(!rt.prompt_open());
    CHECK(rt.telemetry().fallback_calls == 1);
    CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::NoLoanPath)] == 1);
    CHECK(rt.score(0, 9) == 0u);

    // A second request sees no score from the first request.
    rt.begin_prompt(40, 256);
    CHECK(rt.score(0, 9) == 0u);
    const int32_t c[8] = {11, 1, 2, 3, 4, 6, 7, 8};
    rt.observe_layer(1, 1, c, 8);
    CHECK(rt.score(1, 11) == 1u);
    CHECK(rt.score(0, 11) == 0u);
    rt.abort_prompt();
    CHECK(rt.score(1, 11) == 0u);
}

void test_order_only_and_determinism() {
    bs::Config cfg = bs::parse_config("1,half_rows=8,min_rows=1");
    bs::BootstrapRuntime rt(cfg);
    rt.begin_prompt(40, 256);
    // Make expert (3,40) recent/strong, (1,10) old, (2,20) recent.
    std::vector<int32_t> ids(16, 0);
    ids[0] = 40;
    ids[8] = 10;
    std::vector<int32_t> ids2(8, 0);
    ids2[0] = 20;
    rt.observe_layer(3, 1, ids.data(), 8);
    for (int r = 0; r < 8; ++r) rt.observe_layer(1, 1, ids.data() + 8, 8);  // epoch0 then 8 rows -> decay
    for (int r = 0; r < 4; ++r) rt.observe_layer(2, 1, ids2.data(), 8);
    // Scores: (3,40) row0 epoch0, now epoch1 (rows=1? layer3 rows=1 now_epoch0 -> score1)
    // layer1 rows=8 -> epoch1; (1,10) at rows 0..7 epoch0 count8 -> shifted to 4.
    // layer2 rows=4 -> epoch0; (2,20) count4.
    // Use unobserved entries first to verify stable ties and full permutation preservation.
    std::vector<FakeEntry> base;
    int slots[6] = {};
    const int pairs[6][2] = {{0, 1}, {2, 20}, {1, 10}, {5, 5}, {3, 40}, {4, 6}};
    for (int i = 0; i < 6; ++i) {
        base.push_back({pairs[i][0], pairs[i][1], &slots[i]});
    }
    const std::vector<FakeEntry> before = base;
    CHECK(rt.reorder_loan_entries(base));
    // Same multiset and unchanged slot pairing.
    for (const FakeEntry& e : before) {
        bool found = false;
        for (const FakeEntry& got : base) {
            if (got.il == e.il && got.e == e.e && got.slot == e.slot) found = true;
        }
        CHECK(found);
    }
    CHECK(base.size() == before.size());
    // Scores: (1,10)=8, (2,20)=4, (3,40)=1, then zero ties keep baseline order.
    CHECK(rt.score(2, 20) == 4u);
    CHECK(rt.score(1, 10) == 8u);
    CHECK(rt.score(3, 40) == 1u);
    CHECK(base[0].il == 1 && base[0].e == 10);
    CHECK(base[1].il == 2 && base[1].e == 20);
    CHECK(base[2].il == 3 && base[2].e == 40);
    CHECK(base[3].il == 0 && base[3].e == 1);  // zero-score ties keep baseline order
    CHECK(base[4].il == 5 && base[4].e == 5);
    CHECK(base[5].il == 4 && base[5].e == 6);
    const bs::Telemetry& t = rt.telemetry();
    CHECK(t.plans == 1 && t.applied == 1 && t.planned_entries == 6 && t.planned_moved > 0);
    CHECK(t.applied_entries == 6 && t.applied_moved == t.planned_moved);
    CHECK(t.applied_first_batch == t.planned_moved);  // all entries fit first 64
    CHECK(t.last_before_fnv != t.last_after_fnv);
    CHECK(t.last_rows == 8 && t.last_picks > 0 && t.last_distinct > 0);

    // Determinism: rerun exact same sequence in a fresh runtime -> identical order/digest.
    bs::BootstrapRuntime rt2(cfg);
    rt2.begin_prompt(40, 256);
    rt2.observe_layer(3, 1, ids.data(), 8);
    for (int r = 0; r < 8; ++r) rt2.observe_layer(1, 1, ids.data() + 8, 8);
    for (int r = 0; r < 4; ++r) rt2.observe_layer(2, 1, ids2.data(), 8);
    std::vector<FakeEntry> again = before;
    CHECK(rt2.reorder_loan_entries(again));
    CHECK(again.size() == base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        CHECK(again[i].il == base[i].il && again[i].e == base[i].e && again[i].slot == base[i].slot);
    }
    CHECK(rt2.telemetry().last_after_fnv == rt.telemetry().last_after_fnv);

    // Second call in the same request is refused as AlreadyConsumed.
    CHECK(!rt.reorder_loan_entries(base));
    CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::AlreadyConsumed)] == 1);
}

void test_observe_mode_and_fallbacks() {
    {
        bs::Config cfg = bs::parse_config("observe,half_rows=8");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> e = {{0, 7, nullptr}, {0, 8, nullptr}};
        const auto saved = e;
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(e[0].e == saved[0].e && e[1].e == saved[1].e);  // unchanged
        CHECK(rt.telemetry().observe_plans == 1 && rt.telemetry().applied == 0);
        CHECK(rt.telemetry().planned_moved == 0);  // already first; no movement
        rt.end_prompt();
    }
    {
        bs::Config cfg = bs::parse_config("1");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        std::vector<FakeEntry> e = {{0, 1, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::NoPromptData)] == 1);
    }
    {
        bs::Config cfg = bs::parse_config("1,min_rows=4");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> e = {{0, 7, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::RowsBelowMin)] == 1);
    }
    {
        bs::Config cfg = bs::parse_config("1");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> empty;
        CHECK(!rt.reorder_loan_entries(empty));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::EmptyEntries)] == 1);
    }
    {
        bs::Config cfg = bs::parse_config("1");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(49, 256);  // > kMaxLayers
        std::vector<FakeEntry> e = {{0, 1, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::ShapeUnsupported)] == 1);
    }
    {
        bs::Config cfg = bs::parse_config("1");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> e = {{1, 8, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::AllZeroScore)] == 1);
    }
    {
        bs::Config cfg = bs::parse_config("1");
        bs::BootstrapRuntime rt(cfg);
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> e = {{40, 0, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().fallback_reason[static_cast<size_t>(bs::Bypass::ShapeUnsupported)] == 1);
    }
    {
        bs::Config off = bs::parse_config("0");
        bs::BootstrapRuntime rt(off);
        CHECK(!rt.active());
        rt.begin_prompt(40, 256);
        int32_t id = 7;
        rt.observe_layer(0, 1, &id, 1);
        std::vector<FakeEntry> e = {{0, 7, nullptr}};
        CHECK(!rt.reorder_loan_entries(e));
        CHECK(rt.telemetry().requests == 0 && rt.telemetry().fallback_calls == 0);
    }
}

void test_first_batch_and_report() {
    bs::Config cfg = bs::parse_config("1,half_rows=64");
    bs::BootstrapRuntime rt(cfg);
    rt.begin_prompt(40, 256);
    // 100 entries: expert 99 of layer 0 observed; earlier entries low/zero.
    std::vector<FakeEntry> e;
    for (int i = 0; i < 100; ++i) e.push_back({0, i, nullptr});
    int32_t ids[8] = {99, -1, -1, -1, -1, -1, -1, -1};
    rt.observe_layer(0, 1, ids, 8);
    CHECK(rt.reorder_loan_entries(e));
    CHECK(e[0].e == 99);
    // 99 moves into position 0 shifts the preceding entries within first 64; positions 64..99
    // shift by one too => 100 moved entries, first 64 all changed.
    CHECK(rt.telemetry().planned_moved == 100);
    CHECK(rt.telemetry().planned_first_batch == 64);
    CHECK(rt.telemetry().applied_moved == 100);
    CHECK(rt.telemetry().applied_first_batch == 64);
    char line[1024];
    rt.render_report(line, sizeof(line));
    CHECK(std::strstr(line, "mode=order") != nullptr);
    CHECK(std::strstr(line, "state_bytes=81920") != nullptr);
    CHECK(std::strstr(line, "applied=1") != nullptr);
    CHECK(std::strstr(line, "fallbacks={}") != nullptr);
    rt.end_prompt();
    rt.render_report(line, sizeof(line));
    CHECK(std::strstr(line, "requests=1") != nullptr);
}

}  // namespace

int main() {
    test_policy_parser();
    test_observe_scores_and_reset();
    test_order_only_and_determinism();
    test_observe_mode_and_fallbacks();
    test_first_batch_and_report();
    if (g_failures != 0) {
        std::fprintf(stderr, "residency_bootstrap_contract: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("residency_bootstrap_contract: PASS\n");
    return 0;
}
