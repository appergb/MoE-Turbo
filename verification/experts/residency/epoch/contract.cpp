// Standalone host C++20 contract & multi-threaded adversarial determinism tests for
// inference/experts/residency/epoch/ (no CUDA, GPU, model weights, or network required).

#include "inference/experts/residency/epoch/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ep = moe_turbo::residency::epoch;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

struct VectorDigestSink {
    std::vector<std::string>* lines = nullptr;

    void write_line(const char* line) const noexcept {
        if (!lines || !line) return;
        try {
            lines->emplace_back(line);
        } catch (...) {
        }
    }
};

static_assert(ep::DigestSink<VectorDigestSink>);

void test_env_parser() {
    // Default / off forms
    {
        const ep::Config c0 = ep::parse_config(nullptr);
        CHECK(c0.valid && !c0.enabled() && !c0.gate_active() && c0.mode == ep::Mode::off);
        const ep::Config c1 = ep::parse_config("");
        CHECK(c1.valid && !c1.enabled());
        const ep::Config c2 = ep::parse_config("   \t\n ");
        CHECK(c2.valid && !c2.enabled());
        const ep::Config c3 = ep::parse_config("0");
        CHECK(c3.valid && !c3.enabled());
        const ep::Config c4 = ep::parse_config("off");
        CHECK(c4.valid && !c4.enabled());
        const ep::Config c5 = ep::parse_config("mode=false,digest=2");
        CHECK(c5.valid && !c5.enabled() && c5.digest == ep::DigestLevel::none);
    }

    // Gated defaults
    {
        const ep::Config c = ep::parse_config("1");
        CHECK(c.valid && c.enabled() && c.gate_active() && !c.observe_only());
        CHECK(c.loan_batches == 1);
        CHECK(c.loan_init == 0);
        CHECK(c.swap_lag == 1);
        CHECK(c.init_experts == 0);
        CHECK(c.pool_mib == 0);
        CHECK(!c.strict_init);
        CHECK(c.digest == ep::DigestLevel::none);
    }

    // Observe mode defaults digest to per_epoch
    {
        const ep::Config c = ep::parse_config("observe");
        CHECK(c.valid && c.enabled() && !c.gate_active() && c.observe_only());
        CHECK(c.digest == ep::DigestLevel::per_epoch);
        CHECK(c.digest_boundaries() && c.digest_per_epoch());

        const ep::Config c1 = ep::parse_config("OBS,digest=1");
        CHECK(c1.valid && c1.observe_only() && c1.digest == ep::DigestLevel::boundaries);
        CHECK(c1.digest_boundaries() && !c1.digest_per_epoch());
    }

    // Full override & aliases
    {
        const ep::Config c = ep::parse_config(
            " 1 , loan = 3 , loan_init = 2 , lag = 4 , init = 1920 , pool = 4096 , strict = 1 , trace = 2 ");
        CHECK(c.valid && c.gate_active());
        CHECK(c.loan_batches == 3);
        CHECK(c.loan_init == 2);
        CHECK(c.swap_lag == 4);
        CHECK(c.init_experts == 1920);
        CHECK(c.pool_mib == 4096);
        CHECK(c.strict_init);
        CHECK(c.digest == ep::DigestLevel::per_epoch);
    }

    // Key-only implies gated
    {
        const ep::Config c = ep::parse_config("loan_batches=2,swap_lag=2,digest=1");
        CHECK(c.valid && c.gate_active() && c.loan_batches == 2 && c.swap_lag == 2 &&
              c.digest == ep::DigestLevel::boundaries);
    }

    // Fail-closed malformed / out-of-range inputs
    const char* bad_inputs[] = {
        "bogus",
        "1,bogus",
        "1,,lag=2",
        ",1",
        "1,",
        "1,unknown=1",
        "1,lag=",
        "1,=2",
        "1,loan_batches=0",
        "1,loan_batches=65",
        "1,loan_init=65",
        "1,swap_lag=0",
        "1,swap_lag=9",
        "1,init_experts=65537",
        "1,pool_mib=131073",
        "1,strict_init=maybe",
        "1,digest=3",
        "1,lag=-1",
        "1,lag=99999999999999999999999",
        "1,mode=invalid",
    };
    for (const char* bad : bad_inputs) {
        const ep::Config c = ep::parse_config(bad);
        CHECK(!c.valid && !c.enabled() && !c.gate_active() && c.mode == ep::Mode::off);
    }

    // RAII override nesting
    {
        const ep::Config before = ep::active_config();
        ep::Config custom{};
        custom.mode = ep::Mode::gated;
        custom.swap_lag = 3;
        {
            ep::ScopedEnvOverride guard1(custom);
            CHECK(ep::active_config().gate_active() && ep::active_config().swap_lag == 3);
            ep::Config inner{};
            inner.mode = ep::Mode::observe;
            inner.digest = ep::DigestLevel::boundaries;
            {
                ep::ScopedEnvOverride guard2(inner);
                CHECK(ep::active_config().observe_only() &&
                      ep::active_config().digest == ep::DigestLevel::boundaries);
            }
            CHECK(ep::active_config().gate_active() && ep::active_config().swap_lag == 3);
        }
        CHECK(ep::active_config().mode == before.mode && ep::active_config().swap_lag == before.swap_lag);
    }
}

void test_budget_policy_and_invariants() {
    // Grain alignment
    CHECK(ep::align_up_grain(0, 2u << 20) == 0);
    CHECK(ep::align_up_grain(1, 2u << 20) == (2u << 20));
    CHECK(ep::align_up_grain(4u << 20, 2u << 20) == (4u << 20));
    CHECK(ep::align_up_grain((4u << 20) + 1, 2u << 20) == (6u << 20));
    CHECK(ep::align_up_grain(SIZE_MAX - 1, 4096) == SIZE_MAX - 1);  // overflow safe

    // Off & observe produce no budget clamps
    {
        const ep::Config off = ep::parse_config("0");
        const auto d0 = ep::plan_initial_budget(off, 10240, false, 2u << 20);
        CHECK(!d0.clamp_init_experts && !d0.clamp_pool_bytes);

        const ep::Config obs = ep::parse_config("observe,init=1920,pool=4096");
        const auto d1 = ep::plan_initial_budget(obs, 10240, false, 2u << 20);
        CHECK(!d1.clamp_init_experts && !d1.clamp_pool_bytes);
    }

    // Gated with init_experts & pool_mib; respects explicit STRATA_GPU_EXPERTS
    {
        const ep::Config cfg = ep::parse_config("1,init=1920,pool=4096");
        const auto d = ep::plan_initial_budget(cfg, 10240, /*expert_cap_explicit=*/false, 2u << 20);
        CHECK(d.clamp_init_experts && d.effective_init_experts == 1920);
        CHECK(d.clamp_pool_bytes && d.effective_pool_bytes == (std::size_t(4096) << 20));

        const auto d_cap = ep::plan_initial_budget(cfg, 10240, /*expert_cap_explicit=*/true, 2u << 20);
        CHECK(!d_cap.clamp_init_experts);
        CHECK(d_cap.clamp_pool_bytes);

        const auto d_small = ep::plan_initial_budget(cfg, 500, false, 2u << 20);
        CHECK(d_small.clamp_init_experts && d_small.effective_init_experts == 500);
    }

    // Validation: graceful fallback vs strict_init
    {
        const ep::Config soft = ep::parse_config("1,init=1920,pool=4096,strict=0");
        const auto v_ok = ep::validate_initial_budget(soft, 1920, 1920, 4096ULL << 20, 4096ULL << 20);
        CHECK(!v_ok.experts_short && !v_ok.pool_short && !v_ok.should_throw);

        const auto v_short = ep::validate_initial_budget(soft, 1920, 1800, 4096ULL << 20, 3800ULL << 20);
        CHECK(v_short.experts_short && v_short.pool_short && !v_short.should_throw);

        const ep::Config strict = ep::parse_config("1,init=1920,pool=4096,strict=1");
        const auto v_strict = ep::validate_initial_budget(strict, 1920, 1800, 4096ULL << 20, 4096ULL << 20);
        CHECK(v_strict.experts_short && !v_strict.pool_short && v_strict.should_throw);
    }

    // Total order tie-breaking for shrink_cache
    {
        struct Held {
            float recent;
            int64_t prior;
            int il;
            int e;
        };
        std::vector<Held> a = {
            {0.f, 10, 3, 5}, {0.f, 10, 1, 9}, {0.f, 10, 1, 2}, {2.f, 1, 9, 9}, {0.f, 20, 8, 1},
        };
        std::vector<Held> b(a.rbegin(), a.rend());
        std::sort(a.begin(), a.end(), ep::strict_held_higher<Held>);
        std::sort(b.begin(), b.end(), ep::strict_held_higher<Held>);
        CHECK(a.size() == b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            CHECK(a[i].il == b[i].il && a[i].e == b[i].e);
        }
        CHECK(a[0].recent == 2.f);
        CHECK(a[1].prior == 20);
        CHECK(a[2].il == 1 && a[2].e == 2);
        CHECK(a[3].il == 1 && a[3].e == 9);
        CHECK(a[4].il == 3 && a[4].e == 5);
    }

    // CPU/GPU index invariant checker
    {
        uint8_t dummy_vram[64]{};
        uint8_t zero_slot[16]{};
        const void* host[4] = {&dummy_vram[0], nullptr, &dummy_vram[16], nullptr};
        uint8_t coming[4] = {0, 1, 0, 0};
        const void* gpu[4] = {&dummy_vram[0], nullptr, &dummy_vram[16], nullptr};
        const void* zgpu[4] = {&dummy_vram[0], &zero_slot[0], &dummy_vram[16], &zero_slot[0]};

        const auto ok = ep::verify_residency_invariants(host, coming, 4, 2, 1, gpu, zgpu, &zero_slot[0]);
        CHECK(ok.ok && ok.counted_cached == 2 && ok.counted_coming == 1);

        // Inject overlap bug
        coming[0] = 1;
        const auto bad_ov = ep::verify_residency_invariants(host, coming, 4, 2, 2, gpu, zgpu, &zero_slot[0]);
        CHECK(!bad_ov.ok && bad_ov.overlap_count == 1);
        coming[0] = 0;

        // Inject GPU zslot desync
        zgpu[1] = nullptr;
        const auto bad_z = ep::verify_residency_invariants(host, coming, 4, 2, 1, gpu, zgpu, &zero_slot[0]);
        CHECK(!bad_z.ok && bad_z.gpu_zslot_mismatches == 1);
    }
}

void test_epoch_schedule_unit() {
    // 1. Loan batch schedule (loan_init=0, loan_batches=1, 200 entries -> 4 batches of 64,64,64,8)
    {
        const ep::Config cfg = ep::parse_config("1,loan_batches=1,loan_init=0,swap_lag=2");
        ep::BasicResidencyEpochRuntime<ep::NullDigestSink> rt(cfg);

        rt.on_loan_begin(200, 64, 0x1234ULL);
        CHECK(rt.schedule().loan().active);
        CHECK(rt.schedule().loan().total_batches == 4);

        // Epoch 1 (tick 0: Token #1 immediately after end_read): 0 batches allowed
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 0);
        CHECK(rt.loan_entry_limit(false) == 0);
        CHECK(!rt.should_wait_for_loan(false, 0));

        // Epoch 2 (tick 1): 1 batch (64 entries) allowed
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 1);
        CHECK(rt.loan_entry_limit(false) == 64);
        CHECK(rt.should_wait_for_loan(false, 0));
        // Repeated mid-epoch check after publishing 64 is strictly idempotent (false)
        CHECK(!rt.should_wait_for_loan(false, 64));

        // Epoch 3 (tick 2): 2 batches (128)
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 2 && rt.loan_entry_limit(false) == 128);

        // Epoch 4 (tick 3): 3 batches (192)
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 3 && rt.loan_entry_limit(false) == 192);

        // Epoch 5 (tick 4): 4 batches (200)
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 4 && rt.loan_entry_limit(false) == 200);
        CHECK(rt.should_wait_for_loan(false, 192));
        CHECK(!rt.should_wait_for_loan(false, 200));

        // Forced wait=true always permits all batches immediately
        rt.on_loan_begin(200, 64, 0x5678ULL);
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 0);
        CHECK(rt.loan_batch_limit(true) == 4);
        CHECK(rt.loan_entry_limit(true) == 200);

        {
            auto drain = rt.force_drain_scope();
            CHECK(rt.is_force_drain());
            CHECK(rt.loan_batch_limit(false) == 4);
        }
        CHECK(!rt.is_force_drain());
        CHECK(rt.loan_batch_limit(false) == 0);
        rt.on_loan_finished(true);
        CHECK(!rt.schedule().loan().active);
    }

    // 2. Custom loan_init=1, loan_batches=2
    {
        const ep::Config cfg = ep::parse_config("1,loan_init=1,loan_batches=2");
        ep::BasicResidencyEpochRuntime<ep::NullDigestSink> rt(cfg);
        rt.on_loan_begin(200, 64, 0x9999ULL);
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 1 && rt.loan_entry_limit(false) == 64);
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 3 && rt.loan_entry_limit(false) == 192);
        rt.begin_verify_epoch();
        CHECK(rt.loan_batch_limit(false) == 4 && rt.loan_entry_limit(false) == 200);
    }

    // 3. Swap lag=2 & next-epoch async rank prediction
    {
        const ep::Config cfg = ep::parse_config("1,swap_lag=2");
        ep::BasicResidencyEpochRuntime<ep::NullDigestSink> rt(cfg);

        rt.begin_verify_epoch();  // epoch 1
        rt.on_swap_dispatched(0);  // commit_epoch = 3
        CHECK(!rt.is_swap_due(0));
        CHECK(!rt.will_swap_commit_next_epoch(0));  // next_epoch = 2 < 3

        rt.begin_verify_epoch();  // epoch 2
        CHECK(!rt.is_swap_due(0));
        CHECK(rt.will_swap_commit_next_epoch(0));   // next_epoch = 3 >= 3
        rt.on_swap_dispatched(1);  // commit_epoch = 4
        CHECK(!rt.will_swap_commit_next_epoch(1));  // next_epoch = 3 < 4

        {
            auto drain = rt.force_drain_scope();
            CHECK(rt.is_swap_due(0) && rt.is_swap_due(1));
        }
        CHECK(!rt.is_swap_due(0) && !rt.is_swap_due(1));

        rt.begin_verify_epoch();  // epoch 3
        CHECK(rt.is_swap_due(0));
        CHECK(!rt.is_swap_due(1));
        rt.on_swap_committed(0, false);

        rt.begin_verify_epoch();  // epoch 4
        CHECK(rt.is_swap_due(1));
        rt.on_swap_committed(1, false);
        CHECK(rt.stats().swaps_dispatched == 2 && rt.stats().swaps_committed == 2);
    }
}

void test_residency_digest_and_mtres() {
    struct MockLayer {
        std::vector<uint8_t*> slot;
    };
    uint8_t arena[4096]{};
    std::vector<MockLayer> layers(2);
    layers[0].slot.assign(4, nullptr);
    layers[1].slot.assign(4, nullptr);
    layers[0].slot[1] = arena + 64;
    layers[1].slot[3] = arena + 128;
    std::vector<uint8_t> coming(8, 0);
    coming[0 * 4 + 2] = 1;

    const ep::ResidencyDigest d1 = ep::compute_residency_digest(layers, 4, arena, coming.data(), coming.size());
    // Reference FNV-1a matching Engine::fill_expert_cache()
    uint64_t ref_set = ep::kFnvOffsetBasis;
    for (uint32_t v : {0u, 1u, 1u, 3u}) ref_set = (ref_set ^ v) * ep::kFnvPrime;
    CHECK(d1.cached == 2 && d1.coming == 1);
    CHECK(d1.set_fnv == ref_set);

    // Swap physical offsets of the same resident set: set_fnv stays equal, slot_fnv changes!
    layers[0].slot[1] = arena + 128;
    layers[1].slot[3] = arena + 64;
    const ep::ResidencyDigest d2 = ep::compute_residency_digest(layers, 4, arena, coming.data(), coming.size());
    CHECK(d2.set_fnv == d1.set_fnv);
    CHECK(d2.slot_fnv != d1.slot_fnv);

    // MTRES output formatting via injected VectorDigestSink
    std::vector<std::string> lines;
    const ep::Config cfg = ep::parse_config("1,digest=2");
    ep::BasicResidencyEpochRuntime<VectorDigestSink> rt(cfg, VectorDigestSink{&lines});
    rt.emit_init_digest(layers, 4, arena, coming.data(), coming.size(), 4096, 3900);
    rt.begin_verify_epoch();
    rt.emit_epoch_digest(layers, 4, arena, coming.data(), coming.size(), 16384, 8, 64, 128);
    rt.emit_summary_digest(layers, 4, arena, coming.data(), coming.size());
    CHECK(lines.size() == 3);
    CHECK(lines[0].rfind("MTRES kind=init ", 0) == 0);
    CHECK(lines[1].rfind("MTRES kind=epoch ", 0) == 0);
    CHECK(lines[2].rfind("MTRES kind=summary ", 0) == 0);
}

// ============================================================================
// Multi-threaded adversarial timing simulation of PolyStrata Engine residency
// (40 layers x 256 experts = 10,240 experts, real loan_worker + swap follower
//  + async_ranker + d_slots/d_zslots GPU mirrors).
// ============================================================================
struct TimingProfile {
    int loan_batch_us = 0;      // per-batch delay inside loan_ret_.worker
    int swap_copy_us = 0;       // per-swap delay inside follower_
    int main_pre_eval_us = 0;   // delay between end_read() and Token #1 eval
    int main_verify_us = 0;     // simulated GPU+CPU verify latency per epoch
    int pre_eval_wait_batches = 0;  // if > 0, main waits until worker records >= N batches before Token #1
    int fail_loan_at_batch = -1;
    int fail_swap_at_count = -1;
};

struct SimResult {
    std::vector<uint64_t> epoch_set_fnv;
    std::vector<uint64_t> epoch_slot_fnv;
    std::vector<uint64_t> epoch_coming_fnv;
    std::vector<uint32_t> epoch_cached;
    std::vector<std::string> mtres_lines;
    int64_t async_rank_hits = 0;
    int64_t async_rank_misses = 0;
    ep::Stats stats{};
    bool all_invariants_ok = true;
    bool saw_swap_error = false;
};

struct SimLayer {
    std::vector<uint8_t*> slot;
    int trade = 0;
};

struct SimSwapSlot {
    enum { kFree = 0, kAsked = 1, kSent = 2 };
    std::atomic<int> at{kFree};
    std::atomic<bool> event_ready{false};
    int il = -1;
    int e = -1;
    uint8_t* slot = nullptr;
};

struct SimLoanEntry {
    int il = 0;
    int e = 0;
    uint8_t* slot = nullptr;
};

struct SimSwapPair {
    int in_il = -1, in_e = 0, out_il = -1, out_e = 0;
    float gain = 0.f;
};

class SimulatedResidencyEngine {
public:
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;
    static constexpr int kTotal = kLayers * kExperts;
    static constexpr int kInitExperts = 1920;
    static constexpr int kLoanBatch = 64;
    static constexpr int kSwaps = 64;
    static constexpr int kTradesPerRound = 16;
    static constexpr float kSwapHalf = 32.0f;
    static constexpr float kSwapMin = 2.0f;

    SimulatedResidencyEngine(const ep::Config& cfg, TimingProfile timing, std::vector<std::string>* sink_out)
        : timing_(timing),
          arena_(static_cast<std::size_t>(kTotal) * 16u, 0),
          zero_slot_(16, 0),
          layers_(kLayers),
          coming_(kTotal, 0),
          recent_(kTotal, 0.0f),
          prior_(kTotal, 0),
          d_slots_(kTotal, nullptr),
          d_zslots_(kTotal, zero_slot_.data()),
          swaps_(kSwaps) {
        if (cfg.enabled()) {
            rt_ = std::make_unique<ep::BasicResidencyEpochRuntime<VectorDigestSink>>(
                cfg, VectorDigestSink{sink_out});
        }
        for (int il = 0; il < kLayers; ++il) {
            layers_[il].slot.assign(kExperts, nullptr);
            layers_[il].trade = (il % 4 == 0) ? 1 : 0;  // 2 slot-size classes
        }
        for (int i = 0; i < kTotal; ++i) {
            prior_[i] = static_cast<int64_t>((i * 2654435761u) & 0xffu);
        }
        // Deterministic initial cache: first kInitExperts in round-robin across layers
        for (int n = 0; n < kInitExperts; ++n) {
            const int il = n % kLayers;
            const int e = n / kLayers;
            uint8_t* ptr = arena_.data() + static_cast<std::size_t>(n) * 16u;
            layers_[il].slot[e] = ptr;
            ++cached_;
        }
        exp_at_ = static_cast<std::size_t>(kInitExperts) * 16u;
        sync_gpu_tables();
        start_threads();
    }

    ~SimulatedResidencyEngine() { shutdown(); }

    void shutdown() {
        if (stopped_) return;
        stopped_ = true;
        stop_async_ranker();
        if (follower_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(swap_mu_);
                swap_quit_ = true;
            }
            swap_cv_.notify_all();
            follower_.join();
        }
        finish_async_loan_return(/*wait=*/true);
    }

    // Simulate prefill borrowing VRAM (shrink_cache) and starting async loan return in end_read()
    void prefill_borrow_and_end_read(int borrow_count) {
        settle_swaps(/*drain_loan=*/true);
        // Evict `borrow_count` experts from the end of arena_ (deterministic)
        std::vector<SimLoanEntry> entries;
        entries.reserve(static_cast<std::size_t>(borrow_count));
        for (int il = kLayers - 1; il >= 0 && static_cast<int>(entries.size()) < borrow_count; --il) {
            for (int e = kExperts - 1; e >= 0 && static_cast<int>(entries.size()) < borrow_count; --e) {
                uint8_t*& s = layers_[il].slot[e];
                if (!s) continue;
                entries.push_back({il, e, s});
                s = nullptr;
                --cached_;
            }
        }
        // Return in deterministic usage-descending order (reverse of eviction here)
        std::reverse(entries.begin(), entries.end());
        for (const auto& le : entries) {
            coming_[static_cast<std::size_t>(le.il) * kExperts + static_cast<std::size_t>(le.e)] = 1;
        }
        begin_async_loan_return(std::move(entries));
        if (timing_.pre_eval_wait_batches > 0) {
            while (loan_recorded_.load(std::memory_order_acquire) <
                       static_cast<std::size_t>(timing_.pre_eval_wait_batches) &&
                   !loan_done_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        if (timing_.main_pre_eval_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(timing_.main_pre_eval_us));
        }
    }

    // Run one decode/verify iteration (rows=1 for Token #1, rows=8 for verify window)
    bool verify_step(int rows, int64_t pos, uint32_t step_seed, SimResult& out) {
        if (rt_) rt_->begin_verify_epoch();

        // Single-stream Engine::run() residency commit boundary
        if (rt_ && rt_->gate_active()) {
            settle_swaps_for_epoch();
            if (!loan_active()) {
                follow(rows);
            }
        } else {
            // Stock Engine::run() with STRATA_POLY_CUDA_AGG_ASYNC_RETURN=1:
            // settle_swaps(false) drains swap_st_ and polls finish_async_loan_return(false)
            settle_swaps(/*drain_loan=*/false);
            if (!loan_active()) {
                follow(rows);
            }
        }

        // Emulate redundant second Engine::run():35428 finish_async_loan_return(false) right before card_moe()
        finish_async_loan_return(/*wait=*/false);

        // Emulate card_moe(): update GPU d_slots_ and d_zslots_ atomically before layer execution
        sync_gpu_tables();

        // Check CPU/GPU index consistency invariants
        if (!check_invariants()) out.all_invariants_ok = false;

        // Record epoch residency snapshot
        const ep::ResidencyDigest d = ep::compute_residency_digest(
            layers_, kExperts, arena_.data(), coming_.data(), coming_.size());
        out.epoch_set_fnv.push_back(d.set_fnv);
        out.epoch_slot_fnv.push_back(d.slot_fnv);
        out.epoch_coming_fnv.push_back(d.coming_fnv);
        out.epoch_cached.push_back(d.cached);
        if (rt_) {
            rt_->emit_epoch_digest(layers_, kExperts, arena_.data(), coming_.data(), coming_.size(),
                                   pos, rows, loan_published_, loan_entries_.size());
        }

        // Simulate GPU+CPU layer compute overlap while background workers run
        if (timing_.main_verify_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(timing_.main_verify_us));
        }

        // Fold deterministic synthetic router usage counts (8 routed experts/row across 40 layers)
        for (int il = 0; il < kLayers; ++il) {
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < 4; ++k) {
                    const uint32_t h = (step_seed * 2654435761u) ^ (static_cast<uint32_t>(il) * 40503u) ^
                                       (static_cast<uint32_t>(r) * 12289u) ^ (static_cast<uint32_t>(k) * 7919u);
                    // Skew toward a hot subset outside initial cache so swaps actively trigger!
                    const int e = (k < 2) ? static_cast<int>(50 + (h % 80)) : static_cast<int>(h % kExperts);
                    recent_[static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e)] += 1.0f;
                }
            }
        }

        // Kick overlapped async ranker (identical to window()/eval() tail)
        kick_async_rank(rows);
        return true;
    }

    void reset_sequence() {
        if (rt_ && rt_->gate_active()) {
            settle_swaps(/*drain_loan=*/true);
        }
        if (rt_) {
            rt_->on_reset(layers_, kExperts, arena_.data(), coming_.data(), coming_.size());
        }
    }

    bool check_invariants() const {
        std::vector<const void*> host_flat(kTotal, nullptr);
        for (int il = 0; il < kLayers; ++il) {
            for (int e = 0; e < kExperts; ++e) {
                host_flat[static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e)] =
                    layers_[il].slot[e];
            }
        }
        uint32_t expected_coming = 0;
        uint32_t active_trades = 0;
        for (int j = 0; j < kSwaps; ++j) {
            if (swaps_[j].at.load(std::memory_order_acquire) != SimSwapSlot::kFree) {
                ++expected_coming;
                ++active_trades;  // all swaps in this simulator are 1-for-1 trades (cached_ stays constant while in flight)
            }
        }
        if (loan_active()) {
            expected_coming += static_cast<uint32_t>(loan_entries_.size() - loan_published_);
        }
        const uint32_t expected_resident = static_cast<uint32_t>(cached_) - active_trades;
        const auto rep = ep::verify_residency_invariants(
            host_flat.data(), coming_.data(), kTotal, expected_resident, expected_coming,
            d_slots_.data(), d_zslots_.data(), zero_slot_.data());
        return rep.ok;
    }

    int64_t async_rank_hits() const noexcept { return async_rank_hits_; }
    int64_t async_rank_misses() const noexcept { return async_rank_misses_; }
    ep::Stats stats() const noexcept { return rt_ ? rt_->stats() : ep::Stats{}; }
    bool loan_active() const noexcept { return !loan_entries_.empty(); }

    void emit_summary() {
        if (rt_) rt_->emit_summary_digest(layers_, kExperts, arena_.data(), coming_.data(), coming_.size());
    }

private:
    void sync_gpu_tables() {
        for (int il = 0; il < kLayers; ++il) {
            for (int e = 0; e < kExperts; ++e) {
                const std::size_t idx = static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e);
                const void* p = layers_[il].slot[e];
                d_slots_[idx] = p;
                d_zslots_[idx] = p ? p : zero_slot_.data();
            }
        }
    }

    void start_threads() {
        follower_ = std::thread([this] { follow_loop(); });
        rank_worker_ = std::thread([this] { rank_loop(); });
    }

    void stop_async_ranker() {
        if (!rank_worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(rank_mu_);
            rank_quit_ = true;
        }
        rank_cv_.notify_all();
        rank_worker_.join();
    }

    void follow_loop() {
        int swaps_done = 0;
        std::unique_lock<std::mutex> lk(swap_mu_);
        for (;;) {
            int found = -1;
            swap_cv_.wait(lk, [&] {
                for (int j = 0; j < kSwaps; ++j) {
                    if (swaps_[j].at.load(std::memory_order_acquire) == SimSwapSlot::kAsked) {
                        found = j;
                        break;
                    }
                }
                return swap_quit_ || found >= 0;
            });
            if (swap_quit_) return;
            lk.unlock();

            if (timing_.swap_copy_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(timing_.swap_copy_us));
            }

            lk.lock();
            if (timing_.fail_swap_at_count >= 0 && swaps_done == timing_.fail_swap_at_count) {
                swap_error_ = "simulated swap H2D error";
                swap_cv_.notify_all();
                return;
            }
            ++swaps_done;
            swaps_[found].event_ready.store(true, std::memory_order_release);
            swaps_[found].at.store(SimSwapSlot::kSent, std::memory_order_release);
            swap_cv_.notify_all();
        }
    }

    std::vector<SimSwapPair> rank_swaps_fast(const std::vector<float>& recent,
                                             const std::vector<uint8_t>& resident,
                                             const std::vector<uint8_t>& coming,
                                             int n_free) const {
        struct PickEntry {
            int il, e;
            float recent;
            int64_t prior;
        };
        const auto more = [](const PickEntry& a, const PickEntry& b) {
            if (a.recent != b.recent) return a.recent > b.recent;
            if (a.prior != b.prior) return a.prior > b.prior;
            return a.il != b.il ? a.il < b.il : a.e < b.e;
        };
        const auto less = [](const PickEntry& a, const PickEntry& b) {
            if (a.recent != b.recent) return a.recent < b.recent;
            if (a.prior != b.prior) return a.prior < b.prior;
            return a.il != b.il ? a.il < b.il : a.e < b.e;
        };
        std::vector<std::vector<PickEntry>> cand(2), vict(2), once(2);
        for (int il = 0; il < kLayers; ++il) {
            const int c = layers_[il].trade;
            for (int e = 0; e < kExperts; ++e) {
                const std::size_t idx = static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e);
                const float r = recent[idx];
                const int64_t pr = prior_[idx];
                if (resident[idx]) {
                    vict[c].push_back({il, e, r, pr});
                } else if (!coming[idx]) {
                    if (r >= kSwapMin) cand[c].push_back({il, e, r, pr});
                    else if (r >= 1.0f) once[c].push_back({il, e, r, pr});
                }
            }
        }
        const std::size_t cap = static_cast<std::size_t>(n_free);
        for (int c = 0; c < 2; ++c) {
            std::sort(cand[c].begin(), cand[c].end(), more);
            std::sort(vict[c].begin(), vict[c].end(), less);
            std::sort(once[c].begin(), once[c].end(), more);
        }
        std::vector<SimSwapPair> out;
        std::array<std::size_t, 2> ci{0, 0}, vi{0, 0}, oi{0, 0};
        for (int rem = n_free; rem > 0; --rem) {
            int best = -1;
            float gain = 0.0f;
            for (int c = 0; c < 2; ++c) {
                if (ci[c] >= cand[c].size() || vi[c] >= vict[c].size()) continue;
                const auto& in = cand[c][ci[c]];
                const auto& out_v = vict[c][vi[c]];
                if (in.recent < 2.0f * out_v.recent + kSwapMin) continue;
                const float g = in.recent - out_v.recent;
                if (best < 0 || g > gain) {
                    best = c;
                    gain = g;
                }
            }
            if (best < 0) break;
            const auto& in = cand[best][ci[best]++];
            const auto& out_v = vict[best][vi[best]++];
            out.push_back({in.il, in.e, out_v.il, out_v.e, in.recent - out_v.recent});
        }
        if (out.size() < cap) {
            const std::size_t room = std::min<std::size_t>(cap - out.size(), 16u);
            for (std::size_t k = 0; k < room; ++k) {
                int best = -1;
                float gain = 0.0f;
                for (int c = 0; c < 2; ++c) {
                    if (oi[c] >= once[c].size() || vi[c] >= vict[c].size()) continue;
                    const auto& in = once[c][oi[c]];
                    const auto& out_v = vict[c][vi[c]];
                    if (!(out_v.recent < 0.5f) || in.recent < out_v.recent + 1.0f) continue;
                    const float g = in.recent - out_v.recent;
                    if (best < 0 || g > gain) {
                        best = c;
                        gain = g;
                    }
                }
                if (best < 0) break;
                const auto& in = once[best][oi[best]++];
                const auto& out_v = vict[best][vi[best]++];
                out.push_back({in.il, in.e, out_v.il, out_v.e, in.recent - out_v.recent});
            }
        }
        return out;
    }

    void rank_loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(rank_mu_);
        for (;;) {
            rank_cv_.wait(lk, [&] { return rank_quit_ || rank_req_seq_ != seen; });
            if (rank_quit_) return;
            const uint64_t my_seq = rank_req_seq_;
            const int written = rank_req_written_;
            const int n_free = rank_req_n_free_;
            seen = my_seq;
            lk.unlock();

            const float keep = std::exp2(-static_cast<float>(written) / kSwapHalf);
            for (float& r : rank_req_recent_) r *= keep;
            rank_result_ = rank_swaps_fast(rank_req_recent_, rank_req_resident_, rank_req_coming_, n_free);

            lk.lock();
            rank_done_seq_ = my_seq;
            rank_done_cv_.notify_all();
        }
    }

    void kick_async_rank(int predicted_written) {
        if (predicted_written <= 0 || loan_active()) return;
        int pred_free = kSwaps;
        std::unique_lock<std::mutex> lk(rank_mu_);
        rank_done_cv_.wait(lk, [&] { return rank_done_seq_ == rank_req_seq_ || rank_quit_; });
        if (rank_quit_) return;

        rank_req_written_ = predicted_written;
        rank_req_recent_ = recent_;
        rank_req_resident_.assign(kTotal, 0);
        rank_req_coming_.assign(kTotal, 0);
        for (int il = 0; il < kLayers; ++il) {
            for (int e = 0; e < kExperts; ++e) {
                if (layers_[il].slot[e]) {
                    rank_req_resident_[static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e)] = 1;
                }
            }
        }
        for (int j = 0; j < kSwaps; ++j) {
            if (swaps_[j].at.load(std::memory_order_acquire) == SimSwapSlot::kFree) continue;
            const std::size_t idx =
                static_cast<std::size_t>(swaps_[j].il) * kExperts + static_cast<std::size_t>(swaps_[j].e);
            const bool commits_next = (!rt_ || !rt_->gate_active()) || rt_->will_swap_commit_next_epoch(j);
            if (commits_next) {
                rank_req_resident_[idx] = 1;
            } else {
                rank_req_coming_[idx] = 1;
                --pred_free;
            }
        }
        const int nf = std::min(std::max(0, pred_free), kTradesPerRound);
        if (nf <= 0) return;
        rank_req_n_free_ = nf;
        ++rank_req_seq_;
        lk.unlock();
        rank_cv_.notify_one();
    }

    bool take_async_rank(int written, int n_free, std::vector<SimSwapPair>& out) {
        std::unique_lock<std::mutex> lk(rank_mu_);
        if (rank_req_seq_ == 0 || rank_req_written_ != written || n_free <= 0 || n_free > rank_req_n_free_) {
            ++async_rank_misses_;
            return false;
        }
        rank_done_cv_.wait(lk, [&] { return rank_done_seq_ == rank_req_seq_ || rank_quit_; });
        if (rank_quit_) {
            ++async_rank_misses_;
            return false;
        }
        std::vector<uint8_t> cur_res(kTotal, 0);
        for (int il = 0; il < kLayers; ++il) {
            for (int e = 0; e < kExperts; ++e) {
                if (layers_[il].slot[e]) cur_res[static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e)] = 1;
            }
        }
        const bool same =
            std::memcmp(rank_req_recent_.data(), recent_.data(), recent_.size() * sizeof(float)) == 0 &&
            std::memcmp(rank_req_resident_.data(), cur_res.data(), kTotal) == 0 &&
            std::memcmp(rank_req_coming_.data(), coming_.data(), kTotal) == 0;
        if (!same) {
            ++async_rank_misses_;
            return false;
        }
        const std::size_t take = std::min<std::size_t>(rank_result_.size(), static_cast<std::size_t>(n_free));
        out.assign(rank_result_.begin(), rank_result_.begin() + static_cast<std::ptrdiff_t>(take));
        ++async_rank_hits_;
        return true;
    }

    void begin_async_loan_return(std::vector<SimLoanEntry> entries) {
        finish_async_loan_return(/*wait=*/true);
        if (entries.empty()) return;
        const std::size_t batches = (entries.size() + kLoanBatch - 1) / kLoanBatch;
        const uint64_t lfnv = ep::compute_loan_digest(entries);
        loan_entries_ = std::move(entries);
        loan_landed_ = 0;
        loan_published_ = 0;
        loan_copy_error_.clear();
        loan_recorded_.store(0, std::memory_order_relaxed);
        loan_done_.store(false, std::memory_order_relaxed);
        if (rt_) {
            rt_->on_loan_begin(loan_entries_.size(), kLoanBatch, lfnv);
            rt_->emit_loan_begin_digest(layers_, kExperts, arena_.data(), coming_.data(), coming_.size(),
                                        loan_entries_.size(), batches, lfnv);
        }
        loan_worker_ = std::thread([this, batches] {
            for (std::size_t b = 0; b < batches; ++b) {
                if (timing_.loan_batch_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(timing_.loan_batch_us));
                }
                if (timing_.fail_loan_at_batch >= 0 && static_cast<int>(b) == timing_.fail_loan_at_batch) {
                    loan_copy_error_ = "simulated loan H2D error";
                    break;
                }
                loan_recorded_.store(b + 1, std::memory_order_release);
                if (rt_) rt_->notify_loan_progress();
            }
            loan_done_.store(true, std::memory_order_release);
            if (rt_) rt_->notify_loan_progress();
        });
    }

    void finish_async_loan_return(bool wait) {
        if (!loan_active()) return;
        const std::size_t total = loan_entries_.size();
        const bool gated = !wait && rt_ && rt_->gate_active() && !rt_->is_force_drain();
        std::size_t batch_limit = (total + kLoanBatch - 1) / kLoanBatch;
        if (gated) {
            batch_limit = rt_->loan_batch_limit(false);
            const std::size_t entry_limit = rt_->loan_entry_limit(false);
            if (loan_published_ >= entry_limit) return;
            rt_->wait_loan_recorded(
                batch_limit,
                [&]() noexcept { return loan_recorded_.load(std::memory_order_acquire); },
                [&]() noexcept { return loan_done_.load(std::memory_order_acquire); });
        }

        const bool worker_done = loan_done_.load(std::memory_order_acquire);
        const bool worker_failed = worker_done && !loan_copy_error_.empty();
        const std::size_t rec = loan_recorded_.load(std::memory_order_acquire);
        const bool reached_failure = worker_failed && (!gated || batch_limit > rec);
        if (wait || reached_failure) {
            if (loan_worker_.joinable()) loan_worker_.join();
        }
        const std::size_t effective_rec = gated ? std::min(rec, batch_limit) : rec;
        const std::size_t extra_ready = (gated && rec > batch_limit) ? (rec - batch_limit) : 0;

        std::size_t newly_batches = 0;
        while (loan_landed_ < total) {
            const std::size_t batch = loan_landed_ / kLoanBatch;
            if (batch >= effective_rec) break;
            loan_landed_ = std::min(total, (batch + 1) * kLoanBatch);
            ++newly_batches;
        }
        if (loan_published_ < loan_landed_) {
            const std::size_t newly_entries = loan_landed_ - loan_published_;
            for (std::size_t i = loan_published_; i < loan_landed_; ++i) {
                const auto& le = loan_entries_[i];
                layers_[le.il].slot[le.e] = le.slot;
                coming_[static_cast<std::size_t>(le.il) * kExperts + static_cast<std::size_t>(le.e)] = 0;
                ++cached_;
            }
            loan_published_ = loan_landed_;
            if (rt_) rt_->on_loan_batches_published(newly_entries, newly_batches, extra_ready);
        }
        const bool finished = (loan_landed_ == total) || wait || reached_failure;
        if (!finished) return;
        if (loan_worker_.joinable()) loan_worker_.join();
        if (loan_published_ < total) {
            for (std::size_t i = loan_published_; i < total; ++i) {
                const auto& le = loan_entries_[i];
                coming_[static_cast<std::size_t>(le.il) * kExperts + static_cast<std::size_t>(le.e)] = 0;
            }
        }
        const bool completed_all = (loan_published_ == total);
        loan_entries_.clear();
        loan_landed_ = 0;
        loan_published_ = 0;
        loan_recorded_.store(0, std::memory_order_relaxed);
        loan_copy_error_.clear();
        if (rt_) rt_->on_loan_finished(completed_all);
    }

    void settle_swaps(bool drain_loan) {
        if (drain_loan) finish_async_loan_return(/*wait=*/true);
        auto wait_all = [&] {
            std::unique_lock<std::mutex> lk(swap_mu_);
            swap_cv_.wait(lk, [&] {
                if (!swap_error_.empty()) return true;
                for (int j = 0; j < kSwaps; ++j) {
                    if (swaps_[j].at.load(std::memory_order_acquire) == SimSwapSlot::kAsked) return false;
                }
                return true;
            });
            if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
        };
        wait_all();
        if (rt_ && drain_loan) {
            auto guard = rt_->force_drain_scope();
            follow(0);
        } else {
            follow(0);
        }
    }

    void settle_swaps_for_epoch() {
        {
            std::unique_lock<std::mutex> lk(swap_mu_);
            swap_cv_.wait(lk, [&] {
                if (!swap_error_.empty()) return true;
                for (int j = 0; j < kSwaps; ++j) {
                    if (rt_ && !rt_->is_swap_due(j)) continue;
                    if (swaps_[j].at.load(std::memory_order_acquire) == SimSwapSlot::kAsked) return false;
                }
                return true;
            });
            if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
        }
        follow(0);
    }

    void follow(int written) {
        finish_async_loan_return(/*wait=*/false);
        {
            std::lock_guard<std::mutex> lk(swap_mu_);
            if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
        }
        int n_free = 0;
        for (int j = 0; j < kSwaps; ++j) {
            auto& s = swaps_[j];
            if (s.at.load(std::memory_order_acquire) == SimSwapSlot::kSent) {
                if (rt_ && !rt_->is_swap_due(j)) {
                    rt_->on_swap_held();
                    continue;
                }
                if (!s.event_ready.load(std::memory_order_acquire)) continue;
                layers_[s.il].slot[s.e] = s.slot;
                coming_[static_cast<std::size_t>(s.il) * kExperts + static_cast<std::size_t>(s.e)] = 0;
                s.event_ready.store(false, std::memory_order_relaxed);
                s.at.store(SimSwapSlot::kFree, std::memory_order_release);
                if (rt_) rt_->on_swap_committed(j, rt_->is_force_drain());
            }
            if (s.at.load(std::memory_order_acquire) == SimSwapSlot::kFree) ++n_free;
        }
        if (loan_active()) written = 0;
        if (written <= 0) return;

        const float keep = std::exp2(-static_cast<float>(written) / kSwapHalf);
        for (float& r : recent_) r *= keep;
        n_free = std::min(n_free, kTradesPerRound);
        if (n_free <= 0) return;

        std::vector<SimSwapPair> pairs;
        const bool hit = take_async_rank(written, n_free, pairs);
        if (rt_) rt_->on_rank_outcome(hit);
        if (!hit) {
            std::vector<uint8_t> resident(kTotal, 0);
            for (int il = 0; il < kLayers; ++il) {
                for (int e = 0; e < kExperts; ++e) {
                    if (layers_[il].slot[e]) {
                        resident[static_cast<std::size_t>(il) * kExperts + static_cast<std::size_t>(e)] = 1;
                    }
                }
            }
            pairs = rank_swaps_fast(recent_, resident, coming_, n_free);
        }

        bool asked = false;
        for (const auto& sp : pairs) {
            int s_idx = -1;
            for (int j = 0; j < kSwaps; ++j) {
                if (swaps_[j].at.load(std::memory_order_acquire) == SimSwapSlot::kFree) {
                    s_idx = j;
                    break;
                }
            }
            if (s_idx < 0) break;
            uint8_t*& given = layers_[sp.out_il].slot[sp.out_e];
            if (!given) continue;
            swaps_[s_idx].il = sp.in_il;
            swaps_[s_idx].e = sp.in_e;
            swaps_[s_idx].slot = given;
            given = nullptr;
            coming_[static_cast<std::size_t>(sp.in_il) * kExperts + static_cast<std::size_t>(sp.in_e)] = 1;
            swaps_[s_idx].event_ready.store(false, std::memory_order_relaxed);
            swaps_[s_idx].at.store(SimSwapSlot::kAsked, std::memory_order_release);
            if (rt_) rt_->on_swap_dispatched(s_idx);
            asked = true;
        }
        if (asked) {
            {
                std::lock_guard<std::mutex> lk(swap_mu_);
            }
            swap_cv_.notify_one();
        }
    }

    TimingProfile timing_;
    std::unique_ptr<ep::BasicResidencyEpochRuntime<VectorDigestSink>> rt_;
    std::vector<uint8_t> arena_;
    std::vector<uint8_t> zero_slot_;
    std::size_t exp_at_ = 0;
    int cached_ = 0;
    std::vector<SimLayer> layers_;
    std::vector<uint8_t> coming_;
    std::vector<float> recent_;
    std::vector<int64_t> prior_;
    std::vector<const void*> d_slots_;
    std::vector<const void*> d_zslots_;

    std::vector<SimSwapSlot> swaps_;
    std::mutex swap_mu_;
    std::condition_variable swap_cv_;
    bool swap_quit_ = false;
    std::string swap_error_;
    std::thread follower_;

    std::mutex rank_mu_;
    std::condition_variable rank_cv_;
    std::condition_variable rank_done_cv_;
    bool rank_quit_ = false;
    uint64_t rank_req_seq_ = 0;
    uint64_t rank_done_seq_ = 0;
    int rank_req_written_ = 0;
    int rank_req_n_free_ = 0;
    std::vector<float> rank_req_recent_;
    std::vector<uint8_t> rank_req_resident_;
    std::vector<uint8_t> rank_req_coming_;
    std::vector<SimSwapPair> rank_result_;
    int64_t async_rank_hits_ = 0;
    int64_t async_rank_misses_ = 0;
    std::thread rank_worker_;

    std::vector<SimLoanEntry> loan_entries_;
    std::atomic<std::size_t> loan_recorded_{0};
    std::atomic<bool> loan_done_{false};
    std::size_t loan_landed_ = 0;
    std::size_t loan_published_ = 0;
    std::string loan_copy_error_;
    std::thread loan_worker_;

    bool stopped_ = false;
};

SimResult run_two_request_simulation(const ep::Config& cfg, TimingProfile timing) {
    SimResult res{};
    SimulatedResidencyEngine eng(cfg, timing, &res.mtres_lines);
    try {
        for (int req = 0; req < 2; ++req) {
            eng.prefill_borrow_and_end_read(/*borrow_count=*/320);  // 5 batches of 64 experts
            // Epoch 0 of request: Token #1 (rows=1)
            eng.verify_step(/*rows=*/1, /*pos=*/16384, static_cast<uint32_t>(req * 100 + 1), res);
            // 14 speculative verify windows (rows=8) covering loan completion + dynamic swaps
            for (int w = 0; w < 14; ++w) {
                eng.verify_step(/*rows=*/8, /*pos=*/16385 + w * 8, static_cast<uint32_t>(req * 100 + 2 + w), res);
            }
            eng.reset_sequence();
        }
    } catch (const std::runtime_error&) {
        res.saw_swap_error = true;
    }
    eng.emit_summary();
    eng.shutdown();
    res.async_rank_hits = eng.async_rank_hits();
    res.async_rank_misses = eng.async_rank_misses();
    res.stats = eng.stats();
    return res;
}

void test_multithreaded_adversarial_determinism() {
    const TimingProfile fast_worker{
        /*loan_batch_us=*/0, /*swap_copy_us=*/0, /*main_pre_eval_us=*/500, /*main_verify_us=*/1500,
        /*pre_eval_wait_batches=*/2, -1, -1};
    const TimingProfile slow_worker{
        /*loan_batch_us=*/4000, /*swap_copy_us=*/400, /*main_pre_eval_us=*/0, /*main_verify_us=*/100,
        /*pre_eval_wait_batches=*/0, -1, -1};

    // 1. Reproduce stock non-determinism (ungated): fast worker lands loan batches before Token #1!
    {
        const ep::Config stock = ep::parse_config("observe,digest=2");
        const SimResult fast = run_two_request_simulation(stock, fast_worker);
        const SimResult slow = run_two_request_simulation(stock, slow_worker);
        CHECK(fast.all_invariants_ok && slow.all_invariants_ok);
        // Stock fast worker lands batches before Token #1, slow worker has 0 landed at Token #1
        CHECK(fast.epoch_cached[0] > slow.epoch_cached[0]);
        CHECK(fast.epoch_set_fnv[0] != slow.epoch_set_fnv[0]);
    }

    // 2. MOE_TURBO_RESIDENCY_EPOCH=1 (loan_batches=1, loan_init=0, swap_lag=1): BIT-EXACT across timing skew!
    {
        const ep::Config cfg = ep::parse_config("1,loan_batches=1,loan_init=0,swap_lag=1,digest=2");
        const SimResult fast = run_two_request_simulation(cfg, fast_worker);
        const SimResult slow = run_two_request_simulation(cfg, slow_worker);
        CHECK(fast.all_invariants_ok && slow.all_invariants_ok);
        CHECK(fast.epoch_set_fnv.size() == 30 && slow.epoch_set_fnv.size() == 30);
        CHECK(fast.epoch_set_fnv == slow.epoch_set_fnv);
        CHECK(fast.epoch_slot_fnv == slow.epoch_slot_fnv);
        CHECK(fast.epoch_coming_fnv == slow.epoch_coming_fnv);
        CHECK(fast.epoch_cached == slow.epoch_cached);
        // Token #1 starts with exact 0 loan batches published (1920 - 320 = 1600) on BOTH runs
        CHECK(fast.epoch_cached[0] == 1600 && slow.epoch_cached[0] == 1600);
        // Next 4 epochs publish exact +64 experts/epoch: 1664, 1728, 1792, 1856;
        // Epoch 5 finishes loan (+64 -> 1920) and immediately dispatches trades (up to 16 victims evicted in-flight)
        CHECK(fast.epoch_cached[1] == 1664 && fast.epoch_cached[2] == 1728 &&
              fast.epoch_cached[3] == 1792 && fast.epoch_cached[4] == 1856);
        CHECK(fast.epoch_cached[5] <= 1920 && fast.epoch_cached[5] >= 1920 - 16);
        // Swaps actively ran & async_ranker hit on overlapped epochs!
        CHECK(fast.stats.swaps_dispatched > 0 && fast.stats.swaps_dispatched == slow.stats.swaps_dispatched);
        CHECK(fast.stats.swaps_committed == fast.stats.swaps_dispatched);
        CHECK(fast.async_rank_hits > 0 && slow.async_rank_hits > 0);
        // Compare MTRES kind=epoch / kind=loan_begin / kind=reset lines byte-for-byte!
        CHECK(fast.mtres_lines.size() == slow.mtres_lines.size());
        for (std::size_t i = 0; i < fast.mtres_lines.size(); ++i) {
            // Summary line differs only in diagnostic loan_waits/loan_held timing telemetry;
            // all epoch, loan_begin, and reset lines MUST be byte-identical!
            if (fast.mtres_lines[i].rfind("MTRES kind=summary ", 0) == 0) continue;
            CHECK(fast.mtres_lines[i] == slow.mtres_lines[i]);
        }
    }

    // 3. Multi-epoch pipelined swap_lag=2 & loan_batches=2: BIT-EXACT across timing skew!
    {
        const ep::Config cfg = ep::parse_config("1,loan_batches=2,loan_init=0,swap_lag=2,digest=2");
        const SimResult fast = run_two_request_simulation(cfg, fast_worker);
        const SimResult slow = run_two_request_simulation(cfg, slow_worker);
        CHECK(fast.all_invariants_ok && slow.all_invariants_ok);
        CHECK(fast.epoch_set_fnv == slow.epoch_set_fnv);
        CHECK(fast.epoch_slot_fnv == slow.epoch_slot_fnv);
        CHECK(fast.epoch_coming_fnv == slow.epoch_coming_fnv);
        CHECK(fast.epoch_cached == slow.epoch_cached);
        // With loan_batches=2 on 320 experts (5 batches): epoch 0 -> 1600, epoch 1 -> 1728, epoch 2 -> 1856,
        // epoch 3 completes loan (+64 -> 1920) and dispatches first swap trades
        CHECK(fast.epoch_cached[0] == 1600 && fast.epoch_cached[1] == 1728 && fast.epoch_cached[2] == 1856);
        CHECK(fast.epoch_cached[3] <= 1920 && fast.epoch_cached[3] >= 1920 - 16);
        // Fast worker definitely arrived early and had swaps intentionally held until commit_epoch!
        CHECK(fast.stats.swaps_held > 0);
        // Async ranker accurately predicted swap_lag=2 next-epoch residency!
        CHECK(fast.async_rank_hits > 0 && slow.async_rank_hits > 0);
        CHECK(fast.stats.swaps_dispatched > 0 && fast.stats.swaps_dispatched == slow.stats.swaps_dispatched);
    }

    // 4. Failure fallback & deadlock-free short-response teardown
    {
        // Partial loan failure after batch 2 of 5 -> keeps landed 128 experts, clears coming_ on remaining 192
        const ep::Config cfg = ep::parse_config("1,loan_batches=1,loan_init=0,swap_lag=1");
        TimingProfile fail_loan{200, 0, 0, 100, 0, /*fail_loan_at_batch=*/2, -1};
        const SimResult res = run_two_request_simulation(cfg, fail_loan);
        CHECK(res.all_invariants_ok);
        CHECK(res.stats.loan_partial_failures == 2);  // once per request
        // Batch 0 (+64 -> 1664), Batch 1 (+64 -> 1728), Batch 2 fails -> loan finishes cleanly at 1728
        // and regular trades resume on epoch 3 without leaving any stale coming_ bits
        CHECK(res.epoch_cached[0] == 1600 && res.epoch_cached[1] == 1664 && res.epoch_cached[2] == 1728);
        CHECK(res.epoch_cached[3] <= 1728 && res.epoch_cached[3] >= 1728 - 16);
    }
    {
        // Swap follower failure -> cleanly propagates exception, teardown joins with zero deadlock
        const ep::Config cfg = ep::parse_config("1,loan_batches=4,loan_init=0,swap_lag=2");
        TimingProfile fail_swap{0, 100, 0, 50, 0, -1, /*fail_swap_at_count=*/3};
        const SimResult res = run_two_request_simulation(cfg, fail_swap);
        CHECK(res.saw_swap_error);
        CHECK(res.all_invariants_ok);
    }
    {
        // Immediate teardown right after Token #1 while 10 loan batches are still in flight (deadlock check!)
        const ep::Config cfg = ep::parse_config("1,loan_batches=1,loan_init=0,swap_lag=2");
        TimingProfile slow_teardown{500, 200, 0, 0, 0, -1, -1};
        SimResult res{};
        {
            SimulatedResidencyEngine eng(cfg, slow_teardown, nullptr);
            eng.prefill_borrow_and_end_read(/*borrow_count=*/640);  // 10 batches
            eng.verify_step(/*rows=*/1, /*pos=*/16384, 7, res);     // Token #1 only (0 batches published)
            CHECK(eng.loan_active());
            // Destructor runs immediately with 10 batches still in flight -> must drain & join cleanly!
        }
        CHECK(res.all_invariants_ok && res.epoch_cached[0] == 1280);
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_budget_policy_and_invariants();
    test_epoch_schedule_unit();
    test_residency_digest_and_mtres();
    test_multithreaded_adversarial_determinism();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: residency_epoch_contract (all unit, invariant, digest, and multi-threaded determinism tests passed)\n");
    return 0;
}
