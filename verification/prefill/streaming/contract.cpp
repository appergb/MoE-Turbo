// Offline host contract & concurrency test suite for inference/prefill/streaming.
// Compiles cleanly under C++17, C++20, ASan+UBSan, and TSan with -Wall -Wextra -Wpedantic -Werror.

#include "inference/prefill/streaming/runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strm = moe_turbo::prefill::streaming;

static void check_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL contract.cpp:%d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(x) check_true((x), #x, __LINE__)

static void test_env_parser_and_codec() {
    // Default OFF / explicit off tokens
    for (const char* off_val : {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "False", "no"}) {
        const strm::Config c = strm::parse_env_config(off_val);
        CHECK(!c.enabled);
        CHECK(!c.malformed);
    }

    // Simple enable tokens
    for (const char* on_val : {"1", "on", "ON", "true", "True", "yes", "YES"}) {
        const strm::Config c = strm::parse_env_config(on_val);
        CHECK(c.enabled);
        CHECK(!c.malformed);
        CHECK(c.ring_slots == 0);
        CHECK(c.stage_cap_mib == -1);
        CHECK(c.cap_stage);
        CHECK(c.cross_layer);
        CHECK(c.wddm_kick);
        CHECK(!c.trace);
    }

    // Full key-value specification + case insensitivity
    {
        const strm::Config c = strm::parse_env_config(
            "1,SLOTS=4,CAP_MIB=256,cap_stage=0,cross_layer=off,wddm_kick=false,trace=yes");
        CHECK(c.enabled);
        CHECK(!c.malformed);
        CHECK(c.ring_slots == 4);
        CHECK(c.stage_cap_mib == 256);
        CHECK(!c.cap_stage);
        CHECK(!c.cross_layer);
        CHECK(!c.wddm_kick);
        CHECK(c.trace);

        const strm::Config rt = strm::decode_config(strm::encode_config(c));
        CHECK(rt.enabled == c.enabled);
        CHECK(rt.malformed == c.malformed);
        CHECK(rt.ring_slots == c.ring_slots);
        CHECK(rt.stage_cap_mib == c.stage_cap_mib);
        CHECK(rt.cap_stage == c.cap_stage);
        CHECK(rt.cross_layer == c.cross_layer);
        CHECK(rt.wddm_kick == c.wddm_kick);
        CHECK(rt.trace == c.trace);
    }

    // auto / off variants for slots and cap_mib
    {
        const strm::Config c = strm::parse_env_config("1,slots=auto,cap_mib=off,trace=1");
        CHECK(c.enabled && !c.malformed);
        CHECK(c.ring_slots == 0);
        CHECK(c.stage_cap_mib == 0);
        CHECK(c.trace);
        const strm::Config rt = strm::decode_config(strm::encode_config(c));
        CHECK(rt.ring_slots == 0 && rt.stage_cap_mib == 0 && rt.trace);
    }
    {
        const strm::Config c = strm::parse_env_config("1,slots=2,cap_mib=auto");
        CHECK(c.enabled && !c.malformed);
        CHECK(c.ring_slots == 2);
        CHECK(c.stage_cap_mib == -1);
        const strm::Config rt = strm::decode_config(strm::encode_config(c));
        CHECK(rt.ring_slots == 2 && rt.stage_cap_mib == -1);
    }

    // Fail-closed malformed matrix
    for (const char* bad : {
             "2",
             "0,trace=1",
             "1,",
             ",1",
             "1,trace=1,",
             "1,unknown=1",
             "1,slots=1",
             "1,slots=5",
             "1,slots=abc",
             "1,cap_mib=32",
             "1,cap_mib=2048",
             "1,cap_mib=-1",
             "1,trace=2",
             "1,trace=",
             "1,=1",
             "1,trace=1,trace=0",
             " 1",
             "1 ",
             "1, slots=3",
         }) {
        const strm::Config c = strm::parse_env_config(bad);
        CHECK(!c.enabled);
        CHECK(c.malformed);
    }
}

static void test_eligibility_and_stage_cap() {
    strm::StreamingEligibilityGate gate;
    const strm::Config on = strm::parse_env_config("1");
    const strm::Config exact_cap = strm::parse_env_config("1,cap_stage=0");
    const strm::Config off = strm::parse_env_config("0");
    constexpr std::size_t mib = 1u << 20;
    const auto bypass = [](const strm::Config& cfg, bool native, std::size_t width) {
        const char* reason = strm::partition_bypass(cfg, native, 3, 192, width, width / 3);
        return std::string(reason ? reason : "");
    };
    CHECK(bypass(on, false, 192 * mib) == "whole_layer");
    CHECK(bypass(on, true, 192 * mib).empty());
    CHECK(bypass(on, true, 552 * mib) == "cap");
    CHECK(bypass(exact_cap, true, 552 * mib).empty());
    strm::Config different = on;
    different.ring_slots = 2;
    CHECK(bypass(different, true, 192 * mib) == "slots");
    CHECK(std::string(strm::partition_bypass(on, true, 3, 192, 192 * mib, 72 * mib)) == "stride");

    // 30K 2-window Window-Outer on RTX 4070 8GB: Qwen4-35B-A3B UD-Q4_K_XL
    // natural_wide ~= 550 MiB, narrow ~= 64 MiB, max_expert ~= 2.26 MiB
    strm::StageCapRequest creq{};
    creq.cuda_backend = true;
    creq.cuda_agg_plan_ok = true;
    creq.all_cached = false;
    creq.full_mirror_active = false;
    creq.has_upload_stream = true;
    creq.win_outer_or_single = true;
    creq.engine_ring_stage = 3;
    creq.engine_ring_cap_mib = 192;
    creq.natural_wide_bytes = 550ull << 20;
    creq.narrow_bytes = 64ull << 20;
    creq.max_expert_bytes = 1507328u + 753664u;
    creq.tail_bytes = 256u;

    {
        const strm::StageCapResult r = gate.resolve_stage_cap(on, creq);
        CHECK(r.applied);
        CHECK(r.target_stage_bytes == (192ull << 20));
        CHECK(r.saved_bytes == (358ull << 20));
        CHECK(r.ring_slots == 3);
        CHECK(r.reason == strm::FallbackReason::Eligible);
    }
    {
        const strm::StageCapResult r = gate.resolve_stage_cap(exact_cap, creq);
        CHECK(!r.applied);
        CHECK(r.reason == strm::FallbackReason::Disabled);
    }
    {
        const strm::StageCapResult r = gate.resolve_stage_cap(off, creq);
        CHECK(!r.applied);
        CHECK(r.reason == strm::FallbackReason::Disabled);
    }
    {
        auto req_mirror = creq;
        req_mirror.full_mirror_active = true;
        const strm::StageCapResult r = gate.resolve_stage_cap(on, req_mirror);
        CHECK(!r.applied);
        CHECK(r.reason == strm::FallbackReason::FullMirrorActive);
    }
    {
        // Floor check: tiny cap_mib=64 with huge max_expert_bytes respects K * align256(exp + 512)
        auto req_huge = creq;
        req_huge.max_expert_bytes = 30ull << 20;
        const strm::Config c64 = strm::parse_env_config("1,cap_mib=64,slots=3");
        const strm::StageCapResult r = gate.resolve_stage_cap(c64, req_huge);
        CHECK(r.applied);
        CHECK(r.target_stage_bytes >= 3u * strm::align_up_pow2((30ull << 20) + 512u, 256u));
        CHECK(r.target_stage_bytes < req_huge.natural_wide_bytes);
    }

    // Window eligibility matrix
    strm::WindowEligibilityRequest wreq{};
    wreq.cuda_backend = true;
    wreq.win_outer = true;
    wreq.win_is_agg = true;
    wreq.all_cached = false;
    wreq.full_mirror_active = false;
    wreq.stage_decode_lent = false;
    wreq.has_stage = true;
    wreq.has_upload_stream = true;
    wreq.has_host_bounce = true;
    wreq.engine_ring_stage = 3;
    wreq.n_layers = 40;
    wreq.stage_addr = 0x100000u;
    wreq.stage_bytes = 192ull << 20;

    {
        const strm::EligibilityDecision d = gate.evaluate_window(on, wreq);
        CHECK(d.eligible);
        CHECK(d.ring_slots == 3);
        CHECK(d.slot_stride == (64ull << 20));
    }
    {
        auto b = wreq;
        b.full_mirror_active = true;
        CHECK(gate.evaluate_window(on, b).reason == strm::FallbackReason::FullMirrorActive);
    }
    {
        auto b = wreq;
        b.stage_decode_lent = true;
        CHECK(gate.evaluate_window(on, b).reason == strm::FallbackReason::StageDecodeLent);
    }
    {
        auto b = wreq;
        b.stage_addr = 0x100080u;
        CHECK(gate.evaluate_window(on, b).reason == strm::FallbackReason::StageMisaligned);
    }
    {
        auto b = wreq;
        b.has_host_bounce = false;
        CHECK(gate.evaluate_window(on, b).reason == strm::FallbackReason::MissingHostBounce);
    }
    {
        auto b = wreq;
        b.stage_bytes = 1024u;
        CHECK(gate.evaluate_window(on, b).reason == strm::FallbackReason::StageTooSmall);
    }

    // Layer eligibility for Qwen4-35B-A3B exact sizes
    strm::LayerEligibilityRequest lreq{};
    lreq.is_moe = true;
    lreq.has_mmq = true;
    lreq.ring_slots = 3;
    lreq.slot_stride = 64ull << 20;
    lreq.gu_step = 1507328u;
    lreq.d_bytes = 753664u;
    lreq.chunk_bytes = 64ull << 20;
    lreq.tail_bytes = 256u;

    {
        const strm::EligibilityDecision ld = gate.evaluate_layer(on, lreq);
        CHECK(ld.eligible);
        CHECK(ld.per_slot == 29);
    }
    {
        auto b = lreq;
        b.chunk_bytes = lreq.gu_step + lreq.d_bytes - 1u;
        CHECK(gate.evaluate_layer(on, b).reason == strm::FallbackReason::BounceBufferTooSmall);
    }
    {
        auto b = lreq;
        b.is_moe = false;
        CHECK(gate.evaluate_layer(on, b).reason == strm::FallbackReason::NotMoeMmqLayer);
    }
}

static void test_planner_and_hybrid_partition() {
    // Balanced chunk parity with plan_cuda_agg_ring_chunks
    for (int n_ahead = 0; n_ahead <= 260; n_ahead += 7) {
        for (int per : {1, 2, 7, 13, 27, 29, 64}) {
            const auto ch = strm::plan_balanced_ring_chunks(n_ahead, per);
            if (n_ahead == 0) {
                CHECK(ch.empty());
                continue;
            }
            const int expected_c = (n_ahead + per - 1) / per;
            CHECK(static_cast<int>(ch.size()) == expected_c);
            int sum = 0;
            int min_c = ch[0].count;
            int max_c = ch[0].count;
            for (const auto& s : ch) {
                CHECK(s.offset == sum);
                CHECK(s.count >= 1 && s.count <= per);
                sum += s.count;
                if (s.count < min_c) min_c = s.count;
                if (s.count > max_c) max_c = s.count;
            }
            CHECK(sum == n_ahead);
            CHECK(max_c - min_c <= 1);
        }
    }

    // Hybrid partition: pure pinned, mixed contiguous (Qwen4 bulk_pin_mib=4096), mixed fragmented + slab split
    constexpr std::size_t kGuStep = 512;
    constexpr std::size_t kDBytes = 256;
    constexpr int kNExp = 16;
    std::vector<std::uint8_t> slab_gu(10 * kGuStep, 0x11);
    std::vector<std::uint8_t> slab_d(10 * kDBytes, 0x22);
    std::vector<const std::uint8_t*> gu_ptrs(kNExp, nullptr);
    std::vector<const std::uint8_t*> d_ptrs(kNExp, nullptr);
    // Experts 0..3 contiguous in slab[0..3]; experts 6..7 contiguous in slab[5..6] (gap in slab!)
    for (int i = 0; i < 4; ++i) {
        gu_ptrs[i] = slab_gu.data() + static_cast<std::size_t>(i) * kGuStep;
        d_ptrs[i] = slab_d.data() + static_cast<std::size_t>(i) * kDBytes;
    }
    for (int i = 0; i < 2; ++i) {
        gu_ptrs[6 + i] = slab_gu.data() + static_cast<std::size_t>(5 + i) * kGuStep;
        d_ptrs[6 + i] = slab_d.data() + static_cast<std::size_t>(5 + i) * kDBytes;
    }

    std::vector<strm::PinnedDmaRun> gu_runs, d_runs;
    std::vector<int> rest;
    std::vector<strm::BounceRun> b_runs;

    // Case 1: Mixed contiguous (bulk_pin_ sorted first: 0,1,2,3 then unpinned 8,9,10,11)
    const std::int32_t mixed_sorted[] = {0, 1, 2, 3, 8, 9, 10, 11};
    strm::partition_hybrid_chunk(mixed_sorted, 8, kGuStep, kDBytes, gu_ptrs.data(), d_ptrs.data(), kNExp, gu_runs,
                                 d_runs, rest);
    CHECK(gu_runs.size() == 1 && gu_runs[0].j0 == 0 && gu_runs[0].count == 4 && gu_runs[0].src == gu_ptrs[0]);
    CHECK(d_runs.size() == 1 && d_runs[0].j0 == 0 && d_runs[0].count == 4 && d_runs[0].src == d_ptrs[0]);
    CHECK(rest.size() == 4 && rest[0] == 4 && rest[3] == 7);
    strm::coalesce_bounce_runs(rest.data(), rest.size(), b_runs);
    CHECK(b_runs.size() == 1 && b_runs[0].k0 == 0 && b_runs[0].j0 == 4 && b_runs[0].count == 4);

    // Case 2: Fragmented + slab gap: 0, 1, 6, 7, 12, 13, 2, 14
    const std::int32_t frag[] = {0, 1, 6, 7, 12, 13, 2, 14};
    strm::partition_hybrid_chunk(frag, 8, kGuStep, kDBytes, gu_ptrs.data(), d_ptrs.data(), kNExp, gu_runs, d_runs,
                                 rest);
    // [0,1] -> run 0 (j0=0, cnt=2); [6,7] -> run 1 (j0=2, cnt=2, slab jump); [2] -> run 2 (j0=6, cnt=1)
    CHECK(gu_runs.size() == 3);
    CHECK(gu_runs[0].j0 == 0 && gu_runs[0].count == 2);
    CHECK(gu_runs[1].j0 == 2 && gu_runs[1].count == 2);
    CHECK(gu_runs[2].j0 == 6 && gu_runs[2].count == 1);
    CHECK(rest.size() == 3 && rest[0] == 4 && rest[1] == 5 && rest[2] == 7);
    strm::coalesce_bounce_runs(rest.data(), rest.size(), b_runs);
    CHECK(b_runs.size() == 2);
    CHECK(b_runs[0].k0 == 0 && b_runs[0].j0 == 4 && b_runs[0].count == 2);
    CHECK(b_runs[1].k0 == 2 && b_runs[1].j0 == 7 && b_runs[1].count == 1);

    // Case 3: Pure unpinned (null bulk_pin pointers)
    strm::partition_hybrid_chunk(mixed_sorted, 8, kGuStep, kDBytes, nullptr, nullptr, kNExp, gu_runs, d_runs, rest);
    CHECK(gu_runs.empty() && d_runs.empty() && rest.size() == 8);

    CHECK(strm::bounce_planar_chunk_cap(4096, 512, 256) == 5);
    CHECK(strm::bounce_gu_run_bytes(3, 512, 480) == 2 * 512 + 480);
}

// Simulated device/host memory model verifying byte-for-byte staging parity,
// zero slot races under TSan, cross-layer pre-staging, overflow reset, drain,
// early abort, and exception propagation.
struct MockHybridBackend final : strm::IHybridTransferBackend {
    static constexpr std::size_t kGu2 = 192;
    static constexpr std::size_t kGuStep = 256;
    static constexpr std::size_t kDBytes = 128;
    static constexpr std::size_t kTail = 256;
    static constexpr int kNExp = 64;
    static constexpr int kNLayers = 8;

    int k_slots = 3;
    std::size_t slot_stride = 0;
    std::vector<std::uint8_t> device_stage;
    std::vector<std::vector<std::uint8_t>> host_gu;
    std::vector<std::vector<std::uint8_t>> host_d;
    std::vector<std::vector<const std::uint8_t*>> pin_gu;
    std::vector<std::vector<const std::uint8_t*>> pin_d;

    std::atomic<int> worker_started{0};
    std::atomic<int> sync_calls{0};
    std::atomic<int> consumer_kicks{0};
    std::atomic<bool> fail_on_start{false};
    int fail_on_layer = -1;
    int fail_on_chunk = -1;
    std::atomic<int> slot_owner[strm::kRingSlotsMax]{};  // 0=free, 1=worker_writing, 2=consumer_reading
    std::atomic<int> saw_ev_free_wait{0};
    std::atomic<int> saw_slot_free_wait{0};

    MockHybridBackend(int slots, std::size_t stride) : k_slots(slots), slot_stride(stride) {
        device_stage.assign(static_cast<std::size_t>(k_slots) * slot_stride, 0xCC);
        host_gu.resize(kNLayers);
        host_d.resize(kNLayers);
        pin_gu.resize(kNLayers);
        pin_d.resize(kNLayers);
        for (int il = 0; il < kNLayers; ++il) {
            host_gu[static_cast<std::size_t>(il)].resize(static_cast<std::size_t>(kNExp) * kGuStep);
            host_d[static_cast<std::size_t>(il)].resize(static_cast<std::size_t>(kNExp) * kDBytes);
            pin_gu[static_cast<std::size_t>(il)].assign(kNExp, nullptr);
            pin_d[static_cast<std::size_t>(il)].assign(kNExp, nullptr);
            for (int e = 0; e < kNExp; ++e) {
                std::uint8_t* g = host_gu[static_cast<std::size_t>(il)].data() + static_cast<std::size_t>(e) * kGuStep;
                std::uint8_t* d = host_d[static_cast<std::size_t>(il)].data() + static_cast<std::size_t>(e) * kDBytes;
                for (std::size_t b = 0; b < kGu2; ++b) {
                    g[b] = static_cast<std::uint8_t>((il * 37 + e * 13 + b) & 0xffu);
                }
                for (std::size_t b = kGu2; b < kGuStep; ++b) g[b] = 0u;
                for (std::size_t b = 0; b < kDBytes; ++b) {
                    d[b] = static_cast<std::uint8_t>((il * 53 + e * 29 + b + 7) & 0xffu);
                }
                // Pin ~20% (first 13 experts per layer, matching 4 GiB / 19.5 GiB ratio)
                if (e < 13) {
                    pin_gu[static_cast<std::size_t>(il)][static_cast<std::size_t>(e)] = g;
                    pin_d[static_cast<std::size_t>(il)][static_cast<std::size_t>(e)] = d;
                }
            }
        }
    }

    void on_worker_start() override {
        worker_started.fetch_add(1, std::memory_order_relaxed);
        if (fail_on_start.load(std::memory_order_acquire)) {
            throw std::runtime_error("injected on_worker_start failure");
        }
    }

    strm::ChunkTransferMetrics execute_hybrid_transfer(const strm::StreamJob& job) override {
        if (job.layer_idx == fail_on_layer && job.chunk_idx == fail_on_chunk) {
            throw std::runtime_error("injected transfer failure");
        }
        int expected = 0;
        CHECK(slot_owner[job.slot].compare_exchange_strong(expected, 1, std::memory_order_acq_rel));

        if (job.wait_slot_free) saw_slot_free_wait.fetch_add(1, std::memory_order_relaxed);
        if (job.wait_ev_free) saw_ev_free_wait.fetch_add(1, std::memory_order_relaxed);

        const int il = job.layer_idx;
        const int cnt = static_cast<int>(job.experts.size());
        const std::size_t down_at = strm::align_up_pow2(static_cast<std::size_t>(cnt) * kGuStep, 256u);
        std::uint8_t* const sb = device_stage.data() + job.slot_offset;

        std::vector<strm::PinnedDmaRun> gu_runs, d_runs;
        std::vector<int> rest;
        strm::partition_hybrid_chunk(job.experts.data(), cnt, kGuStep, kDBytes,
                                     pin_gu[static_cast<std::size_t>(il)].data(),
                                     pin_d[static_cast<std::size_t>(il)].data(), kNExp, gu_runs, d_runs, rest);

        strm::ChunkTransferMetrics m{};
        for (const auto& r : gu_runs) {
            const std::size_t bytes = static_cast<std::size_t>(r.count) * kGuStep;
            std::memcpy(sb + static_cast<std::size_t>(r.j0) * kGuStep, r.src, bytes);
            m.pinned_htod_bytes += static_cast<std::int64_t>(bytes);
            ++m.pinned_htod_count;
            m.pinned_experts += r.count;
        }
        for (const auto& r : d_runs) {
            const std::size_t bytes = static_cast<std::size_t>(r.count) * kDBytes;
            std::memcpy(sb + down_at + static_cast<std::size_t>(r.j0) * kDBytes, r.src, bytes);
            m.pinned_htod_bytes += static_cast<std::int64_t>(bytes);
            ++m.pinned_htod_count;
        }

        if (!rest.empty()) {
            // Simulate 2-expert bounce sub-chunking with coalesced runs
            constexpr std::size_t kPerBounce = 4;
            std::vector<strm::BounceRun> bruns;
            std::vector<std::uint8_t> h_bounce(kPerBounce * (kGuStep + kDBytes), 0xAA);
            for (std::size_t i0 = 0; i0 < rest.size(); i0 += kPerBounce) {
                const std::size_t c = (rest.size() - i0 < kPerBounce) ? (rest.size() - i0) : kPerBounce;
                strm::coalesce_bounce_runs(rest.data() + i0, c, bruns);
                for (std::size_t ui = 0; ui < c; ++ui) {
                    const std::size_t ex = static_cast<std::size_t>(job.experts[static_cast<std::size_t>(rest[i0 + ui])]);
                    const std::uint8_t* src_g = host_gu[static_cast<std::size_t>(il)].data() + ex * kGuStep;
                    const std::uint8_t* src_d = host_d[static_cast<std::size_t>(il)].data() + ex * kDBytes;
                    std::memcpy(h_bounce.data() + ui * kGuStep, src_g, kGu2);
                    std::memset(h_bounce.data() + ui * kGuStep + kGu2, 0, kGuStep - kGu2);
                    std::memcpy(h_bounce.data() + c * kGuStep + ui * kDBytes, src_d, kDBytes);
                }
                for (const auto& r : bruns) {
                    const std::size_t gb = strm::bounce_gu_run_bytes(r.count, kGuStep, kGu2);
                    const std::size_t db = r.count * kDBytes;
                    std::memcpy(sb + static_cast<std::size_t>(r.j0) * kGuStep, h_bounce.data() + r.k0 * kGuStep, gb);
                    std::memcpy(sb + down_at + static_cast<std::size_t>(r.j0) * kDBytes,
                                h_bounce.data() + c * kGuStep + r.k0 * kDBytes, db);
                    m.bounce_htod_bytes += static_cast<std::int64_t>(gb + db);
                    m.bounce_htod_count += 2;
                }
                m.bounce_experts += static_cast<std::int64_t>(c);
                ++m.bounce_subchunks;
            }
        }

        std::memset(sb + down_at + static_cast<std::size_t>(cnt) * kDBytes, 0, kTail);
        m.wddm_kicks = 1;
        m.worker_stage_wait_ms = 0.05;
        m.worker_host_copy_ms = 0.10;
        m.worker_submit_ms = 0.02;

        // Release slot ownership from worker -> consumer
        CHECK(slot_owner[job.slot].exchange(2, std::memory_order_acq_rel) == 1);
        return m;
    }

    bool on_consumer_kick_free(int slot) override {
        CHECK(slot >= 0 && slot < k_slots);
        consumer_kicks.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void sync_upload_stream() override { sync_calls.fetch_add(1, std::memory_order_relaxed); }

    void verify_staged_slot(int il, const std::vector<std::int32_t>& ahead, const strm::SlotChunk& sc) {
        CHECK(slot_owner[sc.slot].load(std::memory_order_acquire) == 2);
        const std::size_t down_at = strm::align_up_pow2(static_cast<std::size_t>(sc.count) * kGuStep, 256u);
        const std::uint8_t* const sb =
            device_stage.data() + static_cast<std::size_t>(sc.slot) * slot_stride;
        for (int j = 0; j < sc.count; ++j) {
            const std::size_t ex = static_cast<std::size_t>(ahead[static_cast<std::size_t>(sc.offset + j)]);
            const std::uint8_t* exp_g = host_gu[static_cast<std::size_t>(il)].data() + ex * kGuStep;
            const std::uint8_t* exp_d = host_d[static_cast<std::size_t>(il)].data() + ex * kDBytes;
            CHECK(std::memcmp(sb + static_cast<std::size_t>(j) * kGuStep, exp_g, kGu2) == 0);
            CHECK(std::memcmp(sb + down_at + static_cast<std::size_t>(j) * kDBytes, exp_d, kDBytes) == 0);
        }
        const std::uint8_t* tail = sb + down_at + static_cast<std::size_t>(sc.count) * kDBytes;
        for (std::size_t b = 0; b < kTail; ++b) {
            CHECK(tail[b] == 0u);
        }
    }

    void consumer_finish_slot(int slot) {
        CHECK(slot_owner[slot].exchange(0, std::memory_order_acq_rel) == 2);
    }
};

static void test_streamer_end_to_end(bool cross_layer, bool test_overflow_and_drain) {
    constexpr int kSlots = 3;
    constexpr int kPerSlot = 9;
    constexpr std::size_t kSlotStride = 8192;
    MockHybridBackend backend(kSlots, kSlotStride);
    strm::StreamingTelemetryTracker telemetry;

    // Layer ahead lists: pinned 0..12 first, then unpinned 13..51 (52 cold experts -> 6 chunks: 9,9,9,9,8,8)
    // Chunk 0: 9 pinned (pure pinned)
    // Chunk 1: 4 pinned + 5 unpinned (mixed)
    // Chunks 2..5: pure bounce
    // Layer 5 is non-MoE when test_overflow_and_drain == true.
    std::vector<std::vector<std::int32_t>> aheads(MockHybridBackend::kNLayers);
    for (int il = 0; il < MockHybridBackend::kNLayers; ++il) {
        if (test_overflow_and_drain && il == 5) continue;
        for (int e = 0; e < 52; ++e) {
            aheads[static_cast<std::size_t>(il)].push_back(e);
        }
    }

    auto planner = [&](int il) -> strm::LayerPlanView {
        strm::LayerPlanView v{};
        if (il < 0 || il >= MockHybridBackend::kNLayers) return v;
        if (test_overflow_and_drain && il == 5) return v;
        v.experts = aheads[static_cast<std::size_t>(il)].data();
        v.count = static_cast<int>(aheads[static_cast<std::size_t>(il)].size());
        v.per_slot = kPerSlot;
        v.eligible = true;
        return v;
    };

    {
        strm::HybridRingStreamer streamer(backend, telemetry, kSlots, kSlotStride, MockHybridBackend::kNLayers,
                                          cross_layer, /*wddm_kick=*/true);
        strm::HybridRingStreamer::WindowScope scope(&streamer);

        for (int il = 0; il < MockHybridBackend::kNLayers; ++il) {
            if (test_overflow_and_drain && il == 5) {
                streamer.drain_for_non_ring();
                continue;
            }
            const int n_chunks = streamer.prepare_layer(il, planner);
            CHECK(n_chunks == 6);
            const bool has_overflow = (test_overflow_and_drain && il == 2);
            const int next_il =
                (il + 1 < MockHybridBackend::kNLayers && !(test_overflow_and_drain && il + 1 == 5)) ? (il + 1) : -1;

            streamer.before_cached(il, next_il, has_overflow, planner);
            for (int ci = 0; ci < n_chunks; ++ci) {
                const strm::SlotChunk sc = streamer.acquire_chunk(il, ci, next_il, has_overflow, planner);
                backend.verify_staged_slot(il, aheads[static_cast<std::size_t>(il)], sc);
                backend.consumer_finish_slot(sc.slot);
                streamer.release_chunk(il, sc.slot, next_il, has_overflow, planner);
            }
            if (has_overflow) {
                streamer.reset_for_overflow();
            }
            streamer.finish_layer(il);
        }
        scope.finish();
        const auto drained = streamer.drain_metrics();
        CHECK(drained.transfer.total_htod_bytes() > 0);
    }

    CHECK(backend.worker_started.load() == 1);
    const strm::TelemetrySnapshot snap = telemetry.snapshot();
    const std::uint64_t expected_layers = test_overflow_and_drain ? 7u : 8u;
    CHECK(snap.layers_run == expected_layers);
    CHECK(snap.chunks_enqueued == expected_layers * 6u);
    CHECK(snap.chunks_pure_pinned == expected_layers * 1u);
    CHECK(snap.chunks_mixed == expected_layers * 1u);
    CHECK(snap.chunks_pure_bounce == expected_layers * 4u);
    CHECK(snap.pinned_experts == static_cast<std::int64_t>(expected_layers * 13u));
    CHECK(snap.bounce_experts == static_cast<std::int64_t>(expected_layers * 39u));
    CHECK(snap.worker_wddm_kicks == expected_layers * 6u);
    CHECK(snap.consumer_wddm_kicks == expected_layers * 6u);
    if (cross_layer) {
        CHECK(snap.cross_layer_chunks > 0);
    } else {
        CHECK(snap.cross_layer_chunks == 0);
    }
    if (test_overflow_and_drain) {
        CHECK(snap.layers_overflow_reset == 1u);
        CHECK(snap.non_ring_drains == 1u);
        CHECK(backend.saw_ev_free_wait.load() >= 2);
    }
    CHECK(backend.saw_slot_free_wait.load() > 0);

    char summary[512];
    const int n = strm::StreamingTelemetryTracker::format_summary(snap, summary, sizeof(summary));
    CHECK(n > 0 && std::strstr(summary, "moe-turbo: prefill_streaming") != nullptr);
}

static void test_worker_exception_and_early_abort() {
    constexpr int kSlots = 3;
    constexpr std::size_t kSlotStride = 8192;

    // 1. Mid-transfer exception propagates cleanly to acquire_chunk
    {
        MockHybridBackend backend(kSlots, kSlotStride);
        backend.fail_on_layer = 0;
        backend.fail_on_chunk = 1;
        strm::StreamingTelemetryTracker telemetry;
        std::vector<std::int32_t> ahead = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        auto planner = [&](int il) -> strm::LayerPlanView {
            return il == 0 ? strm::LayerPlanView{ahead.data(), 10, 4, true} : strm::LayerPlanView{};
        };
        bool caught = false;
        try {
            strm::HybridRingStreamer streamer(backend, telemetry, kSlots, kSlotStride, 2, true, true);
            strm::HybridRingStreamer::WindowScope scope(&streamer);
            const int nc = streamer.prepare_layer(0, planner);
            CHECK(nc == 3);
            for (int ci = 0; ci < nc; ++ci) {
                const auto sc = streamer.acquire_chunk(0, ci, -1, false, planner);
                backend.consumer_finish_slot(sc.slot);
                streamer.release_chunk(0, sc.slot, -1, false, planner);
            }
            scope.finish();
        } catch (const std::runtime_error& ex) {
            caught = (std::strstr(ex.what(), "injected transfer failure") != nullptr);
        }
        CHECK(caught);
    }

    // 2. on_worker_start exception propagates cleanly
    {
        MockHybridBackend backend(kSlots, kSlotStride);
        backend.fail_on_start.store(true, std::memory_order_release);
        strm::StreamingTelemetryTracker telemetry;
        std::vector<std::int32_t> ahead = {0, 1, 2, 3};
        auto planner = [&](int il) -> strm::LayerPlanView {
            return il == 0 ? strm::LayerPlanView{ahead.data(), 4, 4, true} : strm::LayerPlanView{};
        };
        bool caught = false;
        try {
            strm::HybridRingStreamer streamer(backend, telemetry, kSlots, kSlotStride, 1, true, true);
            strm::HybridRingStreamer::WindowScope scope(&streamer);
            (void) streamer.prepare_layer(0, planner);
            (void) streamer.acquire_chunk(0, 0, -1, false, planner);
            scope.finish();
        } catch (const std::runtime_error& ex) {
            caught = (std::strstr(ex.what(), "injected on_worker_start failure") != nullptr);
        }
        CHECK(caught);
    }

    // 3. Early cancel_nothrow stops cleanly with queued jobs pending
    {
        MockHybridBackend backend(kSlots, kSlotStride);
        strm::StreamingTelemetryTracker telemetry;
        std::vector<std::int32_t> ahead(40);
        for (int i = 0; i < 40; ++i) ahead[static_cast<std::size_t>(i)] = i;
        auto planner = [&](int) -> strm::LayerPlanView { return strm::LayerPlanView{ahead.data(), 40, 8, true}; };
        strm::HybridRingStreamer streamer(backend, telemetry, kSlots, kSlotStride, 4, true, true);
        strm::HybridRingStreamer::WindowScope scope(&streamer);
        CHECK(streamer.prepare_layer(0, planner) == 5);
        const auto sc = streamer.acquire_chunk(0, 0, 1, false, planner);
        backend.consumer_finish_slot(sc.slot);
        streamer.release_chunk(0, sc.slot, 1, false, planner);
        scope.cancel_nothrow();
        CHECK(backend.sync_calls.load() >= 1);
    }
}

static void test_runtime_composition_root() {
    strm::Runtime rt(strm::parse_env_config("0"));
    CHECK(!rt.enabled());
    rt.set_config(strm::parse_env_config("1,slots=3,trace=1"));
    CHECK(rt.enabled());
    CHECK(rt.trace_enabled());
    rt.set_config(strm::parse_env_config("1,bad_key=9"));
    CHECK(!rt.enabled());
    CHECK(rt.telemetry().snapshot().fallback_counts[static_cast<std::size_t>(strm::FallbackReason::MalformedEnv)] >=
          1u);
}

int main() {
    test_env_parser_and_codec();
    test_eligibility_and_stage_cap();
    test_planner_and_hybrid_partition();
    test_streamer_end_to_end(/*cross_layer=*/true, /*test_overflow_and_drain=*/false);
    test_streamer_end_to_end(/*cross_layer=*/false, /*test_overflow_and_drain=*/false);
    test_streamer_end_to_end(/*cross_layer=*/true, /*test_overflow_and_drain=*/true);
    test_worker_exception_and_early_abort();
    test_runtime_composition_root();
    std::printf("[PASS] prefill/streaming contract suite passed\n");
    return 0;
}
