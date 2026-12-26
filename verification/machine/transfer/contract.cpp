// Offline pure-host contract tests for windows/machine/transfer/core.hpp.
// Requires NO CUDA toolkit and NO GPU. Verifies byte-pattern/digest parity,
// low-budget L2-bypass planning, nearest-rank percentiles, Hockney prefetch
// block math, and versioned JSON serialization.

#include "windows/machine/transfer/core.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_turbo::transfer;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool approx(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol;
}

void test_digest_and_u32x4_parity() {
    constexpr std::size_t kWords = 4096;  // 32 KiB, multiple of 2 words (16 B)
    constexpr std::uint64_t kSeed = 0x123456789ABCDEF0ull;
    std::vector<std::uint64_t> buf(kWords, 0);

    const BufferDigest d_fill = fill_host_pattern(buf.data(), kSeed, kWords, 0);
    const BufferDigest d_host = digest_host_words(buf.data(), kWords, 0);
    const BufferDigest d_math = expected_pattern_digest(kSeed, kWords, 0);
    check(d_fill == d_host, "fill_host_pattern and digest_host_words must match");
    check(d_fill == d_math, "expected_pattern_digest must match filled buffer");
    check(d_fill.to_hex().size() == 32u, "digest hex must be 32 chars");

    // Verify little-endian uint4 (u32x4) reduction matches host word digest across parallel splits.
    BufferDigest part_a;
    BufferDigest part_b;
    const std::size_t n_vec = kWords / 2u;
    for (std::size_t v = 0; v < n_vec; ++v) {
        const std::uint64_t w0 = buf[2u * v];
        const std::uint64_t w1 = buf[2u * v + 1u];
        const auto x = static_cast<std::uint32_t>(w0 & 0xFFFFFFFFull);
        const auto y = static_cast<std::uint32_t>(w0 >> 32);
        const auto z = static_cast<std::uint32_t>(w1 & 0xFFFFFFFFull);
        const auto w = static_cast<std::uint32_t>(w1 >> 32);
        if ((v & 1u) == 0u) {
            part_a.add_u32x4(static_cast<std::uint64_t>(v), x, y, z, w);
        } else {
            part_b.add_u32x4(static_cast<std::uint64_t>(v), x, y, z, w);
        }
    }
    part_a.combine(part_b);
    check(part_a == d_fill, "split u32x4 reduction must equal sequential host digest");

    // Non-zero base offset (slot-rotated 2 MiB slice).
    const BufferDigest slice_host = digest_host_words(buf.data() + 512, 512, 512);
    const BufferDigest slice_math = expected_pattern_digest(kSeed, 512, 512);
    check(slice_host == slice_math, "offset slice digest must match expected_pattern_digest");

    // Single-bit flip must invalidate digest.
    buf[1337] ^= 1ull << 41;
    check(digest_host_words(buf.data(), kWords, 0) != d_fill, "single-bit flip went undetected");
    buf[1337] ^= 1ull << 41;

    // Swapping two words must invalidate digest (position-sensitive).
    std::swap(buf[10], buf[20]);
    check(digest_host_words(buf.data(), kWords, 0) != d_fill, "word swap went undetected");
}

void test_budget_planning_and_l2_bypass() {
    // 1. RTX 4070 Laptop 8 GiB profile: 32 MiB L2, ~6.5 GiB free.
    {
        BudgetRequest req;
        req.total_vram_bytes = 8188ull * kMiB;
        req.free_vram_bytes = 6500ull * kMiB;
        req.l2_cache_bytes = 32ull * kMiB;
        const BudgetPlan p = plan_budgets(req);
        check(p.vram_budget_bytes == 256ull * kMiB, "4070 auto VRAM budget should stay at 256 MiB");
        check(p.pinned_budget_bytes == 32ull * kMiB, "default pinned budget should be 32 MiB");
        check(p.sustained_h2d_bytes == 32ull * kMiB, "sustained H2D should be 32 MiB");
        check(p.vram_d2d_copy_bytes == 64ull * kMiB, "4070 D2D copy should be 64 MiB (2x L2)");
        check(p.vram_d2d_working_set_bytes == 128ull * kMiB, "4070 D2D footprint should be 4x L2");
        check(p.vram_d2d_l2_bypass_verified, "4070 D2D must verify L2 bypass");
        check(approx(p.vram_d2d_l2_ratio, 4.0), "4070 D2D L2 ratio should be 4.0");
    }

    // 2. RTX 4090 / 5090 high-L2 profile (72 MiB and 96 MiB L2).
    {
        BudgetRequest req;
        req.total_vram_bytes = 24564ull * kMiB;
        req.free_vram_bytes = 22000ull * kMiB;
        req.l2_cache_bytes = 72ull * kMiB;
        const BudgetPlan p = plan_budgets(req);
        check(p.vram_d2d_copy_bytes == 144ull * kMiB, "72 MiB L2 needs 144 MiB per D2D buffer");
        check(p.vram_d2d_working_set_bytes == 288ull * kMiB, "72 MiB L2 needs 288 MiB footprint");
        check(p.vram_d2d_l2_bypass_verified, "72 MiB L2 bypass should be verified");
        check(p.vram_budget_bytes <= kDefaultAutoVramCapBytes, "auto VRAM cap must hold");

        req.total_vram_bytes = 32768ull * kMiB;
        req.free_vram_bytes = 28000ull * kMiB;
        req.l2_cache_bytes = 96ull * kMiB;
        const BudgetPlan p5090 = plan_budgets(req);
        check(p5090.vram_d2d_working_set_bytes == 384ull * kMiB, "96 MiB L2 needs 384 MiB");
        check(p5090.vram_d2d_l2_bypass_verified, "96 MiB L2 bypass should be verified");
    }

    // 3. Constrained free VRAM must NOT blindly grab memory or lie about L2 bypass.
    {
        BudgetRequest req;
        req.total_vram_bytes = 6144ull * kMiB;
        req.free_vram_bytes = 600ull * kMiB;
        req.l2_cache_bytes = 32ull * kMiB;
        const BudgetPlan p = plan_budgets(req);
        // safe_free = (600 - 256) / 4 = 86 MiB
        check(p.vram_budget_bytes == 86ull * kMiB, "tight VRAM must obey 25% above headroom cap");
        check(p.vram_d2d_working_set_bytes + kScratchReserveBytes <= p.vram_budget_bytes,
              "D2D footprint + scratch must stay inside vram_budget");
        check(!p.vram_d2d_l2_bypass_verified,
              "working_set < 4x L2 must NEVER claim l2_bypass_verified");
    }

    // 4. Explicit low VRAM budget override (64 MiB on 32 MiB L2).
    {
        BudgetRequest req;
        req.total_vram_bytes = 8188ull * kMiB;
        req.free_vram_bytes = 6500ull * kMiB;
        req.l2_cache_bytes = 32ull * kMiB;
        req.requested_vram_budget_bytes = 64ull * kMiB;
        const BudgetPlan p = plan_budgets(req);
        check(p.vram_budget_bytes == 64ull * kMiB, "explicit VRAM budget must be respected");
        check(p.vram_d2d_working_set_bytes == 60ull * kMiB, "D2D must fit within 64 MiB - scratch");
        check(!p.vram_d2d_l2_bypass_verified, "60 MiB on 32 MiB L2 is L2-resident, not bypassed");
    }

    // 5. Extreme low VRAM (12 MiB free): no underflow, cleanly clamps.
    {
        BudgetRequest req;
        req.total_vram_bytes = 4096ull * kMiB;
        req.free_vram_bytes = 12ull * kMiB;
        req.l2_cache_bytes = 4ull * kMiB;
        const BudgetPlan p = plan_budgets(req);
        check(p.vram_budget_bytes == 3ull * kMiB, "low free VRAM fallback uses 25% of free");
        check(p.sustained_h2d_bytes == 2ull * kMiB, "2 MiB still fits in 3 MiB - 1 MiB scratch");
        check(p.vram_d2d_copy_bytes == 0ull, "D2D skipped cleanly when two 2 MiB buffers do not fit");
        check(!p.vram_d2d_l2_bypass_verified, "skipped D2D cannot verify L2 bypass");
    }
}

void test_percentiles_and_prefetch_math() {
    std::vector<double> samples = {
        10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
        std::numeric_limits<double>::quiet_NaN(), -5.0,
        std::numeric_limits<double>::infinity(),
    };
    const LatencySummary s = summarize_latency(samples);
    check(s.count == 10u, "non-finite and negative samples must be filtered");
    check(approx(s.min_us, 10.0), "min mismatch");
    check(approx(s.mean_us, 55.0), "mean mismatch");
    check(approx(s.p50_us, 50.0), "nearest-rank p50 mismatch");
    check(approx(s.p95_us, 100.0), "nearest-rank p95 mismatch");
    check(approx(s.p99_us, 100.0), "nearest-rank p99 mismatch");
    check(approx(s.max_us, 100.0), "max mismatch");

    // Bandwidth: 2 MiB in 160 us => 2097152 / 160000 = 13.1072 GB/s.
    check(approx(bandwidth_gb_s(2ull * kMiB, 160.0), 13.1072, 1e-4), "bandwidth_gb_s mismatch");

    // Hockney linear model: 2 MiB = 180 us, 32 MiB = 2680 us.
    // slope = 2500 / 31457280 us/B (~12.582912 GB/s), startup = 180 - 166.666667 = 13.333333 us.
    const LinearTransferModel m =
        fit_linear_transfer(2ull * kMiB, 180.0, 32ull * kMiB, 2680.0);
    check(m.valid, "linear model must be valid");
    check(approx(m.startup_us, 40.0 / 3.0, 1e-4), "startup_us mismatch");
    check(approx(m.marginal_gb_s, 12.582912, 1e-4), "marginal_gb_s mismatch");

    // Overlap = 600 us, safety = 0.75 => budget = 450 us.
    // For 2 MiB block (180 us/block): discrete = floor(450/180) = 2;
    // coalesced = floor((450 - 13.3333) / 166.6667) = floor(2.62) = 2.
    const PrefetchBlocksEstimate e2 =
        estimate_prefetch_blocks(600.0, 2ull * kMiB, m, kDefaultSafetyFactor, 0.0);
    check(e2.feasible && e2.blocks == 2u && e2.coalesced_blocks == 2u,
          "2 MiB prefetch block count mismatch");

    // For 1.6875 MiB nominal Qwen4 expert: payload_us = 140.625 us, per_block = 153.9583 us.
    // Overlap = 620 us => budget = 465 us => discrete = 3 (461.875 <= 465), coalesced = 3.
    const PrefetchBlocksEstimate eq = estimate_prefetch_blocks(
        620.0, kQwen4NominalExpertBytes, m, kDefaultSafetyFactor, 0.0);
    check(eq.feasible && eq.blocks == 3u && eq.coalesced_blocks == 3u,
          "Qwen4 expert prefetch block count mismatch");

    // Zero overlap -> 0 blocks, not feasible.
    const PrefetchBlocksEstimate e0 =
        estimate_prefetch_blocks(0.0, kQwen4NominalExpertBytes, m, kDefaultSafetyFactor, 0.0);
    check(!e0.feasible && e0.blocks == 0u, "zero overlap must yield 0 blocks");
}

CalibrationReport build_synthetic_report() {
    CalibrationReport r;
    r.synthetic = true;
    r.device.index = 0;
    r.device.name = "Synthetic \"RTX\" Test GPU";
    const unsigned char uuid[16] = {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                                    0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
    const unsigned char luid[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    r.device.uuid = format_uuid(uuid);
    r.device.luid = format_luid(luid);
    r.device.pci_bus_id = "0000:01:00.0";
    r.device.compute_capability = "8.9";
    r.device.sm_count = 36;
    r.device.l2_cache_bytes = 32ull * kMiB;
    r.device.total_vram_bytes = 8188ull * kMiB;
    r.device.free_vram_before_bytes = 6800ull * kMiB;
    r.device.free_vram_after_bytes = 6800ull * kMiB;
    r.device.memory_bus_width_bits = 128;
    r.device.memory_clock_khz = 8001000;
    r.device.async_engine_count = 2;
    r.device.driver_model = "wddm";
    r.device.integrated = false;
    r.device.can_map_host_memory = true;
    r.device.unified_addressing = true;
    r.device.cuda_runtime_version = 12080;
    r.device.cuda_driver_version = 12080;

    r.budget.vram_budget_bytes = 256ull * kMiB;
    r.budget.pinned_budget_bytes = 32ull * kMiB;
    r.budget.pageable_budget_bytes = 32ull * kMiB;
    r.budget.peak_vram_allocated_bytes = 128ull * kMiB + 8192ull;
    r.budget.peak_pinned_allocated_bytes = 32ull * kMiB;
    r.budget.peak_pageable_allocated_bytes = 32ull * kMiB;
    r.budget.vram_reserve_headroom_bytes = 256ull * kMiB;
    r.budget.vram_released = true;
    r.budget.pinned_released = true;

    r.sampling.warmup_iterations = 3;
    r.sampling.measured_iterations = 20;
    r.sampling.chunk_bytes = 2ull * kMiB;
    r.sampling.sustained_h2d_bytes = 32ull * kMiB;
    r.sampling.vram_d2d_copy_bytes = 64ull * kMiB;
    r.sampling.vram_d2d_working_set_bytes = 128ull * kMiB;
    r.sampling.vram_d2d_l2_ratio = 4.0;
    r.sampling.vram_d2d_l2_bypass_verified = true;

    r.overhead.total_wall_ms = 510.5;
    r.overhead.setup_ms = 90.0;
    r.overhead.warmup_ms = 40.0;
    r.overhead.measure_ms = 270.0;
    r.overhead.verify_ms = 95.5;
    r.overhead.teardown_ms = 15.0;

    auto make_ok = [](const char* name, const char* family, const char* timing, const char* mode,
                      std::uint64_t payload, int bus_factor, std::uint64_t ws, double cuda_p50,
                      double cuda_p95, double wall_p50, double wall_p95, bool wall_primary) {
        PathMeasurement m;
        m.name = name;
        m.family = family;
        m.status = "ok";
        m.timing_source = timing;
        m.cache_mode = mode;
        m.payload_bytes = payload;
        m.bus_traffic_factor = bus_factor;
        m.effective_bytes = payload * static_cast<std::uint64_t>(bus_factor);
        m.working_set_bytes = ws;
        m.l2_bypass_verified = true;
        m.warmup = 3;
        m.samples = 20;
        m.bytes_verified = true;
        m.digest_hex = "0123456789abcdef0123456789abcdef";
        m.cuda_event_us = LatencySummary{20, cuda_p50 * 0.96, cuda_p50 * 1.01, cuda_p50, cuda_p95,
                                         cuda_p95 * 1.01, cuda_p95 * 1.02};
        m.host_wall_us = LatencySummary{20, wall_p50 * 0.96, wall_p50 * 1.01, wall_p50, wall_p95,
                                        wall_p95 * 1.01, wall_p95 * 1.02};
        m.latency_us = wall_primary ? m.host_wall_us : m.cuda_event_us;
        m.host_overhead_p50_us = wall_p50 > cuda_p50 ? (wall_p50 - cuda_p50) : 0.0;
        m.bandwidth_gb_s = bandwidth_gb_s(m.effective_bytes, m.latency_us.p50_us);
        m.bandwidth_p95_gb_s = bandwidth_gb_s(m.effective_bytes, m.latency_us.p95_us);
        m.payload_gb_s = bandwidth_gb_s(m.payload_bytes, m.latency_us.p50_us);
        return m;
    };

    r.paths.push_back(make_ok("pinned_h2d_2mib", "pinned_h2d", "cuda_event", "dma_pinned",
                              2ull * kMiB, 1, 32ull * kMiB, 180.0, 195.0, 205.0, 225.0, false));
    r.paths.push_back(make_ok("pinned_h2d_sustained", "pinned_h2d", "cuda_event", "dma_pinned",
                              32ull * kMiB, 1, 32ull * kMiB, 2680.0, 2760.0, 2710.0, 2790.0,
                              false));
    r.paths.push_back(make_ok("pageable_h2d_2mib", "pageable_h2d", "host_wall_e2e",
                              "host_staged_pageable", 2ull * kMiB, 1, 32ull * kMiB, 200.0, 220.0,
                              420.0, 470.0, true));
    r.paths.push_back(make_ok("pageable_h2d_sustained", "pageable_h2d", "host_wall_e2e",
                              "host_staged_pageable", 32ull * kMiB, 1, 32ull * kMiB, 3100.0,
                              3250.0, 6200.0, 6600.0, true));
    r.paths.push_back(make_ok("vram_d2d_sustained", "vram_d2d", "cuda_event",
                              "d2d_ring_l2_bypass", 64ull * kMiB, 2, 128ull * kMiB, 560.0, 580.0,
                              590.0, 615.0, false));
    r.paths.push_back(make_ok("vram_d2d_2mib", "vram_d2d", "cuda_event", "d2d_ring_l2_bypass",
                              2ull * kMiB, 2, 128ull * kMiB, 22.0, 25.0, 45.0, 52.0, false));
    r.paths.push_back(make_ok("mapped_uva_read_2mib", "mapped_uva_read", "cuda_event",
                              "ld_cv_system_bypass", 2ull * kMiB, 1, 32ull * kMiB, 210.0, 230.0,
                              235.0, 260.0, false));
    r.paths.push_back(make_ok("mapped_uva_read_sustained", "mapped_uva_read", "cuda_event",
                              "ld_cv_system_bypass", 32ull * kMiB, 1, 32ull * kMiB, 3150.0,
                              3280.0, 3185.0, 3320.0, false));
    r.all_verified = true;
    return r;
}

void test_json_serialization() {
    check(json_escape("a\"b\\c\n\x01") == "a\\\"b\\\\c\\n\\u0001", "json_escape failed");
    const CalibrationReport r = build_synthetic_report();
    const std::string json = serialize_report_json(r);
    check(json.find("\"schema_version\": 1") != std::string::npos, "missing schema_version");
    check(json.find("\"schema_name\": \"moe_turbo.machine.transfer\"") != std::string::npos,
          "missing schema_name");
    check(json.find("Synthetic \\\"RTX\\\" Test GPU") != std::string::npos,
          "device.name must be JSON-escaped");
    check(json.find("GPU-01234567-89ab-cdef-fedc-ba9876543210") != std::string::npos,
          "UUID formatting mismatch");
    check(json.find("\"luid\": \"1122334455667788\"") != std::string::npos,
          "LUID formatting mismatch");
    check(json.find("\"all_verified\": true") != std::string::npos, "missing all_verified");
    check(json.find("nan") == std::string::npos && json.find("inf") == std::string::npos,
          "JSON must never emit NaN/Inf");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--emit-synthetic-json") == 0) {
        const std::string json = serialize_report_json(build_synthetic_report());
        std::fwrite(json.data(), 1, json.size(), stdout);
        return 0;
    }
    test_digest_and_u32x4_parity();
    test_budget_planning_and_l2_bypass();
    test_percentiles_and_prefetch_math();
    test_json_serialization();
    std::puts("transfer core contract passed");
    return 0;
}
