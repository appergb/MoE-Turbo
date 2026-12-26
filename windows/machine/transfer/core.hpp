#pragma once

// Portable C++17/C++20 core for Windows CUDA transfer bandwidth calibration.
// Deliberately free of CUDA, Win32, and OS headers so budget planning,
// deterministic byte checksums, percentile math, JSON serialization, and
// prefetch window analysis can be tested offline without a GPU.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#define MOE_TRANSFER_HD __host__ __device__
#else
#define MOE_TRANSFER_HD
#endif

namespace moe_turbo::transfer {

inline constexpr int kSchemaVersion = 1;
inline constexpr const char* kSchemaName = "moe_turbo.machine.transfer";
inline constexpr const char* kBenchmarkVersion = "1.0.0";

inline constexpr std::uint64_t kMiB = 1024ull * 1024ull;
inline constexpr std::uint64_t kDefaultChunkBytes = 2ull * kMiB;
inline constexpr std::uint64_t kQwen4NominalExpertBytes = 1769472ull;  // 1.6875 MiB
inline constexpr std::uint64_t kDefaultSustainedH2DBytes = 32ull * kMiB;
inline constexpr std::uint64_t kDefaultPinnedBudgetBytes = 32ull * kMiB;
inline constexpr std::uint64_t kDefaultVramHeadroomBytes = 256ull * kMiB;
inline constexpr std::uint64_t kDefaultAutoVramFloorBytes = 256ull * kMiB;
inline constexpr std::uint64_t kDefaultAutoVramCapBytes = 512ull * kMiB;
inline constexpr std::uint64_t kMaxPinnedBudgetBytes = 128ull * kMiB;
inline constexpr std::uint64_t kMaxExplicitVramBudgetBytes = 1024ull * kMiB;
inline constexpr std::uint64_t kScratchReserveBytes = 1ull * kMiB;
inline constexpr std::uint64_t kL2BypassMultiplier = 4ull;
inline constexpr double kDefaultSafetyFactor = 0.75;

MOE_TRANSFER_HD inline std::uint64_t rotl64(std::uint64_t x, unsigned int r) noexcept {
    r &= 63u;
    return r == 0u ? x : ((x << r) | (x >> (64u - r)));
}

MOE_TRANSFER_HD inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Deterministic non-trivial 64-bit payload word for byte verification.
MOE_TRANSFER_HD inline std::uint64_t pattern_word(std::uint64_t seed,
                                                  std::uint64_t word_idx) noexcept {
    return splitmix64(seed ^ (word_idx * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull));
}

// Position-sensitive mixing so reordering, stale pages, or single-bit flips fail checks.
MOE_TRANSFER_HD inline std::uint64_t mix_tagged_word(std::uint64_t word_idx,
                                                     std::uint64_t value) noexcept {
    return splitmix64(value ^ (word_idx * 0x9E3779B97F4A7C15ull + 0x94D049BB133111EBull));
}

// Order-independent 128-bit accumulator (wrapping sum + rotated XOR) usable on
// both CPU and massively parallel GPU block reductions.
struct BufferDigest {
    std::uint64_t sum = 0;
    std::uint64_t xsum = 0;

    MOE_TRANSFER_HD inline void add_word(std::uint64_t word_idx, std::uint64_t value) noexcept {
        const std::uint64_t mixed = mix_tagged_word(word_idx, value);
        sum += mixed;
        xsum ^= rotl64(mixed, static_cast<unsigned int>(word_idx & 63ull));
    }

    MOE_TRANSFER_HD inline void add_u32x4(std::uint64_t vec_idx, std::uint32_t x, std::uint32_t y,
                                          std::uint32_t z, std::uint32_t w) noexcept {
        const std::uint64_t w0 =
            static_cast<std::uint64_t>(x) | (static_cast<std::uint64_t>(y) << 32);
        const std::uint64_t w1 =
            static_cast<std::uint64_t>(z) | (static_cast<std::uint64_t>(w) << 32);
        const std::uint64_t base = vec_idx * 2ull;
        add_word(base, w0);
        add_word(base + 1ull, w1);
    }

    MOE_TRANSFER_HD inline void combine(const BufferDigest& other) noexcept {
        sum += other.sum;
        xsum ^= other.xsum;
    }

    MOE_TRANSFER_HD inline bool operator==(const BufferDigest& other) const noexcept {
        return sum == other.sum && xsum == other.xsum;
    }

    MOE_TRANSFER_HD inline bool operator!=(const BufferDigest& other) const noexcept {
        return !(*this == other);
    }

    inline std::string to_hex() const {
        char buf[33] = {};
        std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                      static_cast<unsigned long long>(sum),
                      static_cast<unsigned long long>(xsum));
        return std::string(buf);
    }
};

inline BufferDigest fill_host_pattern(std::uint64_t* dst, std::uint64_t seed,
                                      std::size_t n_words,
                                      std::uint64_t base_word_idx = 0) noexcept {
    BufferDigest digest;
    for (std::size_t i = 0; i < n_words; ++i) {
        const std::uint64_t idx = base_word_idx + static_cast<std::uint64_t>(i);
        const std::uint64_t word = pattern_word(seed, idx);
        dst[i] = word;
        digest.add_word(idx, word);
    }
    return digest;
}

inline BufferDigest digest_host_words(const std::uint64_t* src, std::size_t n_words,
                                      std::uint64_t base_word_idx = 0) noexcept {
    BufferDigest digest;
    for (std::size_t i = 0; i < n_words; ++i) {
        const std::uint64_t idx = base_word_idx + static_cast<std::uint64_t>(i);
        digest.add_word(idx, src[i]);
    }
    return digest;
}

// Compute expected digest directly from seed without allocating host memory
// (used to cross-check GPU-generated VRAM D2D payloads from the CPU side).
inline BufferDigest expected_pattern_digest(std::uint64_t seed, std::size_t n_words,
                                            std::uint64_t base_word_idx = 0) noexcept {
    BufferDigest digest;
    for (std::size_t i = 0; i < n_words; ++i) {
        const std::uint64_t idx = base_word_idx + static_cast<std::uint64_t>(i);
        digest.add_word(idx, pattern_word(seed, idx));
    }
    return digest;
}

inline std::uint64_t align_down(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment == 0) return value;
    return (value / alignment) * alignment;
}

inline std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment == 0) return value;
    const std::uint64_t rem = value % alignment;
    if (rem == 0) return value;
    if (value > (std::numeric_limits<std::uint64_t>::max)() - (alignment - rem)) {
        return align_down((std::numeric_limits<std::uint64_t>::max)(), alignment);
    }
    return value + (alignment - rem);
}

struct BudgetRequest {
    std::uint64_t free_vram_bytes = 0;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t l2_cache_bytes = 0;
    std::uint64_t requested_vram_budget_bytes = 0;  // 0 = low-footprint auto
    std::uint64_t requested_pinned_budget_bytes = kDefaultPinnedBudgetBytes;
    std::uint64_t requested_chunk_bytes = kDefaultChunkBytes;
    std::uint64_t requested_h2d_bytes = kDefaultSustainedH2DBytes;
    std::uint64_t vram_headroom_bytes = kDefaultVramHeadroomBytes;
};

struct BudgetPlan {
    std::uint64_t chunk_bytes = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t pinned_budget_bytes = 0;
    std::uint64_t pageable_budget_bytes = 0;
    std::uint64_t vram_reserve_headroom_bytes = 0;
    std::uint64_t sustained_h2d_bytes = 0;
    std::uint64_t uva_bytes = 0;
    std::uint64_t vram_d2d_copy_bytes = 0;
    std::uint64_t vram_d2d_working_set_bytes = 0;
    double vram_d2d_l2_ratio = 0.0;
    bool vram_d2d_l2_bypass_verified = false;
};

// Plan conservative VRAM and pinned host quotas so we never blindly grab memory
// and never disguise L2 cache replay as physical VRAM bandwidth.
inline BudgetPlan plan_budgets(const BudgetRequest& req) noexcept {
    BudgetPlan plan;
    const std::uint64_t chunk =
        req.requested_chunk_bytes >= kMiB ? align_down(req.requested_chunk_bytes, kMiB)
                                          : kDefaultChunkBytes;
    plan.chunk_bytes = chunk;
    plan.vram_reserve_headroom_bytes = req.vram_headroom_bytes;

    // Never allocate more than 25% of free VRAM above the desktop/OS headroom.
    std::uint64_t safe_free_vram = 0;
    if (req.free_vram_bytes > req.vram_headroom_bytes) {
        safe_free_vram = (req.free_vram_bytes - req.vram_headroom_bytes) / 4ull;
    } else {
        safe_free_vram = req.free_vram_bytes / 4ull;
    }
    safe_free_vram = align_down(safe_free_vram, kMiB);

    // Target D2D footprint: at least 64 MiB and >= 4x L2 cache so src + dst
    // sequentially evicts L2 on every pass (copy_bytes = working_set / 2 >= 2x L2).
    const std::uint64_t min_d2d_copy =
        (std::max)(32ull * kMiB, align_up(req.l2_cache_bytes * (kL2BypassMultiplier / 2ull), chunk));
    const std::uint64_t target_d2d_ws = min_d2d_copy * 2ull;

    std::uint64_t vram_cap = 0;
    if (req.requested_vram_budget_bytes > 0) {
        vram_cap = (std::min)(req.requested_vram_budget_bytes, kMaxExplicitVramBudgetBytes);
    } else {
        const std::uint64_t auto_target =
            (std::max)(kDefaultAutoVramFloorBytes, target_d2d_ws + kScratchReserveBytes);
        vram_cap = (std::min)(auto_target, kDefaultAutoVramCapBytes);
    }
    plan.vram_budget_bytes = (std::min)(vram_cap, safe_free_vram);

    const std::uint64_t pinned_cap =
        (std::min)(req.requested_pinned_budget_bytes, kMaxPinnedBudgetBytes);
    plan.pinned_budget_bytes = align_down(pinned_cap, kMiB);

    // Single-buffer paths (pinned H2D, pageable H2D, UVA scratch) share one
    // device buffer plus small checksum scratch inside vram_budget_bytes.
    const std::uint64_t usable_vram_single =
        plan.vram_budget_bytes > kScratchReserveBytes
            ? plan.vram_budget_bytes - kScratchReserveBytes
            : 0ull;
    const std::uint64_t h2d_limit =
        (std::min)(req.requested_h2d_bytes,
                   (std::min)(plan.pinned_budget_bytes, usable_vram_single));
    plan.sustained_h2d_bytes = align_down(h2d_limit, chunk);
    plan.pageable_budget_bytes = plan.sustained_h2d_bytes;
    plan.uva_bytes = plan.sustained_h2d_bytes;

    // D2D path needs two disjoint device buffers (src + dst) plus scratch.
    const std::uint64_t max_d2d_copy = align_down(usable_vram_single / 2ull, chunk);
    plan.vram_d2d_copy_bytes = (std::min)(min_d2d_copy, max_d2d_copy);
    plan.vram_d2d_working_set_bytes = plan.vram_d2d_copy_bytes * 2ull;

    if (req.l2_cache_bytes > 0) {
        plan.vram_d2d_l2_ratio =
            static_cast<double>(plan.vram_d2d_working_set_bytes) /
            static_cast<double>(req.l2_cache_bytes);
        plan.vram_d2d_l2_bypass_verified =
            plan.vram_d2d_copy_bytes >= chunk &&
            plan.vram_d2d_working_set_bytes >= kL2BypassMultiplier * req.l2_cache_bytes;
    } else {
        plan.vram_d2d_l2_ratio = 0.0;
        plan.vram_d2d_l2_bypass_verified = plan.vram_d2d_copy_bytes >= chunk;
    }

    return plan;
}

struct LatencySummary {
    std::uint64_t count = 0;
    double min_us = 0.0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

inline double nearest_rank_percentile(const std::vector<double>& sorted, double q) noexcept {
    if (sorted.empty()) return 0.0;
    if (q <= 0.0) return sorted.front();
    if (q >= 1.0) return sorted.back();
    const double pos = q * static_cast<double>(sorted.size());
    std::size_t idx = pos <= 1.0 ? 0u : static_cast<std::size_t>(std::ceil(pos)) - 1u;
    if (idx >= sorted.size()) idx = sorted.size() - 1u;
    return sorted[idx];
}

inline LatencySummary summarize_latency(std::vector<double> samples) noexcept {
    LatencySummary out;
    std::vector<double> valid;
    valid.reserve(samples.size());
    for (const double v : samples) {
        if (std::isfinite(v) && v >= 0.0) valid.push_back(v);
    }
    if (valid.empty()) return out;
    out.count = static_cast<std::uint64_t>(valid.size());
    double sum = 0.0;
    for (const double v : valid) sum += v;
    out.mean_us = sum / static_cast<double>(valid.size());
    std::sort(valid.begin(), valid.end());
    out.min_us = valid.front();
    out.max_us = valid.back();
    out.p50_us = nearest_rank_percentile(valid, 0.50);
    out.p95_us = nearest_rank_percentile(valid, 0.95);
    out.p99_us = nearest_rank_percentile(valid, 0.99);
    return out;
}

// Decimal GB/s (1 GB = 10^9 bytes), consistent with docs/architecture/INFERENCE.md
// and windows/machine/bandwidth.cpp.
inline double bandwidth_gb_s(std::uint64_t bytes, double elapsed_us) noexcept {
    if (!std::isfinite(elapsed_us) || elapsed_us <= 0.0 || bytes == 0) return 0.0;
    return static_cast<double>(bytes) / (elapsed_us * 1000.0);
}

struct DeviceIdentity {
    int index = 0;
    std::string name;
    std::string uuid;
    std::string luid;
    std::string pci_bus_id;
    std::string compute_capability;
    int sm_count = 0;
    std::uint64_t l2_cache_bytes = 0;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t free_vram_before_bytes = 0;
    std::uint64_t free_vram_after_bytes = 0;
    int memory_bus_width_bits = 0;
    int memory_clock_khz = 0;
    int async_engine_count = 0;
    std::string driver_model;
    bool integrated = false;
    bool can_map_host_memory = false;
    bool unified_addressing = false;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
};

struct BudgetReport {
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t pinned_budget_bytes = 0;
    std::uint64_t pageable_budget_bytes = 0;
    std::uint64_t peak_vram_allocated_bytes = 0;
    std::uint64_t peak_pinned_allocated_bytes = 0;
    std::uint64_t peak_pageable_allocated_bytes = 0;
    std::uint64_t vram_reserve_headroom_bytes = 0;
    bool vram_released = false;
    bool pinned_released = false;
};

struct SamplingReport {
    int warmup_iterations = 0;
    int measured_iterations = 0;
    std::uint64_t chunk_bytes = 0;
    std::uint64_t sustained_h2d_bytes = 0;
    std::uint64_t vram_d2d_copy_bytes = 0;
    std::uint64_t vram_d2d_working_set_bytes = 0;
    double vram_d2d_l2_ratio = 0.0;
    bool vram_d2d_l2_bypass_verified = false;
};

struct OverheadReport {
    double total_wall_ms = 0.0;
    double setup_ms = 0.0;
    double warmup_ms = 0.0;
    double measure_ms = 0.0;
    double verify_ms = 0.0;
    double teardown_ms = 0.0;
};

struct PathMeasurement {
    std::string name;
    std::string family;
    std::string status;  // "ok", "degraded_l2_resident", "skipped"
    std::string skip_reason;
    std::string timing_source;  // "cuda_event", "host_wall_e2e"
    std::string cache_mode;
    std::uint64_t payload_bytes = 0;
    int bus_traffic_factor = 1;
    std::uint64_t effective_bytes = 0;
    std::uint64_t working_set_bytes = 0;
    bool l2_bypass_verified = false;
    int warmup = 0;
    int samples = 0;
    bool bytes_verified = false;
    std::string digest_hex;
    LatencySummary latency_us;
    LatencySummary host_wall_us;
    LatencySummary cuda_event_us;
    double host_overhead_p50_us = 0.0;
    double bandwidth_gb_s = 0.0;
    double bandwidth_p95_gb_s = 0.0;
    double payload_gb_s = 0.0;
};

struct CalibrationReport {
    int schema_version = kSchemaVersion;
    std::string schema_name = kSchemaName;
    std::string benchmark_version = kBenchmarkVersion;
    bool synthetic = false;
    DeviceIdentity device;
    BudgetReport budget;
    SamplingReport sampling;
    OverheadReport overhead;
    std::vector<PathMeasurement> paths;
    bool all_verified = false;
};

inline std::string format_uuid(const unsigned char bytes[16]) {
    char buf[41] = {};
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
    return std::string(buf);
}

inline std::string format_luid(const unsigned char bytes[8]) {
    char buf[17] = {};
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
                  bytes[0], bytes[1], bytes[2], bytes[3],
                  bytes[4], bytes[5], bytes[6], bytes[7]);
    return std::string(buf);
}

inline std::string json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 8u);
    for (const unsigned char ch : raw) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20u) {
                    char esc[7] = {};
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(ch));
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

inline double safe_finite(double value) noexcept {
    return std::isfinite(value) ? value : 0.0;
}

inline std::string format_fixed(double value, int precision = 3) {
    char fmt[16] = {};
    std::snprintf(fmt, sizeof(fmt), "%%.%df", precision);
    char buf[64] = {};
    std::snprintf(buf, sizeof(buf), fmt, safe_finite(value));
    return std::string(buf);
}

inline std::string serialize_latency_json(const LatencySummary& s) {
    std::string out = "{";
    out += "\"count\":" + std::to_string(s.count);
    out += ",\"min\":" + format_fixed(s.min_us, 3);
    out += ",\"mean\":" + format_fixed(s.mean_us, 3);
    out += ",\"p50\":" + format_fixed(s.p50_us, 3);
    out += ",\"p95\":" + format_fixed(s.p95_us, 3);
    out += ",\"p99\":" + format_fixed(s.p99_us, 3);
    out += ",\"max\":" + format_fixed(s.max_us, 3);
    out += "}";
    return out;
}

inline std::string serialize_report_json(const CalibrationReport& r) {
    auto qstr = [](const std::string& s) { return "\"" + json_escape(s) + "\""; };
    auto qbool = [](bool b) -> std::string { return b ? "true" : "false"; };

    std::string out;
    out.reserve(8192);
    out += "{\n";
    out += "  \"schema_version\": " + std::to_string(r.schema_version) + ",\n";
    out += "  \"schema_name\": " + qstr(r.schema_name) + ",\n";
    out += "  \"benchmark_version\": " + qstr(r.benchmark_version) + ",\n";
    out += "  \"synthetic\": " + qbool(r.synthetic) + ",\n";

    out += "  \"device\": {\n";
    out += "    \"index\": " + std::to_string(r.device.index) + ",\n";
    out += "    \"name\": " + qstr(r.device.name) + ",\n";
    out += "    \"uuid\": " + qstr(r.device.uuid) + ",\n";
    out += "    \"luid\": " + qstr(r.device.luid) + ",\n";
    out += "    \"pci_bus_id\": " + qstr(r.device.pci_bus_id) + ",\n";
    out += "    \"compute_capability\": " + qstr(r.device.compute_capability) + ",\n";
    out += "    \"sm_count\": " + std::to_string(r.device.sm_count) + ",\n";
    out += "    \"l2_cache_bytes\": " + std::to_string(r.device.l2_cache_bytes) + ",\n";
    out += "    \"total_vram_bytes\": " + std::to_string(r.device.total_vram_bytes) + ",\n";
    out += "    \"free_vram_before_bytes\": " + std::to_string(r.device.free_vram_before_bytes) + ",\n";
    out += "    \"free_vram_after_bytes\": " + std::to_string(r.device.free_vram_after_bytes) + ",\n";
    out += "    \"memory_bus_width_bits\": " + std::to_string(r.device.memory_bus_width_bits) + ",\n";
    out += "    \"memory_clock_khz\": " + std::to_string(r.device.memory_clock_khz) + ",\n";
    out += "    \"async_engine_count\": " + std::to_string(r.device.async_engine_count) + ",\n";
    out += "    \"driver_model\": " + qstr(r.device.driver_model) + ",\n";
    out += "    \"integrated\": " + qbool(r.device.integrated) + ",\n";
    out += "    \"can_map_host_memory\": " + qbool(r.device.can_map_host_memory) + ",\n";
    out += "    \"unified_addressing\": " + qbool(r.device.unified_addressing) + ",\n";
    out += "    \"cuda_runtime_version\": " + std::to_string(r.device.cuda_runtime_version) + ",\n";
    out += "    \"cuda_driver_version\": " + std::to_string(r.device.cuda_driver_version) + "\n";
    out += "  },\n";

    out += "  \"budget\": {\n";
    out += "    \"vram_budget_bytes\": " + std::to_string(r.budget.vram_budget_bytes) + ",\n";
    out += "    \"pinned_budget_bytes\": " + std::to_string(r.budget.pinned_budget_bytes) + ",\n";
    out += "    \"pageable_budget_bytes\": " + std::to_string(r.budget.pageable_budget_bytes) + ",\n";
    out += "    \"peak_vram_allocated_bytes\": " + std::to_string(r.budget.peak_vram_allocated_bytes) + ",\n";
    out += "    \"peak_pinned_allocated_bytes\": " + std::to_string(r.budget.peak_pinned_allocated_bytes) + ",\n";
    out += "    \"peak_pageable_allocated_bytes\": " + std::to_string(r.budget.peak_pageable_allocated_bytes) + ",\n";
    out += "    \"vram_reserve_headroom_bytes\": " + std::to_string(r.budget.vram_reserve_headroom_bytes) + ",\n";
    out += "    \"vram_released\": " + qbool(r.budget.vram_released) + ",\n";
    out += "    \"pinned_released\": " + qbool(r.budget.pinned_released) + "\n";
    out += "  },\n";

    out += "  \"sampling\": {\n";
    out += "    \"warmup_iterations\": " + std::to_string(r.sampling.warmup_iterations) + ",\n";
    out += "    \"measured_iterations\": " + std::to_string(r.sampling.measured_iterations) + ",\n";
    out += "    \"chunk_bytes\": " + std::to_string(r.sampling.chunk_bytes) + ",\n";
    out += "    \"sustained_h2d_bytes\": " + std::to_string(r.sampling.sustained_h2d_bytes) + ",\n";
    out += "    \"vram_d2d_copy_bytes\": " + std::to_string(r.sampling.vram_d2d_copy_bytes) + ",\n";
    out += "    \"vram_d2d_working_set_bytes\": " + std::to_string(r.sampling.vram_d2d_working_set_bytes) + ",\n";
    out += "    \"vram_d2d_l2_ratio\": " + format_fixed(r.sampling.vram_d2d_l2_ratio, 3) + ",\n";
    out += "    \"vram_d2d_l2_bypass_verified\": " + qbool(r.sampling.vram_d2d_l2_bypass_verified) + "\n";
    out += "  },\n";

    out += "  \"overhead\": {\n";
    out += "    \"total_wall_ms\": " + format_fixed(r.overhead.total_wall_ms, 3) + ",\n";
    out += "    \"setup_ms\": " + format_fixed(r.overhead.setup_ms, 3) + ",\n";
    out += "    \"warmup_ms\": " + format_fixed(r.overhead.warmup_ms, 3) + ",\n";
    out += "    \"measure_ms\": " + format_fixed(r.overhead.measure_ms, 3) + ",\n";
    out += "    \"verify_ms\": " + format_fixed(r.overhead.verify_ms, 3) + ",\n";
    out += "    \"teardown_ms\": " + format_fixed(r.overhead.teardown_ms, 3) + "\n";
    out += "  },\n";

    out += "  \"paths\": [\n";
    for (std::size_t i = 0; i < r.paths.size(); ++i) {
        const auto& p = r.paths[i];
        out += "    {\n";
        out += "      \"name\": " + qstr(p.name) + ",\n";
        out += "      \"family\": " + qstr(p.family) + ",\n";
        out += "      \"status\": " + qstr(p.status) + ",\n";
        out += "      \"skip_reason\": " + qstr(p.skip_reason) + ",\n";
        out += "      \"timing_source\": " + qstr(p.timing_source) + ",\n";
        out += "      \"cache_mode\": " + qstr(p.cache_mode) + ",\n";
        out += "      \"payload_bytes\": " + std::to_string(p.payload_bytes) + ",\n";
        out += "      \"bus_traffic_factor\": " + std::to_string(p.bus_traffic_factor) + ",\n";
        out += "      \"effective_bytes\": " + std::to_string(p.effective_bytes) + ",\n";
        out += "      \"working_set_bytes\": " + std::to_string(p.working_set_bytes) + ",\n";
        out += "      \"l2_bypass_verified\": " + qbool(p.l2_bypass_verified) + ",\n";
        out += "      \"warmup\": " + std::to_string(p.warmup) + ",\n";
        out += "      \"samples\": " + std::to_string(p.samples) + ",\n";
        out += "      \"bytes_verified\": " + qbool(p.bytes_verified) + ",\n";
        out += "      \"digest_hex\": " + qstr(p.digest_hex) + ",\n";
        out += "      \"latency_us\": " + serialize_latency_json(p.latency_us) + ",\n";
        out += "      \"host_wall_us\": " + serialize_latency_json(p.host_wall_us) + ",\n";
        out += "      \"cuda_event_us\": " + serialize_latency_json(p.cuda_event_us) + ",\n";
        out += "      \"host_overhead_p50_us\": " + format_fixed(p.host_overhead_p50_us, 3) + ",\n";
        out += "      \"bandwidth_gb_s\": " + format_fixed(p.bandwidth_gb_s, 3) + ",\n";
        out += "      \"bandwidth_p95_gb_s\": " + format_fixed(p.bandwidth_p95_gb_s, 3) + ",\n";
        out += "      \"payload_gb_s\": " + format_fixed(p.payload_gb_s, 3) + "\n";
        out += (i + 1u < r.paths.size()) ? "    },\n" : "    }\n";
    }
    out += "  ],\n";
    out += "  \"all_verified\": " + qbool(r.all_verified) + "\n";
    out += "}\n";
    return out;
}

// Analytical Hockney alpha-beta transfer estimate matching windows/machine/transfer/analyze.py.
struct LinearTransferModel {
    double startup_us = 0.0;
    double us_per_byte = 0.0;
    double marginal_gb_s = 0.0;
    bool valid = false;
};

inline LinearTransferModel fit_linear_transfer(std::uint64_t small_bytes, double small_us,
                                               std::uint64_t large_bytes,
                                               double large_us) noexcept {
    LinearTransferModel m;
    if (small_bytes == 0 || !std::isfinite(small_us) || small_us <= 0.0) return m;
    if (large_bytes > small_bytes && std::isfinite(large_us) && large_us > small_us) {
        const double slope =
            (large_us - small_us) / static_cast<double>(large_bytes - small_bytes);
        const double intercept = small_us - slope * static_cast<double>(small_bytes);
        if (intercept >= 0.0) {
            m.startup_us = intercept;
            m.us_per_byte = slope;
        } else {
            m.startup_us = 0.0;
            m.us_per_byte = large_us / static_cast<double>(large_bytes);
        }
    } else if (large_bytes > 0 && std::isfinite(large_us) && large_us > 0.0) {
        m.startup_us = 0.0;
        m.us_per_byte = large_us / static_cast<double>(large_bytes);
    } else {
        m.startup_us = 0.0;
        m.us_per_byte = small_us / static_cast<double>(small_bytes);
    }
    m.marginal_gb_s = m.us_per_byte > 0.0 ? (1.0 / (m.us_per_byte * 1000.0)) : 0.0;
    m.valid = m.us_per_byte > 0.0;
    return m;
}

struct PrefetchBlocksEstimate {
    double effective_budget_us = 0.0;
    double per_block_us = 0.0;
    std::uint64_t blocks = 0;
    std::uint64_t coalesced_blocks = 0;
    bool feasible = false;
};

inline PrefetchBlocksEstimate estimate_prefetch_blocks(double overlap_us,
                                                       std::uint64_t block_bytes,
                                                       const LinearTransferModel& model,
                                                       double safety_factor = kDefaultSafetyFactor,
                                                       double extra_startup_us = 0.0) noexcept {
    PrefetchBlocksEstimate est;
    if (!model.valid || block_bytes == 0 || !std::isfinite(overlap_us) || overlap_us <= 0.0 ||
        !std::isfinite(safety_factor) || safety_factor <= 0.0 || safety_factor > 1.0 ||
        !std::isfinite(extra_startup_us) || extra_startup_us < 0.0) {
        return est;
    }
    const double startup = model.startup_us + extra_startup_us;
    const double payload_us = model.us_per_byte * static_cast<double>(block_bytes);
    const double per_block = startup + payload_us;
    if (!(per_block > 0.0) || !(payload_us > 0.0)) return est;

    est.effective_budget_us = overlap_us * safety_factor;
    est.per_block_us = per_block;
    if (est.effective_budget_us >= per_block) {
        est.blocks = static_cast<std::uint64_t>(std::floor(est.effective_budget_us / per_block));
    }
    if (est.effective_budget_us >= startup + payload_us) {
        est.coalesced_blocks = static_cast<std::uint64_t>(
            std::floor((est.effective_budget_us - startup) / payload_us));
    }
    est.feasible = est.blocks >= 1ull;
    return est;
}

}  // namespace moe_turbo::transfer
