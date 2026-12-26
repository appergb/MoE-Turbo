#pragma once

// Host-side policy for the opt-in fused GDN prompt prefill candidate.
//
// The candidate lives on the existing Qwen4/Qwen3.5 chunk-16 CUDA prompt path
// only. It is enabled by the exact environment value
// MOE_TURBO_GDN_PREFILL=1; every other value, shape, layout or device falls
// back to the unchanged path before any kernel is launched.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::prefill::gdn {

constexpr int kStateDim = 128;
constexpr int kKeyHeads = 16;
constexpr int kChunkTokens = 16;
constexpr int kMaxDevices = 64;
constexpr std::size_t kPackedQkBytes = 8192;
constexpr std::size_t kPackedControlBytes = 2304;
constexpr std::size_t kFusedChunkSmemBytes = 78400;
constexpr const char* kEnvName = "MOE_TURBO_GDN_PREFILL";

enum class Fallback : std::uint32_t {
    Eligible = 0,
    Disabled,
    Rows,
    StateDim,
    KeyHeads,
    ValueHeads,
    NullPointer,
    QkvAlignment,
    QkvStride,
    ConvAlignment,
    Workspace,
    ComputeCapability,
    SharedMemory,
    DeviceAttribute,
};

inline const char* fallback_name(Fallback reason) noexcept {
    switch (reason) {
        case Fallback::Eligible: return "eligible";
        case Fallback::Disabled: return "env-disabled";
        case Fallback::Rows: return "rows";
        case Fallback::StateDim: return "state-dim";
        case Fallback::KeyHeads: return "key-heads";
        case Fallback::ValueHeads: return "value-heads";
        case Fallback::NullPointer: return "null-pointer";
        case Fallback::QkvAlignment: return "qkv-alignment";
        case Fallback::QkvStride: return "qkv-stride";
        case Fallback::ConvAlignment: return "conv-alignment";
        case Fallback::Workspace: return "workspace";
        case Fallback::ComputeCapability: return "compute-capability";
        case Fallback::SharedMemory: return "shared-memory";
        case Fallback::DeviceAttribute: return "device-attribute";
    }
    return "unknown";
}

struct Eligibility {
    bool eligible = false;
    Fallback reason = Fallback::Disabled;
};

struct Request {
    bool env_enabled = false;
    int rows = 0;
    int s_dim = 0;
    int k_heads = 0;
    int v_heads = 0;
    int qkv_stride = 0;
    const void* qkv = nullptr;
    const void* conv_w = nullptr;
    const void* work = nullptr;
    std::size_t work_bytes = 0;
    int compute_major = 0;
    std::size_t max_optin_smem = 0;
};

constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

struct WorkLayout {
    bool ok = false;
    std::size_t pad = 0;
    std::size_t qk_bytes = 0;
    std::size_t ctl_bytes = 0;
    std::size_t fused_needed = 0;
    std::size_t legacy_required = 0;
};

inline std::size_t legacy_work_bytes(int rows, int v_heads) noexcept {
    if (rows <= 0 || v_heads <= 0) return 0;
    const std::uint64_t chunks = (static_cast<std::uint64_t>(rows) + kChunkTokens - 1) / kChunkTokens;
    const std::uint64_t qk = align256(static_cast<std::size_t>(chunks) * kKeyHeads * kPackedQkBytes);
    const std::uint64_t ctl = align256(static_cast<std::size_t>(chunks) * static_cast<std::uint64_t>(v_heads) *
                                       kPackedControlBytes);
    const std::uint64_t y = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(v_heads) *
                            static_cast<std::uint64_t>(kStateDim) * 2u;
    return static_cast<std::size_t>(256u + qk + ctl + y);
}

inline WorkLayout layout_work(const void* work, std::size_t work_bytes, int rows, int v_heads) noexcept {
    WorkLayout out{};
    if (!work || rows <= 0 || v_heads <= 0) return out;
    const std::uint64_t chunks = (static_cast<std::uint64_t>(rows) + kChunkTokens - 1) / kChunkTokens;
    out.qk_bytes = align256(static_cast<std::size_t>(chunks) * kKeyHeads * kPackedQkBytes);
    out.ctl_bytes = align256(static_cast<std::size_t>(chunks) * static_cast<std::uint64_t>(v_heads) *
                             kPackedControlBytes);
    const auto misalign = reinterpret_cast<std::uintptr_t>(work) & 255u;
    out.pad = misalign ? static_cast<std::size_t>(256u - misalign) : 0u;
    out.fused_needed = out.pad + out.qk_bytes + out.ctl_bytes;
    out.legacy_required = legacy_work_bytes(rows, v_heads);
    out.ok = out.fused_needed <= work_bytes && out.legacy_required <= work_bytes;
    return out;
}

inline Eligibility evaluate(const Request& r) noexcept {
    if (!r.env_enabled) return {false, Fallback::Disabled};
    if (r.rows <= 0 || r.rows > (1 << 27)) return {false, Fallback::Rows};
    if (r.s_dim != kStateDim) return {false, Fallback::StateDim};
    if (r.k_heads != kKeyHeads) return {false, Fallback::KeyHeads};
    if (r.v_heads != 32 && r.v_heads != 48) return {false, Fallback::ValueHeads};
    if (!r.qkv || !r.conv_w || !r.work) return {false, Fallback::NullPointer};
    if ((reinterpret_cast<std::uintptr_t>(r.qkv) & 15u) != 0) return {false, Fallback::QkvAlignment};
    if ((r.qkv_stride & 3) != 0) return {false, Fallback::QkvStride};
    if ((reinterpret_cast<std::uintptr_t>(r.conv_w) & 15u) != 0) return {false, Fallback::ConvAlignment};
    if (!layout_work(r.work, r.work_bytes, r.rows, r.v_heads).ok) return {false, Fallback::Workspace};
    if (r.compute_major < 8) return {false, Fallback::ComputeCapability};
    if (r.max_optin_smem < kFusedChunkSmemBytes) return {false, Fallback::SharedMemory};
    return {true, Fallback::Eligible};
}

inline bool env_enabled(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool prefill_enabled() noexcept {
    return env_enabled(std::getenv(kEnvName));
}

struct Telemetry {
    std::atomic<std::uint64_t> fused_launches{0};
    std::atomic<std::uint64_t> fallback_calls{0};
    std::atomic<std::uint64_t> last_rows{0};
    std::atomic<std::uint32_t> last_v_heads{0};
    std::atomic<std::uint32_t> last_launches{0};
    std::atomic<std::uint32_t> last_chunk_smem{0};
    std::atomic<std::uint32_t> last_fallback{static_cast<std::uint32_t>(Fallback::Disabled)};
};

inline Telemetry g_telemetry{};

inline void note_fused_launched(int rows, int v_heads, int launches, std::size_t chunk_smem) noexcept {
    g_telemetry.fused_launches.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.last_rows.store(static_cast<std::uint64_t>(rows), std::memory_order_relaxed);
    g_telemetry.last_v_heads.store(static_cast<std::uint32_t>(v_heads), std::memory_order_relaxed);
    g_telemetry.last_launches.store(static_cast<std::uint32_t>(launches), std::memory_order_relaxed);
    g_telemetry.last_chunk_smem.store(static_cast<std::uint32_t>(chunk_smem), std::memory_order_relaxed);
    g_telemetry.last_fallback.store(static_cast<std::uint32_t>(Fallback::Eligible), std::memory_order_relaxed);
}

inline void note_fallback(Fallback reason) noexcept {
    g_telemetry.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.last_fallback.store(static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
}

}  // namespace moe_turbo::prefill::gdn
