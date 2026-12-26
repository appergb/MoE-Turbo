#pragma once

// Host-side policy for the second-generation striped GDN prompt prefill path.
//
// This path is independently opt-in through MOE_TURBO_GDN_STRIPED=1 and is
// mutually exclusive with the first-generation candidate:
// if MOE_TURBO_GDN_PREFILL=1 too, the striped path stays off and the existing
// selection (legacy candidate / original path) is left in charge.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace moe_turbo::prefill::striped_gdn {

constexpr int kStateDim = 128;
constexpr int kKeyHeads = 16;
constexpr int kChunkTokens = 16;
constexpr int kNormWarps = 16;
constexpr int kMaxDevices = 64;
constexpr std::size_t kPackedQkBytes = 8192;
constexpr std::size_t kPackedControlBytes = 2304;
constexpr int kStripedLaunches = 3;
constexpr const char* kEnvName = "MOE_TURBO_GDN_STRIPED";
constexpr const char* kLegacyEnvName = "MOE_TURBO_GDN_PREFILL";

enum class Fallback : std::uint32_t {
    Eligible = 0,
    Disabled,
    LegacyConflict,
    Rows,
    StateDim,
    KeyHeads,
    ValueHeads,
    NullPointer,
    QkvAlignment,
    QkvStride,
    ConvAlignment,
    Workspace,
    Device,
    ComputeCapability,
    ChunkLaunch,
};

inline const char* fallback_name(Fallback reason) noexcept {
    switch (reason) {
        case Fallback::Eligible: return "eligible";
        case Fallback::Disabled: return "env-disabled";
        case Fallback::LegacyConflict: return "legacy-conflict";
        case Fallback::Rows: return "rows";
        case Fallback::StateDim: return "state-dim";
        case Fallback::KeyHeads: return "key-heads";
        case Fallback::ValueHeads: return "value-heads";
        case Fallback::NullPointer: return "null-pointer";
        case Fallback::QkvAlignment: return "qkv-alignment";
        case Fallback::QkvStride: return "qkv-stride";
        case Fallback::ConvAlignment: return "conv-alignment";
        case Fallback::Workspace: return "workspace";
        case Fallback::Device: return "device";
        case Fallback::ComputeCapability: return "compute-capability";
        case Fallback::ChunkLaunch: return "chunk-launch";
    }
    return "unknown";
}

inline bool env_is_one(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool prefill_requested() noexcept { return env_is_one(std::getenv(kEnvName)); }
inline bool legacy_enabled() noexcept { return env_is_one(std::getenv(kLegacyEnvName)); }
inline bool prefill_enabled() noexcept { return prefill_requested() && !legacy_enabled(); }

struct Eligibility {
    bool eligible = false;
    Fallback reason = Fallback::Disabled;
};

struct Request {
    bool env_requested = false;
    bool legacy_conflict = false;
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
};

constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

struct WorkLayout {
    bool ok = false;
    std::size_t pad = 0;
    std::size_t qk_bytes = 0;
    std::size_t ctl_bytes = 0;
    std::size_t y_bytes = 0;
    std::size_t needed = 0;
    std::size_t legacy_required = 0;
};

inline std::size_t legacy_work_bytes(int rows, int v_heads) noexcept {
    if (rows <= 0 || v_heads <= 0) return 0;
    const std::uint64_t chunks = (static_cast<std::uint64_t>(rows) + kChunkTokens - 1) / kChunkTokens;
    const std::size_t qk = align256(static_cast<std::size_t>(chunks) * kKeyHeads * kPackedQkBytes);
    const std::size_t ctl = align256(static_cast<std::size_t>(chunks) * static_cast<std::uint64_t>(v_heads) *
                                     kPackedControlBytes);
    const std::uint64_t y = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(v_heads) *
                            static_cast<std::uint64_t>(kStateDim) * 2u;
    return static_cast<std::size_t>(256u + qk + ctl + static_cast<std::size_t>(y));
}

inline WorkLayout layout_work(const void* work, std::size_t work_bytes, int rows, int v_heads) noexcept {
    WorkLayout out{};
    if (!work || rows <= 0 || v_heads <= 0) return out;
    const std::uint64_t chunks = (static_cast<std::uint64_t>(rows) + kChunkTokens - 1) / kChunkTokens;
    out.qk_bytes = align256(static_cast<std::size_t>(chunks) * kKeyHeads * kPackedQkBytes);
    out.ctl_bytes = align256(static_cast<std::size_t>(chunks) * static_cast<std::uint64_t>(v_heads) *
                             kPackedControlBytes);
    out.y_bytes = static_cast<std::size_t>(static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(v_heads) *
                                           static_cast<std::uint64_t>(kStateDim) * 2u);
    const auto misalign = reinterpret_cast<std::uintptr_t>(work) & 255u;
    out.pad = misalign ? static_cast<std::size_t>(256u - misalign) : 0u;
    out.needed = out.pad + out.qk_bytes + out.ctl_bytes + out.y_bytes;
    out.legacy_required = legacy_work_bytes(rows, v_heads);
    out.ok = out.needed <= work_bytes && out.legacy_required <= work_bytes;
    return out;
}

inline Eligibility evaluate(const Request& r) noexcept {
    if (!r.env_requested) return {false, Fallback::Disabled};
    if (r.legacy_conflict) return {false, Fallback::LegacyConflict};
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
    return {true, Fallback::Eligible};
}

// Mirror of the baseline selection table in qwen4_gdn_prompt.cu. The kernel
// header calls the baseline pick_stripe() itself; this copy is for policy
// tests and device-test assertions against the recorded actual stripe width.
struct StripeCost {
    int width;
    int resident;
    double one_ns;
    double full_ns;
};

constexpr StripeCost kStripeCosts[] = {
    {8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};

inline int stripe_width_for(int v_heads, int sms) noexcept {
    if (v_heads <= 0 || sms <= 0) return 64;
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripeCosts) {
        const std::int64_t blocks = static_cast<std::int64_t>(v_heads) * (kStateDim / c.width);
        const std::int64_t capacity = static_cast<std::int64_t>(sms) * c.resident;
        const std::int64_t waves = blocks / capacity;
        const std::int64_t rest = blocks % capacity;
        double ns = static_cast<double>(waves) * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms) ns += static_cast<double>(rest - sms) / sms * (c.full_ns - c.one_ns);
        }
        if (ns < lowest) {
            lowest = ns;
            best = c.width;
        }
    }
    return best;
}

struct Telemetry {
    std::atomic<std::uint64_t> fused_launches{0};
    std::atomic<std::uint64_t> fallback_calls{0};
    std::atomic<std::uint64_t> last_rows{0};
    std::atomic<std::uint64_t> last_chunks{0};
    std::atomic<std::uint32_t> last_v_heads{0};
    std::atomic<std::uint32_t> last_dv{0};
    std::atomic<std::uint32_t> last_launches{0};
    std::atomic<std::uint32_t> last_fallback{static_cast<std::uint32_t>(Fallback::Disabled)};
};

inline Telemetry g_telemetry{};

inline void note_fused_launched(int rows, int v_heads, int dv, int launches, int chunks) noexcept {
    g_telemetry.fused_launches.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.last_rows.store(static_cast<std::uint64_t>(rows), std::memory_order_relaxed);
    g_telemetry.last_chunks.store(static_cast<std::uint64_t>(chunks), std::memory_order_relaxed);
    g_telemetry.last_v_heads.store(static_cast<std::uint32_t>(v_heads), std::memory_order_relaxed);
    g_telemetry.last_dv.store(static_cast<std::uint32_t>(dv), std::memory_order_relaxed);
    g_telemetry.last_launches.store(static_cast<std::uint32_t>(launches), std::memory_order_relaxed);
    g_telemetry.last_fallback.store(static_cast<std::uint32_t>(Fallback::Eligible), std::memory_order_relaxed);
}

inline void note_fallback(Fallback reason) noexcept {
    g_telemetry.fallback_calls.fetch_add(1, std::memory_order_relaxed);
    g_telemetry.last_fallback.store(static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
}

}  // namespace moe_turbo::prefill::striped_gdn
