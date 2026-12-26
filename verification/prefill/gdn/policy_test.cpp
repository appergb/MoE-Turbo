#include "../../../inference/prefill/gdn/policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

namespace gdn = moe_turbo::prefill::gdn;

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    if (_putenv_s(key, value ? value : "") != 0) throw std::runtime_error("setenv");
#else
    if (value)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
}

struct Arena {
    alignas(256) unsigned char bytes[64];
};

Arena arena{};
Arena qkv_arena{};
Arena conv_arena{};

gdn::Request base_request() {
    const int rows = 17, v_heads = 48;
    gdn::Request r;
    r.env_enabled = true;
    r.rows = rows;
    r.s_dim = gdn::kStateDim;
    r.k_heads = gdn::kKeyHeads;
    r.v_heads = v_heads;
    r.qkv_stride = (2 * gdn::kKeyHeads + v_heads) * gdn::kStateDim + 2048;
    r.qkv = qkv_arena.bytes;
    r.conv_w = conv_arena.bytes;
    r.work = arena.bytes;
    r.work_bytes = gdn::legacy_work_bytes(rows, v_heads);
    r.compute_major = 8;
    r.max_optin_smem = gdn::kFusedChunkSmemBytes;
    return r;
}

void check_reason(const gdn::Request& r, gdn::Fallback want, const char* what) {
    const auto e = gdn::evaluate(r);
    if (e.eligible || e.reason != want) {
        std::fprintf(stderr, "%s: got eligible=%d reason=%s, want %s\n", what, static_cast<int>(e.eligible),
                     gdn::fallback_name(e.reason), gdn::fallback_name(want));
        throw std::runtime_error(what);
    }
}

void environment() {
    check(!gdn::env_enabled(nullptr), "null env");
    check(!gdn::env_enabled(""), "empty env");
    check(!gdn::env_enabled("0"), "0 env");
    check(!gdn::env_enabled("2"), "2 env");
    check(!gdn::env_enabled("01"), "01 env");
    check(!gdn::env_enabled("true"), "true env");
    check(!gdn::env_enabled(" 1"), "space env");
    check(!gdn::env_enabled("1 "), "trailing env");
    check(gdn::env_enabled("1"), "exact 1 env");

    set_env(gdn::kEnvName, nullptr);
    check(!gdn::prefill_enabled(), "unset default off");
    set_env(gdn::kEnvName, "0");
    check(!gdn::prefill_enabled(), "0 off");
    set_env(gdn::kEnvName, "true");
    check(!gdn::prefill_enabled(), "true off");
    set_env(gdn::kEnvName, "1");
    check(gdn::prefill_enabled(), "1 on");
    set_env(gdn::kEnvName, "1");
    check(gdn::prefill_enabled(), "per-call read");
    set_env(gdn::kEnvName, nullptr);
    check(!gdn::prefill_enabled(), "back off");
}

void geometry_and_fallbacks() {
    check(gdn::evaluate(base_request()).eligible, "base request eligible");
    check(gdn::evaluate(base_request()).reason == gdn::Fallback::Eligible, "eligible reason");

    for (int rows : {1, 3, 15, 16, 17, 31, 33, 1023, 1024, 1025, 2048, 4096}) {
        for (int v : {32, 48}) {
            gdn::Request r = base_request();
            r.rows = rows;
            r.v_heads = v;
            r.work_bytes = gdn::legacy_work_bytes(rows, v);
            check(gdn::evaluate(r).eligible, "shape row/value-head sweep");
            const auto layout = gdn::layout_work(r.work, r.work_bytes, rows, v);
            check(layout.ok, "layout fits exact legacy bytes");
            check(layout.fused_needed <= layout.legacy_required, "fused scratch <= legacy scratch");
        }
    }

    {
        gdn::Request r = base_request();
        r.env_enabled = false;
        check_reason(r, gdn::Fallback::Disabled, "env");
        r = base_request();
        r.rows = 0;
        check_reason(r, gdn::Fallback::Rows, "rows zero");
        r.rows = -1;
        check_reason(r, gdn::Fallback::Rows, "rows negative");
        r.rows = (1 << 27) + 1;
        check_reason(r, gdn::Fallback::Rows, "rows too large");
        r = base_request();
        r.s_dim = 64;
        check_reason(r, gdn::Fallback::StateDim, "s_dim");
        r = base_request();
        r.k_heads = 8;
        check_reason(r, gdn::Fallback::KeyHeads, "k_heads");
        r = base_request();
        r.v_heads = 16;
        check_reason(r, gdn::Fallback::ValueHeads, "v_heads 16");
        r.v_heads = 64;
        check_reason(r, gdn::Fallback::ValueHeads, "v_heads 64");
        r = base_request();
        r.qkv = nullptr;
        check_reason(r, gdn::Fallback::NullPointer, "null qkv");
        r = base_request();
        r.conv_w = nullptr;
        check_reason(r, gdn::Fallback::NullPointer, "null conv");
        r = base_request();
        r.work = nullptr;
        check_reason(r, gdn::Fallback::NullPointer, "null work");
        r = base_request();
        r.qkv = qkv_arena.bytes + 1;
        check_reason(r, gdn::Fallback::QkvAlignment, "qkv align");
        r = base_request();
        r.qkv_stride = 2 * gdn::kKeyHeads * gdn::kStateDim + 1;
        check_reason(r, gdn::Fallback::QkvStride, "qkv stride");
        r = base_request();
        r.conv_w = conv_arena.bytes + 4;
        check_reason(r, gdn::Fallback::ConvAlignment, "conv align");
        r = base_request();
        r.work_bytes = gdn::legacy_work_bytes(r.rows, r.v_heads) - 1;
        check_reason(r, gdn::Fallback::Workspace, "work short");
        r = base_request();
        r.compute_major = 7;
        check_reason(r, gdn::Fallback::ComputeCapability, "cc 7");
        r = base_request();
        r.compute_major = 9;
        check(gdn::evaluate(r).eligible, "cc 9");
        r = base_request();
        r.max_optin_smem = gdn::kFusedChunkSmemBytes - 1;
        check_reason(r, gdn::Fallback::SharedMemory, "smem short");
        r = base_request();
        r.max_optin_smem = gdn::kFusedChunkSmemBytes;
        check(gdn::evaluate(r).eligible, "smem exact");
    }
}

void layouts() {
    alignas(256) unsigned char buf[256]{};
    for (int mis = 0; mis < 256; mis += 17) {
        gdn::Request r = base_request();
        r.rows = 1024;
        r.work = buf + mis;
        r.work_bytes = gdn::legacy_work_bytes(1024, 48);
        const auto l = gdn::layout_work(r.work, r.work_bytes, 1024, 48);
        check(l.ok, "misaligned work fits through 256 pad");
        check(l.pad == (mis ? 256u - static_cast<unsigned>(mis) : 0u), "pad");
        check((reinterpret_cast<std::uintptr_t>(buf + mis + l.pad) & 255u) == 0, "padded alignment");
    }
    {
        const auto l = gdn::layout_work(buf, gdn::legacy_work_bytes(1, 32), 1, 32);
        check(l.ok && l.qk_bytes == 131072 && l.ctl_bytes == 73728, "row 1 layout");
        check(l.legacy_required == 256 + 131072 + 73728 + 1 * 32 * 128 * 2, "row 1 legacy bytes");
    }
    {
        const auto l = gdn::layout_work(buf, gdn::legacy_work_bytes(17, 48), 17, 48);
        check(l.ok && l.qk_bytes == 262144 && l.ctl_bytes == 221184, "row 17 layout");
        check(l.legacy_required == 256 + 262144 + 221184 + 17 * 48 * 128 * 2, "row 17 legacy bytes");
    }
    {
        const auto l = gdn::layout_work(buf, gdn::legacy_work_bytes(1024, 48), 1024, 48);
        check(l.ok && l.qk_bytes == 8388608 && l.ctl_bytes == 7077888, "row 1024 layout");
        check(l.legacy_required == 256 + 8388608 + 7077888 + 1024 * 48 * 128 * 2, "row 1024 legacy bytes");
    }
    check(!gdn::layout_work(nullptr, 1u << 20, 17, 48).ok, "null layout");
    check(!gdn::layout_work(buf, 1u << 20, 0, 48).ok, "zero row layout");
    check(gdn::legacy_work_bytes(0, 48) == 0 && gdn::legacy_work_bytes(17, 0) == 0, "invalid legacy bytes");
}

void telemetry() {
    const std::uint64_t launches = gdn::g_telemetry.fused_launches.load();
    const std::uint64_t fallbacks = gdn::g_telemetry.fallback_calls.load();
    gdn::note_fused_launched(17, 48, 2, gdn::kFusedChunkSmemBytes);
    check(gdn::g_telemetry.fused_launches.load() == launches + 1, "fused telemetry");
    check(gdn::g_telemetry.last_rows.load() == 17, "last rows");
    check(gdn::g_telemetry.last_v_heads.load() == 48, "last heads");
    check(gdn::g_telemetry.last_launches.load() == 2, "last launches");
    check(gdn::g_telemetry.last_chunk_smem.load() == gdn::kFusedChunkSmemBytes, "last smem");
    gdn::note_fallback(gdn::Fallback::SharedMemory);
    check(gdn::g_telemetry.fallback_calls.load() == fallbacks + 1, "fallback telemetry");
    check(gdn::g_telemetry.last_fallback.load() == static_cast<std::uint32_t>(gdn::Fallback::SharedMemory),
          "fallback reason telemetry");
    for (int i = static_cast<int>(gdn::Fallback::Eligible); i <= static_cast<int>(gdn::Fallback::DeviceAttribute);
         ++i) {
        check(gdn::fallback_name(static_cast<gdn::Fallback>(i))[0] != '\0', "fallback name");
    }
}

}  // namespace

int main() {
    try {
        environment();
        geometry_and_fallbacks();
        layouts();
        telemetry();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("GDN prefill policy offline checks passed");
    return 0;
}
