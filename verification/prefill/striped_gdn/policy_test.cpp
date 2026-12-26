#include "../../../inference/prefill/striped_gdn/policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

namespace sg = moe_turbo::prefill::striped_gdn;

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

struct alignas(256) Arena {
    unsigned char bytes[64];
};
Arena work_arena{}, qkv_arena{}, conv_arena{};

sg::Request base_request() {
    sg::Request r;
    r.env_requested = true;
    r.legacy_conflict = false;
    r.rows = 1024;
    r.s_dim = sg::kStateDim;
    r.k_heads = sg::kKeyHeads;
    r.v_heads = 32;
    r.qkv_stride = (2 * sg::kKeyHeads + 32) * sg::kStateDim + 16;
    r.qkv = qkv_arena.bytes;
    r.conv_w = conv_arena.bytes;
    r.work = work_arena.bytes;
    r.work_bytes = sg::legacy_work_bytes(r.rows, r.v_heads);
    r.compute_major = 8;
    return r;
}

void check_reason(const sg::Request& r, sg::Fallback want, const char* what) {
    const auto e = sg::evaluate(r);
    if (e.eligible || e.reason != want) {
        std::fprintf(stderr, "%s: got eligible=%d reason=%s, want %s\n", what, static_cast<int>(e.eligible),
                     sg::fallback_name(e.reason), sg::fallback_name(want));
        throw std::runtime_error(what);
    }
}

void environment() {
    check(!sg::env_is_one(nullptr), "null env");
    check(!sg::env_is_one(""), "empty env");
    check(!sg::env_is_one("0"), "0 env");
    check(!sg::env_is_one("2"), "2 env");
    check(!sg::env_is_one("01"), "01 env");
    check(!sg::env_is_one("true"), "true env");
    check(!sg::env_is_one(" 1"), "leading space env");
    check(!sg::env_is_one("1 "), "trailing space env");
    check(sg::env_is_one("1"), "exact 1 env");

    set_env(sg::kEnvName, nullptr);
    set_env(sg::kLegacyEnvName, nullptr);
    check(!sg::prefill_requested() && !sg::legacy_enabled() && !sg::prefill_enabled(), "defaults off");

    set_env(sg::kEnvName, "0");
    check(!sg::prefill_requested() && !sg::prefill_enabled(), "0 off");
    set_env(sg::kEnvName, "true");
    check(!sg::prefill_requested() && !sg::prefill_enabled(), "true off");
    set_env(sg::kEnvName, "1");
    check(sg::prefill_requested() && sg::prefill_enabled(), "new on");

    set_env(sg::kLegacyEnvName, "1");
    check(sg::prefill_requested() && sg::legacy_enabled() && !sg::prefill_enabled(), "legacy conflict disables new");
    set_env(sg::kLegacyEnvName, "0");
    check(sg::prefill_enabled(), "legacy 0 does not conflict");
    set_env(sg::kLegacyEnvName, nullptr);
    check(sg::prefill_enabled(), "unset legacy allows new");
    set_env(sg::kEnvName, nullptr);
    check(!sg::prefill_enabled(), "back off");
}

void geometry_and_fallbacks() {
    check(sg::evaluate(base_request()).eligible, "base request eligible");
    check(sg::evaluate(base_request()).reason == sg::Fallback::Eligible, "eligible reason");

    for (int rows : {1, 3, 15, 16, 17, 31, 33, 63, 65, 255, 1023, 1024, 1025, 2049}) {
        for (int v : {32, 48}) {
            sg::Request r = base_request();
            r.rows = rows;
            r.v_heads = v;
            r.work_bytes = sg::legacy_work_bytes(rows, v);
            check(sg::evaluate(r).eligible, "shape row/value-head sweep");
            const auto l = sg::layout_work(r.work, r.work_bytes, rows, v);
            check(l.ok, "layout fits exact legacy bytes");
            check(l.needed <= l.legacy_required, "needed <= legacy requirement");
        }
    }

    {
        sg::Request r = base_request();
        r.env_requested = false;
        check_reason(r, sg::Fallback::Disabled, "env disabled");
        r = base_request();
        r.legacy_conflict = true;
        check_reason(r, sg::Fallback::LegacyConflict, "legacy conflict");
        r = base_request();
        r.rows = 0;
        check_reason(r, sg::Fallback::Rows, "rows zero");
        r.rows = -1;
        check_reason(r, sg::Fallback::Rows, "rows negative");
        r.rows = (1 << 27) + 1;
        check_reason(r, sg::Fallback::Rows, "rows too large");
        r = base_request();
        r.s_dim = 64;
        check_reason(r, sg::Fallback::StateDim, "s_dim");
        r = base_request();
        r.k_heads = 8;
        check_reason(r, sg::Fallback::KeyHeads, "k_heads");
        r = base_request();
        r.v_heads = 16;
        check_reason(r, sg::Fallback::ValueHeads, "v_heads 16");
        r.v_heads = 64;
        check_reason(r, sg::Fallback::ValueHeads, "v_heads 64");
        r = base_request();
        r.qkv = nullptr;
        check_reason(r, sg::Fallback::NullPointer, "null qkv");
        r = base_request();
        r.conv_w = nullptr;
        check_reason(r, sg::Fallback::NullPointer, "null conv");
        r = base_request();
        r.work = nullptr;
        check_reason(r, sg::Fallback::NullPointer, "null work");
        r = base_request();
        r.qkv = qkv_arena.bytes + 1;
        check_reason(r, sg::Fallback::QkvAlignment, "qkv alignment");
        r = base_request();
        r.qkv_stride = 2 * sg::kKeyHeads * sg::kStateDim + 1;
        check_reason(r, sg::Fallback::QkvStride, "qkv stride");
        r = base_request();
        r.conv_w = conv_arena.bytes + 4;
        check_reason(r, sg::Fallback::ConvAlignment, "conv alignment");
        r = base_request();
        r.work_bytes = sg::legacy_work_bytes(r.rows, r.v_heads) - 1;
        check_reason(r, sg::Fallback::Workspace, "workspace short");
        r = base_request();
        r.compute_major = 7;
        check_reason(r, sg::Fallback::ComputeCapability, "compute capability 7");
        r.compute_major = 8;
        check(sg::evaluate(r).eligible, "compute capability 8");
        r.compute_major = 9;
        check(sg::evaluate(r).eligible, "compute capability 9");
    }
}

void layouts() {
    alignas(256) unsigned char buf[256]{};
    for (int mis = 0; mis < 256; mis += 17) {
        const auto l = sg::layout_work(buf + mis, sg::legacy_work_bytes(1024, 32), 1024, 32);
        check(l.ok, "misaligned work fits through 256 pad");
        check(l.pad == (mis ? 256u - static_cast<unsigned>(mis) : 0u), "pad");
        check((reinterpret_cast<std::uintptr_t>(buf + mis + l.pad) & 255u) == 0, "padded alignment");
    }
    {
        const auto l = sg::layout_work(buf, sg::legacy_work_bytes(1, 32), 1, 32);
        check(l.ok && l.qk_bytes == 131072 && l.ctl_bytes == 73728 && l.y_bytes == 8192, "row 1 layout");
        check(l.needed == 131072 + 73728 + 8192, "row 1 needed");
        check(l.legacy_required == 256 + l.needed, "row 1 legacy bytes");
    }
    {
        const auto l = sg::layout_work(buf, sg::legacy_work_bytes(1023, 32), 1023, 32);
        check(l.ok && l.qk_bytes == 8388608 && l.ctl_bytes == 4718592 && l.y_bytes == 8380416, "row 1023 layout");
        check(l.legacy_required == 256 + l.needed, "row 1023 legacy bytes");
    }
    {
        const auto l = sg::layout_work(buf, sg::legacy_work_bytes(1024, 32), 1024, 32);
        check(l.ok && l.qk_bytes == 8388608 && l.ctl_bytes == 4718592 && l.y_bytes == 8388608, "row 1024 layout");
        check(l.legacy_required == 256 + l.needed, "row 1024 legacy bytes");
    }
    {
        const auto l = sg::layout_work(buf, sg::legacy_work_bytes(17, 48), 17, 48);
        check(l.ok && l.qk_bytes == 262144 && l.ctl_bytes == 221184, "row 17 v48 layout");
    }
    check(!sg::layout_work(nullptr, 1u << 20, 17, 48).ok, "null layout");
    check(!sg::layout_work(buf, 1u << 20, 0, 48).ok, "zero row layout");
    check(sg::legacy_work_bytes(0, 48) == 0 && sg::legacy_work_bytes(17, 0) == 0, "invalid legacy bytes");
}

void stripes() {
    check(sg::stripe_width_for(32, 36) == 32, "target hv32/sms36 selects DV32");
    check(sg::stripe_width_for(48, 36) == 32, "target hv48/sms36 selects DV32");
    check(sg::stripe_width_for(32, 64) == 64, "hv32/sms64 selects DV64");
    check(sg::stripe_width_for(32, 80) == 32, "hv32/sms80 selects DV32");
    check(sg::stripe_width_for(48, 48) == 64, "hv48/sms48 selects DV64");
    check(sg::stripe_width_for(48, 100) == 32, "hv48/sms100 selects DV32");
    for (int hv : {32, 48}) {
        for (int sms = 8; sms <= 200; ++sms) {
            const int dv = sg::stripe_width_for(hv, sms);
            check(dv == 8 || dv == 16 || dv == 32 || dv == 64, "stripe width in {8,16,32,64}");
        }
    }
    check(sg::stripe_width_for(32, 0) == 64, "invalid sms default");
}

void telemetry() {
    const auto& t = sg::g_telemetry;
    const std::uint64_t launches = t.fused_launches.load();
    const std::uint64_t fallbacks = t.fallback_calls.load();
    sg::note_fused_launched(1023, 32, 32, sg::kStripedLaunches, 64);
    check(t.fused_launches.load() == launches + 1, "fused telemetry");
    check(t.last_rows.load() == 1023 && t.last_chunks.load() == 64, "row/chunk telemetry");
    check(t.last_v_heads.load() == 32 && t.last_dv.load() == 32 && t.last_launches.load() == 3,
          "head/dv/launch telemetry");
    sg::note_fallback(sg::Fallback::LegacyConflict);
    check(t.fallback_calls.load() == fallbacks + 1, "fallback telemetry");
    check(t.last_fallback.load() == static_cast<std::uint32_t>(sg::Fallback::LegacyConflict), "fallback reason");
    for (int i = static_cast<int>(sg::Fallback::Eligible); i <= static_cast<int>(sg::Fallback::ChunkLaunch); ++i) {
        check(sg::fallback_name(static_cast<sg::Fallback>(i))[0] != '\0', "fallback name");
    }
}

}  // namespace

int main() {
    try {
        environment();
        geometry_and_fallbacks();
        layouts();
        stripes();
        telemetry();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("GDN striped prefill policy offline checks passed");
    return 0;
}
