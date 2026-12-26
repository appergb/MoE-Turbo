// q4k_dispatch_test.cpp - portable check of the runtime policy in cpu_q4k_compute.hpp:
// environment parsing, override precedence, safe fallback when the build/CPU has no
// x86 kernel path, and no crash on malformed shapes.  Builds natively on any host.
#include "cpu_q4k_compute.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mt = strata::poly::moe_turbo_q4k;

int main() {
    const char* env_mode = std::getenv("MOE_TURBO_Q4K_COMPUTE");
    const int want_mode = !env_mode ? 1 : (std::strcmp(env_mode, "0") == 0 ? 0 : std::strcmp(env_mode, "2") == 0 ? 2 : std::strcmp(env_mode, "3") == 0 ? 3 : 1);
    if (mt::enabled_mode() != want_mode) {
        std::printf("FAIL enabled_mode got %d want %d\n", mt::enabled_mode(), want_mode);
        return 1;
    }
    mt::override_mode(0);
    if (mt::enabled_mode() != 0) return 1;
    mt::override_mode(2);
    if (mt::enabled_mode() != 2) return 1;
    mt::override_mode(-1);
    if (mt::enabled_mode() != want_mode) return 1;

    const char* env_pf = std::getenv("MOE_TURBO_Q4K_PREFETCH");
    int want_pf = 2;
    if (env_pf && *env_pf) {
        const int n = std::atoi(env_pf);
        if (n >= 0 && n <= 5) want_pf = n;
    }
    if (mt::prefetch_mode() != want_pf) {
        std::printf("FAIL prefetch_mode got %d want %d\n", mt::prefetch_mode(), want_pf);
        return 1;
    }
    mt::override_prefetch(5);
    if (mt::prefetch_mode() != 5) return 1;
    mt::override_prefetch(9);
    if (mt::prefetch_mode() != 2) return 1;
    mt::override_prefetch(-1);
    if (mt::prefetch_mode() != want_pf) return 1;

    const char* env_vnni = std::getenv("MOE_TURBO_Q4K_VNNI");
    const bool want_vnni = !(env_vnni && env_vnni[0] == '0');
    if (mt::vnni_requested() != want_vnni) return 1;
    mt::override_vnni(!want_vnni);
    if (mt::vnni_requested() != !want_vnni) return 1;
    mt::override_vnni(-1);

    // On a build/host without the x86 kernel objects and AVX2/AVX-VNNI, dispatch must
    // decline every request so the caller keeps the baseline path.
    float out[8] = {};
    alignas(32) const uint8_t fake_x[320] = {};
    const void* act[1] = {fake_x};
    const uint8_t fake_w[144] = {};
    const bool dispatched = mt::products_dispatch(12, 256, 1, 1, out, 1, fake_w, 144, act);
#if !defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (dispatched) {
        std::printf("FAIL products_dispatch succeeded without an x86 IQ8 build\n");
        return 1;
    }
#else
    (void)dispatched;
#endif
    // Malformed shapes/types must always decline, even on x86.
    if (mt::products_dispatch(13, 256, 1, 1, out, 1, fake_w, 144, act)) return 1;
    if (mt::products_dispatch(12, 255, 1, 1, out, 1, fake_w, 144, act)) return 1;
    if (mt::products_dispatch(12, 256, 1, 1, out, 1, fake_w, 143, act)) return 1;
    if (mt::products_dispatch(12, 256, 1, 17, out, 16, fake_w, 144, act)) return 1;
    mt::override_mode(0);
    if (mt::products_dispatch(12, 256, 1, 1, out, 1, fake_w, 144, act)) return 1;
    mt::override_mode(-1);
    std::printf("q4k_dispatch_test: PASS (mode=%d pf=%d vnni_req=%d)\n", want_mode, want_pf, int(want_vnni));
    return 0;
}
