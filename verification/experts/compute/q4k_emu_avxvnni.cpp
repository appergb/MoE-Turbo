// Compiles cpu_q4k_compute.inc for the portable emulator in AVX-VNNI mode.
#ifndef MOE_TURBO_Q4K_EMU
#define MOE_TURBO_Q4K_EMU 1
#endif
#include "q4k_emu_simd.hpp"
#include "cpu_q4k_compute.hpp"
// Emulator builds route every software prefetch to the test recorder so bounds and
// line offsets can be checked on hosts without x86 prefetch instructions.
extern "C" void moe_turbo_q4k_emu_prefetch(const char* p, int hint) noexcept;
#define _mm_prefetch(p, hint) moe_turbo_q4k_emu_prefetch((p), (hint))
#define MOE_TURBO_Q4K_VNNI 1
#define MOE_TURBO_Q4K_NAME(name) name##_avxvnni
#include "cpu_q4k_compute.inc"
