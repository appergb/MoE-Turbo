// Compiles cpu_q4k_compute.inc and inference/experts/balance/fused_gu.inc for the
// portable AVX-VNNI emulator (non-x86 hosts) in AVX-VNNI mode.
#ifndef MOE_TURBO_Q4K_EMU
#define MOE_TURBO_Q4K_EMU 1
#endif
#include "../compute/q4k_emu_simd.hpp"
#include "cpu_q4k_compute.hpp"

extern "C" void moe_turbo_q4k_emu_prefetch(const char* p, int hint) noexcept;
#define _mm_prefetch(p, hint) moe_turbo_q4k_emu_prefetch((p), (hint))
#define MOE_TURBO_Q4K_VNNI 1
#define MOE_TURBO_Q4K_NAME(name) name##_avxvnni
#include "cpu_q4k_compute.inc"

#define MOE_TURBO_BALANCE_NAME(name) name##_avxvnni
#include "fused_gu.inc"
