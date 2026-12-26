// Compiles cpu_q6k_compute.inc for the portable emulator in AVX2 mode.
#ifndef MOE_TURBO_Q6K_EMU
#define MOE_TURBO_Q6K_EMU 1
#endif
#include "q6k_emu_extras.hpp"
#include "cpu_q6k_compute.hpp"
#define MOE_TURBO_Q6K_VNNI 0
#define MOE_TURBO_Q6K_NAME(name) name##_avx2
#include "cpu_q6k_compute.inc"
