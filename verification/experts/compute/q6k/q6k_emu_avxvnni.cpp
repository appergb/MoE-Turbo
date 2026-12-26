// Compiles cpu_q6k_compute.inc for the portable emulator in AVX-VNNI mode.
#ifndef MOE_TURBO_Q6K_EMU
#define MOE_TURBO_Q6K_EMU 1
#endif
#include "q6k_emu_extras.hpp"
#include "cpu_q6k_compute.hpp"
#define MOE_TURBO_Q6K_VNNI 1
#define MOE_TURBO_Q6K_NAME(name) name##_avxvnni
#include "cpu_q6k_compute.inc"
