#pragma once

#include <cstdint>

namespace strata::poly {

struct ExpertBell;
struct PolyMoeGroups;

struct GrBellBridgeArgs {
    // GR-up Q8_0 inputs
    const void* w_up = nullptr;      // Q8_0 [hc * n_embd, hc_lr] = [8192, 256]
    const void* lo_xq = nullptr;     // optional pre-quantized Q8_1 [rows, 8]; null => inline quant lo_f32
    const float* lo_f32 = nullptr;   // FP32 gr_lo_ [rows, 256]
    const float* gr_xn = nullptr;    // FP32 gr_xn_ [rows, 4, 2048]

    // Router BF16 weight & outputs
    const void* w_gate = nullptr;    // BF16 [256, 2048], 16B aligned
    float* xn = nullptr;             // FP32 xn_ [rows, 2048], 16B aligned
    float* hx = nullptr;             // pinned FP32 h_x_ [rows, 2048], 16B aligned
    float* part_buf = nullptr;       // dead scratch (gr_gate_) >= 8 * rows * 256 floats, 16B aligned
    float* rl = nullptr;             // FP32 rl_ [rows, 256]

    // Routing & bell outputs
    const void* const* slots = nullptr;  // layer_d_slots(il) [256]
    int32_t* ids = nullptr;              // d_ids_ [rows * 8]
    float* wts = nullptr;                // d_wts_ [rows * 8]
    ExpertBell* bell = nullptr;          // one 128-job publication, at most 16 rows
    uint32_t* seq = nullptr;             // d_bell_seq_ [4]
    int32_t* uses = nullptr;             // optional d_use_ + il * 256
    uint32_t* cnt = nullptr;             // per-Engine zero-initialized 16-word device arrival counters
    PolyMoeGroups* grp_out = nullptr;    // optional d_grp_ (populated strictly post-bell)

    int layer = 0;
    int rows = 0;                        // 1..16
    bool trace = false;
};

struct GrBellBridgeDeviceCounters {
    uint64_t bridge_execs = 0;
    uint64_t short_rings = 0;
    uint64_t wide_rings = 0;
    uint64_t empty_rings = 0;
    uint64_t aborts = 0;
    uint64_t groups_built = 0;
    uint64_t deferred_xq_execs = 0;
    uint64_t side_shgate_execs = 0;
};

// False means declined before launch. Launch errors propagate to the
// engine's unwind handler because a host ring may already be visible.
bool gr_bell_bridge_launch(const GrBellBridgeArgs& args, void* stream);

bool gr_bell_deferred_xq_quant_launch(const float* x, void* xq, int n_cols, int rows,
                                      bool trace, void* stream);

bool gr_bell_shgate_bf16_launch(const void* w_sh, const float* x, float* sg, int n_embd, int rows,
                                bool trace, void* stream);

bool gr_bell_bridge_read_device_counters(GrBellBridgeDeviceCounters& out) noexcept;

void gr_bell_bridge_reset_device_counters() noexcept;

}  // namespace strata::poly
