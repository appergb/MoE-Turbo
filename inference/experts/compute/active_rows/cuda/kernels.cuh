#pragma once

// Included after the upstream grouped kernel helpers at file scope.
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "api.hpp"
#include "../domain/codec.hpp"
#include "../runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly {
namespace active_rows_detail {

namespace arp = ::moe_turbo::experts::compute::active_rows;
namespace arl = ::moe_turbo::experts::compute::active_rows::codec;

struct ArDispatchTable {
    const void* const* slots;
    const void* cpu_placeholder;
};

struct RawDeviceCounters {
    unsigned long long plan_execs;
    unsigned long long hot_groups_sum;
    unsigned long long hot_entries_sum;
    unsigned long long cold_slots_sum;
    unsigned long long invalid_slots_sum;
    unsigned long long all_cold_execs;
    unsigned long long all_hot_execs;
    unsigned long long gu_active_tiles;
    unsigned long long dn_active_tiles;
};

__device__ RawDeviceCounters g_dev_counters = {0, 0, 0, 0, 0, 0, 0, 0, 0};

#include "dot.inc"
#include "singleton.inc"
#include "compact.inc"
#include "gate_up.inc"
#include "down.inc"
#include "launch.inc"

}  // namespace active_rows_detail

bool active_rows_read_device_counters(
    moe_turbo::experts::compute::active_rows::DeviceCounters& out) noexcept {
    active_rows_detail::RawDeviceCounters raw{};
    if (cudaMemcpyFromSymbol(&raw, active_rows_detail::g_dev_counters, sizeof(raw)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out.plan_execs = static_cast<std::uint64_t>(raw.plan_execs);
    out.hot_groups_sum = static_cast<std::uint64_t>(raw.hot_groups_sum);
    out.hot_entries_sum = static_cast<std::uint64_t>(raw.hot_entries_sum);
    out.cold_slots_sum = static_cast<std::uint64_t>(raw.cold_slots_sum);
    out.invalid_slots_sum = static_cast<std::uint64_t>(raw.invalid_slots_sum);
    out.all_cold_execs = static_cast<std::uint64_t>(raw.all_cold_execs);
    out.all_hot_execs = static_cast<std::uint64_t>(raw.all_hot_execs);
    out.gu_active_tiles = static_cast<std::uint64_t>(raw.gu_active_tiles);
    out.dn_active_tiles = static_cast<std::uint64_t>(raw.dn_active_tiles);
    return true;
}

bool active_rows_reset_device_counters() noexcept {
    const active_rows_detail::RawDeviceCounters zero{};
    if (cudaMemcpyToSymbol(active_rows_detail::g_dev_counters, &zero, sizeof(zero)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool active_rows_direct_down_test_launch(
    int d_type, const void* const* table, const void* cpu_placeholder,
    const int32_t* ids, const void* hq, float* out, void* grp_buf, size_t grp_bytes,
    size_t down_off, int n_tok, int n_used, int n_ff, int n_embd,
    bool work_steal, bool trace, void* stream) {
    namespace arp = moe_turbo::experts::compute::active_rows;
    int sm_count = 0;
    if (!active_rows_detail::ensure_device_ready(sm_count)) return false;
    if (!arp::format_supported(d_type) || !table || !ids || !hq || !out || !grp_buf) return false;
    if (grp_bytes < sizeof(arp::ActiveRowsPlan) ||
        (reinterpret_cast<std::uintptr_t>(grp_buf) & 15u) != 0u) {
        return false;
    }
    const int rr = n_tok * n_used;
    if (rr < 1 || rr > arp::kMaxActiveSlots || n_ff < arp::kMinBlockPairK ||
        (n_ff % arp::kMinBlockPairK) != 0 || n_embd < 1 || n_embd > arp::kMaxDim) {
        return false;
    }
    if (!arp::offset_aligned(d_type, down_off) ||
        !arp::is_aligned(reinterpret_cast<std::uintptr_t>(hq), arp::kInputAlignBytes)) {
        return false;
    }

    const cudaStream_t s = cs(stream);
    const active_rows_detail::ArDispatchTable slots{table, cpu_placeholder};
    auto* dev_plan = static_cast<arp::ActiveRowsPlan*>(grp_buf);
    if (rr <= 64) {
        launch_pdl(active_rows_detail::active_rows_plan_kernel<64>, dim3(1), dim3(64), 0, s,
                   slots, ids, rr, n_used, dev_plan, trace);
    } else {
        launch_pdl(active_rows_detail::active_rows_plan_kernel<128>, dim3(1), dim3(128), 0, s,
                   slots, ids, rr, n_used, dev_plan, trace);
    }
    check_launch("active_rows_direct_down_plan");

    const int dn_tiles_x = (n_embd + arp::kDownTileRows - 1) / arp::kDownTileRows;
    const int grid_ctas = arp::select_persistent_ctas(rr * dn_tiles_x, sm_count, arp::kDefaultCtasPerSm);
    const size_t d_row = fmt_row_bytes(d_type, n_ff);
    const auto* hq_blk = static_cast<const block_q8_1*>(hq);
    const bool single_step = arp::down_single_step(n_ff);
    if (single_step) {
        if (work_steal) {
            active_rows_detail::launch_down_typed<true, true>(
                d_type, static_cast<unsigned>(grid_ctas), s, slots, dev_plan, down_off, d_row,
                hq_blk, out, n_ff, n_embd, trace);
        } else {
            active_rows_detail::launch_down_typed<true, false>(
                d_type, static_cast<unsigned>(grid_ctas), s, slots, dev_plan, down_off, d_row,
                hq_blk, out, n_ff, n_embd, trace);
        }
    } else {
        if (work_steal) {
            active_rows_detail::launch_down_typed<false, true>(
                d_type, static_cast<unsigned>(grid_ctas), s, slots, dev_plan, down_off, d_row,
                hq_blk, out, n_ff, n_embd, trace);
        } else {
            active_rows_detail::launch_down_typed<false, false>(
                d_type, static_cast<unsigned>(grid_ctas), s, slots, dev_plan, down_off, d_row,
                hq_blk, out, n_ff, n_embd, trace);
        }
    }
    check_launch("active_rows_direct_down_kernel");
    return true;
}

}  // namespace strata::poly

#endif  // !__HIPCC__ && !STRATA_USE_HIP
