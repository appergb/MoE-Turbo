// ---- Capture-safe per-device capability + SM count cache ----

std::atomic<int8_t> g_ready[64]{};
std::atomic<int> g_sm_count[64]{};

bool ensure_device_ready(int& sm_count_out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        sm_count_out = 0;
        return false;
    }
    const int8_t cur = g_ready[dev].load(std::memory_order_acquire);
    if (cur != 0) {
        sm_count_out = g_sm_count[dev].load(std::memory_order_relaxed);
        return cur > 0;
    }

    int major = 0;
    int mp = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        sm_count_out = 0;
        return false;
    }
    g_sm_count[dev].store(mp, std::memory_order_relaxed);
    sm_count_out = mp;
    if (major < arp::kMinArchMajor) {
        g_ready[dev].store(-1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    cudaError_t err = cudaFuncGetAttributes(&fa, active_rows_gu_kernel<arp::kTypeQ4K, true>);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
            err = cudaFuncGetAttributes(&fa, active_rows_gu_kernel<arp::kTypeQ4K, true>);
            (void) cudaThreadExchangeStreamCaptureMode(&mode);
        }
    }
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (err == cudaSuccess && fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
    if (err != cudaSuccess) (void) cudaGetLastError();
    g_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <bool kWorkSteal>
void launch_gu_typed(int gu_type, unsigned grid_x, cudaStream_t s, ArDispatchTable slots,
                     arp::ActiveRowsPlan* plan, size_t up_off, size_t gu_row,
                     const block_q8_1* xq, block_q8_1* hq, const float* gate_scale,
                     const float* up_scale, float clamp_limit, int n_embd, int n_ff, bool trace) {
    switch (gu_type) {
        case arp::kTypeQ4K:
            launch_pdl(active_rows_gu_kernel<arp::kTypeQ4K, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, up_off, gu_row, xq, hq,
                       gate_scale, up_scale, clamp_limit, n_embd, n_ff, trace);
            break;
        case arp::kTypeQ5K:
            launch_pdl(active_rows_gu_kernel<arp::kTypeQ5K, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, up_off, gu_row, xq, hq,
                       gate_scale, up_scale, clamp_limit, n_embd, n_ff, trace);
            break;
        case arp::kTypeQ6K:
            launch_pdl(active_rows_gu_kernel<arp::kTypeQ6K, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, up_off, gu_row, xq, hq,
                       gate_scale, up_scale, clamp_limit, n_embd, n_ff, trace);
            break;
        default:
            break;
    }
}

template <bool kSingleStep, bool kWorkSteal>
void launch_down_typed(int d_type, unsigned grid_x, cudaStream_t s, ArDispatchTable slots,
                       arp::ActiveRowsPlan* plan, size_t down_off, size_t d_row,
                       const block_q8_1* hq, float* out, int n_ff, int n_embd, bool trace) {
    switch (d_type) {
        case arp::kTypeQ4K:
            launch_pdl(active_rows_down_kernel<arp::kTypeQ4K, kSingleStep, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, down_off, d_row, hq, out,
                       n_ff, n_embd, trace);
            break;
        case arp::kTypeQ5K:
            launch_pdl(active_rows_down_kernel<arp::kTypeQ5K, kSingleStep, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, down_off, d_row, hq, out,
                       n_ff, n_embd, trace);
            break;
        case arp::kTypeQ6K:
            launch_pdl(active_rows_down_kernel<arp::kTypeQ6K, kSingleStep, kWorkSteal>, dim3(grid_x),
                       dim3(arp::kThreadsPerBlock), 0, s, slots, plan, down_off, d_row, hq, out,
                       n_ff, n_embd, trace);
            break;
        default:
            break;
    }
}

bool try_launch_active_rows(int gu_type, int d_type, const PolyMoeFusedArgs& a, cudaStream_t s) {
    auto& rt = arp::process_runtime();
    if (!rt.active()) return false;
    const ArDispatchTable slots{a.table, a.cpu_placeholder};

    int sm_count = 0;
    const bool sm_ok = ensure_device_ready(sm_count);

    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;

    arp::DispatchInput din{};
    din.sm_ok = sm_ok;
    din.sm_count = sm_count;
    din.gu_type = gu_type;
    din.d_type = d_type;
    din.n_tok = a.n_tok;
    din.n_used = a.n_used;
    din.n_embd = a.n_embd;
    din.n_ff = a.n_ff;
    din.up_off = up_off;
    din.down_off = a.down_off;
    din.xq_addr = reinterpret_cast<std::uintptr_t>(a.xq);
    din.hq_addr = reinterpret_cast<std::uintptr_t>(a.hq);
    din.out_addr = reinterpret_cast<std::uintptr_t>(a.out);
    din.grp_addr = reinterpret_cast<std::uintptr_t>(a.grp_buf);
    din.grp_bytes = a.grp_bytes;
    din.has_table = (a.table != nullptr);
    din.has_ids = (a.ids != nullptr);
    din.has_cpu_placeholder = (a.cpu_placeholder != nullptr);

    arp::LaunchPlan plan_cfg{};
    if (rt.plan_dispatch(din, plan_cfg) != arp::BypassReason::None) {
        return false;
    }

    arp::ActiveRowsPlan* dev_plan = static_cast<arp::ActiveRowsPlan*>(a.grp_buf);
    if (plan_cfg.plan_threads <= 64) {
        launch_pdl(active_rows_plan_kernel<64>, dim3(1), dim3(64), 0, s, slots, a.ids,
                   plan_cfg.rr, a.n_used, dev_plan, plan_cfg.trace);
    } else {
        launch_pdl(active_rows_plan_kernel<128>, dim3(1), dim3(128), 0, s, slots, a.ids,
                   plan_cfg.rr, a.n_used, dev_plan, plan_cfg.trace);
    }
    check_launch("active_rows_plan_kernel");

    const auto* xq = static_cast<const block_q8_1*>(a.xq);
    auto* hq = static_cast<block_q8_1*>(a.hq);

    if (plan_cfg.work_steal) {
        launch_gu_typed<true>(gu_type, static_cast<unsigned>(plan_cfg.gu_grid_ctas), s, slots, dev_plan,
                              up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit,
                              a.n_embd, a.n_ff, plan_cfg.trace);
    } else {
        launch_gu_typed<false>(gu_type, static_cast<unsigned>(plan_cfg.gu_grid_ctas), s, slots, dev_plan,
                               up_off, gu_row, xq, hq, a.gate_scale, a.up_scale, a.clamp_limit,
                               a.n_embd, a.n_ff, plan_cfg.trace);
    }
    check_launch("active_rows_gu_kernel");

    if (plan_cfg.down_single_step) {
        if (plan_cfg.work_steal) {
            launch_down_typed<true, true>(d_type, static_cast<unsigned>(plan_cfg.dn_grid_ctas), s, slots,
                                          dev_plan, a.down_off, d_row, hq, a.out, a.n_ff, a.n_embd,
                                          plan_cfg.trace);
        } else {
            launch_down_typed<true, false>(d_type, static_cast<unsigned>(plan_cfg.dn_grid_ctas), s, slots,
                                           dev_plan, a.down_off, d_row, hq, a.out, a.n_ff, a.n_embd,
                                           plan_cfg.trace);
        }
    } else {
        if (plan_cfg.work_steal) {
            launch_down_typed<false, true>(d_type, static_cast<unsigned>(plan_cfg.dn_grid_ctas), s, slots,
                                           dev_plan, a.down_off, d_row, hq, a.out, a.n_ff, a.n_embd,
                                           plan_cfg.trace);
        } else {
            launch_down_typed<false, false>(d_type, static_cast<unsigned>(plan_cfg.dn_grid_ctas), s, slots,
                                            dev_plan, a.down_off, d_row, hq, a.out, a.n_ff, a.n_embd,
                                            plan_cfg.trace);
        }
    }
    check_launch("active_rows_down_kernel");
    return true;
}
