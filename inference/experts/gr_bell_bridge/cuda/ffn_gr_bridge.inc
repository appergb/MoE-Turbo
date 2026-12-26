{
    // Included inside Qwen4::layer_head at the B.hc_ffn Gated Residual boundary (native CUDA only).
    namespace gbb = moe_turbo::experts::gr_bell_bridge;
    static_assert(kBellJobs == gbb::kMaxBellJobs, "native expert queue size changed");
    static_assert(static_cast<int>(kTypeBF16) == gbb::kTypeBf16, "BF16 type id mismatch");
    auto& gbb_rt = gbb::process_runtime();
    if (gbb_rt.enabled()) {
        const bool has_merged = (B.hc_ffn.down_inject.p != nullptr);
        const Dev& w_first = has_merged ? B.hc_ffn.down_inject : B.hc_ffn.down;
        const bool has_split_inj = (!has_merged && B.hc_ffn.inject.p != nullptr);
        const bool q_first = (mat_uses_q8_1(w_first, n) || gr_planes_mma_active_for(B.hc_ffn, n)) &&
                             (n_embd_ % 32 == 0);
        const bool has_sh = fuse_sh_gate(L, il, n);
        const Dev* sh_dev =
            (il >= 0 && il < static_cast<int>(blocks_.size())) ? &blocks_[static_cast<size_t>(il)].sh_gate_inp
                                                               : nullptr;
        const bool mmvq_ok =
            kernels::native_mmvq_ids_supported(static_cast<int>(L.gu_type)) &&
            kernels::native_mmvq_ids_supported(static_cast<int>(L.u_type)) &&
            kernels::native_mmvq_ids_supported(static_cast<int>(L.d_type));
        const bool card_ready =
            whole_rec_ || (!recording_ && !h_slots_.empty() && n < moe_stage_min_rows() &&
                           n * n_used_ <= card_rows());
        const bool want_grp =
            n > 1 && n * n_used_ <= gbb::kMaxGroupSlots && d_grp_ != nullptr &&
            !L.mxfp8_slots && poly_moe_fused_enabled() && !poly_moe_fused_tiled_enabled() &&
            !L.mixed() && !(situ_beta_ > 0.f) && !gelu_ &&
            poly_moe_fused_supported(static_cast<int>(L.gu_type), static_cast<int>(L.d_type), n_embd_, n_ff_exp_);
        static const char down_mma_mode = [] {
            const char* v = std::getenv("STRATA_POLY_GR_DOWN_MMA");
            return v ? v[0] : '\0';
        }();

        gbb::BridgeGateInput gin{};
        gin.whole_rec = whole_rec_;
        gin.recording = recording_;
        gin.graphs_enabled = opt_.graphs;
        gin.bell_active = bell_;
        gin.bell_early_ring = bell_early_ring();
        gin.bell_defer = bell_defer_;
        gin.block_pass = block_pass_;
        gin.dump = opt_.dump;
        gin.diverge_capture = diverge_capture_active_;
        gin.has_ecard = (ecard_ != nullptr);
        gin.layer_moe = L.moe;
        gin.batched = batched(L, n);
        gin.layer_card_disabled = (L.card == 0);
        gin.mmvq_ids_supported = mmvq_ok;
        gin.card_moe_ready = card_ready;
        gin.router_rows_to_host = router_rows_to_host(n);
        gin.ahead_active = (ahead_slots_ > 0) || (prefetch_k_ > 0 && !whole_rec_ && !bell_);
        gin.tail_skip_or_renorm = (opt_.tail_skip > 0) || opt_.tail_renorm;
        gin.route_bias_or_consensus =
            (opt_.cache_bias > 0.f) || (opt_.consensus_bias > 0.f) || consensus_routing_active(il, n);
        gin.bf16_wide_override = cuda_bf16_wide_gemv_enabled();
        gin.hc_fp8_active = hc_fp8_active();
        gin.gr_planes_mma_active = gr_planes_mma_active_for(B.hc_ffn, n);
        gin.q_first = q_first;
        gin.gr_down_mma_enabled = down_mma_mode != '0';
        gin.force_short_down_mma = down_mma_mode == '1';
        gin.has_side_stream = (side_st_ != nullptr && ev_side_fork_ != nullptr && ev_side_done_ != nullptr);
        gin.side_shgate_pending = gr_bell_side_shgate_pending_;

        gin.rows = n;
        gin.stage_rows = kStageRows;
        gin.bell_jobs_cap = kBellJobs;
        gin.bell_chunk_rows = bell_chunk_rows_;
        gin.n_expert = n_expert_;
        gin.n_used = n_used_;
        gin.n_embd = n_embd_;
        gin.hc = hc_;
        gin.hc_dim = hc_dim_;
        gin.hc_lr = hc_lr_;

        gin.gr_has_merged_down_inject = has_merged;
        gin.gr_has_split_inject = has_split_inj;
        gin.gr_down_type = static_cast<int>(w_first.type);
        gin.gr_down_scale = w_first.scale;
        gin.gr_down_n_in = w_first.n_in;
        gin.gr_down_n_out = w_first.n_out;
        gin.gr_down_ptr = w_first.p;

        gin.gr_up_type = static_cast<int>(B.hc_ffn.up.type);
        gin.gr_up_scale = B.hc_ffn.up.scale;
        gin.gr_up_n_in = B.hc_ffn.up.n_in;
        gin.gr_up_n_out = B.hc_ffn.up.n_out;
        gin.gr_up_ptr = B.hc_ffn.up.p;
        gin.gr_norm_ptr = B.hc_ffn.norm.p ? static_cast<const void*>(fp(B.hc_ffn.norm)) : nullptr;

        gin.gate_type = static_cast<int>(L.gate_inp.type);
        gin.gate_scale = L.gate_inp.scale;
        gin.gate_n_in = L.gate_inp.n_in;
        gin.gate_n_out = L.gate_inp.n_out;
        gin.gate_ptr = L.gate_inp.p;

        gin.fuse_sh_gate = has_sh;
        if (sh_dev != nullptr) {
            gin.sh_gate_type = static_cast<int>(sh_dev->type);
            gin.sh_gate_scale = sh_dev->scale;
            gin.sh_gate_n_in = sh_dev->n_in;
            gin.sh_gate_n_out = sh_dev->n_out;
            gin.sh_gate_ptr = sh_dev->p;
        }

        const void* const* table = (d_slots_ != nullptr && il >= 0) ? layer_d_slots(il) : nullptr;
        gin.r_ptr = r_;
        gin.ao_ptr = ao_;
        gin.prev_inj_ptr = gr_inj_attn_;
        gin.gr_xn_ptr = gr_xn_;
        gin.q8_ptr = q8_;
        gin.gr_lo_ptr = gr_lo_;
        gin.gr_lo_q8_ptr = gr_lo_q8_;
        gin.gr_gate_ptr = gr_gate_;
        gin.out_inj_ptr = gr_inj_ffn_;
        gin.xn_ptr = xn_;
        gin.xq_ptr = gr_xq_ffn;
        gin.hx_ptr = h_x_;
        gin.rl_ptr = rl_;
        gin.sg_ptr = sg_;
        gin.ids_ptr = d_ids_;
        gin.wts_ptr = d_wts_;
        gin.slots_ptr = table;
        gin.bell_ptr = h_bell_;
        gin.bell_seq_ptr = d_bell_seq_;
        gin.cnt_ptr = gr_bell_bridge_cnt_;
        gin.gr_q8_cnt_ptr = gr_q8_cnt_;
        gin.want_group = want_grp;
        gin.grp_ptr = d_grp_;

        gbb::BridgePlan plan{};
        if (gbb_rt.plan_bridge(gin, plan) == gbb::BypassReason::None) {
            // Step 1: Exact baseline residual write + RMS norm + Q8_1 quant into q8_.
            q4_gr_write_norm_quant(r_, ao_, gr_inj_attn_, fp(B.hc_ffn.norm), gr_xn_, q8_,
                                   n_embd_, hc_, n, rms_eps_, st_, nullptr, nullptr, 0);

            // Step 2: GR down (+ inject). For rows <= 8, skip lo_xq to eliminate q4_gr_quant_lo_pdl_kernel.
            bool down_done = false;
            const void* lo_xq_for_bridge = nullptr;
            if (plan.use_down_mma) {
                down_done = q4_gr_down_q8_mma(w_first.p, q8_, gr_lo_, gr_lo_q8_,
                                              has_merged ? gr_inj_ffn_ : nullptr,
                                              gr_gate_, static_cast<size_t>(n) * static_cast<size_t>(hc_dim_),
                                              hc_dim_, hc_lr_, hc_, has_merged, n, st_);
                lo_xq_for_bridge = gr_lo_q8_;
            } else {
                down_done = q4_gr_down_silu_quant(static_cast<int>(w_first.type), w_first.p, q8_, gr_xn_,
                                                  gr_lo_, /*lo_xq=*/nullptr,
                                                  has_merged ? gr_inj_ffn_ : nullptr, gr_q8_cnt_,
                                                  hc_dim_, hc_lr_, hc_, has_merged, n, st_);
            }

            if (!down_done) {
                gbb_rt.note_down_launch_failed();
                // r_ was already mutated once by Step 1; complete via exact gr_finish (no double write to r_).
                gr_finish(B.hc_ffn, true, xn_, gr_xq_ffn, gr_inj_ffn_, n);
                ffn_gr_handled = true;
            } else {
                strata::poly::GrBellBridgeArgs bargs{};
                bargs.w_up = B.hc_ffn.up.p;
                bargs.lo_xq = lo_xq_for_bridge;
                bargs.lo_f32 = gr_lo_;
                bargs.gr_xn = gr_xn_;
                bargs.w_gate = L.gate_inp.p;
                bargs.xn = xn_;
                bargs.hx = h_x_;
                bargs.part_buf = gr_gate_;
                bargs.rl = rl_;
                bargs.slots = table;
                bargs.ids = d_ids_;
                bargs.wts = d_wts_;
                bargs.bell = h_bell_;
                bargs.seq = d_bell_seq_;
                bargs.uses = (!block_pass_ && d_use_ != nullptr)
                                 ? (d_use_ + static_cast<size_t>(il) * static_cast<size_t>(n_expert_))
                                 : nullptr;
                bargs.cnt = gr_bell_bridge_cnt_;
                bargs.grp_out = plan.build_groups ? static_cast<PolyMoeGroups*>(d_grp_) : nullptr;
                bargs.layer = il;
                bargs.rows = n;
                bargs.trace = gbb_rt.trace_enabled();

                if (strata::poly::gr_bell_bridge_launch(bargs, st_)) {
                    gr_bell_bridged_layer_ = il;
                    gr_bell_bridged_rows_ = n;
                    if (plan.build_groups) {
                        gr_bell_bridged_grp_layer_ = il;
                        gr_bell_bridged_grp_rows_ = n;
                    }
                    // Strictly POST-BELL: optional CUDA Graph side_st_ fork for sh_gate_inp.
                    if (plan.async_side_shgate) {
                        side_fork();
                        if (strata::poly::gr_bell_shgate_bf16_launch(sh_dev->p, xn_, sg_, n_embd_, n,
                                                                     gbb_rt.trace_enabled(), side_st_)) {
                            gr_bell_side_shgate_pending_ = true;
                            gr_bell_bridged_shgate_deferred_ = false;
                        } else {
                            side_join();
                            gr_bell_bridged_shgate_deferred_ = has_sh;
                            plan.async_side_shgate = false;
                            plan.defer_sh_gate = has_sh;
                        }
                    } else {
                        gr_bell_bridged_shgate_deferred_ = plan.defer_sh_gate;
                    }
                    // Strictly POST-BELL: deferred Q8_1 quantization of xn_ -> xq_ (hidden in CPU wait window).
                    if (plan.defer_xq) {
                        if (!strata::poly::gr_bell_deferred_xq_quant_launch(xn_, gr_xq_ffn, n_embd_, n,
                                                                            gbb_rt.trace_enabled(), st_)) {
                            kernels::native_quantize_q8_1(xn_, gr_xq_ffn, n_embd_, n, st_);
                            plan.defer_xq = false;
                        }
                    }
                    gbb_rt.note_launched(plan);
                    ffn_gr_handled = true;
                    ffn_gr_bridged = true;
                } else {
                    // Runtime fallback after down_done: quantize gr_lo_ if needed, then run standard GR-up.
                    gbb_rt.note_bridge_launch_failed();
                    void* fb_lo_xq = const_cast<void*>(lo_xq_for_bridge);
                    if (fb_lo_xq == nullptr) {
                        if (!strata::poly::gr_bell_deferred_xq_quant_launch(gr_lo_, gr_lo_q8_, hc_lr_, n, false, st_)) {
                            kernels::native_quantize_q8_1(gr_lo_, gr_lo_q8_, hc_lr_, n, st_);
                        }
                        fb_lo_xq = gr_lo_q8_;
                    }
                    if (!q4_gr_up_gate_mean_quant(static_cast<int>(B.hc_ffn.up.type), B.hc_ffn.up.p, fb_lo_xq,
                                                  gr_lo_, gr_xn_, xn_, gr_xq_ffn, gr_q8_cnt_, n_embd_, hc_, hc_lr_, n,
                                                  st_)) {
                        lin(B.hc_ffn.up, gr_lo_, gr_gate_, n, fb_lo_xq);
                        q4_gr_gate_mean_quant(gr_xn_, gr_gate_, xn_, gr_xq_ffn, n_embd_, hc_, n, st_);
                    }
                    ffn_gr_handled = true;
                }
            }
        }
    }
}
