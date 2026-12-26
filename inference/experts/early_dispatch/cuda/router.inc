{
    namespace ed = moe_turbo::experts::early_dispatch;
    static_assert((int) kTypeBF16 == ed::kTypeBf16, "BF16 type id mismatch");
    auto& ed_rt = ed::process_runtime();
    if (ed_rt.uses_pre_bell()) {
        const bool has_sh = fuse_sh_gate(L, il, n);
        const Dev* sh_dev =
            (il >= 0 && il < (int) blocks_.size()) ? &blocks_[(size_t) il].sh_gate_inp : nullptr;
        const bool mmvq_ok =
            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
            kernels::native_mmvq_ids_supported((int) L.u_type) &&
            kernels::native_mmvq_ids_supported((int) L.d_type);
        const bool card_ready =
            whole_rec_ || (!recording_ && !h_slots_.empty() && n < moe_stage_min_rows() &&
                           n * n_used_ <= card_rows());
        const bool want_grp =
            n > 1 && n * n_used_ <= ed::kMaxBellJobs && d_grp_ != nullptr &&
            !L.mxfp8_slots && poly_moe_fused_enabled() && !poly_moe_fused_tiled_enabled() &&
            !L.mixed() && !(situ_beta_ > 0.f) && !gelu_ &&
            poly_moe_fused_supported((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_);

        ed::PreBellGateInput gin{};
        gin.whole_rec = whole_rec_;
        gin.recording = recording_;
        gin.bell_active = bell_;
        gin.bell_early_ring = bell_early_ring();
        gin.bell_defer = bell_defer_;
        gin.block_pass = block_pass_;
        gin.dump = opt_.dump;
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
        gin.bf16_tc_or_wide_override = cuda_bf16_wide_gemv_enabled();

        gin.rows = n;
        gin.stage_rows = kStageRows;
        gin.bell_jobs_cap = kBellJobs;
        gin.bell_chunk_rows = bell_chunk_rows_;
        gin.n_expert = n_expert_;
        gin.n_used = n_used_;
        gin.n_embd = n_embd_;

        gin.gate_type = (int) L.gate_inp.type;
        gin.gate_scale = L.gate_inp.scale;
        gin.gate_n_in = L.gate_inp.n_in;
        gin.gate_n_out = L.gate_inp.n_out;
        gin.gate_ptr = L.gate_inp.p;

        gin.fuse_sh_gate = has_sh;
        if (sh_dev != nullptr) {
            gin.sh_gate_type = (int) sh_dev->type;
            gin.sh_gate_scale = sh_dev->scale;
            gin.sh_gate_n_in = sh_dev->n_in;
            gin.sh_gate_n_out = sh_dev->n_out;
            gin.sh_gate_ptr = sh_dev->p;
        }

        const void* const* table = (d_slots_ != nullptr && il >= 0) ? layer_d_slots(il) : nullptr;
        gin.xn_ptr = xn_;
        gin.hx_ptr = h_x_;
        gin.rl_ptr = rl_;
        gin.sg_ptr = sg_;
        gin.ids_ptr = d_ids_;
        gin.wts_ptr = d_wts_;
        gin.slots_ptr = table;
        gin.bell_ptr = h_bell_;
        gin.bell_seq_ptr = d_bell_seq_;
        gin.done_cnt_ptr = early_dispatch_cnt_;
        gin.want_group = want_grp;
        gin.grp_ptr = d_grp_;

        ed::PreBellPlan plan{};
        if (ed_rt.plan_pre_bell(gin, plan) == ed::BypassReason::None) {
            strata::poly::EarlyRouterBellArgs args{};
            args.w_gate = L.gate_inp.p;
            args.w_sh = plan.run_sh_gate_cta ? sh_dev->p : nullptr;
            args.x = xn_;
            args.hx = h_x_;
            args.rl = rl_;
            args.sg = plan.run_sh_gate_cta ? sg_ : nullptr;
            args.slots = table;
            args.ids = d_ids_;
            args.wts = d_wts_;
            args.bell = h_bell_;
            args.seq = d_bell_seq_;
            args.uses = (!block_pass_ && d_use_ != nullptr) ? (d_use_ + (size_t) il * n_expert_) : nullptr;
            args.done_cnt = early_dispatch_cnt_;
            args.grp_out = plan.build_groups ? static_cast<PolyMoeGroups*>(d_grp_) : nullptr;
            args.layer = il;
            args.rows = n;
            args.copy_ctas = plan.copy_ctas;
            args.trace = ed_rt.trace_enabled();
            if (strata::poly::early_router_bell_launch(args, st_)) {
                early_dispatched_layer_ = il;
                early_dispatched_rows_ = n;
                if (plan.build_groups) {
                    early_dispatched_grp_layer_ = il;
                    early_dispatched_grp_rows_ = n;
                }
                early_dispatched_shgate_deferred_ = plan.defer_sh_gate;
                return;
            }
            ed_rt.note_pre_bell_launch_failed();
        }
    }
}
