// Included inside Qwen4::layer_tail right after residual write into r_ when diverge_capture_active_.
if (diverge_capture_active_ && !recording_ && !rows_of_ && n >= 1 && n <= moe_turbo::speculation::divergence::kMaxWindowNodes) {
    auto& rec = moe_turbo::speculation::divergence::process_runtime().recorder();
    if (il < rec.config().max_layers) {
        ck(cudaStreamSynchronize(cs(st_)), "branch-diverge layer_tail sync");
        const Layer& cur_l = layers_[(size_t) il];
        const bool is_gdn = blocks_[(size_t) il].gdn;
        std::vector<int32_t> h_rids;
        std::vector<float> h_rwts;
        bool has_route = false;
        if (cur_l.moe && n_used_ > 0) {
            const size_t rr = (size_t) n * (size_t) n_used_;
            if (cur_l.card == 1 && d_ids_ != nullptr && d_wts_ != nullptr) {
                h_rids.resize(rr);
                h_rwts.resize(rr);
                ck(cudaMemcpy(h_rids.data(), d_ids_, rr * sizeof(int32_t), cudaMemcpyDeviceToHost),
                   "branch-diverge d_ids d2h");
                ck(cudaMemcpy(h_rwts.data(), d_wts_, rr * sizeof(float), cudaMemcpyDeviceToHost),
                   "branch-diverge d_wts d2h");
                has_route = true;
            }
        }
        std::vector<float> h_r((size_t) n * (size_t) hc_dim_);
        ck(cudaMemcpy(h_r.data(), r_, h_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "branch-diverge r d2h");
        for (int u = 0; u < n; ++u) {
            moe_turbo::speculation::divergence::RouteSnapshot rs{};
            if (has_route) {
                rs = moe_turbo::speculation::divergence::hash_route(
                    h_rids.data() + (size_t) u * (size_t) n_used_,
                    h_rwts.data() + (size_t) u * (size_t) n_used_, n_used_);
            }
            const auto out_d = moe_turbo::speculation::divergence::hash_f32_vector(
                h_r.data() + (size_t) u * (size_t) hc_dim_, (uint32_t) hc_dim_);
            rec.record_layer_tail(il, is_gdn, u, rs, out_d);
        }
    }
}
