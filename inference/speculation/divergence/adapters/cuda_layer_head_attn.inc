// Included inside Qwen4::layer_head right after gdn()/attn() when diverge_capture_active_ is true.
// Diagnostic-only bounded capture: zero hot-path overhead when diverge_capture_active_ is false.
if (diverge_capture_active_ && !recording_ && !rows_of_ && n >= 1 && n <= moe_turbo::speculation::divergence::kMaxWindowNodes) {
    auto& rec = moe_turbo::speculation::divergence::process_runtime().recorder();
    if (il < rec.config().max_layers) {
        ck(cudaStreamSynchronize(cs(st_)), "branch-diverge attn sync");
        std::vector<float> h_ao((size_t) n * (size_t) n_embd_);
        ck(cudaMemcpy(h_ao.data(), ao_, h_ao.size() * sizeof(float), cudaMemcpyDeviceToHost), "branch-diverge ao d2h");

        const bool capture_kvk = !B.gdn && S.keys != nullptr && !codes_read() && !nvfp4_kv() &&
                                 kv_ring() == 0 && !basinkv_on();
        const size_t kv_stride = (size_t) n_kv_ * (size_t) head_dim_;
        std::vector<uint16_t> h_kvk;
        if (capture_kvk && kv_stride > 0) {
            h_kvk.resize((size_t) n * kv_stride);
            ck(cudaMemcpy(h_kvk.data(), S.keys + (size_t) pos_ * kv_stride, h_kvk.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost),
               "branch-diverge kvk d2h");
        }

        const bool capture_qsa = !B.gdn && B.idx_block > 0 && !basinkv_on() && kv_ring() == 0 &&
                                 qsa_sel_ids_ != nullptr && qsa_sel_count_ != nullptr && qsa_sel_cap_ > 0 &&
                                 (pos_ + n > qsa_dense_limit(B.idx_block));
        std::vector<int32_t> h_sel_cnt;
        std::vector<int32_t> h_sel_ids;
        if (capture_qsa) {
            h_sel_cnt.resize((size_t) n);
            ck(cudaMemcpy(h_sel_cnt.data(), qsa_sel_count_, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost),
               "branch-diverge qsa cnt d2h");
        }

        for (int u = 0; u < n; ++u) {
            const auto ao_d = moe_turbo::speculation::divergence::hash_f32_vector(
                h_ao.data() + (size_t) u * (size_t) n_embd_, (uint32_t) n_embd_);
            moe_turbo::speculation::divergence::KvKeyDigest kvk_d{};
            if (capture_kvk && kv_stride > 0) {
                kvk_d = moe_turbo::speculation::divergence::hash_f16_kv_row(
                    h_kvk.data() + (size_t) u * kv_stride, (uint32_t) kv_stride);
            }
            moe_turbo::speculation::divergence::QsaSelDigest qsa_d{};
            if (capture_qsa) {
                const int32_t cnt = std::clamp<int32_t>(h_sel_cnt[(size_t) u], 0, qsa_sel_cap_);
                h_sel_ids.resize((size_t) cnt);
                if (cnt > 0) {
                    ck(cudaMemcpy(h_sel_ids.data(), qsa_sel_ids_ + (size_t) u * (size_t) qsa_sel_cap_,
                                  (size_t) cnt * sizeof(int32_t), cudaMemcpyDeviceToHost),
                       "branch-diverge qsa ids d2h");
                }
                qsa_d = moe_turbo::speculation::divergence::hash_qsa_sel_logical(
                    h_sel_ids.data(), cnt, pos_, tree_verify_, rec.staged_depth(u), rec.staged_anc_row(u));
            }
            rec.record_layer_attn(il, B.gdn, u, ao_d, kvk_d, qsa_d);
        }
    }
}
