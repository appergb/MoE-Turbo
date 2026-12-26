// Included inside Qwen4::layer_head right after gr_read_after_write(B.hc_ffn, ...) when diverge_capture_active_.
if (diverge_capture_active_ && !recording_ && !rows_of_ && n >= 1 && n <= moe_turbo::speculation::divergence::kMaxWindowNodes) {
    auto& rec = moe_turbo::speculation::divergence::process_runtime().recorder();
    if (il < rec.config().max_layers) {
        ck(cudaStreamSynchronize(cs(st_)), "branch-diverge ffn_in sync");
        std::vector<float> h_xn((size_t) n * (size_t) n_embd_);
        ck(cudaMemcpy(h_xn.data(), xn_, h_xn.size() * sizeof(float), cudaMemcpyDeviceToHost), "branch-diverge xn d2h");
        for (int u = 0; u < n; ++u) {
            const auto xn_d = moe_turbo::speculation::divergence::hash_f32_vector(
                h_xn.data() + (size_t) u * (size_t) n_embd_, (uint32_t) n_embd_);
            rec.record_layer_ffn_in(il, B.gdn, u, xn_d);
        }
    }
}
