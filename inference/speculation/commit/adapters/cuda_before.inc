    // Opt-in diagnostic-only pre-vs-post GPU slot audit (MOE_TURBO_BRANCH_COMMIT=audit=1; default OFF, 0 hot-path sync).
    const bool run_audit = moe_turbo::speculation::commit::should_run_engine_audit(need_compact);
    struct PreAuditSnap {
        int win_n = 0;
        bool kv_f16 = false;
        size_t kv_row_bytes = 0;
        std::vector<std::vector<uint8_t>> kv_k_pre;
        std::vector<std::vector<uint8_t>> kv_v_pre;
        std::vector<uint8_t> df2_pre;
        size_t df2_row_bytes = 0;
        std::vector<std::vector<float>> qsa_kraw_pre;
        std::vector<std::vector<float>> qsa_ring_pre;
        std::vector<std::vector<float>> qsa_knorm_pre;
        std::vector<int> qsa_idx_blocks;
        bool gdn_f32_ok = false;
        int conv_dim = 0;
        size_t gdn_qkv_row = 0;
        std::vector<std::vector<float>> gdn_past_pre;
        std::vector<std::vector<float>> gdn_raw_qkv_pre;
        std::vector<std::vector<float>> gdn_qkv_pre;
        std::vector<std::vector<float>> gdn_alpha_pre;
        std::vector<std::vector<float>> gdn_beta_pre;
        std::vector<std::vector<float>> gdn_col0_pre;
        std::vector<std::vector<float>> gdn_col1_pre;
        bool ple_ok = false;
        int ple_hlen = 0;
        std::vector<float> ple_hist_pre;
        std::vector<float> ple_ro_in_pre;
    } audit_pre;
    if (run_audit) {
        // Raw FP16 rows are only linearly addressable on a single, unsplit sequence.
        // Refuse unsupported layouts before making any device read.
        if (bound_ != 0 || split_ || kv_ring() != 0 || opt_.batch > 0 ||
            win_ < n || win_ > moe_turbo::speculation::commit::kMaxCommitNodes ||
            win_ > gdn_ro_max_rows_ || (qsa_ro_count_ > 0 && win_ > qsa_ro_max_rows_) ||
            pos_ < 0 || pos_ + win_ > opt_.max_context) {
            throw std::logic_error("branch-commit-audit requires a contiguous 1..8 row single-sequence window");
        }
        ck(cudaStreamSynchronize(cs(st_)), "branch-commit-audit pre sync");
        audit_pre.win_n = (win_ > 0 && win_ <= moe_turbo::speculation::commit::kMaxCommitNodes)
                              ? win_
                              : std::max(n, (int) cur_tree_.n);
        audit_pre.kv_f16 = !nvfp4_kv() && opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 &&
                           !k8v4_kv();
        if (audit_pre.kv_f16 && audit_pre.win_n > 0) {
            audit_pre.kv_row_bytes = (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
            const size_t span_bytes = (size_t) audit_pre.win_n * audit_pre.kv_row_bytes;
            for (const CacheSlot& S : slots_) {
                if (!runs(S.il) || S.il >= n_layer_ || blocks_[(size_t) S.il].gdn || !S.keys || !S.vals) continue;
                std::vector<uint8_t> kb(span_bytes), vb(span_bytes);
                ck(cudaMemcpy(kb.data(), S.keys + (size_t) pos_ * (size_t) n_kv_ * (size_t) head_dim_, span_bytes,
                              cudaMemcpyDeviceToHost),
                   "audit pre kv k");
                ck(cudaMemcpy(vb.data(), S.vals + (size_t) pos_ * (size_t) n_kv_ * (size_t) head_dim_, span_bytes,
                              cudaMemcpyDeviceToHost),
                   "audit pre kv v");
                audit_pre.kv_k_pre.push_back(std::move(kb));
                audit_pre.kv_v_pre.push_back(std::move(vb));
            }
        }
        if (df2_ && df2_->landing() && audit_pre.win_n > 0) {
            audit_pre.df2_row_bytes = (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
            audit_pre.df2_pre.resize((size_t) audit_pre.win_n * audit_pre.df2_row_bytes);
            ck(cudaMemcpy(audit_pre.df2_pre.data(), df2_->landing(), audit_pre.df2_pre.size(), cudaMemcpyDeviceToHost),
               "audit pre df2 landing");
        }
        if (qsa_ro_kraw_ && qsa_ro_count_ > 0 && idx_dim_ > 0 && audit_pre.win_n > 0) {
            for (const CacheSlot& S : slots_) {
                if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
                const Block& B = blocks_[(size_t) S.il];
                if (B.idx_block <= 0 || !S.idx_raw_ring || !fp(B.idx_k_norm)) continue;
                const float* kraw_src =
                    qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_;
                std::vector<float> kr((size_t) audit_pre.win_n * (size_t) idx_dim_);
                std::vector<float> rg((size_t) kIdxRawRing * (size_t) idx_dim_);
                std::vector<float> kn((size_t) idx_dim_);
                ck(cudaMemcpy(kr.data(), kraw_src, kr.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre qsa kraw");
                ck(cudaMemcpy(rg.data(), S.idx_raw_ring, rg.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre qsa ring");
                ck(cudaMemcpy(kn.data(), fp(B.idx_k_norm), kn.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre qsa knorm");
                audit_pre.qsa_kraw_pre.push_back(std::move(kr));
                audit_pre.qsa_ring_pre.push_back(std::move(rg));
                audit_pre.qsa_knorm_pre.push_back(std::move(kn));
                audit_pre.qsa_idx_blocks.push_back(B.idx_block);
            }
        }
        if (bound_ == 0 && !gdn_state_bf16_ && s_dim_ == moe_turbo::speculation::commit::kGdnSdim &&
            v_heads_ > 0 && k_heads_ > 0 && !h_gdn_ro_.empty() && audit_pre.win_n > 0) {
            audit_pre.gdn_f32_ok = true;
            audit_pre.conv_dim = (2 * k_heads_ + v_heads_) * s_dim_;
            const size_t keys = (size_t) s_dim_ * (size_t) k_heads_;
            const size_t d_inner = (size_t) s_dim_ * (size_t) v_heads_;
            audit_pre.gdn_qkv_row = 2u * keys + d_inner;
            const size_t col1_off = ((size_t) (v_heads_ - 1) * (size_t) s_dim_ + (size_t) (s_dim_ - 1)) * (size_t) s_dim_;
            for (const Q4GdnRoLayer& rl : h_gdn_ro_) {
                std::vector<float> past((size_t) audit_pre.conv_dim * 3u);
                std::vector<float> raw((size_t) audit_pre.win_n * (size_t) audit_pre.conv_dim);
                std::vector<float> qkv((size_t) audit_pre.win_n * audit_pre.gdn_qkv_row);
                std::vector<float> alp((size_t) audit_pre.win_n * (size_t) v_heads_);
                std::vector<float> bet((size_t) audit_pre.win_n * (size_t) v_heads_);
                std::vector<float> col0((size_t) s_dim_), col1((size_t) s_dim_);
                ck(cudaMemcpy(past.data(), rl.past, past.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn past");
                ck(cudaMemcpy(raw.data(), rl.raw_qkv, raw.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn raw");
                ck(cudaMemcpy(qkv.data(), rl.qkv, qkv.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn qkv");
                ck(cudaMemcpy(alp.data(), rl.alpha, alp.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn alpha");
                ck(cudaMemcpy(bet.data(), rl.beta, bet.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn beta");
                ck(cudaMemcpy(col0.data(), rl.state, col0.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn col0");
                ck(cudaMemcpy(col1.data(), rl.state + col1_off, col1.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre gdn col1");
                audit_pre.gdn_past_pre.push_back(std::move(past));
                audit_pre.gdn_raw_qkv_pre.push_back(std::move(raw));
                audit_pre.gdn_qkv_pre.push_back(std::move(qkv));
                audit_pre.gdn_alpha_pre.push_back(std::move(alp));
                audit_pre.gdn_beta_pre.push_back(std::move(bet));
                audit_pre.gdn_col0_pre.push_back(std::move(col0));
                audit_pre.gdn_col1_pre.push_back(std::move(col1));
            }
        }
        if (has_ple_ && runs(ple_layer_) && ple_ro_in_ && blocks_[(size_t) ple_layer_].ple_hist &&
            audit_pre.win_n > 0) {
            const int hlen = (ple_conv_k_ - 1) * ple_dil_;
            if (hlen > 0 && hlen <= 16) {
                audit_pre.ple_ok = true;
                audit_pre.ple_hlen = hlen;
                audit_pre.ple_hist_pre.resize((size_t) hc_dim_ * (size_t) hlen);
                audit_pre.ple_ro_in_pre.resize((size_t) audit_pre.win_n * (size_t) hc_dim_);
                ck(cudaMemcpy(audit_pre.ple_hist_pre.data(), blocks_[(size_t) ple_layer_].ple_hist,
                              audit_pre.ple_hist_pre.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre ple hist");
                ck(cudaMemcpy(audit_pre.ple_ro_in_pre.data(), ple_ro_in_,
                              audit_pre.ple_ro_in_pre.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit pre ple ro_in");
            }
        }
    }
