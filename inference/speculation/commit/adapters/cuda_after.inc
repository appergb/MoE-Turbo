    if (run_audit) {
        ck(cudaStreamSynchronize(cs(st_)), "branch-commit-audit post sync");
        const auto& eng = moe_turbo::speculation::commit::default_audit_engine();
        moe_turbo::speculation::commit::CommitSlotAuditResult ares{};
        ares.pos0 = pos_;
        ares.n_keep = n;
        ares.window_n = audit_pre.win_n;
        ares.need_compact = need_compact;
        for (int i = 0; i < n && i < moe_turbo::speculation::commit::kMaxCommitNodes; ++i) {
            ares.path_idx[(size_t) i] = path.idx[i];
        }

        if (audit_pre.kv_f16 && !audit_pre.kv_k_pre.empty()) {
            const size_t keep_bytes = (size_t) n * audit_pre.kv_row_bytes;
            std::vector<uint8_t> k_post(keep_bytes), v_post(keep_bytes);
            size_t li = 0;
            for (const CacheSlot& S : slots_) {
                if (!runs(S.il) || S.il >= n_layer_ || blocks_[(size_t) S.il].gdn || !S.keys || !S.vals) continue;
                if (li >= audit_pre.kv_k_pre.size()) break;
                ck(cudaMemcpy(k_post.data(), S.keys + (size_t) pos_ * (size_t) n_kv_ * (size_t) head_dim_, keep_bytes,
                              cudaMemcpyDeviceToHost),
                   "audit post kv k");
                ck(cudaMemcpy(v_post.data(), S.vals + (size_t) pos_ * (size_t) n_kv_ * (size_t) head_dim_, keep_bytes,
                              cudaMemcpyDeviceToHost),
                   "audit post kv v");
                ares.kv_mismatches += eng.count_compacted_byte_mismatches(
                    audit_pre.kv_k_pre[li].data(), k_post.data(), audit_pre.kv_row_bytes, n, path.idx);
                ares.kv_mismatches += eng.count_compacted_byte_mismatches(
                    audit_pre.kv_v_pre[li].data(), v_post.data(), audit_pre.kv_row_bytes, n, path.idx);
                ++li;
            }
            ares.kv_layers_checked = (int) li;
        }

        if (!audit_pre.df2_pre.empty() && df2_ && df2_->landing()) {
            std::vector<uint8_t> df2_post((size_t) n * audit_pre.df2_row_bytes);
            ck(cudaMemcpy(df2_post.data(), df2_->landing(), df2_post.size(), cudaMemcpyDeviceToHost),
               "audit post df2 landing");
            ares.df2_mismatches += eng.count_compacted_byte_mismatches(
                audit_pre.df2_pre.data(), df2_post.data(), audit_pre.df2_row_bytes, n, path.idx);
        }

        if (!audit_pre.qsa_kraw_pre.empty() && qsa_ro_kraw_) {
            const int64_t turn0 = turn(pos_);
            const size_t kraw_row_bytes = (size_t) idx_dim_ * sizeof(float);
            std::vector<float> kr_post((size_t) n * (size_t) idx_dim_);
            std::vector<float> rg_post((size_t) kIdxRawRing * (size_t) idx_dim_);
            std::vector<float> pool_f32((size_t) idx_dim_);
            std::vector<uint16_t> pool_u16((size_t) idx_dim_);
            size_t qi = 0;
            for (const CacheSlot& S : slots_) {
                if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
                const Block& B = blocks_[(size_t) S.il];
                if (B.idx_block <= 0 || !S.idx_raw_ring || !fp(B.idx_k_norm)) continue;
                if (qi >= audit_pre.qsa_kraw_pre.size()) break;
                const float* kraw_src =
                    qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * (size_t) qsa_ro_max_rows_ * (size_t) idx_dim_;
                ck(cudaMemcpy(kr_post.data(), kraw_src, kr_post.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit post qsa kraw");
                ck(cudaMemcpy(rg_post.data(), S.idx_raw_ring, rg_post.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit post qsa ring");
                ares.kraw_mismatches += eng.count_compacted_byte_mismatches(
                    reinterpret_cast<const uint8_t*>(audit_pre.qsa_kraw_pre[qi].data()),
                    reinterpret_cast<const uint8_t*>(kr_post.data()), kraw_row_bytes, n, path.idx);
                for (int step = 0; step < n; ++step) {
                    const int src = (int) path.idx[step];
                    const int slot = (int) ((pos_ + step) & (kIdxRawRing - 1));
                    const float* exp_row = audit_pre.qsa_kraw_pre[qi].data() + (size_t) src * (size_t) idx_dim_;
                    const float* got_row = rg_post.data() + (size_t) slot * (size_t) idx_dim_;
                    if (std::memcmp(exp_row, got_row, kraw_row_bytes) != 0) ++ares.idx_ring_mismatches;

                    const int64_t p_end = pos_ + step;
                    if ((p_end % B.idx_block) == (B.idx_block - 1)) {
                        const int64_t blk = p_end / B.idx_block;
                        if (idx_pool_fp16() && S.idx_pool_f16) {
                            ck(cudaMemcpy(pool_u16.data(), S.idx_pool_f16 + (size_t) blk * (size_t) idx_dim_,
                                          pool_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                               "audit post idx pool f16");
                            for (int d = 0; d < idx_dim_; ++d) {
                                pool_f32[(size_t) d] = strata::quant::fp16_to_fp32(pool_u16[(size_t) d]);
                            }
                        } else if (S.idx_pool) {
                            ck(cudaMemcpy(pool_f32.data(), S.idx_pool + (size_t) blk * (size_t) idx_dim_,
                                          pool_f32.size() * sizeof(float), cudaMemcpyDeviceToHost),
                               "audit post idx pool f32");
                        } else {
                            continue;
                        }
                        float blk_err = 0.0f;
                        const float tol = idx_pool_fp16() ? 1e-2f : 1e-4f;
                        ares.idx_pool_mismatches += eng.count_qsa_pool_block_mismatches(
                            audit_pre.qsa_ring_pre[qi].data(), kr_post.data(), audit_pre.qsa_knorm_pre[qi].data(),
                            pool_f32.data(), idx_dim_, B.idx_block, n_rot_, theta_scale_, rms_eps_, pos_, turn0,
                            p_end, idx_pool_fp16(), tol, blk_err);
                        if (blk_err > ares.idx_pool_max_abs_err) ares.idx_pool_max_abs_err = blk_err;
                        ++ares.idx_pool_blocks_checked;
                    }
                }
                ++qi;
            }
            ares.qsa_layers_checked = (int) qi;
        }

        if (audit_pre.gdn_f32_ok && !audit_pre.gdn_past_pre.empty()) {
            std::vector<float> past_post((size_t) audit_pre.conv_dim * 3u);
            std::vector<float> col0_post((size_t) s_dim_), col1_post((size_t) s_dim_);
            const size_t col1_off =
                ((size_t) (v_heads_ - 1) * (size_t) s_dim_ + (size_t) (s_dim_ - 1)) * (size_t) s_dim_;
            for (size_t gi = 0; gi < h_gdn_ro_.size() && gi < audit_pre.gdn_past_pre.size(); ++gi) {
                const Q4GdnRoLayer& rl = h_gdn_ro_[gi];
                ck(cudaMemcpy(past_post.data(), rl.past, past_post.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit post gdn past");
                ares.gdn_conv_mismatches += eng.count_gdn_conv_shift_mismatches(
                    audit_pre.gdn_past_pre[gi].data(), past_post.data(), audit_pre.gdn_raw_qkv_pre[gi].data(),
                    audit_pre.conv_dim, n, path.idx);
                ck(cudaMemcpy(col0_post.data(), rl.state, col0_post.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "audit post gdn col0");
                ck(cudaMemcpy(col1_post.data(), rl.state + col1_off, col1_post.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "audit post gdn col1");
                float err0 = 0.0f, err1 = 0.0f;
                uint32_t ulp0 = 0, ulp1 = 0;
                ares.gdn_rec_mismatches += eng.count_gdn_rec_column_mismatches(
                    audit_pre.gdn_col0_pre[gi].data(), col0_post.data(), audit_pre.gdn_qkv_pre[gi].data(),
                    audit_pre.gdn_alpha_pre[gi].data(), audit_pre.gdn_beta_pre[gi].data(),
                    v_heads_, k_heads_, 0, 0, n, path.idx, err0, ulp0);
                ares.gdn_rec_mismatches += eng.count_gdn_rec_column_mismatches(
                    audit_pre.gdn_col1_pre[gi].data(), col1_post.data(), audit_pre.gdn_qkv_pre[gi].data(),
                    audit_pre.gdn_alpha_pre[gi].data(), audit_pre.gdn_beta_pre[gi].data(),
                    v_heads_, k_heads_, v_heads_ - 1, s_dim_ - 1, n, path.idx, err1, ulp1);
                if (err0 > ares.gdn_rec_max_abs_err) ares.gdn_rec_max_abs_err = err0;
                if (err1 > ares.gdn_rec_max_abs_err) ares.gdn_rec_max_abs_err = err1;
                if (ulp0 > ares.gdn_rec_max_ulp) ares.gdn_rec_max_ulp = ulp0;
                if (ulp1 > ares.gdn_rec_max_ulp) ares.gdn_rec_max_ulp = ulp1;
            }
            ares.gdn_layers_checked = (int) std::min(h_gdn_ro_.size(), audit_pre.gdn_past_pre.size());
        }

        if (audit_pre.ple_ok && has_ple_ && runs(ple_layer_) && blocks_[(size_t) ple_layer_].ple_hist) {
            std::vector<float> ple_post(audit_pre.ple_hist_pre.size());
            ck(cudaMemcpy(ple_post.data(), blocks_[(size_t) ple_layer_].ple_hist, ple_post.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "audit post ple hist");
            ares.ple_hist_mismatches += eng.count_ple_hist_shift_mismatches(
                audit_pre.ple_hist_pre.data(), ple_post.data(), audit_pre.ple_ro_in_pre.data(),
                hc_dim_, audit_pre.ple_hlen, n, path.idx);
            const auto& rg = ple_ring_[(size_t) bound_];
            for (int step = 0; step < n; ++step) {
                const int32_t want = win_tok_[(int) path.idx[step]];
                const int32_t got = rg[(size_t) ((pos_ + step) & (kPleRing - 1))];
                if (got != want) ++ares.ple_ring_mismatches;
            }
        }

        moe_turbo::speculation::commit::record_engine_audit(ares, stderr);
        if (commit_cfg.audit_fail_fast && !ares.passed()) {
            throw std::runtime_error("branch-commit-audit failed at pos=" + std::to_string(pos_));
        }
    }
