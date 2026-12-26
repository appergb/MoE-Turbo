struct EngineCudaHybridStreamingBackend final : strm::IHybridTransferBackend {
    Engine& e;
    bool wddm_kick = true;
    std::atomic<bool> any_up_work{false};
    std::vector<strm::PinnedDmaRun> gu_runs;
    std::vector<strm::PinnedDmaRun> d_runs;
    std::vector<int> rest_idx;
    std::vector<strm::BounceRun> bounce_runs;
    EngineCudaHybridStreamingBackend(Engine& eng, bool kick) noexcept
        : e(eng), wddm_kick(kick) {}
    void on_worker_start() override {
        ck(cudaSetDevice(e.device_), "prefill-streaming set device");
    }
    strm::ChunkTransferMetrics execute_hybrid_transfer(const strm::StreamJob& job) override {
        any_up_work.store(true, std::memory_order_release);
        strm::ChunkTransferMetrics m{};
        const int il = job.layer_idx;
        const Layer& L = e.layers_[(size_t) il];
        const int cnt = (int) job.experts.size();
        const int32_t* const experts = job.experts.data();
        const size_t step = L.gu_step;
        const size_t d_bytes = L.d_bytes;
        const size_t gu2 = L.gu2();
        const size_t down_at = pad((size_t) cnt * step);
        uint8_t* const sb = e.stage_ + job.slot_offset;

        const uint8_t* const* gu_ptrs = e.bulk_pin_.empty() ? nullptr : e.bulk_pin_.gu_layer(il);
        const uint8_t* const* d_ptrs = e.bulk_pin_.empty() ? nullptr : e.bulk_pin_.d_layer(il);
        strm::partition_hybrid_chunk(experts, cnt, step, d_bytes, gu_ptrs, d_ptrs, e.n_expert_,
                                     gu_runs, d_runs, rest_idx);

        bool waited_slot = false;
        auto ensure_slot_wait = [&]() {
            if (waited_slot) return;
            waited_slot = true;
            if (job.wait_slot_free) {
                ck(cudaStreamWaitEvent(cs(e.up_),
                                       (cudaEvent_t) e.ev_agg_ring_free_[job.slot], 0),
                   "prefill-streaming free wait");
            } else if (job.wait_ev_free && e.ev_free_) {
                ck(cudaStreamWaitEvent(cs(e.up_), (cudaEvent_t) e.ev_free_, 0),
                   "prefill-streaming ev_free wait");
            }
        };

        if (!gu_runs.empty()) {
            const Clock::time_point ts0 = Clock::now();
            ensure_slot_wait();
            for (const strm::PinnedDmaRun& r : gu_runs) {
                const size_t bytes = (size_t) r.count * step;
                ck(cudaMemcpyAsync(sb + (size_t) r.j0 * step, r.src, bytes,
                                   cudaMemcpyHostToDevice, cs(e.up_)),
                   "prefill-streaming pin gu");
                m.pinned_htod_bytes += (int64_t) bytes;
                ++m.pinned_htod_count;
                m.pinned_experts += r.count;
            }
            for (const strm::PinnedDmaRun& r : d_runs) {
                const size_t bytes = (size_t) r.count * d_bytes;
                ck(cudaMemcpyAsync(sb + down_at + (size_t) r.j0 * d_bytes, r.src, bytes,
                                   cudaMemcpyHostToDevice, cs(e.up_)),
                   "prefill-streaming pin dn");
                m.pinned_htod_bytes += (int64_t) bytes;
                ++m.pinned_htod_count;
            }
            m.worker_submit_ms += ms_since(ts0);
        }

        if (!rest_idx.empty()) {
            const size_t per_planar = strm::bounce_planar_chunk_cap(e.chunk_bytes_, step, d_bytes);
            if (per_planar == 0 || step < gu2) {
                throw std::logic_error("prefill-streaming: bounce buffer smaller than one expert");
            }
            const size_t gu_pad = step - gu2;
            const auto put = [&](void* dst, const void* src, size_t bytes) {
                if (e.stream_stage_) stage_copy_streaming(dst, src, bytes);
                else std::memcpy(dst, src, bytes);
            };
            for (size_t i0 = 0; i0 < rest_idx.size(); i0 += per_planar) {
                const size_t c = (std::min)(per_planar, rest_idx.size() - i0);
                strm::coalesce_bounce_runs(rest_idx.data() + i0, c, bounce_runs);
                e.stage_turn_ ^= 1;
                uint8_t* const h = e.h_stage_[e.stage_turn_];
                const cudaEvent_t left = (cudaEvent_t) e.ev_stage_[e.stage_turn_];

                const Clock::time_point tw = Clock::now();
                ck(cudaEventSynchronize(left), "prefill-streaming pin wait");
                m.worker_stage_wait_ms += ms_since(tw);

                const Clock::time_point tc = Clock::now();
                const auto copy = [&](int i) {
                    const size_t ui = (size_t) i / 3;
                    const size_t ex = (size_t) experts[rest_idx[i0 + ui]];
                    const uint8_t* in = e.pool_has(il, (int) ex);
                    const bool use_uncached = e.stage_expert_uncached(il, ex);
                    const bool mapped = e.mapped_expert(il, ex);
                    const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t at) {
                        if (in) put(dst, in + at, n);
                        else if (use_uncached) {
                            if (!e.read_file(dst, src, n, /*copy=*/false, /*uncached=*/true)) {
                                put(dst, src, n);
                            }
                        } else if (mapped || !e.read_file(dst, src, n)) {
                            put(dst, src, n);
                        }
                    };
                    if (i % 3 == 0) {
                        get(h + ui * step, L.exp_gate + ex * L.gu_stride, L.gu_bytes, 0);
                    } else if (i % 3 == 1) {
                        uint8_t* const gu_dst = h + ui * step;
                        get(gu_dst + L.gu_bytes, L.exp_up + ex * L.u_stride, L.u_bytes, L.gu_bytes);
                        if (gu_pad > 0) std::memset(gu_dst + gu2, 0, gu_pad);
                    } else {
                        get(h + c * step + ui * d_bytes, L.exp_down + ex * d_bytes, d_bytes, gu2);
                    }
                };
                e.stagers_->run((int) (3 * c), copy);
                m.worker_host_copy_ms += ms_since(tc);

                const Clock::time_point ts1 = Clock::now();
                ensure_slot_wait();
                for (const strm::BounceRun& r : bounce_runs) {
                    const size_t gb = strm::bounce_gu_run_bytes(r.count, step, gu2);
                    const size_t db = r.count * d_bytes;
                    ck(cudaMemcpyAsync(sb + (size_t) r.j0 * step, h + r.k0 * step, gb,
                                       cudaMemcpyHostToDevice, cs(e.up_)),
                       "prefill-streaming bounce gu");
                    ck(cudaMemcpyAsync(sb + down_at + (size_t) r.j0 * d_bytes,
                                       h + c * step + r.k0 * d_bytes, db,
                                       cudaMemcpyHostToDevice, cs(e.up_)),
                       "prefill-streaming bounce dn");
                    m.bounce_htod_bytes += (int64_t) (gb + db);
                    m.bounce_htod_count += 2;
                }
                ck(cudaEventRecord(left, cs(e.up_)), "prefill-streaming pin rec");
                m.worker_submit_ms += ms_since(ts1);
                m.bounce_experts += (int64_t) c;
                ++m.bounce_subchunks;
            }
        }

        const Clock::time_point ts2 = Clock::now();
        ensure_slot_wait();
        ck(cudaMemsetAsync(sb + down_at + (size_t) cnt * d_bytes, 0, kTail, cs(e.up_)),
           "prefill-streaming tail zero");
        ck(cudaEventRecord((cudaEvent_t) e.ev_agg_ring_ready_[job.slot], cs(e.up_)),
           "prefill-streaming ready");
        if (wddm_kick) {
            const cudaError_t q = cudaEventQuery((cudaEvent_t) e.ev_agg_ring_ready_[job.slot]);
            if (q != cudaSuccess && q != cudaErrorNotReady) {
                ck(q, "prefill-streaming ready kick");
            }
            ++m.wddm_kicks;
        }
        m.worker_submit_ms += ms_since(ts2);
        return m;
    }
    bool on_consumer_kick_free(int slot) override {
        if (!wddm_kick) return false;
        const cudaError_t q = cudaEventQuery((cudaEvent_t) e.ev_agg_ring_free_[slot]);
        if (q != cudaSuccess && q != cudaErrorNotReady) {
            ck(q, "prefill-streaming free kick");
        }
        return true;
    }
    void sync_upload_stream() override {
        if (any_up_work.exchange(false, std::memory_order_acq_rel) && e.up_) {
            ck(cudaStreamSynchronize(cs(e.up_)), "prefill-streaming drain");
        }
    }
} hybrid_stream_backend{*this, strm::process_runtime().config().wddm_kick};
