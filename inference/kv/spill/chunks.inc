    // Publish every participating plane in a single transaction. The previous
    // allocations remain alive until the device shadow has been synchronized.
    void swap_kv_planes(int seq, const std::vector<int>& slots, int chunk, HkChunkHandle* incoming) {
        if (seq < 0 || seq >= n_seq_ || (n_planes() != 4 && n_planes() != 2) || chunk < 0 || chunk >= allocated_chunks(seq))
            throw std::logic_error("Invalid KV chunk exchange");
        std::vector<uint8_t> touched(n_slots_, 0);
        for (int slot : slots) {
            if (slot < 0 || slot >= n_slots_ || touched[slot])
                throw std::logic_error("Invalid KV slot");
            touched[slot] = 1;
        }
        auto swap = [&] {
            size_t i = 0;
            for (int slot : slots) for (int p = 0; p < n_planes(); ++p, ++i) {
                auto& plane = table(seq, slot, p);
                std::swap(plane.h_chunks.at(chunk), incoming[i].host);
                std::swap(plane.d_shadow.at(chunk), incoming[i].dev);
            }
        };
        auto upload = [&] {
            for (int slot : slots) for (int p = 0; p < n_planes(); ++p) {
                auto& plane = table(seq, slot, p);
                ops_.upload_table(plane.d_table + chunk, plane.d_shadow.data() + chunk, 1);
            }
            if (ops_.sync_tables) ops_.sync_tables();
        };
        swap();
        try {
            upload();
        } catch (...) {
            try { if (ops_.sync_tables) ops_.sync_tables(); } catch (...) {}
            swap();
            try { upload(); } catch (...) {}
            throw;
        }
        size_t i = 0;
        for (int slot : slots) for (int p = 0; p < n_planes(); ++p, ++i) {
            if (incoming[i].host) {
                ops_.free_chunk(incoming[i]);
                --live_chunks_;
                live_bytes_ -= plane_chunk_bytes(p);
                incoming[i] = {};
            }
            if (host_chunk(seq, slot, p, chunk)) {
                ++live_chunks_;
                live_bytes_ += plane_chunk_bytes(p);
            }
        }
    }

    void evict_kv_planes(int seq, const std::vector<int>& slots, int chunk) {
        std::vector<HkChunkHandle> empty(slots.size() * n_planes());
        swap_kv_planes(seq, slots, chunk, empty.data());
    }

    template<class Reader>
    void restore_kv_planes(int seq, int slot, int chunk, Reader read) {
        HkChunkHandle incoming[4]{};
        try {
            for (int p = 0; p < n_planes(); ++p) {
                incoming[p] = ops_.alloc_chunk(plane_chunk_bytes(p));
                if (!incoming[p].host || !incoming[p].dev)
                    throw HkMirrorOutOfMemory("Insufficient pinned memory for KV rewind");
            }
            read(incoming[0].host, incoming[1].host, incoming[2].host, incoming[3].host);
            swap_kv_planes(seq, {slot}, chunk, incoming);
        } catch (...) {
            for (const auto& h : incoming)
                if (h.host) ops_.free_chunk(h);
            throw;
        }
    }

    // Atomically restore every participating slot of one chunk, reusing the bounded
    // free pool first and publishing all device pointer tables in one transaction.
    template<class Reader>
    void restore_kv_chunk(int seq, const std::vector<int>& slots, int chunk, Reader&& read) {
        if (!initialized_) throw std::logic_error("HkChunkedMirror::restore_kv_chunk: not initialized");
        if (seq < 0 || seq >= n_seq_ || (n_planes() != 4 && n_planes() != 2) || chunk < 0 ||
            chunk >= allocated_chunks(seq) || slots.empty())
            throw std::logic_error("Invalid KV chunk restore");
        std::vector<uint8_t> touched(n_slots_, 0);
        for (int slot : slots) {
            if (slot < 0 || slot >= n_slots_ || touched[slot])
                throw std::logic_error("Invalid KV slot");
            touched[slot] = 1;
        }
        const int np = n_planes();
        std::vector<HkChunkHandle> incoming(slots.size() * static_cast<size_t>(np));
        std::vector<uint8_t> from_pool(incoming.size(), 0);
        auto release_staged = [&]() noexcept {
            for (size_t idx = incoming.size(); idx > 0; --idx) {
                const size_t i = idx - 1;
                if (!incoming[i].host && !incoming[i].dev) continue;
                const size_t bytes = plane_chunk_bytes(static_cast<int>(i % static_cast<size_t>(np)));
                if (from_pool[i]) {
                    free_pool_[bytes].push_back(incoming[i]);
                } else {
                    ops_.free_chunk(incoming[i]);
                }
                incoming[i] = {};
            }
        };
        try {
            size_t i = 0;
            for (size_t s = 0; s < slots.size(); ++s) {
                for (int p = 0; p < np; ++p, ++i) {
                    const size_t bytes = plane_chunk_bytes(p);
                    auto pit = free_pool_.find(bytes);
                    if (pit != free_pool_.end() && !pit->second.empty()) {
                        incoming[i] = pit->second.back();
                        pit->second.pop_back();
                        from_pool[i] = 1;
                    } else {
                        incoming[i] = ops_.alloc_chunk(bytes);
                    }
                    if (!incoming[i].host || !incoming[i].dev) {
                        if (incoming[i].host || incoming[i].dev) {
                            ops_.free_chunk(incoming[i]);
                            incoming[i] = {};
                        }
                        throw HkMirrorOutOfMemory("Insufficient pinned memory for KV chunk restore");
                    }
                }
            }
            for (size_t s = 0; s < slots.size(); ++s) {
                const size_t base = s * static_cast<size_t>(np);
                read(slots[s],
                     incoming[base + 0].host,
                     incoming[base + 1].host,
                     np == 4 ? incoming[base + 2].host : nullptr,
                     np == 4 ? incoming[base + 3].host : nullptr);
            }
            swap_kv_planes(seq, slots, chunk, incoming.data());
        } catch (...) {
            release_staged();
            throw;
        }
    }

    // Ensure logical chunks [0, need_chunks) exist for `seq` without allocating
    // pinned memory for `managed_slots` on chunks where `is_sealed(chunk)` is true.
    // Atomic on allocation or device-table upload failure.
    template<class SealedPred>
    void ensure_kv_chunks(int seq, const std::vector<int>& managed_slots, int need_chunks, SealedPred&& is_sealed) {
        if (!initialized_) throw std::logic_error("HkChunkedMirror::ensure_kv_chunks: not initialized");
        if (seq < 0 || seq >= n_seq_) throw std::out_of_range("HkChunkedMirror::ensure_kv_chunks: seq out of range");
        if (need_chunks <= 0) return;
        if (need_chunks > max_chunks_)
            throw std::runtime_error("the context is full (" + std::to_string(max_context_) + " tokens)");
        std::vector<uint8_t> managed(n_slots_, 0);
        for (int slot : managed_slots) {
            if (slot < 0 || slot >= n_slots_ || managed[slot])
                throw std::logic_error("Invalid managed KV slot");
            managed[slot] = 1;
        }
        std::vector<uint8_t> sealed(static_cast<size_t>(need_chunks), 0);
        for (int c = 0; c < need_chunks; ++c) sealed[static_cast<size_t>(c)] = is_sealed(c) ? 1 : 0;

        struct Staged {
            int slot;
            int plane;
            int chunk;
            size_t bytes;
            HkChunkHandle handle;
            bool from_pool;
        };
        const int np = n_planes();
        std::vector<Staged> staged;
        auto rollback = [&]() noexcept {
            for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
                if (it->from_pool) {
                    free_pool_[it->bytes].push_back(it->handle);
                } else {
                    ops_.free_chunk(it->handle);
                }
            }
            staged.clear();
        };

        for (int slot = 0; slot < n_slots_; ++slot) {
            for (int plane = 0; plane < np; ++plane) {
                PlaneTable& t = table(seq, slot, plane);
                const size_t bytes = plane_chunk_bytes(plane);
                for (int c = 0; c < need_chunks; ++c) {
                    if (managed[slot] && sealed[static_cast<size_t>(c)]) {
                        if (t.h_chunks[static_cast<size_t>(c)] || t.d_shadow[static_cast<size_t>(c)]) {
                            rollback();
                            throw std::logic_error("Sealed KV chunk is still warm in host mirror");
                        }
                        continue;
                    }
                    if (t.h_chunks[static_cast<size_t>(c)]) continue;
                    HkChunkHandle h{};
                    bool from_pool = false;
                    auto pit = free_pool_.find(bytes);
                    if (pit != free_pool_.end() && !pit->second.empty()) {
                        h = pit->second.back();
                        pit->second.pop_back();
                        from_pool = true;
                    } else {
                        h = ops_.alloc_chunk(bytes);
                    }
                    if (!h.host || !h.dev) {
                        if (h.host || h.dev) ops_.free_chunk(h);
                        rollback();
                        throw HkMirrorOutOfMemory(
                            "not enough pinned host RAM for host-KV mirror chunks (need " +
                            std::to_string(need_chunks) + " chunks for seq " + std::to_string(seq) +
                            "); existing rows are preserved");
                    }
                    staged.push_back({slot, plane, c, bytes, h, from_pool});
                }
            }
        }

        const int upload_count = std::max(seq_chunks_[static_cast<size_t>(seq)], need_chunks);
        if (!staged.empty()) {
            std::vector<uint8_t> table_dirty(static_cast<size_t>(n_slots_) * static_cast<size_t>(np), 0);
            std::vector<PlaneTable*> uploaded;
            uploaded.reserve(table_dirty.size());
            try {
                for (const Staged& st : staged) {
                    PlaneTable& t = table(seq, st.slot, st.plane);
                    t.h_chunks[static_cast<size_t>(st.chunk)] = st.handle.host;
                    t.d_shadow[static_cast<size_t>(st.chunk)] = st.handle.dev;
                    table_dirty[static_cast<size_t>(st.slot) * static_cast<size_t>(np) + static_cast<size_t>(st.plane)] = 1;
                }
                for (int slot = 0; slot < n_slots_; ++slot) {
                    for (int plane = 0; plane < np; ++plane) {
                        if (!table_dirty[static_cast<size_t>(slot) * static_cast<size_t>(np) + static_cast<size_t>(plane)])
                            continue;
                        PlaneTable& t = table(seq, slot, plane);
                        ops_.upload_table(t.d_table, t.d_shadow.data(), static_cast<size_t>(upload_count));
                        uploaded.push_back(&t);
                    }
                }
                if (ops_.sync_tables) ops_.sync_tables();
            } catch (...) {
                for (const Staged& st : staged) {
                    PlaneTable& t = table(seq, st.slot, st.plane);
                    t.h_chunks[static_cast<size_t>(st.chunk)] = nullptr;
                    t.d_shadow[static_cast<size_t>(st.chunk)] = nullptr;
                }
                try {
                    for (PlaneTable* t : uploaded)
                        ops_.upload_table(t->d_table, t->d_shadow.data(), static_cast<size_t>(upload_count));
                    if (!uploaded.empty() && ops_.sync_tables) ops_.sync_tables();
                } catch (...) {}
                rollback();
                throw;
            }
            for (const Staged& st : staged) {
                ++live_chunks_;
                live_bytes_ += st.bytes;
            }
        }
        seq_chunks_[static_cast<size_t>(seq)] = upload_count;
    }
