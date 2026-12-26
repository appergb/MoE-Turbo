#pragma once

#include "inference/kv/spill/archive.hpp"
#include "inference/kv/spill/export.hpp"
#include "hk_chunked_mirror.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace moe_turbo::kv {

using ConstPlanes = std::array<const uint8_t*, 4>;

struct HostStorage {
    int span = 1;
    int reuse_mib = 0;
    anticipation::AnticipationConfig ahead{};
};

// Pure cross-platform tiered host/cold KV lifecycle controller.
// Operates on HkChunkedMirror + Archive with bounded pinned RAM across
// forward growth, prefix rewind/truncation, ring restoration, row loading,
// and sequence duplication while preserving exact Q8/FP16 bytes.
class TierLifecycle {
public:
    using Mirror = strata::poly::HkChunkedMirror;
    static constexpr int kRingSliceRows = 1024;

    TierLifecycle(Mirror& mirror, int seq, std::vector<int> layers, int mib, int ring, int hints,
                  const std::filesystem::path& file, const HostStorage& storage = {})
        : mirror_(mirror),
          layout_(mirror.n_planes() == 2 ? Precision::fp16 : Precision::q8),
          seq_(seq),
          layers_(std::move(layers)),
          ring_(ring),
          hints_(std::clamp(hints, 0, 32)),
          sealed_chunk_(static_cast<size_t>(mirror.max_chunks()), 0),
          path_(file), storage_(storage) {
        if (seq < 0 || seq >= mirror.n_seq() || mirror.chunk_rows() != Archive::rows ||
            mirror.n_planes() != layout_.planes || layers_.empty() || mib < 1 || ring < 0)
            throw std::invalid_argument("Cold KV requires chunked Q8 or FP16");
        std::vector<uint8_t> seen(static_cast<size_t>(mirror.n_slots()), 0);
        for (int layer : layers_) {
            if (layer < 0 || layer >= mirror.n_slots() || seen[static_cast<size_t>(layer)])
                throw std::invalid_argument("Invalid cold KV layer list");
            seen[static_cast<size_t>(layer)] = 1;
        }
        for (int p = 0; p < layout_.planes; ++p)
            if (mirror.plane_row_bytes(p) * 4 != static_cast<size_t>(layout_.plane_bytes[p]))
                throw std::invalid_argument("Unsupported cold KV plane layout");
        keep_ = std::max(1, static_cast<int>((static_cast<size_t>(mib) << 20) / (layers_.size() * layout_.chunk_bytes)));
    }

    const BlockLayout& layout() const noexcept { return layout_; }
    int seq() const noexcept { return seq_; }
    const std::vector<int>& layers() const noexcept { return layers_; }
    int hints() const noexcept { return hints_; }
    bool anticipation_active() const noexcept {
        return archive_ && archive_->anticipation_active();
    }
    bool overlap_demand() const noexcept {
        return anticipation_active() && storage_.ahead.overlap_demand;
    }
    bool anticipation_qkv_overlap() const noexcept {
        return archive_ && archive_->anticipation_qkv_overlap();
    }
    int anticipation_hint_cap() const noexcept {
        return archive_ ? archive_->anticipation_hint_cap() : 32;
    }
    void on_vram_epoch_bump() {
        if (archive_) archive_->on_vram_epoch_bump();
    }
    void submit_exact_hints(int layer, const int32_t* hints, int max_hints) {
        if (!archive_ || !archive_->anticipation_active() || !hints || max_hints <= 0) return;
        const int count = hints[0];
        if (count > 0 && count <= max_hints) {
            archive_->anticipate_exact(layer, hints + 1, count);
        }
    }
    int keep_chunks() const noexcept { return keep_; }
    int sealed_chunks() const noexcept { return sealed_count_; }
    bool has_sealed() const noexcept { return sealed_count_ > 0; }
    bool is_sealed(int chunk) const noexcept {
        return chunk >= 0 && chunk < static_cast<int>(sealed_chunk_.size()) &&
               sealed_chunk_[static_cast<size_t>(chunk)] != 0;
    }
    size_t peak_live() const noexcept { return std::max(peak_live_, mirror_.live_bytes()); }
    const Archive* archive() const noexcept { return archive_.get(); }
    Archive* prefill_source() noexcept {
        for (int i = 0; i < sealed_count_; ++i) if (!is_sealed(i)) return nullptr;
        return sealed_count_ ? archive_.get() : nullptr;
    }

    void record_peak() noexcept {
        peak_live_ = std::max(peak_live_, mirror_.live_bytes());
    }

    template<class Fence>
    void reset(Fence&& fence) {
        if (sealed_count_ == 0 && mirror_.allocated_chunks(seq_) == 0) return;
        fence();
        if (archive_ && sealed_count_ > 0) {
            discard_hints_barrier();
            mirror_.release_excess(seq_, 0);
            archive_->reset();
            std::fill(sealed_chunk_.begin(), sealed_chunk_.end(), 0);
            sealed_count_ = 0;
        } else {
            mirror_.release_excess(seq_, 0);
        }
    }

    // Rewind/truncate logical sequence length to `first`:
    // - Keeps chunks strictly below `first / rows` sealed on disk (0 reads, 0 pinned RAM).
    // - Releases dead warm/sealed chunks at/above `ceil(first / rows)` first to free RAM.
    // - Restores at most ONE straddling boundary chunk if `first % rows != 0` and it is sealed.
    // When `keep_tail_slack` is true (speculative reject of a small window), avoids thrashing
    // a single warm lookahead chunk across a chunk boundary unless sealed chunks or budget require it.
    template<class Fence>
    void rewind(int64_t first, Fence&& fence, bool keep_tail_slack = false) {
        first = std::max<int64_t>(first, 0);
        if (first == 0) {
            reset(fence);
            return;
        }
        const int target_chunk = static_cast<int>(first / Archive::rows);
        const bool partial = (first % Archive::rows) != 0;
        const int keep_chunks = std::min(mirror_.max_chunks(), target_chunk + (partial ? 1 : 0));
        const int have = mirror_.allocated_chunks(seq_);

        std::vector<int> dead_sealed;
        for (int c = keep_chunks; c < static_cast<int>(sealed_chunk_.size()); ++c) {
            if (sealed_chunk_[static_cast<size_t>(c)]) dead_sealed.push_back(c);
        }
        const bool need_restore = partial && is_sealed(target_chunk);
        const int warm_now = std::max(0, have - sealed_count_);
        const bool need_release = (have > keep_chunks) &&
            (!keep_tail_slack || !dead_sealed.empty() || need_restore || warm_now > keep_ || have > keep_chunks + 1);
        if (dead_sealed.empty() && !need_restore && !need_release) return;

        fence();
        if (!dead_sealed.empty()) {
            // Drain/clear prefetched hints before mutating mirror or archive state.
            discard_hints_barrier(dead_sealed.front());
        }
        if (need_release) {
            mirror_.release_excess(seq_, keep_chunks);
        }
        if (!dead_sealed.empty()) {
            if (static_cast<int>(dead_sealed.size()) == sealed_count_) {
                archive_->reset();
                std::fill(sealed_chunk_.begin(), sealed_chunk_.end(), 0);
                sealed_count_ = 0;
            } else {
                for (int c : dead_sealed) {
                    for (int layer : layers_) {
                        if (archive_->contains(layer, c)) archive_->published_warm(layer, c);
                    }
                    sealed_chunk_[static_cast<size_t>(c)] = 0;
                    --sealed_count_;
                }
            }
        }
        if (need_restore) {
            restore_single_chunk(target_chunk);
        }
        record_peak();
    }

    // Ensure unmanaged slots (e.g., MTP draft layer without hk_ent) cover `[0, end)`
    // without allocating pinned RAM for sealed managed chunks.
    void ensure_unmanaged(int64_t end) {
        if (end <= 0) return;
        const int need_chunks = static_cast<int>((end + Archive::rows - 1) / Archive::rows);
        mirror_.ensure_kv_chunks(seq_, layers_, need_chunks, [&](int c) { return is_sealed(c); });
        record_peak();
    }

    template<class Fence>
    void trim(int64_t committed, int64_t end, Fence&& fence) {
        record_peak();
        const int live = mirror_.allocated_chunks(seq_);
        const int required = static_cast<int>((std::max<int64_t>(end, 0) + Archive::rows - 1) / Archive::rows);
        const int complete = static_cast<int>(std::max<int64_t>(0, committed - ring_ - 64) / Archive::rows);
        const int total_after = std::max(live, required);
        int need_evict = total_after - sealed_count_ - keep_;
        const int limit = std::min(live, complete);
        if (need_evict <= 0 || limit <= 0) return;
        bool fenced = false;
        for (int c = 0; c < limit && need_evict > 0; ++c) {
            if (is_sealed(c)) continue;
            if (!mirror_.host_chunk(seq_, layers_.front(), 0, c)) continue;
            if (!fenced) {
                fence();
                fenced = true;
            }
            evict_single_chunk(c);
            --need_evict;
        }
        record_peak();
    }

    // Forward coverage entry point for `on_cover(end)`.
    // Never backfills already-sealed chunks below `committed`.
    template<class Fence>
    void cover(int64_t committed, int64_t end, Fence&& fence) {
        if (end <= 0) return;
        const int need_chunks = static_cast<int>((end + Archive::rows - 1) / Archive::rows);
        if (end < committed) {
            // Do not discard valid rows [end, committed); e.g. zero_draft_gap(from, to <= pos).
            mirror_.ensure_kv_chunks(seq_, layers_, need_chunks, [&](int c) { return is_sealed(c); });
            record_peak();
            return;
        }
        const int write_first = static_cast<int>(std::max<int64_t>(committed, 0) / Archive::rows);
        bool fenced = false;
        for (int c = write_first; c < need_chunks; ++c) {
            if (!is_sealed(c)) continue;
            if (!fenced) {
                fence();
                fenced = true;
            }
            restore_single_chunk(c);
        }
        trim(committed, end, [&](void) {
            if (!fenced) {
                fence();
                fenced = true;
            }
        });
        mirror_.ensure_kv_chunks(seq_, layers_, need_chunks, [&](int c) { return is_sealed(c); });
        record_peak();
    }

    // Stream rows [r_lo, r_hi) of `layer` for GPU ring restoration without unsealing
    // or re-pinning any sealed chunk. Returns false if no chunk in [r_lo, r_hi) is sealed.
    template<class CopySlice>
    bool restore_ring(int layer, int64_t r_lo, int64_t r_hi, int ring, CopySlice&& copy_slice) {
        if (!archive_ || sealed_count_ == 0 || r_hi <= r_lo || ring <= 0) return false;
        const int first_c = static_cast<int>(r_lo / Archive::rows);
        const int last_c = static_cast<int>((r_hi - 1) / Archive::rows);
        bool any_sealed = false;
        for (int c = first_c; c <= last_c; ++c) {
            if (archive_->contains(layer, c)) {
                any_sealed = true;
                break;
            }
        }
        if (!any_sealed) return false;

        const size_t slice_rows = static_cast<size_t>(std::min<int64_t>(kRingSliceRows, r_hi - r_lo));
        std::array<size_t, 4> plane_off{};
        size_t total_bytes = 0;
        for (int p = 0; p < layout_.planes; ++p) {
            plane_off[static_cast<size_t>(p)] = total_bytes;
            total_bytes += slice_rows * row_stride(p);
        }
        std::vector<uint8_t> scratch(total_bytes);

        for (int64_t r = r_lo; r < r_hi;) {
            const int p0 = static_cast<int>(r % ring);
            const int c = static_cast<int>(r / Archive::rows);
            const int off = static_cast<int>(r % Archive::rows);
            const int m = static_cast<int>(std::min<int64_t>(
                {r_hi - r, static_cast<int64_t>(ring - p0), static_cast<int64_t>(Archive::rows - off),
                 static_cast<int64_t>(slice_rows)}));
            Planes src{};
            if (archive_->contains(layer, c)) {
                for (int p = 0; p < layout_.planes; ++p)
                    src[static_cast<size_t>(p)] = scratch.data() + plane_off[static_cast<size_t>(p)];
                archive_->read_rows(layer, c, off, m, src);
            } else {
                for (int p = 0; p < layout_.planes; ++p) {
                    uint8_t* base = mirror_.host_chunk(seq_, layer, p, c);
                    if (!base) throw std::logic_error("Missing warm KV chunk during ring restore");
                    src[static_cast<size_t>(p)] = base + static_cast<size_t>(off) * row_stride(p);
                }
            }
            copy_slice(r, p0, m, src);
            r += m;
        }
        return true;
    }

    size_t save_cold(int layer, int64_t first, int64_t n, uint8_t* dst) {
        if (!archive_ || sealed_count_ == 0 || n <= 0) return 0;
        if (first < 0 || n > mirror_.max_context() || first > mirror_.max_context() - n)
            throw std::out_of_range("Invalid KV snapshot bounds");
        const int first_c = static_cast<int>(first / Archive::rows);
        const int last_c = static_cast<int>((first + n - 1) / Archive::rows);
        bool any_sealed = false;
        for (int c = first_c; c <= last_c; ++c) {
            if (archive_->contains(layer, c)) {
                any_sealed = true;
                break;
            }
        }
        if (!any_sealed) return 0;
        return export_rows(*archive_, layer, first, n, dst, [&](int plane, int chunk) {
            return mirror_.host_chunk(seq_, layer, plane, chunk);
        });
    }

    // Bounded-RAM prefix/snapshot row loader for all managed layers.
    // Preserves sealed chunks strictly below `first / rows`, seals full chunks
    // below the active warm window directly from `src_layers` with zero pinned RAM,
    // and enforces the warm budget across incremental slices even while `pos_ == 0`.
    template<class Fence>
    void load_rows(int64_t first, int64_t n, const std::vector<int>& layer_ids,
                   const std::vector<ConstPlanes>& src_layers, Fence&& fence) {
        if (first < 0 || n < 0 || first > mirror_.max_context() || n > mirror_.max_context() - first)
            throw std::out_of_range("Invalid cold KV load_rows bounds");
        if (layer_ids != layers_ || src_layers.size() != layers_.size())
            throw std::invalid_argument("Mismatched cold KV layer planes");
        if (n == 0) return;
        for (const auto& lp : src_layers) {
            for (int p = 0; p < layout_.planes; ++p)
                if (!lp[static_cast<size_t>(p)]) throw std::invalid_argument("Missing source KV plane");
        }

        fence();
        const int64_t end = first + n;
        const int first_chunk = static_cast<int>(first / Archive::rows);
        const int end_chunk = static_cast<int>((end + Archive::rows - 1) / Archive::rows);
        const int complete = static_cast<int>(std::max<int64_t>(0, end - ring_ - 64) / Archive::rows);
        const int total_after = std::max(mirror_.allocated_chunks(seq_), end_chunk);
        const int seal_goal = std::min(complete, std::max(0, total_after - keep_));

        // Phase 1: Evict already-complete warm chunks strictly before `first_chunk`
        // so pinned memory is freed before allocating new tail chunks.
        const int pre_limit = std::min({mirror_.allocated_chunks(seq_), first_chunk, seal_goal});
        for (int c = 0; c < pre_limit; ++c) {
            if (is_sealed(c)) continue;
            if (!mirror_.host_chunk(seq_, layers_.front(), 0, c)) continue;
            evict_single_chunk(c);
        }

        // Phase 2: Load chunks [first_chunk, end_chunk) one chunk at a time.
        for (int c = first_chunk; c < end_chunk; ++c) {
            const int64_t chunk_start = static_cast<int64_t>(c) * Archive::rows;
            const int64_t row_lo = std::max(first, chunk_start);
            const int64_t row_hi = std::min(end, chunk_start + Archive::rows);
            const int off = static_cast<int>(row_lo - chunk_start);
            const int take = static_cast<int>(row_hi - row_lo);
            const int64_t src_row_off = row_lo - first;
            const bool full_chunk = (off == 0 && take == Archive::rows);

            if (full_chunk && c < seal_goal) {
                // Direct zero-pinned-RAM seal from `src_layers`.
                const bool was_warm = c < mirror_.allocated_chunks(seq_) && !is_sealed(c) &&
                                      mirror_.host_chunk(seq_, layers_.front(), 0, c) != nullptr;
                if (is_sealed(c)) {
                    drop_sealed_single(c);
                }
                ensure_archive();
                size_t written = 0;
                try {
                    for (size_t idx = 0; idx < layers_.size(); ++idx) {
                        Planes view{};
                        for (int p = 0; p < layout_.planes; ++p) {
                            view[static_cast<size_t>(p)] =
                                const_cast<uint8_t*>(src_layers[idx][static_cast<size_t>(p)] +
                                                     static_cast<size_t>(src_row_off) * row_stride(p));
                        }
                        archive_->seal(layers_[idx], c, view);
                        ++written;
                    }
                    if (was_warm) {
                        mirror_.evict_kv_planes(seq_, layers_, c);
                    }
                    sealed_chunk_[static_cast<size_t>(c)] = 1;
                    ++sealed_count_;
                    mirror_.ensure_kv_chunks(seq_, layers_, c + 1, [&](int k) { return is_sealed(k); });
                } catch (...) {
                    if (is_sealed(c)) {
                        sealed_chunk_[static_cast<size_t>(c)] = 0;
                        --sealed_count_;
                    }
                    for (size_t j = 0; j < written; ++j) {
                        try {
                            if (archive_->contains(layers_[j], c)) archive_->published_warm(layers_[j], c);
                        } catch (...) {}
                    }
                    throw;
                }
                continue;
            }

            if (is_sealed(c)) {
                if (full_chunk) {
                    // Overwrite full sealed chunk directly into warm RAM without reading old bytes from disk.
                    discard_hints_barrier(c);
                    mirror_.restore_kv_chunk(seq_, layers_, c,
                        [&](int layer, uint8_t* k, uint8_t* v, uint8_t* sk, uint8_t* sv) {
                            const size_t idx = layer_index(layer);
                            uint8_t* dst[4]{k, v, sk, sv};
                            for (int p = 0; p < layout_.planes; ++p) {
                                std::memcpy(dst[p],
                                            src_layers[idx][static_cast<size_t>(p)] +
                                                static_cast<size_t>(src_row_off) * row_stride(p),
                                            static_cast<size_t>(Archive::rows) * row_stride(p));
                            }
                        });
                    for (int layer : layers_) {
                        if (archive_->contains(layer, c)) archive_->published_warm(layer, c);
                    }
                    sealed_chunk_[static_cast<size_t>(c)] = 0;
                    --sealed_count_;
                    record_peak();
                    continue;
                }
                // Partial write into an existing sealed chunk: restore only this 1 chunk atomically.
                restore_single_chunk(c);
            } else {
                mirror_.ensure_kv_chunks(seq_, layers_, c + 1, [&](int k) { return is_sealed(k); });
            }

            for (size_t idx = 0; idx < layers_.size(); ++idx) {
                for (int p = 0; p < layout_.planes; ++p) {
                    uint8_t* dst = mirror_.host_chunk(seq_, layers_[idx], p, c);
                    if (!dst) throw std::logic_error("Missing warm KV chunk during load_rows");
                    std::memcpy(dst + static_cast<size_t>(off) * row_stride(p),
                                src_layers[idx][static_cast<size_t>(p)] +
                                    static_cast<size_t>(src_row_off) * row_stride(p),
                                static_cast<size_t>(take) * row_stride(p));
                }
            }
            record_peak();
            if (c < seal_goal && row_hi == chunk_start + Archive::rows) {
                evict_single_chunk(c);
            }
        }
        record_peak();
    }

    // Duplicate exact rows [0, rows) from `src` into `*this` with bounded peak RAM
    // and full sequence/archive/reuse/hint isolation:
    // - `src` is never unsealed or mutated.
    // - Sealed chunks stream archive-to-archive via one 1-layer pageable staging buffer (<= 16 MiB).
    // - Only the active warm tail (<= keep_ + active ring chunks) is pinned in `mirror_`.
    // - Strong failure remediation: on any failure, `src` is intact and `*this` is cleanly reset.
    template<class Fence>
    void copy_from(TierLifecycle& src, int64_t rows, Fence&& fence) {
        if (&src == this) return;
        if (rows < 0 || rows > mirror_.max_context())
            throw std::out_of_range("copy_from: row count out of range");
        if (&src.mirror_ != &mirror_ || src.layers_ != layers_ || src.layout_.precision != layout_.precision)
            throw std::logic_error("copy_from: incompatible KV tier geometry");

        fence();
        if (rows == 0) {
            reset([&] {});
            return;
        }
        const int need_chunks = static_cast<int>((rows + Archive::rows - 1) / Archive::rows);
        if (src.mirror_.allocated_chunks(src.seq_) < need_chunks)
            throw std::logic_error("copy_from: source mirror does not cover requested rows");

        // Release destination's old state first so old warm chunks return to pool/OS before allocation.
        reset([&] {});

        const int complete = static_cast<int>(std::max<int64_t>(0, rows - ring_ - 64) / Archive::rows);
        const int target_seal_limit = std::min(complete, std::max(0, need_chunks - keep_));
        std::vector<uint8_t> dst_sealed(static_cast<size_t>(need_chunks), 0);
        bool need_staging = false;
        for (int c = 0; c < need_chunks; ++c) {
            const bool full_chunk = static_cast<int64_t>(c + 1) * Archive::rows <= rows;
            if (full_chunk && (src.is_sealed(c) || c < target_seal_limit)) {
                dst_sealed[static_cast<size_t>(c)] = 1;
                if (src.is_sealed(c)) need_staging = true;
            }
        }

        bool committed = false;
        struct Rollback {
            TierLifecycle& dst;
            bool& committed;
            ~Rollback() noexcept {
                if (committed) return;
                try {
                    if (dst.archive_) dst.archive_->reset();
                } catch (...) {}
                std::fill(dst.sealed_chunk_.begin(), dst.sealed_chunk_.end(), 0);
                dst.sealed_count_ = 0;
                try {
                    dst.mirror_.release_excess(dst.seq_, 0);
                } catch (...) {}
            }
        } guard{*this, committed};

        std::vector<uint8_t> staging;
        Planes stage_planes{};
        if (need_staging) {
            staging.resize(static_cast<size_t>(layout_.chunk_bytes));
            size_t off = 0;
            for (int p = 0; p < layout_.planes; ++p) {
                stage_planes[static_cast<size_t>(p)] = staging.data() + off;
                off += static_cast<size_t>(layout_.plane_bytes[static_cast<size_t>(p)]) * Archive::blocks;
            }
        }

        for (int c = 0; c < need_chunks; ++c) {
            if (!dst_sealed[static_cast<size_t>(c)]) continue;
            ensure_archive();
            if (src.is_sealed(c)) {
                if (!src.archive_) throw std::logic_error("copy_from: missing source archive");
                for (int layer : layers_) {
                    src.archive_->read_chunk(layer, c, stage_planes);
                    archive_->seal(layer, c, stage_planes);
                }
            } else {
                for (int layer : layers_) {
                    Planes warm{};
                    for (int p = 0; p < layout_.planes; ++p) {
                        warm[static_cast<size_t>(p)] = src.mirror_.host_chunk(src.seq_, layer, p, c);
                        if (!warm[static_cast<size_t>(p)])
                            throw std::logic_error("copy_from: missing source warm chunk");
                    }
                    archive_->seal(layer, c, warm);
                }
            }
            sealed_chunk_[static_cast<size_t>(c)] = 1;
            ++sealed_count_;
        }

        mirror_.ensure_kv_chunks(seq_, layers_, need_chunks, [&](int c) { return is_sealed(c); });

        for (int c = 0; c < need_chunks; ++c) {
            if (is_sealed(c)) continue;
            const int64_t chunk_start = static_cast<int64_t>(c) * Archive::rows;
            const int take = static_cast<int>(std::min<int64_t>(rows - chunk_start, Archive::rows));
            if (src.is_sealed(c)) {
                if (!src.archive_) throw std::logic_error("copy_from: missing source archive");
                for (int layer : layers_) {
                    Planes dst_p{};
                    for (int p = 0; p < layout_.planes; ++p) {
                        dst_p[static_cast<size_t>(p)] = mirror_.host_chunk(seq_, layer, p, c);
                        if (!dst_p[static_cast<size_t>(p)])
                            throw std::logic_error("copy_from: missing destination warm chunk");
                    }
                    src.archive_->read_rows(layer, c, 0, take, dst_p);
                }
            } else {
                for (int layer : layers_) {
                    for (int p = 0; p < layout_.planes; ++p) {
                        const uint8_t* sp = src.mirror_.host_chunk(src.seq_, layer, p, c);
                        uint8_t* dp = mirror_.host_chunk(seq_, layer, p, c);
                        if (!sp || !dp) throw std::logic_error("copy_from: missing warm chunk during copy");
                        std::memcpy(dp, sp, static_cast<size_t>(take) * row_stride(p));
                    }
                }
            }
        }

        committed = true;
        record_peak();
    }

    // Core miss gather & lookahead dispatch shared by HostTier::resolve and CPU tests.
    void gather_miss(int layer, int next, int32_t* ids, int n, const int32_t* hints,
                     bool has_exact, uint8_t* output, DecodeCache* overflow = nullptr) {
        if (!archive_) {
            for (int i = 0; i < n; ++i) ids[i] = -1;
            return;
        }
        if (archive_->anticipation_active()) {
            const int cap = archive_->anticipation_hint_cap();
            Lookahead exact{};
            if (has_exact && hints && hints[0] > 0 && hints[0] <= cap) {
                exact = {layer, hints + 1, hints[0], cap};
            }
            archive_->gather_anticipated(layer, ids, n, output, exact, next);
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || !archive_->contains(layer, ids[i] / Archive::blocks)) ids[i] = -1;
            }
            return;
        }
        Lookahead ahead;
        if (has_exact && hints && hints[0] >= 0 && hints[0] <= 32) {
            ahead = {layer, hints + 1, hints[0], hints_};
        } else if (next >= 0 && hints_ && cross_enabled()) {
            ahead = {next, ids, n, std::min(4, hints_)};
            ++cross_calls_;
        }
        archive_->gather(layer, ids, n, output, ahead, overflow);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || !archive_->contains(layer, ids[i] / Archive::blocks)) ids[i] = -1;
        }
    }

private:
    size_t row_stride(int plane) const noexcept {
        return static_cast<size_t>(layout_.plane_bytes[static_cast<size_t>(plane)] / 4);
    }

    size_t layer_index(int layer) const {
        for (size_t i = 0; i < layers_.size(); ++i)
            if (layers_[i] == layer) return i;
        throw std::out_of_range("Unknown cold KV layer");
    }

    bool cross_enabled() const {
        if (cross_calls_ < 16) return true;
        const auto stats = archive_->stats();
        return stats.hints && stats.used * 4 >= stats.hints;
    }

    void ensure_archive() {
        if (archive_) return;
        const auto epoch = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1ull;
        archive_ = std::make_unique<Archive>(path_, mirror_.n_slots(), mirror_.max_chunks(), epoch,
                                             storage_.span, storage_.reuse_mib,
                                             layout_.precision, storage_.ahead);
        std::fprintf(stderr, "moe-turbo: IOCP KV seq=%d warm_chunks=%d chunk_group=%zu direct=%d\n",
                     seq_, keep_, layers_.size() * layout_.chunk_bytes, static_cast<int>(archive_->direct()));
    }

    // Drain any in-flight speculative hints and clear Archive::ready_ before dropping
    // sealed chunks without full-chunk reads. Does not distort ArchiveStats counters.
    void discard_hints_barrier(int chunk_hint = -1) {
        if (!archive_ || sealed_count_ == 0) return;
        if (archive_->anticipation_active()) {
            archive_->drain_anticipation();
            return;
        }
        int probe_chunk = -1;
        if (chunk_hint >= 0 && is_sealed(chunk_hint) && archive_->contains(layers_.front(), chunk_hint)) {
            probe_chunk = chunk_hint;
        } else {
            for (int c = 0; c < static_cast<int>(sealed_chunk_.size()); ++c) {
                if (sealed_chunk_[static_cast<size_t>(c)] && archive_->contains(layers_.front(), c)) {
                    probe_chunk = c;
                    break;
                }
            }
        }
        if (probe_chunk < 0) return;
        std::array<std::array<uint8_t, 1024>, 4> scratch{};
        Planes dst{};
        for (int p = 0; p < layout_.planes; ++p) dst[static_cast<size_t>(p)] = scratch[static_cast<size_t>(p)].data();
        archive_->read_rows(layers_.front(), probe_chunk, 0, 1, dst);
    }

    void drop_sealed_single(int c) {
        if (!is_sealed(c)) return;
        if (sealed_count_ == 1) {
            discard_hints_barrier(c);
            archive_->reset();
            sealed_chunk_[static_cast<size_t>(c)] = 0;
            sealed_count_ = 0;
            return;
        }
        discard_hints_barrier(c);
        for (int layer : layers_) {
            if (archive_->contains(layer, c)) archive_->published_warm(layer, c);
        }
        sealed_chunk_[static_cast<size_t>(c)] = 0;
        --sealed_count_;
    }

    void restore_single_chunk(int c) {
        if (!is_sealed(c) || !archive_) return;
        mirror_.restore_kv_chunk(seq_, layers_, c,
            [&](int layer, uint8_t* k, uint8_t* v, uint8_t* sk, uint8_t* sv) {
                archive_->read_chunk(layer, c, {k, v, sk, sv});
            });
        for (int layer : layers_) {
            if (archive_->contains(layer, c)) archive_->published_warm(layer, c);
        }
        sealed_chunk_[static_cast<size_t>(c)] = 0;
        --sealed_count_;
        record_peak();
    }

    void evict_single_chunk(int c) {
        ensure_archive();
        archive_->evict(layers_, c, [&](int layer) {
            Planes src{};
            for (int p = 0; p < layout_.planes; ++p) src[static_cast<size_t>(p)] = mirror_.host_chunk(seq_, layer, p, c);
            return src;
        }, [&] { mirror_.evict_kv_planes(seq_, layers_, c); });
        sealed_chunk_[static_cast<size_t>(c)] = 1;
        ++sealed_count_;
    }

    Mirror& mirror_;
    const BlockLayout layout_;
    int seq_;
    std::vector<int> layers_;
    int ring_;
    int hints_;
    int keep_ = 0;
    std::vector<uint8_t> sealed_chunk_;
    int sealed_count_ = 0;
    std::filesystem::path path_;
    HostStorage storage_;
    std::unique_ptr<Archive> archive_;
    size_t peak_live_ = 0;
    int cross_calls_ = 0;
};

}  // namespace moe_turbo::kv
