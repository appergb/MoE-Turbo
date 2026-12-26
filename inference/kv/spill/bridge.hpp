#pragma once

#include "inference/kv/spill/dispatch.hpp"
#include "inference/kv/spill/lifecycle.hpp"
#include "inference/kv/spill/mapped_layer.hpp"
#include "inference/kv/spill/prefill.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace moe_turbo::kv {

class HostTier {
    using Mirror = strata::poly::HkChunkedMirror;
public:
    HostTier(Mirror& mirror, int seq, std::vector<int> layers, int mib, int ring, int hints,
             const std::filesystem::path& file)
        : core_(mirror, seq, std::move(layers), mib, ring, hints, file, storage_plan()),
          reader_(prefill_budget(), retained_limit(mirror, core_)),
          decode_cache_(decode_cache_enabled() && reader_.enabled() && !reader_.reuse_last()) {}

    ~HostTier() {
        try { reader_.invalidate(); } catch (...) {}
        if (pre_fork_) (void) cudaEventDestroy(static_cast<cudaEvent_t>(pre_fork_));
        if (pre_hints_) (void) cudaFreeHost(pre_hints_);
        if (staging_) (void) cudaFreeHost(staging_);
        const Archive* archive = core_.archive();
        if (!archive) return;
        const auto s = archive->stats();
        if (reader_.enabled()) {
            const auto& r = reader_.stats();
            std::fprintf(stderr, "moe-turbo: kv_layers requested=%llu issued=%llu ready=%llu joined=%llu "
                         "wasted=%llu fallback=%llu peak=%llu reads=%llu bytes=%llu pipelined=%llu\n",
                         static_cast<unsigned long long>(r.requests), static_cast<unsigned long long>(r.issued),
                         static_cast<unsigned long long>(r.ready), static_cast<unsigned long long>(r.joined),
                         static_cast<unsigned long long>(r.wasted), static_cast<unsigned long long>(r.fallback),
                         static_cast<unsigned long long>(r.peak), static_cast<unsigned long long>(s.layer_reads),
                         static_cast<unsigned long long>(s.layer_bytes),
                         static_cast<unsigned long long>(s.layer_pipelined));
            if (reader_.reuse_last())
                std::fprintf(stderr, "moe-turbo: kv_layer_reuse calls=%llu views=%llu prefix=%llu mapped=%llu\n",
                             static_cast<unsigned long long>(r.small_calls),
                             static_cast<unsigned long long>(r.reused_views),
                             static_cast<unsigned long long>(r.prefix_peak),
                             static_cast<unsigned long long>(r.mapped_peak));
        }
        const auto& layout = core_.layout();
        std::fprintf(stderr, "moe-turbo: kv_cold sealed=%llu restored=%llu reads=%llu demanded=%llu hints=%llu used=%llu ready=%llu joined=%llu io_bytes=%llu reused=%llu hint_reads=%llu overlapped=%llu block_bytes=%d peak_live=%zu staging=%zu shared=%llu\n",
                     static_cast<unsigned long long>(s.written), static_cast<unsigned long long>(s.restored),
                     static_cast<unsigned long long>(s.reads), static_cast<unsigned long long>(s.requested),
                     static_cast<unsigned long long>(s.hints), static_cast<unsigned long long>(s.used),
                     static_cast<unsigned long long>(s.ready), static_cast<unsigned long long>(s.joined),
                     static_cast<unsigned long long>(s.bytes_read), static_cast<unsigned long long>(s.reused),
                     static_cast<unsigned long long>(s.hint_reads), static_cast<unsigned long long>(s.overlapped),
                     layout.block_bytes, core_.peak_live(),
                     static_cast<size_t>(capacity_) * (layout.block_bytes + sizeof(int32_t)) + (capacity_ ? header_bytes_ : 0),
                     static_cast<unsigned long long>(s.shared));
        if (decode_cache_) {
            const auto& d = reader_.decode_stats();
            std::fprintf(stderr, "moe-turbo: kv_decode_cache leases=%llu peak=%llu slots=%llu fence_us=%llu "
                                 "probes=%llu hits=%llu stores=%llu evictions=%llu suppressed=%llu\n",
                         d.leases, d.peak, d.slots, d.fence_us, d.probes, d.hits, d.stores,
                         d.evictions, d.suppressed);
        }
        archive->log_anticipation_stats();
        if (reads_) {
            std::fprintf(stderr, "moe-turbo: kv_claim calls=%llu projected=%llu copied=%llu wait_us=%llu gather_us=%llu "
                                 "early_calls=%llu probe_us=%llu submit_us=%llu\n",
                         reads_, projected_, copied_, wait_us_, gather_us_, early_calls_, probe_us_, submit_us_);
        }
    }

    void reset(void* stream, void* side) {
        reader_.release([&] { fence(stream, side); });
        core_.reset([&] { fence(stream, side); });
    }

    void rewind(int64_t first, void* stream, void* side, bool keep_tail_slack = false) {
        reader_.invalidate();
        core_.rewind(first, [&] { fence(stream, side); }, keep_tail_slack);
    }

    void ensure_unmanaged(int64_t end) {
        core_.ensure_unmanaged(end);
    }

    size_t save_cold(int layer, int64_t first, int64_t n, uint8_t* dst) {
        reader_.invalidate();
        return core_.save_cold(layer, first, n, dst);
    }

    void trim(int64_t committed, int64_t end, void* stream, void* side) {
        reader_.invalidate();
        core_.trim(committed, end, [&] { fence(stream, side); });
    }

    void cover(int64_t committed, int64_t end, void* stream, void* side) {
        reader_.invalidate();
        core_.cover(committed, end, [&] { fence(stream, side); });
    }

    template<class CopySlice>
    bool restore_ring(int layer, int64_t r_lo, int64_t r_hi, int ring, CopySlice&& copy_slice) {
        reader_.invalidate();
        return core_.restore_ring(layer, r_lo, r_hi, ring, std::forward<CopySlice>(copy_slice));
    }

    void load_rows(int64_t first, int64_t n, const std::vector<int>& layer_ids,
                   const std::vector<ConstPlanes>& src_layers, void* stream, void* side) {
        reader_.invalidate();
        core_.load_rows(first, n, layer_ids, src_layers, [&] { fence(stream, side); });
    }

    void copy_from(HostTier& src, int64_t rows, void* stream, void* side) {
        src.reader_.invalidate();
        reader_.invalidate();
        core_.copy_from(src.core_, rows, [&] { fence(stream, side); });
    }

    bool anticipation_active() const noexcept { return core_.anticipation_active(); }
    int anticipation_hint_cap() const noexcept { return core_.anticipation_hint_cap(); }
    void on_vram_epoch_bump() { core_.on_vram_epoch_bump(); }

    bool overlap_demand() const noexcept { return core_.overlap_demand(); }

    bool should_pre_anticipate(int batch) const noexcept {
        if (!core_.anticipation_qkv_overlap() || !core_.has_sealed() ||
            core_.anticipation_hint_cap() <= 0) {
            return false;
        }
        if (reader_.enabled() && batch >= 128) {
            const size_t bytes =
                static_cast<size_t>(core_.sealed_chunks()) * core_.layout().chunk_bytes;
            if (bytes <= reader_.budget() &&
                static_cast<int64_t>(core_.sealed_chunks()) * Archive::blocks <=
                    static_cast<int64_t>(batch) * 256) {
                return false;
            }
        }
        return true;
    }

    void* pre_anticipate_event() {
        if (!pre_fork_) {
            cudaEvent_t ev = nullptr;
            check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            pre_fork_ = ev;
        }
        return pre_fork_;
    }

    void pre_anticipate(int layer, const int32_t* d_hints, int max_hints, void* side) {
        if (!d_hints || max_hints <= 0 || !side || !core_.anticipation_active()) return;
        using Clock = std::chrono::steady_clock;
        using Micros = std::chrono::microseconds;
        const auto start = Clock::now();
        const int need = max_hints + 1;
        if (need > pre_hints_cap_) {
            if (pre_hints_) {
                check(cudaFreeHost(pre_hints_));
                pre_hints_ = nullptr;
            }
            pre_hints_cap_ = 0;
            check(cudaHostAlloc(reinterpret_cast<void**>(&pre_hints_),
                                static_cast<size_t>(need) * sizeof(int32_t),
                                cudaHostAllocPortable));
            pre_hints_cap_ = need;
        }
        const auto s = static_cast<cudaStream_t>(side);
        check(cudaMemcpyAsync(pre_hints_, d_hints, static_cast<size_t>(need) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        const auto copied = Clock::now();
        core_.submit_exact_hints(layer, pre_hints_, max_hints);
        ++early_calls_;
        probe_us_ += std::chrono::duration_cast<Micros>(copied - start).count();
        submit_us_ += std::chrono::duration_cast<Micros>(Clock::now() - copied).count();
    }

    moe::kv::MissResolver resolver(int slot, int next, int rows, bool recording,
                                   int batch, int following, void* stream, void* side) {
        if (!core_.has_sealed()) return {};
        if (recording) throw std::logic_error("Disk KV requires an uncaptured CUDA stream");
        if (reader_.enabled() && batch >= 128) {
            if (auto* store = core_.prefill_source()) {
                moe::kv::MissResolver direct;
                direct.prefix = reader_.read(*store, slot, following, core_.sealed_chunks(),
                                             batch, [&] { fence(stream, side); });
                if (direct.prefix.packed) return direct;
            }
        }
        if (decode_cache_)
            reader_.begin_decode(core_.archive(), batch, [&] { fence(stream, side); });
        else
            reader_.invalidate();
        const bool wide = core_.anticipation_active();
        if (reader_.reuse_last() && batch > 0 && batch < 128 && !wide) {
            moe::kv::MissResolver direct;
            direct.prefix = reader_.small_view(core_.prefill_source(), slot, core_.sealed_chunks(), next);
            if (direct.prefix.packed) return direct;
        }
        const int hint_cap = core_.anticipation_hint_cap();
        const int want_rows = ((wide && hint_cap > 0) || (!wide && core_.hints())) ? rows : 0;
        return {resolve, this, slot, next, want_rows, hint_cap, wide};
    }

    const TierLifecycle& lifecycle() const noexcept { return core_; }

private:
    static HostStorage storage_plan() {
        const char* span = std::getenv("MOE_TURBO_KV_IO_SPAN");
        const char* reuse = std::getenv("MOE_TURBO_KV_REUSE_MIB");
        const char* slots = std::getenv("MOE_TURBO_KV_ANTICIPATE_SLOTS");
        const auto mib = reuse ? std::clamp(std::atoi(reuse), 0, 1024) : 0;
        const auto blocks = slots ? std::clamp(std::atoi(slots), 1, 1 << 20) : 2048;
        return {span ? std::atoi(span) : 1, mib, anticipation::parse_env_config(mib, blocks)};
    }

    static size_t retained_limit(const Mirror& mirror, const TierLifecycle& core) {
        const char* raw = std::getenv("MOE_TURBO_KV_RETAIN_LAYER");
        if (!raw || raw[0] != '1' || raw[1]) return 0;
        const int chunks = std::max(0, mirror.max_chunks() - core.keep_chunks());
        return static_cast<size_t>(chunks) * core.layout().chunk_bytes;
    }

    static bool decode_cache_enabled() {
        const char* value = std::getenv("MOE_TURBO_KV_DECODE_CACHE");
        return value && value[0] == '1' && !value[1];
    }

    static size_t prefill_budget() {
        const char* value = std::getenv("MOE_TURBO_KV_PREFILL_MIB");
        if (!value || !*value) return 0;
        char* end = nullptr;
        const auto mib = std::strtoul(value, &end, 10);
        return !*end && mib <= 4096 ? static_cast<size_t>(mib) << 20 : 0;
    }

    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("Cold KV: ") + cudaGetErrorString(e));
    }
    static void fence(void* stream, void* side) {
        check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        if (side) check(cudaStreamSynchronize(static_cast<cudaStream_t>(side)));
    }

    static size_t header_size(int hint_cap) {
        // Sixteen counters followed by count + block IDs, aligned for mapped transfers.
        return ((16u + static_cast<size_t>(hint_cap) + 1u) * sizeof(int32_t) + 255u) & ~size_t(255);
    }

    void reserve(int count, int hint_cap) {
        const size_t need_hdr = header_size(hint_cap);
        if (capacity_ >= count && header_bytes_ >= need_hdr) return;
        if (staging_) {
            check(cudaFreeHost(staging_));
            staging_ = nullptr;
        }
        capacity_ = 0;
        header_bytes_ = need_hdr;
        const size_t reserved = (static_cast<size_t>(count) + 3) & ~size_t(3);
        const size_t bytes = header_bytes_ + reserved * (sizeof(int32_t) + core_.layout().block_bytes);
        check(cudaHostAlloc(reinterpret_cast<void**>(&staging_), bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), staging_, 0));
        capacity_ = static_cast<int>(reserved);
    }

    static moe::kv::StagedRows resolve(void* self, int layer, int next, const int32_t* misses,
                                       const int32_t* counter, int max_miss, const int32_t* exact, void* stream,
                                       const std::function<void()>* projection) {
        auto& t = *static_cast<HostTier*>(self);
        const auto st = static_cast<cudaStream_t>(stream);
        const int hint_cap = t.core_.anticipation_hint_cap();
        const size_t need_hdr = header_size(hint_cap);
        if ((max_miss > t.capacity_ || need_hdr > t.header_bytes_) && t.staging_)
            check(cudaStreamSynchronize(st));
        t.reserve(max_miss, hint_cap);
        auto* counters = reinterpret_cast<int32_t*>(t.staging_);
        auto* hints = counters + 16;
        auto* ids = reinterpret_cast<int32_t*>(t.staging_ + t.header_bytes_);
        const size_t offset = t.header_bytes_ + static_cast<size_t>(t.capacity_) * sizeof(int32_t);
        if (exact) {
            check(cudaMemcpyAsync(hints, exact, static_cast<size_t>(hint_cap + 1) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, st));
        }
        check(cudaMemcpyAsync(counters, counter, 64, cudaMemcpyDeviceToHost, st));
        check(cudaMemcpyAsync(ids, misses, static_cast<size_t>(max_miss) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        using Clock = std::chrono::steady_clock;
        const bool timing = t.core_.anticipation_active();
        const auto start = timing ? Clock::now() : Clock::time_point{};
        if (projection) {
            // Copy the actual miss list once. QKV follows the copy on the
            // compute stream, so waiting for this event does not wait on QKV.
            auto event = static_cast<cudaEvent_t>(t.pre_anticipate_event());
            check(cudaEventRecord(event, st));
            (*projection)();
            check(cudaEventSynchronize(event));
            ++t.projected_;
        } else {
            check(cudaStreamSynchronize(st));
        }
        const auto after = timing ? Clock::now() : Clock::time_point{};
        const int n = counters[(counters[13] & 1) * 4];
        if (n < 0 || n > max_miss) throw std::runtime_error("Corrupt KV GPU miss list");
        t.core_.gather_miss(layer, next, ids, n, hints, exact != nullptr, t.staging_ + offset,
                            t.reader_.overflow());
        if (timing) {
            ++t.reads_;
            t.copied_ += static_cast<unsigned long long>(n);
            t.wait_us_ += std::chrono::duration_cast<std::chrono::microseconds>(after - start).count();
            t.gather_us_ += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - after).count();
        }
        return {t.device_ + offset, reinterpret_cast<const int32_t*>(t.device_ + t.header_bytes_)};
    }

    TierLifecycle core_;
    LayerReader<MappedLayer> reader_;
    const bool decode_cache_;
    int capacity_ = 0;
    size_t header_bytes_ = 256;
    uint8_t *staging_ = nullptr, *device_ = nullptr;
    int32_t* pre_hints_ = nullptr;
    int pre_hints_cap_ = 0;
    void* pre_fork_ = nullptr;
    unsigned long long reads_ = 0, projected_ = 0, copied_ = 0, wait_us_ = 0, gather_us_ = 0;
    unsigned long long early_calls_ = 0, probe_us_ = 0, submit_us_ = 0;
};

}  // namespace moe_turbo::kv
