#include "inference/kv/spill/archive.hpp"
#include "inference/kv/anticipation/archive_bridge.hpp"
#include "inference/kv/cold/crc32c.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace moe_turbo::kv {
namespace {

uint32_t digest(const uint8_t* data, int bytes) {
#if defined(_MSC_VER) && defined(_M_X64)
    static const bool accelerated = [] {
        int cpu[4]{};
        __cpuid(cpu, 1);
        return (cpu[2] & (1 << 20)) != 0;
    }();
    if (accelerated) {
        uint64_t result = 0xffffffffu;
        for (int i = 0; i < bytes; i += 8) {
            uint64_t v;
            std::memcpy(&v, data + i, sizeof(v));
            result = _mm_crc32_u64(result, v);
        }
        return ~static_cast<uint32_t>(result);
    }
#endif
    return crc32c(data, bytes);
}

ColdFile create_empty(const std::filesystem::path& path, int layers, int chunks, uint64_t generation, int stride) {
    if (layers < 1 || layers > 128 || chunks < 1 || chunks > 128 || !generation)
        throw std::invalid_argument("Cold mirror dimensions exceed the model limits");
    if (std::filesystem::exists(path)) throw std::runtime_error("The scratch KV file already exists");
    ColdFileOptions options;
    options.max_inflight = 64;
    options.private_scratch = true;
    options.capacity_bytes = static_cast<uint64_t>(layers) * chunks * stride;
    options.generation = generation;
    return ColdFile::create(path, options);
}

void validate(const Planes& planes, int count) {
    for (int p = 0; p < count; ++p)
        if (!planes[p]) throw std::invalid_argument("Missing KV plane");
}

}  // namespace

Archive::Archive(const std::filesystem::path& path, int layers, int chunks, uint64_t generation, int span,
                 int reuse_mib, Precision precision, const anticipation::AnticipationConfig& cfg)
    : layout_(precision), span_(std::clamp(span, 1, max_span)), layers_(layers), chunks_(chunks),
      file_(create_empty(path, layers, chunks, generation, layout_.chunk_bytes)),
      stored_(static_cast<size_t>(layers) * chunks), checksum_(stored_.size() * blocks),
      cache_(cfg.active()
                 ? 0
                 : (static_cast<size_t>(std::clamp(reuse_mib, 0, 1024)) << 20),
             layout_.block_bytes) {
    free_.reserve(max_ready + depth);
    pending_.reserve(depth);
    inflight_.reserve(depth);
    ready_.reserve(max_ready);
    if (cfg.active()) {
        anticipation_ = std::make_unique<anticipation::ArchiveAnticipationBridge>(
            cfg, file_, layers_, chunks_, blocks, static_cast<size_t>(layout_.block_bytes),
            stored_, checksum_);
    }
}

Archive::~Archive() {
    if (anticipation_) anticipation_->close();
    file_.close();
}

bool Archive::anticipation_active() const noexcept {
    return anticipation_ && anticipation_->active();
}

bool Archive::anticipation_qkv_overlap() const noexcept {
    return anticipation_active() && anticipation_->config().qkv_overlap;
}

int Archive::anticipation_hint_cap() const noexcept {
    return anticipation_active() ? static_cast<int>(anticipation_->config().max_exact_hints) : 32;
}

void Archive::on_vram_epoch_bump() {
    if (anticipation_) anticipation_->on_vram_epoch_bump();
}

void Archive::log_anticipation_stats() const {
    if (anticipation_) anticipation_->log_summary(stderr);
}

ArchiveStats Archive::stats() const {
    ArchiveStats out = stats_;
    if (anticipation_ && anticipation_->active()) {
        anticipation_->overlay_archive_stats(out);
    }
    return out;
}

size_t Archive::index(int layer, int chunk) const {
    if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_)
        throw std::out_of_range("Invalid cold KV block");
    return static_cast<size_t>(layer) * chunks_ + chunk;
}

size_t Archive::key_for(int layer, int block) const {
    if (block < 0) throw std::out_of_range("Negative cold block");
    return index(layer, block / blocks) * blocks + block % blocks;
}

bool Archive::contains(int layer, int chunk) const {
    return stored_[index(layer, chunk)] != 0;
}

ColdCompletion Archive::receive() {
    ColdCompletion done;
    if (!file_.wait(done) || !done.status || done.generation != file_.generation()
        || done.status.bytes_transferred != done.bytes || done.buffer.size() != done.bytes)
        throw std::runtime_error("Cold KV completion failed");
    return done;
}

void Archive::drain() {
    if (anticipation_) anticipation_->drain_for_barrier();
    while (!inflight_.empty()) collect(nullptr);
}

void Archive::discard_hints() {
    drain();
    for (auto& item : ready_) release(item.second);
    ready_.clear();
    order_.clear();
}

void Archive::reset() {
    if (anticipation_) anticipation_->on_reset();
    discard_hints();
    for (auto& buffer : scan_) buffer.reset();
    cache_.reset();
    std::fill(stored_.begin(), stored_.end(), 0);
    changed();
}

void Archive::seal(int layer, int chunk, const Planes& src) {
    const size_t ix = index(layer, chunk);
    if (stored_[ix]) throw std::logic_error("Sealed KV is immutable");
    validate(src, layout_.planes);
    drain();
    AlignedBuffer payload(layout_.chunk_bytes);
    for (int b = 0; b < blocks; ++b) {
        auto* dst = payload.data() + static_cast<size_t>(b) * layout_.block_bytes;
        int offset = 0;
        for (int p = 0; p < layout_.planes; ++p) {
            std::memcpy(dst + offset, src[p] + b * layout_.plane_bytes[p], layout_.plane_bytes[p]);
            offset += layout_.plane_bytes[p];
        }
        checksum_[ix * blocks + b] = digest(dst, layout_.block_bytes);
    }
    const auto submission = file_.try_write(ix * layout_.chunk_bytes, std::move(payload));
    if (!submission) throw std::runtime_error("Could not stage cold KV");
    const auto done = receive();
    if (done.id != submission.id || done.op != ColdOp::write || done.offset != ix * layout_.chunk_bytes)
        throw std::runtime_error("Mismatched cold KV write");
    stored_[ix] = 1;
    changed();
    if (anticipation_) anticipation_->on_sealed(layer, chunk);
    ++stats_.written;
}

void Archive::restore(int layer, int chunk, const Planes& dst) {
    read_chunk(layer, chunk, dst);
    published_warm(layer, chunk);
}

void Archive::read_chunk(int layer, int chunk, const Planes& dst) {
    read_rows(layer, chunk, 0, rows, dst);
}

void Archive::read_prefix(int layer, int chunks, uint8_t* dst, size_t capacity) {
    const auto size = static_cast<size_t>(layout_.chunk_bytes);
    if (!dst || chunks < 1 || chunks > chunks_ || capacity / size < static_cast<size_t>(chunks))
        throw std::invalid_argument("Invalid KV layer window");
    for (int c = 0; c < chunks; ++c)
        if (!contains(layer, c)) throw std::logic_error("Incomplete cold KV prefix");

    // Keep one read in flight while checking and copying the previous chunk.
    // No other caller may submit to this archive until both buffers return.
    discard_hints();
    if (!scan_[0]) scan_[0] = AlignedBuffer(size);
    if (chunks > 1 && !scan_[1]) {
        try {
            scan_[1] = AlignedBuffer(size);
        } catch (const std::bad_alloc&) {
            // The second page is optional. The synchronous path still checks every block.
        }
    }
    const bool overlap = chunks > 1 && scan_[1];
    const auto submit = [&](int c) {
        auto& page = scan_[overlap ? c % 2 : 0];
        auto read = file_.try_read(index(layer, c) * size, std::move(page));
        if (!read) throw std::runtime_error("Could not issue cold KV layer read");
        return read.id;
    };
    auto next = submit(0);
    for (int c = 0; c < chunks; ++c) {
        const size_t ix = index(layer, c);
        auto done = receive();
        if (done.id != next || done.op != ColdOp::read || done.offset != ix * size ||
            done.bytes != size)
            throw std::runtime_error("Unexpected KV layer transfer");
        auto& buffer = scan_[overlap ? c % 2 : 0];
        buffer = std::move(done.buffer);
        const bool more = c + 1 < chunks;
        if (more && overlap) {
            next = submit(c + 1);
            ++stats_.layer_pipelined;
        }
        for (int b = 0; b < blocks; ++b) {
            const auto* block = buffer.data() + static_cast<size_t>(b) * layout_.block_bytes;
            if (digest(block, layout_.block_bytes) != checksum_[ix * blocks + b]) {
                // Reap the only outstanding completion before allowing demand reads again.
                if (more && overlap) (void) receive();
                throw std::runtime_error("Corrupt cold KV layer");
            }
        }
        std::memcpy(dst + static_cast<size_t>(c) * size, buffer.data(), size);
        ++stats_.layer_reads;
        stats_.layer_bytes += size;
        if (more && !overlap) next = submit(c + 1);
    }
}

void Archive::read_rows(int layer, int chunk, int first, int count, const Planes& dst) {
    const size_t ix = index(layer, chunk);
    if (!stored_[ix]) throw std::logic_error("Unpublished cold KV chunk");
    if (first < 0 || count <= 0 || count > rows || first > rows - count)
        throw std::out_of_range("Invalid cold KV snapshot interval");
    validate(dst, layout_.planes);
    discard_hints();
    const int begin = first / 4, end = (first + count + 3) / 4;
    const size_t start = begin * layout_.block_bytes / kPageBytes * kPageBytes;
    const size_t stop = (end * layout_.block_bytes + kPageBytes - 1) / kPageBytes * kPageBytes;
    const size_t position = ix * layout_.chunk_bytes + start;
    const auto submission = file_.try_read(position, AlignedBuffer(stop - start));
    if (!submission) throw std::runtime_error("Could not restore KV");
    const auto done = receive();
    if (done.id != submission.id || done.op != ColdOp::read || done.offset != position ||
        done.bytes != stop - start)
        throw std::runtime_error("Mismatched cold KV restore");
    for (int b = begin; b < end; ++b) {
        const auto* src = done.buffer.data() + (static_cast<size_t>(b) * layout_.block_bytes - start);
        if (digest(src, layout_.block_bytes) != checksum_[ix * blocks + b]) throw std::runtime_error("Corrupt KV chunk");
        const int row = std::max(first, b * 4);
        const int take = std::min(first + count, b * 4 + 4) - row;
        int offset = 0;
        for (int p = 0; p < layout_.planes; ++p) {
            const int stride = layout_.plane_bytes[p] / 4;
            std::memcpy(dst[p] + (row - first) * stride, src + offset + (row % 4) * stride, take * stride);
            offset += layout_.plane_bytes[p];
        }
    }
}

void Archive::published_warm(int layer, int chunk) {
    const size_t ix = index(layer, chunk);
    if (!stored_[ix]) throw std::logic_error("Missing sealed KV chunk");
    cache_.invalidate(ix * blocks, blocks);
    stored_[ix] = 0;
    changed();
    if (anticipation_) anticipation_->on_unsealed(layer, chunk);
    ++stats_.restored;
}

AlignedBuffer Archive::acquire(size_t bytes) {
    auto& pool = bytes == 2 * kPageBytes ? free_ : grouped_.at(bytes / kPageBytes);
    if (pool.empty()) return AlignedBuffer(bytes);
    auto page = std::move(pool.back());
    pool.pop_back();
    if (bytes != 2 * kPageBytes) grouped_bytes_ -= bytes;
    return page;
}

void Archive::recycle(AlignedBuffer page) {
    if (page.size() == 2 * kPageBytes) {
        free_.push_back(std::move(page));
    } else if (grouped_bytes_ + page.size() <= 8u * 1024 * 1024) {
        grouped_bytes_ += page.size();
        grouped_.at(page.size() / kPageBytes).push_back(std::move(page));
    }
}

void Archive::start(size_t key, int destination, int count) {
    const size_t pos = (key * layout_.block_bytes / kPageBytes) * kPageBytes;
    const size_t last = (key + count) * layout_.block_bytes;
    const size_t bytes = (last + kPageBytes - 1) / kPageBytes * kPageBytes - pos;
    auto submission = file_.try_read(pos, acquire(bytes));
    if (!submission) throw std::runtime_error("Could not submit paged KV read");
    inflight_.emplace(submission.id, Read{key, destination, count});
    if (destination < 0) {
        for (int i = 0; i < count; ++i) pending_.emplace(key + i, Pending{submission.id});
        stats_.hints += count;
        ++stats_.hint_reads;
    } else {
        remaining_ += count;
    }
    stats_.bytes_read += bytes;
    stats_.joined += count - 1;
    ++stats_.reads;
}

void Archive::copy_verified(size_t key, const uint8_t* raw, uint8_t* output) const {
    if (digest(raw, layout_.block_bytes) != checksum_[key]) throw std::runtime_error("Corrupt KV block");
    std::memcpy(output, raw, layout_.block_bytes);
}

void Archive::deliver(size_t key, const uint8_t* data, uint8_t* output, DecodeCache* overflow) {
    copy_verified(key, data, output);
    cache_.insert(key, data, overflow);
}

void Archive::release(Hint& hint) {
    if (hint.buffer.use_count() == 1) recycle(std::move(*hint.buffer));
    hint.buffer.reset();
}

void Archive::remember(size_t key, Hint hint) {
    order_.emplace_back(key, hint.serial);
    ready_.emplace(key, std::move(hint));
    while (order_.size() > max_ready) {
        const auto oldest = order_.front();
        order_.pop_front();
        const auto old = ready_.find(oldest.first);
        if (old != ready_.end() && old->second.serial == oldest.second) {
            release(old->second);
            ready_.erase(old);
        }
    }
}

void Archive::collect(uint8_t* output, DecodeCache* overflow) {
    dispatch(receive(), output, overflow);
}

void Archive::dispatch(ColdCompletion done, uint8_t* output, DecodeCache* overflow) {
    const auto request = inflight_.at(done.id);
    if (done.op != ColdOp::read || done.offset != request.key * layout_.block_bytes / kPageBytes * kPageBytes)
        throw std::runtime_error("Mismatched paged KV completion");
    inflight_.erase(done.id);
    std::shared_ptr<AlignedBuffer> held;
    const auto* page = done.buffer.data();
    for (int i = 0; i < request.count; ++i) {
        const auto key = request.key + i;
        const auto offset = key * layout_.block_bytes - done.offset;
        if (offset + layout_.block_bytes > done.bytes) throw std::logic_error("Invalid coalesced KV extent");
        int dst = request.destination;
        if (dst < 0) {
            const auto hint = pending_.at(key);
            if (hint.id != done.id) throw std::logic_error("Stale cold hint");
            pending_.erase(key);
            if (hint.destination < 0) {
                // A single IOCP extent can cover both ready and already requested rows.
                if (!held) held = std::make_shared<AlignedBuffer>(std::move(done.buffer));
                remember(key, {held, offset, ++serial_});
                continue;
            }
            dst = hint.destination;
        } else if (request.count > 1) {
            const auto& item = demands_.at(dst + i);
            if (item.key != key) throw std::logic_error("Wrong cold KV scatter order");
            dst = item.destination;
        }
        if (!output || remaining_ <= 0) throw std::logic_error("Missing cold KV gather target");
        deliver(key, page + offset, output + static_cast<size_t>(dst) * layout_.block_bytes, overflow);
        --remaining_;
    }
    if (!held) recycle(std::move(done.buffer));
}

void Archive::anticipate_exact(int layer, const int32_t* ids, int count) {
    if (!anticipation_ || !anticipation_->active() || count <= 0 || !ids) return;
    (void)anticipation_->submit_exact(layer, ids, static_cast<size_t>(count),
                                      anticipation::HintSource::exact_qkv_overlap);
}

void Archive::drain_anticipation() {
    if (anticipation_) anticipation_->drain_for_barrier();
}

void Archive::gather_anticipated(int layer, const int32_t* ids, int count, uint8_t* output,
                                 Lookahead exact_next, int next_qsa_layer) {
    if (count < 0 || (count && (!ids || !output))) throw std::invalid_argument("Missing miss list");
    if (exact_next.count < 0 || (exact_next.count && !exact_next.ids))
        throw std::invalid_argument("Missing hint list");
    if (!anticipation_ || !anticipation_->active()) {
        gather(layer, ids, count, output, exact_next);
        return;
    }
    anticipation::ExactLookahead ahead{};
    if (exact_next.count > 0 && exact_next.budget > 0) {
        ahead.layer = exact_next.layer;
        ahead.blocks = exact_next.ids;
        ahead.count = static_cast<size_t>(std::min(exact_next.count, exact_next.budget));
        ahead.source = anticipation::HintSource::exact_substep;
    }
    (void)anticipation_->gather(layer, ids, static_cast<size_t>(count), output,
                                ahead, next_qsa_layer);
}

void Archive::gather(int layer, const int32_t* ids, int count, uint8_t* output, Lookahead next,
                     DecodeCache* overflow) {
    if (anticipation_ && anticipation_->active()) {
        gather_anticipated(layer, ids, count, output, next, -1);
        return;
    }
    if (count < 0 || (count && (!ids || !output))) throw std::invalid_argument("Missing miss list");
    if (next.count < 0 || (next.count && !next.ids)) throw std::invalid_argument("Missing hint list");
    // The lease is scoped to a synchronous call. No worker, pending request
    // or completion retains a pointer into mapped prefill memory.
    if (overflow && !overflow->matches(this, revision_, layout_.block_bytes)) overflow = nullptr;
    // Count a ready hit only if IOCP had already delivered the bytes before
    // handling the miss list. An in-flight hint is useful, but still late.
    ColdCompletion done;
    const auto visible = inflight_.empty() ? 0 : file_.ready_count();
    for (size_t i = 0; i < visible && !inflight_.empty() && file_.poll(done); ++i) {
        if (!done.status || done.generation != file_.generation() || !done.bytes ||
            done.status.bytes_transferred != done.bytes || done.buffer.size() != done.bytes)
            throw std::runtime_error("Invalid prefetch completion");
        dispatch(std::move(done), nullptr);
    }
    const auto boundary = serial_;
    demands_.clear();
    // The GPU probe deduplicates misses. Only entries not backed by a host chunk are written.
    for (int i = 0; i < count; ++i) {
        const auto key = key_for(layer, ids[i]);
        if (!stored_[key / blocks]) continue;
        ++stats_.requested;
        auto* dst = output + static_cast<size_t>(i) * layout_.block_bytes;
        if (const auto* cached = cache_.find(key)) {
            copy_verified(key, cached, dst);
            ++stats_.reused;
            continue;
        }
        if (overflow) {
            if (const auto* row = overflow->find(key, true)) {
                copy_verified(key, row, dst);
                overflow->verified_hit();
                ++stats_.reused;
                continue;
            }
        }
        auto already = ready_.find(key);
        if (already != ready_.end()) {
            if (already->second.serial <= boundary) ++stats_.ready;
            auto& hint = already->second;
            deliver(key, hint.buffer->data() + hint.offset, dst, overflow);
            release(hint);
            ready_.erase(already);
            ++stats_.used;
        } else if (auto p = pending_.find(key); p != pending_.end()) {
            auto& r = p->second;
            if (r.destination >= 0) throw std::logic_error("Duplicate GPU KV miss");
            r.destination = i;
            ++remaining_;
            ++stats_.used;
        } else {
            demands_.push_back({key, i});
        }
    }
    // Reorder I/O only. Scatter by the original miss index; no block is skipped.
    if (span_ > 1) {
        std::sort(demands_.begin(), demands_.end(), [](Demand a, Demand b) { return a.key < b.key; });
    }
    for (int i = 0, n = static_cast<int>(demands_.size()); i < n;) {
        const size_t key = demands_[i].key;
        int span = 1;
        while (span < span_ && i + span < n && demands_[i + span].key == key + span) ++span;
        if (inflight_.size() == depth) collect(output, overflow);
        start(key, span == 1 ? demands_[i].destination : i, span);
        i += span;
    }
    // Real misses own the queue first. As soon as there are enough free
    // slots, issue lookahead while the last demands are still outstanding.
    if (next.budget > 0 && next.count > 0) {
        const size_t room = std::min({depth / 2, size_t(next.budget), size_t(next.count)});
        while (remaining_ && inflight_.size() + room > depth) collect(output, overflow);
        const auto before = stats_.hints;
        if (next.layer == layer && count) {
            std::array<int32_t, depth / 2> unique{};
            int n = 0;
            for (int i = 0; i < next.count && n < static_cast<int>(unique.size()); ++i) {
                const auto id = next.ids[i];
                if (std::find(ids, ids + count, id) == ids + count)
                    unique[n++] = id;
            }
            predict(next.layer, unique.data(), n, next.budget, overflow);
        } else {
            predict(next.layer, next.ids, next.count, next.budget, overflow);
        }
        if (remaining_) stats_.overlapped += stats_.hints - before;
    }
    // Never wait for unrelated speculative reads on the demand critical path.
    while (remaining_ > 0) collect(output, overflow);
}

void Archive::predict(int layer, const int32_t* ids, int count, int budget, DecodeCache* overflow) {
    if (anticipation_ && anticipation_->active()) {
        if (count > 0 && ids && budget > 0) {
            (void)anticipation_->submit_exact(layer, ids,
                                              static_cast<size_t>(std::min(count, budget)),
                                              anticipation::HintSource::exact_substep);
        }
        return;
    }
    if (count < 0 || (count && !ids)) throw std::invalid_argument("Missing hint list");
    if (overflow && !overflow->matches(this, revision_, layout_.block_bytes)) overflow = nullptr;
    // A hint joined by demand still occupies an I/O slot, but now belongs to
    // this gather. Only unclaimed hints consume the next wave's quota.
    const auto unclaimed = std::count_if(pending_.begin(), pending_.end(),
                                        [](const auto& p) { return p.second.destination < 0; });
    const int available = std::min({budget, static_cast<int>(depth / 2) - static_cast<int>(unclaimed),
                                    static_cast<int>(depth - inflight_.size())});
    if (available <= 0) return;
    std::array<size_t, depth / 2> keys{};
    int n = 0;
    for (int i = 0; i < count && n < available; ++i) {
        const auto key = key_for(layer, ids[i]);
        if (!stored_[key / blocks] || pending_.count(key) || ready_.count(key) || cache_.find(key, false))
            continue;
        if (overflow && overflow->find(key, false)) continue;
        if (std::find(keys.begin(), keys.begin() + n, key) == keys.begin() + n) keys[n++] = key;
    }
    if (span_ > 1) std::sort(keys.begin(), keys.begin() + n);
    for (int i = 0; i < n;) {
        int span = 1;
        while (span < span_ && i + span < n && keys[i + span] == keys[i] + span) ++span;
        start(keys[i], -1, span);
        i += span;
    }
}

}  // namespace moe_turbo::kv
