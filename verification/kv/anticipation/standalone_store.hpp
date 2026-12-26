#pragma once

#include "inference/kv/anticipation/archive_bridge.hpp"

namespace moe_turbo::kv::anticipation {

class StandaloneAnticipationStore {
public:
    StandaloneAnticipationStore(const std::filesystem::path& file_path, std::int32_t layers,
                                std::int32_t chunks, std::uint64_t generation, Precision precision,
                                const AnticipationConfig& config)
        : layout_(precision),
          layers_(layers),
          chunks_(chunks),
          file_(create_file(file_path, layers, chunks, generation, layout_.chunk_bytes,
                            config.max_inflight_io)),
          stored_(static_cast<std::size_t>(layers) * static_cast<std::size_t>(chunks), 0u),
          checksum_(stored_.size() * static_cast<std::size_t>(BlockLayout::blocks), 0u),
          bridge_(config, file_, layers, chunks, BlockLayout::blocks,
                  static_cast<std::size_t>(layout_.block_bytes), stored_, checksum_) {}

    ~StandaloneAnticipationStore() {
        bridge_.close();
        file_.close();
    }

    StandaloneAnticipationStore(const StandaloneAnticipationStore&) = delete;
    StandaloneAnticipationStore& operator=(const StandaloneAnticipationStore&) = delete;

    const BlockLayout& layout() const noexcept { return layout_; }
    bool active() const noexcept { return bridge_.active(); }
    bool direct() const noexcept { return file_.unbuffered(); }

    bool contains(std::int32_t layer, std::int32_t chunk) const {
        return stored_.at(flat(layer, chunk)) != 0;
    }

    void seal(std::int32_t layer, std::int32_t chunk, const Planes& src) {
        const std::size_t ix = flat(layer, chunk);
        if (stored_[ix]) throw std::logic_error("StandaloneAnticipationStore: chunk already sealed");
        for (int p = 0; p < layout_.planes; ++p) {
            if (!src[static_cast<std::size_t>(p)]) {
                throw std::invalid_argument("StandaloneAnticipationStore: null plane");
            }
        }
        bridge_.drain_for_barrier();

        AlignedBuffer payload(static_cast<std::size_t>(layout_.chunk_bytes));
        for (int b = 0; b < BlockLayout::blocks; ++b) {
            auto* dst =
                payload.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(layout_.block_bytes);
            int offset = 0;
            for (int p = 0; p < layout_.planes; ++p) {
                const int pb = layout_.plane_bytes[static_cast<std::size_t>(p)];
                std::memcpy(dst + offset,
                            src[static_cast<std::size_t>(p)] + static_cast<std::size_t>(b) * pb,
                            static_cast<std::size_t>(pb));
                offset += pb;
            }
            checksum_[ix * static_cast<std::size_t>(BlockLayout::blocks) +
                      static_cast<std::size_t>(b)] =
                fast_block_crc32c(dst, static_cast<std::size_t>(layout_.block_bytes));
        }

        const std::uint64_t pos =
            static_cast<std::uint64_t>(ix) * static_cast<std::uint64_t>(layout_.chunk_bytes);
        auto sub = file_.try_write(pos, std::move(payload));
        if (!sub) throw std::runtime_error("StandaloneAnticipationStore: write rejected");
        ColdCompletion done;
        if (!file_.wait(done) || !done.status || done.id != sub.id || done.op != ColdOp::write ||
            done.offset != pos || done.status.bytes_transferred != done.bytes) {
            throw std::runtime_error("StandaloneAnticipationStore: write completion failed");
        }
        stored_[ix] = 1;
        bridge_.on_sealed(layer, chunk);
    }

    void unseal(std::int32_t layer, std::int32_t chunk) {
        const std::size_t ix = flat(layer, chunk);
        if (!stored_[ix]) return;
        stored_[ix] = 0;
        bridge_.on_unsealed(layer, chunk);
    }

    void rewind_from_chunk(std::int32_t first_chunk) {
        for (std::int32_t l = 0; l < layers_; ++l) {
            for (std::int32_t c = std::max<std::int32_t>(0, first_chunk); c < chunks_; ++c) {
                stored_[flat(l, c)] = 0;
            }
        }
        bridge_.on_rewind_from_chunk(first_chunk);
    }

    void reset() {
        std::fill(stored_.begin(), stored_.end(), 0u);
        bridge_.on_reset();
    }

    std::size_t submit_exact(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                             HintSource source = HintSource::exact_qkv_overlap) {
        return bridge_.submit_exact(layer, blocks, count, source);
    }

    GatherSummary gather(std::int32_t layer, const std::int32_t* blocks, std::size_t count,
                         std::uint8_t* output, ExactLookahead exact_next = {},
                         std::int32_t next_qsa_layer = -1) {
        return bridge_.gather(layer, blocks, count, output, exact_next, next_qsa_layer);
    }

    void on_vram_epoch_bump() { bridge_.on_vram_epoch_bump(); }

    AnticipationMetrics metrics() const { return bridge_.metrics(); }

    ArchiveStats archive_stats() const {
        ArchiveStats s;
        bridge_.overlay_archive_stats(s);
        return s;
    }

private:
    static ColdFile create_file(const std::filesystem::path& path, std::int32_t layers,
                                std::int32_t chunks, std::uint64_t generation, int stride,
                                std::size_t max_inflight) {
        ColdFileOptions opts;
        opts.max_inflight = std::max<std::size_t>(1, max_inflight);
        opts.private_scratch = true;
        opts.capacity_bytes = static_cast<std::uint64_t>(layers) *
                              static_cast<std::uint64_t>(chunks) *
                              static_cast<std::uint64_t>(stride);
        opts.generation = generation;
        return ColdFile::create(path, opts);
    }

    std::size_t flat(std::int32_t layer, std::int32_t chunk) const {
        if (layer < 0 || layer >= layers_ || chunk < 0 || chunk >= chunks_) {
            throw std::out_of_range("StandaloneAnticipationStore: invalid (layer, chunk)");
        }
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(chunks_) +
               static_cast<std::size_t>(chunk);
    }

    const BlockLayout layout_;
    std::int32_t layers_ = 0;
    std::int32_t chunks_ = 0;
    ColdFile file_;
    std::vector<std::uint8_t> stored_;
    std::vector<std::uint32_t> checksum_;
    ArchiveAnticipationBridge bridge_;
};

}  // namespace moe_turbo::kv::anticipation
