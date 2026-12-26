#pragma once

#include "inference/kv/cold/cold_file.hpp"
#include "inference/kv/anticipation/config.hpp"
#include "inference/kv/spill/reuse.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>

namespace moe_turbo::kv {

namespace anticipation { class ArchiveAnticipationBridge; }

using Planes = std::array<uint8_t*, 4>;

struct ArchiveStats {
    uint64_t written = 0;
    uint64_t restored = 0;
    uint64_t reads = 0;
    uint64_t bytes_read = 0;
    uint64_t joined = 0;
    uint64_t shared = 0;
    uint64_t requested = 0;
    uint64_t hints = 0;
    uint64_t used = 0;
    uint64_t ready = 0;
    uint64_t reused = 0;
    uint64_t hint_reads = 0;
    uint64_t overlapped = 0;
    uint64_t layer_reads = 0;
    uint64_t layer_bytes = 0;
    uint64_t layer_pipelined = 0;
};

struct Lookahead {
    int layer = -1;
    const int32_t* ids = nullptr;
    int count = 0;
    int budget = 0;
};

enum class Precision { q8, fp16 };

// A block contains four Qwen positions. Planes preserve the upstream
// representation byte for byte, including the Q8 per-row scales.
struct BlockLayout {
    static constexpr int rows = 8192;
    static constexpr int blocks = rows / 4;
    Precision precision;
    int planes;
    std::array<int, 4> plane_bytes;
    int block_bytes;
    int chunk_bytes;

    explicit constexpr BlockLayout(Precision kind = Precision::q8)
        : precision(kind),
          planes(kind == Precision::fp16 ? 2 : 4),
          plane_bytes(kind == Precision::fp16 ? std::array<int,4>{4096, 4096, 0, 0}
                                             : std::array<int,4>{2048, 2048, 128, 128}),
          block_bytes(plane_bytes[0] + plane_bytes[1] + plane_bytes[2] + plane_bytes[3]),
          chunk_bytes(block_bytes * blocks) {}
};

class Archive {
public:
    static constexpr int rows = BlockLayout::rows;
    static constexpr int blocks = BlockLayout::blocks;
    const BlockLayout& layout() const noexcept { return layout_; }

    static constexpr int max_span = 32;
    Archive(const std::filesystem::path& file, int layers, int chunks, uint64_t generation,
            int span = 1, int reuse_mib = 0, Precision precision = Precision::q8,
            const anticipation::AnticipationConfig& ahead = {});
    ~Archive();
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;

    void seal(int layer, int chunk, const Planes& src);
    void restore(int layer, int chunk, const Planes& dst);
    void read_chunk(int layer, int chunk, const Planes& dst);
    void read_rows(int layer, int chunk, int first, int count, const Planes& dst);
    void read_prefix(int layer, int chunks, uint8_t* dst, size_t capacity);
    void published_warm(int layer, int chunk);

    // First transfer every layer. Only detach host memory if all writes
    // succeed. A failed pointer-table update must leave the warm copy usable.
    template<class View, class Detach>
    void evict(const std::vector<int>& layers, int chunk, View view, Detach detach) {
        size_t written = 0;
        try {
            for (const int layer : layers) {
                seal(layer, chunk, view(layer));
                ++written;
            }
            detach();
        } catch (...) {
            for (size_t i = 0; i < written; ++i) stored_[index(layers[i],chunk)] = 0;
            throw;
        }
    }
    bool contains(int layer, int chunk) const;
    void reset();
    void gather(int layer, const int32_t* ids, int count, uint8_t* output, Lookahead next = {},
                DecodeCache* overflow = nullptr);
    void gather_anticipated(int layer, const int32_t* ids, int count, uint8_t* output,
                            Lookahead exact_next, int next_qsa_layer);
    void anticipate_exact(int layer, const int32_t* ids, int count);
    void drain_anticipation();
    void predict(int layer, const int32_t* ids, int count, int budget,
                 DecodeCache* overflow = nullptr);
    void on_vram_epoch_bump();
    bool anticipation_active() const noexcept;
    bool anticipation_qkv_overlap() const noexcept;
    int anticipation_hint_cap() const noexcept;
    void log_anticipation_stats() const;
    ArchiveStats stats() const;
    bool direct() const { return file_.unbuffered(); }
    // Changes even when a rewind and reseal produce the same prefix length.
    uint64_t revision() const noexcept { return revision_; }

private:
    static constexpr size_t depth = 64;
    static constexpr size_t max_ready = 128;
    struct Demand {
        size_t key;
        int destination;
    };
    struct Read {
        size_t key;
        int destination;
        int count = 1;
    };
    struct Hint {
        std::shared_ptr<AlignedBuffer> buffer;
        size_t offset;
        uint64_t serial;
    };
    struct Pending {
        ColdRequestId id;
        int destination = -1;
    };

    size_t index(int layer, int chunk) const;
    size_t key_for(int layer, int block) const;
    void drain();
    void collect(uint8_t* output, DecodeCache* overflow = nullptr);
    void dispatch(ColdCompletion done, uint8_t* output, DecodeCache* overflow = nullptr);
    void remember(size_t key, Hint hint);
    void release(Hint& hint);
    void deliver(size_t key, const uint8_t* data, uint8_t* output, DecodeCache* overflow);
    void start(size_t key, int destination, int count = 1);
    AlignedBuffer acquire(size_t bytes);
    void recycle(AlignedBuffer page);
    void copy_verified(size_t key, const uint8_t* data, uint8_t* output) const;
    ColdCompletion receive();
    void discard_hints();

    const BlockLayout layout_;
    int span_;
    int layers_;
    int chunks_;
    ColdFile file_;
    ArchiveStats stats_;
    std::vector<uint8_t> stored_;
    std::vector<uint32_t> checksum_;
    ReuseWindow cache_;
    std::unordered_map<ColdRequestId, Read> inflight_;
    std::unordered_map<size_t, Pending> pending_;
    std::unordered_map<size_t, Hint> ready_;
    std::deque<std::pair<size_t, uint64_t>> order_;
    std::vector<AlignedBuffer> free_;
    std::array<AlignedBuffer, 2> scan_;
    std::vector<Demand> demands_;
    std::array<std::vector<AlignedBuffer>, 2 * max_span + 1> grouped_;
    size_t grouped_bytes_ = 0;
    uint64_t serial_ = 0;
    uint64_t revision_ = 1;
    void changed() noexcept { if (revision_) ++revision_; } // zero disables reuse on wrap
    int remaining_ = 0;
    std::unique_ptr<anticipation::ArchiveAnticipationBridge> anticipation_;
};

}  // namespace moe_turbo::kv
