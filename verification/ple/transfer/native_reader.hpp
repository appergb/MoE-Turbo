// verification/ple/transfer/native_reader.hpp - adapter around the locked upstream PleReader.
//
// Row cache is always disabled (cache_rows = 0) and keep-alive is explicitly off,
// so every requested row is a miss resolved by the upstream direct reader.
#pragma once

#include "plan.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moe_turbo::ple::transfer {

inline constexpr uint32_t kMinNativeInflight = 1;
inline constexpr uint32_t kMaxNativeInflight = 1024;

struct NativeOptions {
    uint32_t max_inflight = 256;
    bool io_thread = true;
};

struct NativeRunStats {
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t dedup_rows = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    uint64_t keepalive_reads = 0;
    uint64_t late_injected = 0;
    double wait_us = 0;
    double submit_us = 0;
    double read_us_sum = 0;
    std::vector<float> read_us;
    double wall_s = 0;
};

class NativeReader {
public:
    NativeReader();
    ~NativeReader();
    NativeReader(const NativeReader&) = delete;
    NativeReader& operator=(const NativeReader&) = delete;

    bool open(const std::string& path, uint64_t table_offset, uint64_t table_rows, uint32_t row_bytes,
              const NativeOptions& options, std::string& err);
    bool run(const std::vector<uint32_t>& rows, std::vector<uint8_t>& out, NativeRunStats& stats, std::string& err);
    void close() noexcept;

    static const char* backend_name(bool io_thread);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moe_turbo::ple::transfer
