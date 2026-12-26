// verification/ple/transfer/benchmark.hpp - orchestration and reporting for PLE I/O calibration.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace moe_turbo::ple::transfer {

struct BenchmarkConfig {
    std::string file;            ///< real weight file, opened read-only only

    // Table geometry supplied by the caller (no GGUF parsing).
    uint64_t table_offset = 0;   ///< byte offset of PLE row 0
    uint64_t table_rows = 0;     ///< rows in the PLE table; 0 = derive from file size
    uint32_t row_bytes = 72;     ///< bytes per row, 1..4096

    // Deterministic workload.
    uint64_t rows = 131072;      ///< requested rows in one workload
    uint64_t seed = 1;
    bool sort_rows = true;

    // Arms.
    bool run_native = true;
    bool run_direct = true;
    uint32_t native_inflight = 256;
    bool native_io_thread = true;
    std::vector<uint32_t> qd_list{256};

    // Measurement/output.
    uint32_t repeats = 1;
    uint32_t warmup = 0;
    bool json = false;
};

/// Runs the calibration against a readable regular file. Emits text or JSON Lines
/// to `out`; returns false with a diagnostic in `err` on any I/O, statistics, or
/// output-byte verification failure. Never writes to the input file or any file.
bool run_calibration(const BenchmarkConfig& config, std::ostream& out, std::string& err);

}  // namespace moe_turbo::ple::transfer
