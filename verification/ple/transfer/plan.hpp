// verification/ple/transfer/plan.hpp - deterministic PLE row plan and pure helpers.
//
// The calibration workload is a deterministic list of row indices, optionally
// sorted ascending, then grouped into 4 KiB-aligned reads exactly as the locked
// upstream PleReader does inside one `issue` call:
//   - rows sharing an aligned start page become one job;
//   - a job reads one or two 4 KiB pages (a row can straddle a page boundary);
//   - job order is sorted by aligned offset.
// Nothing here touches files, threads, or the OS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe_turbo::ple::transfer {

inline constexpr uint32_t kPageBytes = 4096;
inline constexpr uint32_t kMaxRowBytes = kPageBytes;
inline constexpr size_t kLatencyRing = 65536;

struct WorkloadSpec {
    uint64_t table_rows = 0;  ///< PLE table row count (row indices are [0, table_rows))
    uint64_t rows = 0;        ///< requested rows in the workload
    uint64_t seed = 1;
    bool sort_rows = true;    ///< sort row indices ascending after generation
};

/// Deterministic SplitMix64 row requests in [0, table_rows). Duplicates are preserved.
std::vector<uint32_t> generate_rows(const WorkloadSpec& spec);

/// One requested row placed into the page buffer read for its job.
struct RowUse {
    uint32_t input_index = 0;  ///< position in the original row request list / output row
    uint32_t row = 0;          ///< table row index
    uint32_t in_page = 0;      ///< byte offset of the row inside its read buffer
};

/// One 4 KiB-aligned read job. `length` is 4096 (one page) or 8192 (cross-page).
struct ReadJob {
    uint64_t offset = 0;    ///< aligned file offset
    uint32_t length = 0;    ///< bytes requested by the aligned read
    uint32_t first_use = 0; ///< index into PagePlan::uses
    uint32_t use_count = 0;
};

struct PagePlan {
    uint64_t table_offset = 0;
    uint32_t row_bytes = 0;
    uint64_t requests = 0;          ///< number of input rows
    std::vector<ReadJob> jobs;      ///< sorted by offset, unique aligned start pages
    std::vector<RowUse> uses;       ///< grouped per job, input order inside a job
    uint64_t total_bytes = 0;       ///< sum of aligned job lengths (requested bytes)
    uint64_t cross_page_jobs = 0;   ///< jobs whose length is 8192
    uint64_t dedup_rows = 0;        ///< requests - jobs (rows sharing an aligned start page)
};

/// Build the grouped plan. Rows are expected to address valid table rows; this
/// function validates row_bytes, overflow on the offset arithmetic, and sizes.
bool build_plan(const std::vector<uint32_t>& rows, uint64_t table_offset, uint32_t row_bytes, PagePlan& out,
                std::string& err);

/// Validate all invariants of a plan produced by build_plan: sorted unique job
/// offsets, alignment, 1..2 page lengths, use bounds, coverage of every input row
/// exactly once, and matching counters.
bool validate_plan(const PagePlan& plan, std::string& err);

/// Validate the request-level invariants a direct adapter needs: aligned job offsets,
/// 1..2 page lengths, use ranges covering rows, and that every assembled row fits in
/// an output buffer of `out_size` bytes. Job order is intentionally not constrained.
bool validate_direct_request(const PagePlan& plan, size_t out_size, std::string& err);

/// Bytes a job must deliver to satisfy all of its row uses (0 when it has none).
uint32_t job_required_bytes(const PagePlan& plan, const ReadJob& job);

/// Copy each use's row bytes out of a completed job buffer into the output buffer
/// at input_index * row_bytes. Caller has checked that the delivered bytes cover
/// job_required_bytes() and output is large enough.
void assemble_job(const PagePlan& plan, const ReadJob& job, const uint8_t* page_bytes, uint8_t* out);

/// Bytes a real read of every job transfers up to EOF: sum min(length, file_size - offset).
/// A table ending at a non-page-aligned EOF makes the last job return fewer bytes;
/// that is legal as long as job_required_bytes() still fits.
uint64_t expected_transfer_bytes(const PagePlan& plan, uint64_t file_size);

/// Latency summary in microseconds.
struct LatencySummary {
    double p50_us = 0;
    double p95_us = 0;
    double p99_us = 0;
};

/// Fixed-size latency ring (same bound as upstream ReaderStats::read_us).
void record_latency(std::vector<float>& samples, size_t& next_pos, double us);
LatencySummary summarize_latencies(const std::vector<float>& samples);

/// FNV-1a 64-bit over output bytes, for compact cross-arm diagnostics.
uint64_t fnv1a64(const uint8_t* data, size_t size);

/// Split a 64-bit file offset for OVERLAPPED::Offset / OffsetHigh.
struct OffsetSplit {
    uint32_t low = 0;
    uint32_t high = 0;
};
OffsetSplit split_offset(uint64_t offset);

}  // namespace moe_turbo::ple::transfer
