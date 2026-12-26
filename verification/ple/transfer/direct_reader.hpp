// verification/ple/transfer/direct_reader.hpp - direct-read port for calibration.
//
// Windows adapter: one caller thread submits and reaps unbuffered overlapped
// reads through an I/O completion port; no background threads, fixed QD slots,
// 4 KiB-aligned buffers and offsets. POSIX adapter: synchronous pread used only
// by local tests; its backend name and metrics must never be reported as
// Windows Overlapped/IOCP results.
#pragma once

#include "plan.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moe_turbo::ple::transfer {

inline constexpr uint32_t kMinQd = 1;
inline constexpr uint32_t kMaxQd = 512;

struct DirectRunStats {
    uint64_t jobs = 0;                ///< plan jobs
    uint64_t submitted = 0;           ///< jobs accepted by the OS async read call
    uint64_t completed_ok = 0;        ///< jobs completed with all row uses covered
    uint64_t failed = 0;              ///< failed submissions + failed completions
    uint64_t bytes = 0;               ///< actual bytes transferred by successful jobs
    uint64_t pending_submits = 0;     ///< ReadFile returned ERROR_IO_PENDING
    uint64_t immediate_submits = 0;   ///< ReadFile returned TRUE (packet still queued to IOCP)
    uint64_t immediate_failures = 0;  ///< ReadFile failed before queueing an operation
    uint64_t max_inflight = 0;        ///< high-water mark of outstanding jobs (<= qd)
    double submit_us = 0;
    double harvest_us = 0;
    double assemble_us = 0;
    double read_us_sum = 0;
    double wall_s = 0;
    std::vector<float> read_us;       ///< last <= 65,536 read latencies
    size_t latency_pos = 0;
};

class DirectReader {
public:
    DirectReader();
    ~DirectReader();
    DirectReader(const DirectReader&) = delete;
    DirectReader& operator=(const DirectReader&) = delete;

    bool open(const std::string& path, uint32_t qd, std::string& err);
    bool run(const PagePlan& plan, std::vector<uint8_t>& out, DirectRunStats& stats, std::string& err);
    void close() noexcept;

    static const char* backend_name();
    uint32_t sector_alignment() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moe_turbo::ple::transfer
