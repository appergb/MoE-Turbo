#include "native_reader.hpp"

#include "strata/ngram/ple_reader.hpp"

#include <chrono>
#include <cstdlib>
#include <limits>
#include <utility>

namespace moe_turbo::ple::transfer {

struct NativeReader::Impl {
    strata::ngram::PleReader reader;
    uint32_t row_bytes = 0;
    bool io_thread = true;
    bool is_open = false;

    ~Impl() { close(); }

    void close() noexcept {
        if (is_open) reader.close();
        is_open = false;
        row_bytes = 0;
    }
};

NativeReader::NativeReader() : impl_(new Impl) {}
NativeReader::~NativeReader() = default;

const char* NativeReader::backend_name(bool io_thread) {
    return io_thread ? "strata-ple-reader-io-thread" : "strata-ple-reader-caller-thread";
}

bool NativeReader::open(const std::string& path, uint64_t table_offset, uint64_t table_rows, uint32_t row_bytes,
                        const NativeOptions& options, std::string& err) {
    err.clear();
    close();
    if (options.max_inflight < kMinNativeInflight || options.max_inflight > kMaxNativeInflight) {
        err = "NativeReader: max_inflight must be 1..1024";
        return false;
    }
    if (row_bytes == 0 || row_bytes > kPageBytes) {
        err = "NativeReader: row_bytes must be 1..4096";
        return false;
    }
    // Match the production launch environment (inherited STRATA_* stripped) so
    // upstream DirectFile uses its locked default of 4 Windows producer threads.
#if defined(_WIN32)
    (void)_putenv_s("STRATA_IO_THREADS", "");
#else
    (void)::unsetenv("STRATA_IO_THREADS");
#endif
    // cache_rows = 0 disables the row cache completely for calibration.
    if (!impl_->reader.open(path, table_offset, table_rows, options.max_inflight, 0, err, options.io_thread,
                            row_bytes)) {
        err = "NativeReader: PleReader::open failed: " + err;
        return false;
    }
    impl_->reader.set_keepalive(0.0, 0.0);
    impl_->reader.set_injected_delay_us(0.0);
    impl_->reader.reset_stats();
    impl_->row_bytes = row_bytes;
    impl_->io_thread = options.io_thread;
    impl_->is_open = true;
    return true;
}

bool NativeReader::run(const std::vector<uint32_t>& rows, std::vector<uint8_t>& out, NativeRunStats& stats,
                       std::string& err) {
    err.clear();
    stats = NativeRunStats{};
    if (!impl_->is_open) {
        err = "NativeReader: not open";
        return false;
    }
    if (rows.size() > std::numeric_limits<uint32_t>::max()) {
        err = "NativeReader: more than 2^32-1 rows in one ticket";
        return false;
    }
    if (out.size() < rows.size() * static_cast<size_t>(impl_->row_bytes)) {
        err = "NativeReader: output buffer is smaller than rows * row_bytes";
        return false;
    }
    impl_->reader.reset_stats();
    const auto start = std::chrono::steady_clock::now();
    const strata::ngram::PleReader::Ticket ticket = impl_->reader.issue(rows.data(), rows.size(), out.data());
    const bool collected = impl_->reader.collect(ticket, err);
    const auto stop = std::chrono::steady_clock::now();
    stats.wall_s = std::chrono::duration<double>(stop - start).count();
    const strata::ngram::ReaderStats snap = impl_->reader.snapshot();
    stats.requests = snap.requests;
    stats.cache_hits = snap.cache_hits;
    stats.dedup_rows = snap.dedup_rows;
    stats.reads = snap.reads;
    stats.bytes = snap.bytes;
    stats.keepalive_reads = snap.keepalive_reads;
    stats.late_injected = snap.late_injected;
    stats.wait_us = snap.wait_us;
    stats.submit_us = snap.submit_us;
    stats.read_us_sum = snap.read_us_sum;
    stats.read_us = snap.read_us;
    if (!collected) {
        if (err.empty()) err = "NativeReader: collect failed";
        return false;
    }
    return true;
}

void NativeReader::close() noexcept { impl_->close(); }

}  // namespace moe_turbo::ple::transfer
