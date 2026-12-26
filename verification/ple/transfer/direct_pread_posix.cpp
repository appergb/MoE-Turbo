// verification/ple/transfer/direct_pread_posix.cpp - POSIX local-test adapter.
//
// This is NOT the Windows Overlapped/IOCP calibration arm. It exists so the
// grouping/assembly/verification pipeline can be exercised end to end on a
// POSIX host without pretending synchronous pread numbers are Windows results.
#include "direct_reader.hpp"

#if defined(_WIN32)
#error "direct_pread_posix.cpp must not be compiled on Windows"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

#if !defined(O_CLOEXEC)
#define O_CLOEXEC 0
#endif

namespace moe_turbo::ple::transfer {

namespace {

double now_us() {
    using namespace std::chrono;
    return static_cast<double>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()) / 1000.0;
}

}  // namespace

struct DirectReader::Impl {
    int fd = -1;
    uint32_t qd = 0;
    uint32_t sector_align = kPageBytes;

    ~Impl() { close(); }

    void close() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        qd = 0;
        sector_align = kPageBytes;
    }

    bool open(const std::string& path, uint32_t qd_in, std::string& err) {
        close();
        if (qd_in < kMinQd || qd_in > kMaxQd) {
            err = "DirectReader: qd must be 1..512";
            return false;
        }
        const int opened = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (opened < 0) {
            err = "DirectReader(posix test): cannot open '" + path + "' read-only (errno " +
                  std::to_string(errno) + ": " + std::strerror(errno) + ")";
            return false;
        }
#if defined(__APPLE__) && defined(F_NOCACHE)
        // Mirrors upstream DirectFile's macOS attempt to keep reads out of the unified cache.
        (void)::fcntl(opened, F_NOCACHE, 1);
#endif
        fd = opened;
        qd = qd_in;
        sector_align = kPageBytes;
        return true;
    }

    bool run(const PagePlan& plan, std::vector<uint8_t>& out, DirectRunStats& stats, std::string& err) {
        err.clear();
        stats = DirectRunStats{};
        if (fd < 0) {
            err = "DirectReader(posix test): not open";
            return false;
        }
        if (!validate_direct_request(plan, out.size(), err)) return false;
        stats.jobs = plan.jobs.size();
        std::vector<uint8_t> buffer(2 * kPageBytes);
        const double run_start = now_us();

        for (size_t ji = 0; ji < plan.jobs.size(); ++ji) {
            const ReadJob& job = plan.jobs[ji];
            const uint32_t required = job_required_bytes(plan, job);
            ++stats.submitted;
            stats.max_inflight = std::max<uint64_t>(stats.max_inflight, 1);

            const double t0 = now_us();
            size_t got = 0;
            bool io_failed = false;
            int io_errno = 0;
            while (got < static_cast<size_t>(job.length)) {
                const ssize_t n = ::pread(fd, buffer.data() + got, static_cast<size_t>(job.length) - got,
                                          static_cast<off_t>(job.offset + got));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    io_failed = true;
                    io_errno = errno;
                    break;
                }
                if (n == 0) break;  // EOF: a partial final page is allowed if all uses fit.
                got += static_cast<size_t>(n);
            }
            const double t1 = now_us();
            stats.harvest_us += t1 - t0;  // Synchronous test backend: wait includes the pread.
            if (io_failed) {
                ++stats.failed;
                err = "DirectReader(posix test): pread failed at offset " + std::to_string(job.offset) +
                      " length " + std::to_string(job.length) + " (errno " + std::to_string(io_errno) + ": " +
                      std::strerror(io_errno) + ")";
                stats.wall_s = (now_us() - run_start) / 1e6;
                return false;
            }
            if (got < required) {
                ++stats.failed;
                err = "DirectReader(posix test): short read at offset " + std::to_string(job.offset) +
                      " need " + std::to_string(required) + " bytes, got " + std::to_string(got);
                stats.wall_s = (now_us() - run_start) / 1e6;
                return false;
            }

            const double a0 = now_us();
            assemble_job(plan, job, buffer.data(), out.data());
            stats.assemble_us += now_us() - a0;

            const double latency = t1 - t0;
            stats.read_us_sum += latency;
            record_latency(stats.read_us, stats.latency_pos, latency);
            stats.bytes += got;
            ++stats.completed_ok;
        }
        stats.wall_s = (now_us() - run_start) / 1e6;
        return true;
    }
};

DirectReader::DirectReader() : impl_(new Impl) {}
DirectReader::~DirectReader() = default;

const char* DirectReader::backend_name() { return "posix-pread-test"; }

uint32_t DirectReader::sector_alignment() const { return impl_->sector_align; }

bool DirectReader::open(const std::string& path, uint32_t qd, std::string& err) {
    return impl_->open(path, qd, err);
}

bool DirectReader::run(const PagePlan& plan, std::vector<uint8_t>& out, DirectRunStats& stats, std::string& err) {
    return impl_->run(plan, out, stats, err);
}

void DirectReader::close() noexcept { impl_->close(); }

}  // namespace moe_turbo::ple::transfer
