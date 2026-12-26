// verification/ple/transfer/direct_iocp_windows.cpp - minimal Windows Overlapped + IOCP arm.
//
// One caller thread does everything: it submits unbuffered overlapped ReadFile
// calls directly (no worker/producer threads), keeps at most qd requests in
// flight in fixed slots, and reaps completions from one I/O completion port.
// Buffers/OVERLAPPED live in a fixed slab sized qd * 8 KiB and are never reused
// before their completion is harvested. Errors stop new submissions and every
// already-issued read is reaped before run() returns; close() is idempotent.
#include "direct_reader.hpp"

#if !defined(_WIN32)
#error "direct_iocp_windows.cpp must be compiled only on Windows"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace moe_turbo::ple::transfer {

namespace {

constexpr uint32_t kStatusEndOfFile = 0xC0000011u;
constexpr ULONG kHarvestBatch = 64;

double now_us() {
    using namespace std::chrono;
    return static_cast<double>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()) / 1000.0;
}

std::string hex_u32(uint32_t value) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
    return os.str();
}

uint32_t round_up_sector_alignment(uint32_t logical_sector, uint32_t atomic_sector) noexcept {
    uint32_t need = kPageBytes;
    if (logical_sector > need) need = logical_sector;
    if (atomic_sector > need) need = atomic_sector;
    if (need > (1u << 20)) need = (1u << 20);
    uint32_t p2 = kPageBytes;
    while (p2 < need && p2 < (1u << 20)) p2 <<= 1;
    return p2;
}

bool utf8_to_wide(const std::string& text, std::wstring& out) {
    out.clear();
    if (text.empty() || text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return false;
    const int bytes = static_cast<int>(text.size());
    const int need = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, nullptr, 0);
    if (need <= 0) return false;
    out.resize(static_cast<size_t>(need));
    const int wrote = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, out.data(), need);
    if (wrote != need) {
        out.clear();
        return false;
    }
    return true;
}

// The OVERLAPPED must stay at offset 0 so an lpOverlapped completion address
// is also the Slot address; slots live in a vector sized once during open().
struct Slot {
    OVERLAPPED ov{};
    uint64_t job_index = 0;
    uint32_t length = 0;
    bool in_use = false;
    double issued_us = 0.0;
};

static_assert(std::is_standard_layout<Slot>::value, "Slot must be standard layout");
static_assert(offsetof(Slot, ov) == 0, "OVERLAPPED must be the first Slot member");

}  // namespace

struct DirectReader::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint32_t qd = 0;
    uint32_t sector_align = kPageBytes;
    uint8_t* slab = nullptr;
    size_t slab_bytes = 0;
    std::vector<Slot> slots;
    uint64_t outstanding = 0;

    ~Impl() { close(); }

    void close() noexcept {
        if (file != INVALID_HANDLE_VALUE && port != nullptr && outstanding > 0) {
            (void)::CancelIoEx(file, nullptr);
            // Reap every issued request before releasing its buffer or closing handles.
            while (outstanding > 0) {
                OVERLAPPED_ENTRY entries[64];
                ULONG got = 0;
                if (!::GetQueuedCompletionStatusEx(port, entries, 64, &got, INFINITE, FALSE)) break;
                for (ULONG i = 0; i < got; ++i) {
                    if (entries[i].lpOverlapped != nullptr && outstanding > 0) --outstanding;
                }
                if (got == 0) break;
            }
        }
        if (slab != nullptr) {
            ::VirtualFree(slab, 0, MEM_RELEASE);
            slab = nullptr;
        }
        slab_bytes = 0;
        slots.clear();
        if (port != nullptr) {
            ::CloseHandle(port);
            port = nullptr;
        }
        if (file != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
        }
        qd = 0;
        sector_align = kPageBytes;
        outstanding = 0;
    }

    bool open(const std::string& path, uint32_t qd_in, std::string& err) {
        close();
        err.clear();
        if (qd_in < kMinQd || qd_in > kMaxQd) {
            err = "DirectReader: qd must be 1..512";
            return false;
        }
        std::wstring wpath;
        if (!utf8_to_wide(path, wpath)) {
            err = "DirectReader: invalid UTF-8 file path";
            return false;
        }
        HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD e = ::GetLastError();
            err = "DirectReader: CreateFileW failed for '" + path + "' (error " + std::to_string(e) + ")";
            return false;
        }
        LARGE_INTEGER file_size{};
        if (!::GetFileSizeEx(h, &file_size) || file_size.QuadPart < 0) {
            const DWORD e = ::GetLastError();
            ::CloseHandle(h);
            err = "DirectReader: GetFileSizeEx failed (error " + std::to_string(e) + ")";
            return false;
        }
        uint32_t align = kPageBytes;
        FILE_STORAGE_INFO storage{};
        if (::GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage))) {
            align = round_up_sector_alignment(storage.LogicalBytesPerSector,
                                              storage.PhysicalBytesPerSectorForAtomicity);
        }
        if (align > kPageBytes) {
            ::CloseHandle(h);
            err = "DirectReader: volume sector alignment " + std::to_string(align) +
                  " exceeds the 4 KiB aligned calibration plan";
            return false;
        }
        HANDLE p = ::CreateIoCompletionPort(h, nullptr, 0, 1);
        if (p == nullptr) {
            const DWORD e = ::GetLastError();
            ::CloseHandle(h);
            err = "DirectReader: CreateIoCompletionPort failed (error " + std::to_string(e) + ")";
            return false;
        }
        const size_t bytes = static_cast<size_t>(qd_in) * 2u * kPageBytes;
        void* mem = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (mem == nullptr) {
            const DWORD e = ::GetLastError();
            ::CloseHandle(p);
            ::CloseHandle(h);
            err = "DirectReader: VirtualAlloc(" + std::to_string(bytes) + ") failed (error " + std::to_string(e) + ")";
            return false;
        }
        file = h;
        port = p;
        qd = qd_in;
        sector_align = align;
        slab = static_cast<uint8_t*>(mem);
        slab_bytes = bytes;
        slots.resize(qd_in);
        outstanding = 0;
        return true;
    }

    bool run(const PagePlan& plan, std::vector<uint8_t>& out, DirectRunStats& stats, std::string& err) {
        err.clear();
        stats = DirectRunStats{};
        if (file == INVALID_HANDLE_VALUE || port == nullptr || slab == nullptr || slots.empty()) {
            err = "DirectReader: not open";
            return false;
        }
        if (outstanding != 0) {
            err = "DirectReader: previous run left outstanding requests";
            return false;
        }
        if (!validate_direct_request(plan, out.size(), err)) return false;
        stats.jobs = plan.jobs.size();
        if (plan.jobs.empty()) return true;

        const size_t job_count = plan.jobs.size();
        std::vector<uint32_t> free_slots;
        free_slots.reserve(qd);
        for (uint32_t s = qd; s-- > 0;) free_slots.push_back(s);
        for (Slot& slot : slots) {
            slot.in_use = false;
            slot.job_index = 0;
            slot.length = 0;
            slot.issued_us = 0.0;
        }

        size_t next_job = 0;
        bool fatal = false;
        const double run_start = now_us();

        auto submit_next = [&]() -> bool {
            const uint32_t si = free_slots.back();
            free_slots.pop_back();
            Slot& slot = slots[si];
            const ReadJob& job = plan.jobs[next_job];
            std::memset(&slot.ov, 0, sizeof(slot.ov));
            const OffsetSplit split = split_offset(job.offset);
            slot.ov.Offset = split.low;
            slot.ov.OffsetHigh = split.high;
            slot.ov.hEvent = nullptr;
            slot.job_index = static_cast<uint64_t>(next_job);
            slot.length = job.length;
            slot.in_use = false;
            uint8_t* buffer = slab + static_cast<size_t>(si) * 2u * kPageBytes;

            const double issue_us = now_us();
            const BOOL issued = ::ReadFile(file, buffer, static_cast<DWORD>(job.length), nullptr, &slot.ov);
            const DWORD last_error = issued ? 0u : ::GetLastError();
            const double after_us = now_us();
            stats.submit_us += after_us - issue_us;

            if (!issued && last_error != ERROR_IO_PENDING) {
                ++stats.immediate_failures;
                ++stats.failed;
                if (err.empty()) {
                    err = "DirectReader: ReadFile failed at offset " + std::to_string(job.offset) + " length " +
                          std::to_string(job.length) + " (error " + std::to_string(last_error) + ")";
                }
                free_slots.push_back(si);
                return false;
            }
            slot.in_use = true;
            slot.issued_us = issue_us;
            ++stats.submitted;
            if (issued) {
                ++stats.immediate_submits;  // completed synchronously, packet still queued to the IOCP
            } else {
                ++stats.pending_submits;
            }
            ++outstanding;
            if (outstanding > stats.max_inflight) stats.max_inflight = outstanding;
            return true;
        };

        auto pump = [&]() -> bool {
            while (err.empty() && next_job < job_count && !free_slots.empty()) {
                if (!submit_next()) break;
                ++next_job;
            }
            return err.empty();
        };

        (void)pump();
        while (outstanding > 0) {
            OVERLAPPED_ENTRY entries[kHarvestBatch];
            ULONG got = 0;
            const double h0 = now_us();
            const BOOL waited = ::GetQueuedCompletionStatusEx(port, entries, kHarvestBatch, &got, INFINITE, FALSE);
            const double h1 = now_us();
            stats.harvest_us += h1 - h0;
            if (!waited) {
                const DWORD e = ::GetLastError();
                if (err.empty()) {
                    err = "DirectReader: GetQueuedCompletionStatusEx failed (error " + std::to_string(e) + ")";
                }
                fatal = true;
                break;
            }
            if (got == 0) continue;

            for (ULONG i = 0; i < got; ++i) {
                LPOVERLAPPED ov = entries[i].lpOverlapped;
                if (ov == nullptr) {
                    if (err.empty()) err = "DirectReader: unexpected null completion packet";
                    continue;
                }
                const uintptr_t ov_addr = reinterpret_cast<uintptr_t>(ov);
                const uintptr_t slot_base = reinterpret_cast<uintptr_t>(slots.data());
                const uintptr_t slot_end = slot_base + slots.size() * sizeof(Slot);
                const bool known = ov_addr >= slot_base && ov_addr < slot_end &&
                                   ((ov_addr - slot_base) % sizeof(Slot)) == 0;
                if (!known) {
                    if (err.empty()) err = "DirectReader: completion for unknown slot";
                    fatal = true;
                    break;
                }
                const size_t si = static_cast<size_t>((ov_addr - slot_base) / sizeof(Slot));
                Slot& slot = slots[si];
                if (!slot.in_use) {
                    if (err.empty()) err = "DirectReader: completion for inactive slot";
                    fatal = true;
                    break;
                }
                slot.in_use = false;
                if (outstanding > 0) --outstanding;

                const uint64_t job_index = slot.job_index;
                const uint32_t status = static_cast<uint32_t>(entries[i].Internal);
                const uint32_t transferred = entries[i].dwNumberOfBytesTransferred;
                const double done_us = now_us();
                const double latency = done_us - slot.issued_us;
                const uint8_t* page_bytes = slab + si * 2u * kPageBytes;

                bool completion_valid = false;
                std::string completion_err;
                if (job_index >= job_count) {
                    completion_err = "DirectReader: completion job index out of range";
                } else {
                    const ReadJob& job = plan.jobs[static_cast<size_t>(job_index)];
                    const uint32_t required = job_required_bytes(plan, job);
                    if (status != 0u && status != kStatusEndOfFile) {
                        completion_err = "DirectReader: read failed at offset " + std::to_string(job.offset) +
                                         " (NTSTATUS " + hex_u32(status) + ")";
                    } else if (transferred > job.length) {
                        completion_err = "DirectReader: completion at offset " + std::to_string(job.offset) +
                                         " returned " + std::to_string(transferred) + " bytes, over length " +
                                         std::to_string(job.length);
                    } else if (transferred < required) {
                        completion_err = "DirectReader: short read at offset " + std::to_string(job.offset) +
                                         " need " + std::to_string(required) + " bytes, got " +
                                         std::to_string(transferred) + " (NTSTATUS " + hex_u32(status) + ")";
                    } else {
                        completion_valid = true;
                    }
                }

                if (completion_valid && err.empty()) {
                    const double a0 = now_us();
                    assemble_job(plan, plan.jobs[static_cast<size_t>(job_index)], page_bytes, out.data());
                    stats.assemble_us += now_us() - a0;
                    stats.read_us_sum += latency;
                    record_latency(stats.read_us, stats.latency_pos, latency);
                    stats.bytes += transferred;
                    ++stats.completed_ok;
                } else if (!completion_valid) {
                    ++stats.failed;
                    if (err.empty()) err = std::move(completion_err);
                }
                free_slots.push_back(static_cast<uint32_t>(si));
            }
            if (fatal) break;
            if (err.empty()) (void)pump();
        }

        if (!fatal && err.empty() && (next_job != job_count || outstanding != 0)) {
            err = "DirectReader: internal error: pending jobs remain";
        }
        stats.wall_s = (now_us() - run_start) / 1e6;
        return err.empty();
    }
};

DirectReader::DirectReader() : impl_(new Impl) {}
DirectReader::~DirectReader() = default;

const char* DirectReader::backend_name() { return "win-iocp-direct"; }

uint32_t DirectReader::sector_alignment() const { return impl_->sector_align; }

bool DirectReader::open(const std::string& path, uint32_t qd, std::string& err) { return impl_->open(path, qd, err); }

bool DirectReader::run(const PagePlan& plan, std::vector<uint8_t>& out, DirectRunStats& stats, std::string& err) {
    return impl_->run(plan, out, stats, err);
}

void DirectReader::close() noexcept { impl_->close(); }

}  // namespace moe_turbo::ple::transfer
