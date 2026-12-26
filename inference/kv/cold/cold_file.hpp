#pragma once

#include "inference/kv/cold/aligned_buffer.hpp"
#include "inference/kv/cold/page_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace moe_turbo::kv {

// File format version stored in the 4 KiB header page. Opening a file with a
// different version fails with ColdErrorCode::version_mismatch before any
// payload byte is read or written.
inline constexpr std::uint32_t kColdFormatVersion = 1u;
inline constexpr std::uint64_t kColdHeaderBytes = kPageBytes;

// Largest request accepted by ColdFile: largest 4 KiB multiple within DWORD.
inline constexpr std::size_t kColdMaxRequestBytes = static_cast<std::size_t>(0xFFFFF000ull);

enum class ColdErrorCode : std::uint32_t {
    ok = 0,
    busy,               // try_read/try_write rejected: all max_inflight slots are in use
    closed,             // try_read/try_write/flush rejected: file is closing or closed
    cancelled,          // terminal: cancellation intent took effect (or OS reported abort)
    short_read,         // terminal: read transferred fewer bytes than requested (incl. EOF)
    short_write,        // terminal: write transferred fewer bytes than requested
    io_error,           // OS failure; os_error carries GetLastError() on Windows, errno on POSIX
    bad_header,         // open: not a cold file, truncated header, or malformed geometry
    version_mismatch,   // open: unsupported format version or unexpected generation
    checksum_mismatch,  // open: header CRC32C mismatch
    size_mismatch,      // open: file size differs from header size + payload capacity
};

const char* to_string(ColdErrorCode code) noexcept;

struct ColdStatus {
    ColdErrorCode code = ColdErrorCode::ok;
    std::uint32_t os_error = 0;
    std::uint64_t bytes_transferred = 0;
    bool ok() const noexcept { return code == ColdErrorCode::ok; }
    explicit operator bool() const noexcept { return ok(); }
};

// Thrown by ColdFile::create / ColdFile::open. Async I/O failures are reported
// through ColdCompletion::status instead.
class ColdFileError : public std::runtime_error {
public:
    ColdFileError(ColdErrorCode code, std::uint32_t os_error, const std::string& message);
    ColdErrorCode code() const noexcept { return code_; }
    std::uint32_t os_error() const noexcept { return os_error_; }

private:
    ColdErrorCode code_;
    std::uint32_t os_error_;
};

struct ColdFileOptions {
    // Bound on accepted-and-unreaped requests (in flight + completed but not
    // yet reaped). Must be >= 1. Submissions beyond it are rejected with busy.
    std::size_t max_inflight = 16;

    // ColdFile::create only: payload capacity in bytes. Required: > 0 and a
    // multiple of 4096. The file is pre-sized to 4096 + capacity_bytes.
    std::uint64_t capacity_bytes = 0;

    // ColdFile::create only: stored in the header and echoed in completions.
    std::uint64_t generation = 1;

    // ColdFile::open only: when set, a different stored generation fails with
    // version_mismatch.
    std::optional<std::uint64_t> expected_generation;

    // Windows: open with FILE_FLAG_NO_BUFFERING first and fall back to a
    // buffered overlapped handle when the volume refuses it.
    // POSIX fallback: try F_NOCACHE on macOS; alignment is always enforced.
    bool prefer_direct = true;

    // POSIX fallback only: worker threads issuing pread/pwrite. 0 selects
    // min(max_inflight, 64); values are clamped to [1, min(max_inflight, 256)].
    // Windows IOCP uses OS concurrency and ignores this field.
    unsigned worker_threads = 0;

    // Create a new private scratch file only. The OS reclaims it on close.
    bool private_scratch = false;
};

enum class ColdOp : std::uint8_t { read, write };
using ColdRequestId = std::uint64_t;  // nonzero while a request is accepted

// Returned by try_read / try_write. On success id != 0 and the buffer has been
// moved into the request (buffer is empty here). On rejection id == 0 and the
// caller still owns buffer unchanged.
struct ColdSubmission {
    ColdRequestId id = 0;
    ColdStatus status;
    AlignedBuffer buffer;
    explicit operator bool() const noexcept { return id != 0; }
};

// Terminal notification for one accepted request. Exactly one completion is
// delivered per accepted request, including cancelled and failed ones. The
// buffer is always returned here; on failure or cancellation its contents are
// unspecified and must not be used as KV data.
struct ColdCompletion {
    ColdRequestId id = 0;
    ColdOp op = ColdOp::read;
    std::uint64_t offset = 0;         // payload-relative request offset (header excluded)
    std::size_t bytes = 0;            // requested bytes
    ColdStatus status;                // ok / cancelled / short_read / short_write / io_error
    AlignedBuffer buffer;             // ownership returned to the caller
    std::uint64_t generation = 0;     // file generation when accepted
};

// One standalone 4 KiB-aligned cold-tier file with a validated header page and
// a bounded asynchronous I/O engine:
//   Windows 10/11: unbuffered OVERLAPPED ReadFile/WriteFile + IOCP completion
//                  port (buffered overlapped fallback when direct is refused).
//   POSIX (local test fallback): pread/pwrite worker pool over the same API.
// Bytes are transferred verbatim; the file never quantizes or interprets them.
// All public methods except close()/destructor may be called concurrently.
// close() and destruction must not race with member calls on other objects'
// behalf; destructor waits for every pending completion before closing handles.
class ColdFile {
public:
    // Creates or truncates `path`, pre-sizes payload capacity to capacity_bytes
    // and durably writes and flushes the header page.
    // Throws std::invalid_argument for bad options, ColdFileError for OS errors.
    static ColdFile create(const std::filesystem::path& path, const ColdFileOptions& options);

    // Opens an existing file, validates magic, format version, header geometry,
    // CRC32C, optional expected generation and exact file size.
    // Throws ColdFileError with bad_header / version_mismatch /
    // checksum_mismatch / size_mismatch / io_error (or std::invalid_argument).
    static ColdFile open(const std::filesystem::path& path, const ColdFileOptions& options);

    ~ColdFile();
    ColdFile(ColdFile&&) noexcept;
    ColdFile& operator=(ColdFile&&) noexcept;
    ColdFile(const ColdFile&) = delete;
    ColdFile& operator=(const ColdFile&) = delete;

    // Submits a page-aligned read/write into `buffer` at payload offset `offset`.
    // Ordering between concurrent requests is not guaranteed: do not submit
    // overlapping ranges concurrently. Wait for a write's ok completion (and
    // flush() when durability is required) before reading or publishing it.
    // Preconditions:
    //   offset % 4096 == 0, buffer non-empty multiple of 4096,
    //   offset + buffer.size() <= capacity_bytes, size <= kColdMaxRequestBytes.
    // Throws std::invalid_argument for misalignment/size and std::out_of_range
    // when the span exceeds capacity (the moved-in buffer is then released).
    // Capacity/close rejections return id == 0 with status busy or closed and
    // the buffer intact.
    ColdSubmission try_read(std::uint64_t offset, AlignedBuffer buffer);
    ColdSubmission try_write(std::uint64_t offset, AlignedBuffer buffer);

    // Reaps one terminal completion. poll() never blocks. wait() blocks until a
    // completion arrives, or returns false once the file is closing/closed and
    // no completions remain. Reaping releases the request's capacity slot.
    bool poll(ColdCompletion& out);
    bool wait(ColdCompletion& out);

    // Cancellation is intent only. Returns true when the request was still
    // recorded in flight (not yet completed/reaped) and intent was recorded.
    // The caller must still reap its terminal completion; its status can still
    // be ok if the OS completed first. The buffer is never released early.
    bool cancel(ColdRequestId id);
    // Records cancellation intent for every in-flight request; returns the count.
    std::size_t cancel_all();

    // Blocks until writes already reaped are durable on the backing file.
    // Returns closed if the file is closing/closed.
    ColdStatus flush();

    // Stops submissions, cancels in-flight requests, waits for and discards all
    // remaining completions (releasing buffers), then closes handles. Blocks
    // until the OS delivered every completion. Idempotent; not thread-safe to
    // call concurrently with other member calls.
    void close() noexcept;

    // Immutable geometry/identity after create/open.
    std::uint32_t format_version() const noexcept;
    std::uint64_t capacity_bytes() const noexcept;
    std::uint64_t generation() const noexcept;
    std::size_t max_inflight() const noexcept;
    const std::string& backend() const noexcept;  // e.g. win-iocp-direct, posix-pread
    bool unbuffered() const noexcept;             // direct I/O (or POSIX F_NOCACHE) granted

    // Thread-safe counters.
    std::size_t in_flight() const noexcept;   // accepted, terminal not yet published by the engine
    // Number of completions already visible at the instant the demand arrives.
    std::size_t ready_count() const noexcept;
    std::size_t outstanding() const noexcept; // in_flight + completed but unreaped
    bool closed() const noexcept;

private:
    struct Impl;
    explicit ColdFile(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moe_turbo::kv
