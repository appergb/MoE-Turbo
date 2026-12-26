#include "inference/kv/cold/cold_file.hpp"

#include "inference/kv/cold/crc32c.hpp"

#if defined(_WIN32)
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
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if !defined(O_CLOEXEC)
#define O_CLOEXEC 0
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moe_turbo::kv {
namespace {

constexpr std::size_t kHeaderSize = static_cast<std::size_t>(kColdHeaderBytes);
constexpr std::uint8_t kMagic[8] = {'M', 'F', 'L', 'K', 'C', 'O', 'L', 'D'};

// Little-endian header field offsets inside the 4 KiB header page.
constexpr std::size_t kOffMagic = 0;
constexpr std::size_t kOffVersion = 8;
constexpr std::size_t kOffHeaderBytes = 12;
constexpr std::size_t kOffPageBytes = 16;
constexpr std::size_t kOffFlags = 20;
constexpr std::size_t kOffDataBytes = 24;
constexpr std::size_t kOffGeneration = 32;
constexpr std::size_t kOffChecksum = 40;

constexpr std::uint64_t kMaxCapacityBytes =
    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - kColdHeaderBytes;

void put_u32(std::uint8_t* p, std::uint32_t value) noexcept {
    p[0] = static_cast<std::uint8_t>(value & 0xFFu);
    p[1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((value >> 16) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((value >> 24) & 0xFFu);
}

std::uint32_t get_u32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

void put_u64(std::uint8_t* p, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i)
        p[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
}

std::uint64_t get_u64(const std::uint8_t* p) noexcept {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i)
        value |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return value;
}

struct HeaderFields {
    std::uint32_t format_version = 0;
    std::uint64_t data_bytes = 0;
    std::uint64_t generation = 0;
};

std::array<std::uint8_t, kHeaderSize> encode_header(const HeaderFields& h) {
    std::array<std::uint8_t, kHeaderSize> bytes{};
    std::memcpy(bytes.data() + kOffMagic, kMagic, sizeof(kMagic));
    put_u32(bytes.data() + kOffVersion, h.format_version);
    put_u32(bytes.data() + kOffHeaderBytes, static_cast<std::uint32_t>(kHeaderSize));
    put_u32(bytes.data() + kOffPageBytes, static_cast<std::uint32_t>(kPageBytes));
    put_u32(bytes.data() + kOffFlags, 0u);
    put_u64(bytes.data() + kOffDataBytes, h.data_bytes);
    put_u64(bytes.data() + kOffGeneration, h.generation);
    put_u32(bytes.data() + kOffChecksum, 0u);
    put_u32(bytes.data() + kOffChecksum, crc32c(bytes.data(), bytes.size()));
    return bytes;
}

struct DecodedHeader {
    HeaderFields fields;
    ColdErrorCode error = ColdErrorCode::ok;
    std::string reason;
};

DecodedHeader decode_header(const std::uint8_t* raw, std::size_t raw_size,
                            std::optional<std::uint64_t> expected_generation,
                            std::uint64_t file_size) {
    DecodedHeader out;
    if (raw_size != kHeaderSize) {
        out.error = ColdErrorCode::bad_header;
        out.reason = "truncated header page";
        return out;
    }
    std::array<std::uint8_t, kHeaderSize> bytes;
    std::memcpy(bytes.data(), raw, kHeaderSize);
    if (std::memcmp(bytes.data() + kOffMagic, kMagic, sizeof(kMagic)) != 0) {
        out.error = ColdErrorCode::bad_header;
        out.reason = "bad magic (not a cold file)";
        return out;
    }
    const std::uint32_t version = get_u32(bytes.data() + kOffVersion);
    if (version != kColdFormatVersion) {
        out.error = ColdErrorCode::version_mismatch;
        out.reason = "unsupported format version " + std::to_string(version);
        return out;
    }
    const std::uint32_t header_bytes = get_u32(bytes.data() + kOffHeaderBytes);
    const std::uint32_t page_bytes = get_u32(bytes.data() + kOffPageBytes);
    const std::uint32_t flags = get_u32(bytes.data() + kOffFlags);
    const std::uint64_t data_bytes = get_u64(bytes.data() + kOffDataBytes);
    const std::uint64_t generation = get_u64(bytes.data() + kOffGeneration);
    if (header_bytes != kHeaderSize || page_bytes != kPageBytes || flags != 0u) {
        out.error = ColdErrorCode::bad_header;
        out.reason = "unsupported header geometry or flags";
        return out;
    }
    if (data_bytes == 0u || !is_page_multiple(data_bytes) || data_bytes > kMaxCapacityBytes) {
        out.error = ColdErrorCode::bad_header;
        out.reason = "invalid payload capacity in header";
        return out;
    }
    const std::uint32_t stored_crc = get_u32(bytes.data() + kOffChecksum);
    put_u32(bytes.data() + kOffChecksum, 0u);
    if (crc32c(bytes.data(), bytes.size()) != stored_crc) {
        out.error = ColdErrorCode::checksum_mismatch;
        out.reason = "header CRC32C mismatch";
        return out;
    }
    if (expected_generation && *expected_generation != generation) {
        out.error = ColdErrorCode::version_mismatch;
        out.reason = "unexpected generation " + std::to_string(generation);
        return out;
    }
    if (file_size != kColdHeaderBytes + data_bytes) {
        out.error = ColdErrorCode::size_mismatch;
        out.reason = "file size does not match header capacity";
        return out;
    }
    out.fields.format_version = version;
    out.fields.data_bytes = data_bytes;
    out.fields.generation = generation;
    return out;
}

ColdStatus make_status(ColdErrorCode code, std::uint32_t os_error = 0,
                       std::uint64_t bytes_transferred = 0) noexcept {
    ColdStatus st;
    st.code = code;
    st.os_error = os_error;
    st.bytes_transferred = bytes_transferred;
    return st;
}

std::string path_label(const std::filesystem::path& path) {
    try {
        return path.string();
    } catch (...) {
        return "<path>";
    }
}

std::string io_message(const char* what, const std::filesystem::path& path, std::uint32_t os_error) {
    return std::string(what) + " '" + path_label(path) +
           "' (os_error=" + std::to_string(os_error) + ")";
}

#if defined(_WIN32)
// Synchronous overlapped I/O used only for the header page during create/open.
bool win_sync_io(HANDLE handle, bool is_write, void* buffer, DWORD bytes, std::uint64_t offset,
                 DWORD& transferred, DWORD& error) {
    transferred = 0;
    error = 0;
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>((offset >> 32) & 0xFFFFFFFFull);
    ov.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ov.hEvent == nullptr) {
        error = ::GetLastError();
        return false;
    }
    const BOOL issued = is_write ? ::WriteFile(handle, buffer, bytes, nullptr, &ov)
                                 : ::ReadFile(handle, buffer, bytes, nullptr, &ov);
    if (!issued) {
        const DWORD e = ::GetLastError();
        if (e != ERROR_IO_PENDING) {
            error = e;
            ::CloseHandle(ov.hEvent);
            return false;
        }
    }
    // Handles both immediate success (event already signaled) and pending.
    DWORD n = 0;
    if (::GetOverlappedResult(handle, &ov, &n, TRUE)) {
        transferred = n;
        ::CloseHandle(ov.hEvent);
        return true;
    }
    error = ::GetLastError();
    ::CloseHandle(ov.hEvent);
    return false;
}
#else
bool posix_pread_full(int fd, std::uint8_t* dst, std::size_t bytes, std::uint64_t offset,
                      std::size_t& done, int& error) {
    done = 0;
    error = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, dst + done, bytes - done,
                                  static_cast<off_t>(offset + static_cast<std::uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = errno;
            return false;
        }
        if (n == 0) break;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool posix_pwrite_full(int fd, const std::uint8_t* src, std::size_t bytes, std::uint64_t offset,
                       int& error) {
    std::size_t done = 0;
    error = 0;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd, src + done, bytes - done,
                                   static_cast<off_t>(offset + static_cast<std::uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = errno;
            return false;
        }
        if (n == 0) {
            error = EIO;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool posix_fsync_full(int fd, int& error) {
    int rc = 0;
    do {
        rc = ::fsync(fd);
    } while (rc != 0 && errno == EINTR);
    error = rc == 0 ? 0 : errno;
    return rc == 0;
}
#endif

// Per-request state. On Windows the OVERLAPPED must stay at a stable address
// until the completion packet is consumed; inflight_ owns the request until then.
struct ColdRequest {
    ColdRequestId id = 0;
    ColdOp op = ColdOp::read;
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
    AlignedBuffer buffer;
    bool cancel_requested = false;
#if defined(_WIN32)
    OVERLAPPED overlapped{};
#endif
};

#if defined(_WIN32)
static_assert(std::is_standard_layout<ColdRequest>::value,
              "CONTAINING_RECORD requires a standard-layout ColdRequest");
#endif

}  // namespace

const char* to_string(ColdErrorCode code) noexcept {
    switch (code) {
        case ColdErrorCode::ok: return "ok";
        case ColdErrorCode::busy: return "busy";
        case ColdErrorCode::closed: return "closed";
        case ColdErrorCode::cancelled: return "cancelled";
        case ColdErrorCode::short_read: return "short_read";
        case ColdErrorCode::short_write: return "short_write";
        case ColdErrorCode::io_error: return "io_error";
        case ColdErrorCode::bad_header: return "bad_header";
        case ColdErrorCode::version_mismatch: return "version_mismatch";
        case ColdErrorCode::checksum_mismatch: return "checksum_mismatch";
        case ColdErrorCode::size_mismatch: return "size_mismatch";
    }
    return "unknown";
}

ColdFileError::ColdFileError(ColdErrorCode code, std::uint32_t os_error, const std::string& message)
    : std::runtime_error(message), code_(code), os_error_(os_error) {}

struct ColdFile::Impl {
    // Written once during create/open before the ColdFile is returned.
    std::uint32_t format_version_ = kColdFormatVersion;
    std::uint64_t capacity_bytes_ = 0;
    std::uint64_t generation_ = 0;
    std::size_t max_inflight_ = 0;
    bool prefer_direct_ = true;
    unsigned worker_threads_ = 0;
    std::string backend_ = "closed";
    bool unbuffered_ = false;

#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;
    std::thread worker_;
#else
    int fd_ = -1;
    std::vector<std::thread> workers_;
    bool stop_workers_ = false;
#endif
    std::atomic<bool> stop_{false};

    mutable std::mutex state_mutex_;
    std::condition_variable cv_;
    bool closing_ = false;
    bool closed_ = false;
    ColdRequestId next_id_ = 1;
    std::unordered_map<ColdRequestId, std::unique_ptr<ColdRequest>> inflight_;
    std::deque<ColdRequestId> queue_;
    std::deque<ColdCompletion> completed_;
    std::mutex close_mutex_;

    ~Impl() { close(); }

    void init_common(const ColdFileOptions& options);
    void init_create(const std::filesystem::path& path, const ColdFileOptions& options);
    void init_open(const std::filesystem::path& path, const ColdFileOptions& options);

#if defined(_WIN32)
    void win_worker() noexcept;
    void start_win_worker();
#else
    void posix_worker() noexcept;
    void start_posix_workers();
#endif

    ColdSubmission submit(ColdOp op, std::uint64_t offset, AlignedBuffer buffer);
    void publish_locked(ColdRequestId id, const ColdStatus& status);
    bool poll(ColdCompletion& out);
    bool wait(ColdCompletion& out);
    bool cancel(ColdRequestId id);
    std::size_t cancel_all();
    ColdStatus flush();
    void close() noexcept;

    std::size_t in_flight() const noexcept;
    std::size_t ready_count() const noexcept;
    std::size_t outstanding() const noexcept;
    bool closed() const noexcept;
};

void ColdFile::Impl::init_common(const ColdFileOptions& options) {
    if (options.max_inflight == 0)
        throw std::invalid_argument("ColdFile: max_inflight must be at least 1");
    max_inflight_ = options.max_inflight;
    prefer_direct_ = options.prefer_direct;
    worker_threads_ = options.worker_threads;
}

#if defined(_WIN32)

void ColdFile::Impl::start_win_worker() {
    iocp_ = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    if (iocp_ == nullptr) {
        const DWORD e = ::GetLastError();
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            "ColdFile: CreateIoCompletionPort failed (os_error=" +
                                std::to_string(e) + ")");
    }
    if (!::CreateIoCompletionPort(handle_, iocp_, static_cast<ULONG_PTR>(0), 0)) {
        const DWORD e = ::GetLastError();
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            "ColdFile: associating file with IOCP failed (os_error=" +
                                std::to_string(e) + ")");
    }
    stop_.store(false, std::memory_order_release);
    worker_ = std::thread(&Impl::win_worker, this);
}

void ColdFile::Impl::init_create(const std::filesystem::path& path,
                                 const ColdFileOptions& options) {
    if (options.capacity_bytes == 0u || !is_page_multiple(options.capacity_bytes) ||
        options.capacity_bytes > kMaxCapacityBytes) {
        throw std::invalid_argument(
            "ColdFile::create: capacity_bytes must be a nonzero 4 KiB multiple");
    }
    capacity_bytes_ = options.capacity_bytes;
    generation_ = options.generation;

    const std::uint64_t total = kColdHeaderBytes + capacity_bytes_;
    const DWORD base_flags = FILE_FLAG_OVERLAPPED |
        (options.private_scratch ? FILE_FLAG_DELETE_ON_CLOSE : FILE_ATTRIBUTE_NORMAL);
    const DWORD access = GENERIC_READ | GENERIC_WRITE | (options.private_scratch ? DELETE : 0);
    const DWORD sharing = options.private_scratch ? 0 : FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const DWORD disposition = options.private_scratch ? CREATE_NEW : CREATE_ALWAYS;
    bool direct = prefer_direct_;
    HANDLE h = ::CreateFileW(
        path.c_str(), access, sharing, nullptr, disposition,
        base_flags | (direct ? FILE_FLAG_NO_BUFFERING : 0u), nullptr);
    if (h == INVALID_HANDLE_VALUE && direct) {
        const DWORD e = ::GetLastError();
        if (e == ERROR_INVALID_PARAMETER || e == ERROR_NOT_SUPPORTED ||
            e == ERROR_INVALID_FUNCTION) {
            direct = false;
            h = ::CreateFileW(path.c_str(), access, sharing, nullptr, disposition, base_flags, nullptr);
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = ::GetLastError();
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::create: CreateFileW failed for", path, e));
    }
    handle_ = h;
    unbuffered_ = direct;
    backend_ = direct ? "win-iocp-direct" : "win-iocp-buffered";

    try {
        HeaderFields fields;
        fields.format_version = kColdFormatVersion;
        fields.data_bytes = capacity_bytes_;
        fields.generation = generation_;
        const std::array<std::uint8_t, kHeaderSize> encoded = encode_header(fields);
        // The header must be written from a page-aligned buffer for unbuffered I/O.
        AlignedBuffer hdr_buf(kHeaderSize);
        std::memcpy(hdr_buf.data(), encoded.data(), kHeaderSize);

        DWORD moved = 0;
        DWORD err = 0;
        if (!win_sync_io(handle_, true, hdr_buf.data(), static_cast<DWORD>(kHeaderSize), 0, moved,
                         err) ||
            moved != static_cast<DWORD>(kHeaderSize)) {
            const DWORD e = err != 0 ? err : ERROR_WRITE_FAULT;
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                                io_message("ColdFile::create: header write failed for", path, e));
        }
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(total);
        if (!::SetFilePointerEx(handle_, li, nullptr, FILE_BEGIN)) {
            const DWORD e = ::GetLastError();
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                                io_message("ColdFile::create: SetFilePointerEx failed for", path, e));
        }
        if (!::SetEndOfFile(handle_)) {
            const DWORD e = ::GetLastError();
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                                io_message("ColdFile::create: SetEndOfFile failed for", path, e));
        }
        if (!::FlushFileBuffers(handle_)) {
            const DWORD e = ::GetLastError();
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                                io_message("ColdFile::create: FlushFileBuffers failed for", path, e));
        }
    } catch (...) {
        ::CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw;
    }
    start_win_worker();
}

void ColdFile::Impl::init_open(const std::filesystem::path& path,
                               const ColdFileOptions& options) {
    const DWORD base_flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    bool direct = prefer_direct_;
    HANDLE h = ::CreateFileW(
        path.c_str(), GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        base_flags | (direct ? FILE_FLAG_NO_BUFFERING : 0u), nullptr);
    if (h == INVALID_HANDLE_VALUE && direct) {
        const DWORD e = ::GetLastError();
        if (e == ERROR_INVALID_PARAMETER || e == ERROR_NOT_SUPPORTED ||
            e == ERROR_INVALID_FUNCTION) {
            direct = false;
            h = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, base_flags, nullptr);
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = ::GetLastError();
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::open: CreateFileW failed for", path, e));
    }
    handle_ = h;
    unbuffered_ = direct;
    backend_ = direct ? "win-iocp-direct" : "win-iocp-buffered";

    LARGE_INTEGER size_li{};
    if (!::GetFileSizeEx(handle_, &size_li) || size_li.QuadPart < 0) {
        const DWORD e = ::GetLastError();
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::open: GetFileSizeEx failed for", path, e));
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(size_li.QuadPart);

    AlignedBuffer hdr_buf(kHeaderSize);
    DWORD moved = 0;
    DWORD err = 0;
    const bool read_ok =
        win_sync_io(handle_, false, hdr_buf.data(), static_cast<DWORD>(kHeaderSize), 0, moved, err);
    if (!read_ok || moved != static_cast<DWORD>(kHeaderSize)) {
        if (!read_ok && err != 0 && err != ERROR_HANDLE_EOF) {
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(err),
                                io_message("ColdFile::open: header read failed for", path, err));
        }
        throw ColdFileError(ColdErrorCode::bad_header, 0,
                            "ColdFile::open: truncated header page in '" + path_label(path) + "'");
    }
    const DecodedHeader decoded =
        decode_header(hdr_buf.data(), kHeaderSize, options.expected_generation, file_size);
    if (decoded.error != ColdErrorCode::ok) {
        throw ColdFileError(decoded.error, 0,
                            "ColdFile::open: " + decoded.reason + " in '" + path_label(path) + "'");
    }
    format_version_ = decoded.fields.format_version;
    capacity_bytes_ = decoded.fields.data_bytes;
    generation_ = decoded.fields.generation;
    start_win_worker();
}

void ColdFile::Impl::win_worker() noexcept {
    for (;;) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED ov = nullptr;
        const BOOL ok = ::GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, 100);
        (void)key;
        if (ov == nullptr) {
            if (stop_.load(std::memory_order_acquire)) return;
            if (!ok) {
                const DWORD e = ::GetLastError();
                if (e == WAIT_TIMEOUT) continue;
                // Unexpected wait failure: avoid a busy loop; stop_ is checked next.
                ::Sleep(1);
            }
            continue;
        }
        ColdRequest* req = CONTAINING_RECORD(ov, ColdRequest, overlapped);
        ColdStatus st;
        if (!ok) {
            const DWORD e = ::GetLastError();
            if (e == ERROR_OPERATION_ABORTED || e == ERROR_CANCELLED) {
                st = make_status(ColdErrorCode::cancelled, static_cast<std::uint32_t>(e), bytes);
            } else if (req->op == ColdOp::read && e == ERROR_HANDLE_EOF) {
                st = make_status(ColdErrorCode::short_read, static_cast<std::uint32_t>(e), bytes);
            } else {
                st = make_status(ColdErrorCode::io_error, static_cast<std::uint32_t>(e), bytes);
            }
        } else if (static_cast<std::uint64_t>(bytes) != static_cast<std::uint64_t>(req->bytes)) {
            st = make_status(
                req->op == ColdOp::read ? ColdErrorCode::short_read : ColdErrorCode::short_write,
                0u, static_cast<std::uint64_t>(bytes));
        } else {
            st = make_status(ColdErrorCode::ok, 0u, static_cast<std::uint64_t>(bytes));
        }
        const ColdRequestId id = req->id;
        std::lock_guard<std::mutex> lock(state_mutex_);
        publish_locked(id, st);
    }
}

#else  // POSIX fallback for local tests

void ColdFile::Impl::start_posix_workers() {
    const unsigned auto_workers =
        static_cast<unsigned>(std::min<std::size_t>(max_inflight_, 64u));
    unsigned count = worker_threads_ == 0 ? auto_workers : worker_threads_;
    if (count == 0) count = 1;
    if (count > 256u) count = 256u;
    if (max_inflight_ < static_cast<std::size_t>(count))
        count = static_cast<unsigned>(max_inflight_);
    workers_.reserve(count);
    for (unsigned i = 0; i < count; ++i)
        workers_.emplace_back(&Impl::posix_worker, this);
}

void ColdFile::Impl::init_create(const std::filesystem::path& path,
                                 const ColdFileOptions& options) {
    if (options.capacity_bytes == 0u || !is_page_multiple(options.capacity_bytes) ||
        options.capacity_bytes > kMaxCapacityBytes) {
        throw std::invalid_argument(
            "ColdFile::create: capacity_bytes must be a nonzero 4 KiB multiple");
    }
    capacity_bytes_ = options.capacity_bytes;
    generation_ = options.generation;

    const std::uint64_t total = kColdHeaderBytes + capacity_bytes_;
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC |
                          (options.private_scratch ? O_EXCL : O_TRUNC), 0600);
    if (fd >= 0 && options.private_scratch && ::unlink(path.c_str()) != 0) {
        const int err = errno;
        ::close(fd);
        throw ColdFileError(ColdErrorCode::io_error, static_cast<uint32_t>(err),
                            "Cannot retire scratch name");
    }
    if (fd < 0) {
        const int e = errno;
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::create: open failed for", path,
                                       static_cast<std::uint32_t>(e)));
    }
    fd_ = fd;
    unbuffered_ = false;
    backend_ = "posix-pread";
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (prefer_direct_ && ::fcntl(fd_, F_NOCACHE, 1) == 0) {
        unbuffered_ = true;
        backend_ = "posix-pread-nocache";
    }
#endif
    try {
        if (total > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
            throw ColdFileError(ColdErrorCode::io_error, 0,
                                io_message("ColdFile::create: file too large for off_t:", path, 0));
        }
        HeaderFields fields;
        fields.format_version = kColdFormatVersion;
        fields.data_bytes = capacity_bytes_;
        fields.generation = generation_;
        const std::array<std::uint8_t, kHeaderSize> encoded = encode_header(fields);
        AlignedBuffer hdr_buf(kHeaderSize);
        std::memcpy(hdr_buf.data(), encoded.data(), kHeaderSize);

        if (::ftruncate(fd_, static_cast<off_t>(total)) != 0) {
            const int e = errno;
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                                io_message("ColdFile::create: ftruncate failed for", path,
                                           static_cast<std::uint32_t>(e)));
        }
        int err = 0;
        if (!posix_pwrite_full(fd_, hdr_buf.data(), kHeaderSize, 0, err)) {
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(err),
                                io_message("ColdFile::create: header write failed for", path,
                                           static_cast<std::uint32_t>(err)));
        }
        if (!posix_fsync_full(fd_, err)) {
            throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(err),
                                io_message("ColdFile::create: fsync failed for", path,
                                           static_cast<std::uint32_t>(err)));
        }
    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw;
    }
    start_posix_workers();
}

void ColdFile::Impl::init_open(const std::filesystem::path& path,
                               const ColdFileOptions& options) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        const int e = errno;
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::open: open failed for", path,
                                       static_cast<std::uint32_t>(e)));
    }
    fd_ = fd;
    unbuffered_ = false;
    backend_ = "posix-pread";
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (prefer_direct_ && ::fcntl(fd_, F_NOCACHE, 1) == 0) {
        unbuffered_ = true;
        backend_ = "posix-pread-nocache";
    }
#endif
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        const int e = errno;
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(e),
                            io_message("ColdFile::open: fstat failed for", path,
                                       static_cast<std::uint32_t>(e)));
    }
    if (!S_ISREG(st.st_mode)) {
        throw ColdFileError(ColdErrorCode::bad_header, 0,
                            "ColdFile::open: not a regular file '" + path_label(path) + "'");
    }
    const std::uint64_t file_size =
        st.st_size < 0 ? 0u : static_cast<std::uint64_t>(st.st_size);

    AlignedBuffer hdr_buf(kHeaderSize);
    std::size_t done = 0;
    int err = 0;
    if (!posix_pread_full(fd_, hdr_buf.data(), kHeaderSize, 0, done, err)) {
        throw ColdFileError(ColdErrorCode::io_error, static_cast<std::uint32_t>(err),
                            io_message("ColdFile::open: header read failed for", path,
                                       static_cast<std::uint32_t>(err)));
    }
    if (done != kHeaderSize) {
        throw ColdFileError(ColdErrorCode::bad_header, 0,
                            "ColdFile::open: truncated header page in '" + path_label(path) + "'");
    }
    const DecodedHeader decoded =
        decode_header(hdr_buf.data(), kHeaderSize, options.expected_generation, file_size);
    if (decoded.error != ColdErrorCode::ok) {
        throw ColdFileError(decoded.error, 0,
                            "ColdFile::open: " + decoded.reason + " in '" + path_label(path) + "'");
    }
    format_version_ = decoded.fields.format_version;
    capacity_bytes_ = decoded.fields.data_bytes;
    generation_ = decoded.fields.generation;
    start_posix_workers();
}

void ColdFile::Impl::posix_worker() noexcept {
    for (;;) {
        ColdRequest* req = nullptr;
        ColdRequestId id = 0;
        {
            std::unique_lock<std::mutex> lock(state_mutex_);
            cv_.wait(lock, [this] { return stop_workers_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_workers_) return;
                continue;
            }
            id = queue_.front();
            queue_.pop_front();
            const auto it = inflight_.find(id);
            if (it == inflight_.end()) continue;
            req = it->second.get();
            if (req->cancel_requested) {
                publish_locked(id, make_status(ColdErrorCode::cancelled));
                continue;
            }
        }
        const std::uint64_t physical = kColdHeaderBytes + req->offset;
        const std::size_t bytes = req->bytes;
        const ColdOp op = req->op;
        std::uint8_t* data = req->buffer.data();
        ssize_t n = 0;
        do {
            if (op == ColdOp::read)
                n = ::pread(fd_, data, bytes, static_cast<off_t>(physical));
            else
                n = ::pwrite(fd_, data, bytes, static_cast<off_t>(physical));
        } while (n < 0 && errno == EINTR);
        ColdStatus st;
        if (n < 0) {
            const int e = errno;
            st = make_status(ColdErrorCode::io_error, static_cast<std::uint32_t>(e));
        } else if (static_cast<std::size_t>(n) != bytes) {
            st = make_status(
                op == ColdOp::read ? ColdErrorCode::short_read : ColdErrorCode::short_write,
                0u, static_cast<std::uint64_t>(n));
        } else {
            st = make_status(ColdErrorCode::ok, 0u, static_cast<std::uint64_t>(n));
        }
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            publish_locked(id, st);
        }
    }
}

#endif

void ColdFile::Impl::publish_locked(ColdRequestId id, const ColdStatus& status) {
    const auto it = inflight_.find(id);
    if (it == inflight_.end()) return;
    ColdRequest& req = *it->second;
    ColdCompletion c;
    c.id = req.id;
    c.op = req.op;
    c.offset = req.offset;
    c.bytes = req.bytes;
    c.status = status;
    c.buffer = std::move(req.buffer);
    c.generation = generation_;
    inflight_.erase(it);
    completed_.push_back(std::move(c));
    cv_.notify_all();
}

ColdSubmission ColdFile::Impl::submit(ColdOp op, std::uint64_t offset, AlignedBuffer buffer) {
    if (buffer.size() == 0 || !is_page_multiple(static_cast<std::uint64_t>(buffer.size())))
        throw std::invalid_argument("ColdFile: buffer must be a nonzero multiple of 4096 bytes");
    if (!is_page_aligned(offset))
        throw std::invalid_argument("ColdFile: offset must be 4 KiB aligned");
    if (buffer.size() > kColdMaxRequestBytes)
        throw std::invalid_argument("ColdFile: request exceeds the maximum transfer size");
    const std::uint64_t bytes = static_cast<std::uint64_t>(buffer.size());
    if (offset > capacity_bytes_ || bytes > capacity_bytes_ - offset)
        throw std::out_of_range("ColdFile: request span exceeds payload capacity");

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (closing_ || closed_) {
        ColdSubmission out;
        out.status = make_status(ColdErrorCode::closed);
        out.buffer = std::move(buffer);
        return out;
    }
    if (inflight_.size() + completed_.size() >= max_inflight_) {
        ColdSubmission out;
        out.status = make_status(ColdErrorCode::busy);
        out.buffer = std::move(buffer);
        return out;
    }

    auto req = std::make_unique<ColdRequest>();
    ColdRequestId id = next_id_++;
    if (next_id_ == 0) next_id_ = 1;
    while (id == 0 || inflight_.find(id) != inflight_.end()) {
        id = next_id_++;
        if (next_id_ == 0) next_id_ = 1;
    }
    req->id = id;
    req->op = op;
    req->offset = offset;
    req->bytes = buffer.size();
    req->buffer = std::move(buffer);
#if defined(_WIN32)
    ColdRequest* raw = req.get();
#endif
    inflight_.emplace(id, std::move(req));

#if defined(_WIN32)
    std::memset(&raw->overlapped, 0, sizeof(raw->overlapped));
    const std::uint64_t physical = kColdHeaderBytes + offset;
    raw->overlapped.Offset = static_cast<DWORD>(physical & 0xFFFFFFFFull);
    raw->overlapped.OffsetHigh = static_cast<DWORD>((physical >> 32) & 0xFFFFFFFFull);
    const BOOL ok = op == ColdOp::read
        ? ::ReadFile(handle_, raw->buffer.data(), static_cast<DWORD>(raw->bytes), nullptr,
                     &raw->overlapped)
        : ::WriteFile(handle_, raw->buffer.data(), static_cast<DWORD>(raw->bytes), nullptr,
                      &raw->overlapped);
    if (!ok) {
        const DWORD e = ::GetLastError();
        if (e != ERROR_IO_PENDING) {
            ColdStatus st;
            if (e == ERROR_OPERATION_ABORTED || e == ERROR_CANCELLED) {
                st = make_status(ColdErrorCode::cancelled, static_cast<std::uint32_t>(e));
            } else if (op == ColdOp::read && e == ERROR_HANDLE_EOF) {
                st = make_status(ColdErrorCode::short_read, static_cast<std::uint32_t>(e));
            } else {
                st = make_status(ColdErrorCode::io_error, static_cast<std::uint32_t>(e));
            }
            publish_locked(id, st);
        }
    }
#else
    queue_.push_back(id);
    cv_.notify_all();
#endif

    ColdSubmission out;
    out.id = id;
    return out;
}

bool ColdFile::Impl::poll(ColdCompletion& out) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (completed_.empty()) return false;
    out = std::move(completed_.front());
    completed_.pop_front();
    cv_.notify_all();
    return true;
}

bool ColdFile::Impl::wait(ColdCompletion& out) {
    std::unique_lock<std::mutex> lock(state_mutex_);
    cv_.wait(lock, [this] {
        return !completed_.empty() || ((closing_ || closed_) && inflight_.empty());
    });
    if (completed_.empty()) return false;
    out = std::move(completed_.front());
    completed_.pop_front();
    cv_.notify_all();
    return true;
}

bool ColdFile::Impl::cancel(ColdRequestId id) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const auto it = inflight_.find(id);
    if (it == inflight_.end()) return false;
    ColdRequest& req = *it->second;
    req.cancel_requested = true;
#if defined(_WIN32)
    if (handle_ != INVALID_HANDLE_VALUE) ::CancelIoEx(handle_, &req.overlapped);
#endif
    return true;
}

std::size_t ColdFile::Impl::cancel_all() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (auto& kv : inflight_) {
        ColdRequest& req = *kv.second;
        req.cancel_requested = true;
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) ::CancelIoEx(handle_, &req.overlapped);
#endif
    }
    return inflight_.size();
}

ColdStatus ColdFile::Impl::flush() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (closing_ || closed_) return make_status(ColdErrorCode::closed);
#if defined(_WIN32)
    if (handle_ == INVALID_HANDLE_VALUE) return make_status(ColdErrorCode::closed);
    if (!::FlushFileBuffers(handle_)) {
        const DWORD e = ::GetLastError();
        return make_status(ColdErrorCode::io_error, static_cast<std::uint32_t>(e));
    }
#else
    if (fd_ < 0) return make_status(ColdErrorCode::closed);
    int err = 0;
    if (!posix_fsync_full(fd_, err))
        return make_status(ColdErrorCode::io_error, static_cast<std::uint32_t>(err));
#endif
    return make_status(ColdErrorCode::ok);
}

void ColdFile::Impl::close() noexcept {
    std::lock_guard<std::mutex> close_lock(close_mutex_);
    if (closed_) return;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        closing_ = true;
        cv_.notify_all();
        for (auto& kv : inflight_) {
            ColdRequest& req = *kv.second;
            req.cancel_requested = true;
#if defined(_WIN32)
            if (handle_ != INVALID_HANDLE_VALUE) ::CancelIoEx(handle_, &req.overlapped);
#endif
        }
    }
    // Wait for every accepted request to reach a terminal completion, discarding
    // completions (and releasing their buffers) as they arrive.
    for (;;) {
        ColdCompletion discard;
        {
            std::unique_lock<std::mutex> lock(state_mutex_);
            cv_.wait(lock, [this] { return !completed_.empty() || inflight_.empty(); });
            if (completed_.empty()) break;  // predicate => inflight_.empty()
            discard = std::move(completed_.front());
            completed_.pop_front();
            cv_.notify_all();
        }
        // `discard` (and its buffer) is destroyed here, outside the lock.
    }
#if defined(_WIN32)
    stop_.store(true, std::memory_order_release);
    if (iocp_ != nullptr) ::PostQueuedCompletionStatus(iocp_, 0, 0, nullptr);
    if (worker_.joinable()) worker_.join();
    if (iocp_ != nullptr) {
        ::CloseHandle(iocp_);
        iocp_ = nullptr;
    }
    if (handle_ != INVALID_HANDLE_VALUE) {
        ::CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
    }
#else
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        stop_workers_ = true;
        cv_.notify_all();
    }
    for (std::thread& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        closed_ = true;
        closing_ = true;
        cv_.notify_all();
    }
}

std::size_t ColdFile::Impl::in_flight() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return inflight_.size();
}

std::size_t ColdFile::Impl::ready_count() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return completed_.size();
}

std::size_t ColdFile::Impl::outstanding() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return inflight_.size() + completed_.size();
}

bool ColdFile::Impl::closed() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return closed_;
}

ColdFile::ColdFile(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

ColdFile::~ColdFile() = default;

ColdFile::ColdFile(ColdFile&&) noexcept = default;

ColdFile& ColdFile::operator=(ColdFile&&) noexcept = default;

ColdFile ColdFile::create(const std::filesystem::path& path, const ColdFileOptions& options) {
    auto impl = std::make_unique<Impl>();
    impl->init_common(options);
    impl->init_create(path, options);
    return ColdFile(std::move(impl));
}

ColdFile ColdFile::open(const std::filesystem::path& path, const ColdFileOptions& options) {
    auto impl = std::make_unique<Impl>();
    impl->init_common(options);
    impl->init_open(path, options);
    return ColdFile(std::move(impl));
}

ColdSubmission ColdFile::try_read(std::uint64_t offset, AlignedBuffer buffer) {
    if (!impl_) throw std::logic_error("ColdFile: empty or moved-from object");
    return impl_->submit(ColdOp::read, offset, std::move(buffer));
}

ColdSubmission ColdFile::try_write(std::uint64_t offset, AlignedBuffer buffer) {
    if (!impl_) throw std::logic_error("ColdFile: empty or moved-from object");
    return impl_->submit(ColdOp::write, offset, std::move(buffer));
}

bool ColdFile::poll(ColdCompletion& out) {
    return impl_ ? impl_->poll(out) : false;
}

bool ColdFile::wait(ColdCompletion& out) {
    return impl_ ? impl_->wait(out) : false;
}

bool ColdFile::cancel(ColdRequestId id) {
    return impl_ ? impl_->cancel(id) : false;
}

std::size_t ColdFile::cancel_all() {
    return impl_ ? impl_->cancel_all() : 0u;
}

ColdStatus ColdFile::flush() {
    return impl_ ? impl_->flush() : make_status(ColdErrorCode::closed);
}

void ColdFile::close() noexcept {
    if (impl_) impl_->close();
}

std::uint32_t ColdFile::format_version() const noexcept {
    return impl_ ? impl_->format_version_ : 0u;
}

std::uint64_t ColdFile::capacity_bytes() const noexcept {
    return impl_ ? impl_->capacity_bytes_ : 0u;
}

std::uint64_t ColdFile::generation() const noexcept {
    return impl_ ? impl_->generation_ : 0u;
}

std::size_t ColdFile::max_inflight() const noexcept {
    return impl_ ? impl_->max_inflight_ : 0u;
}

const std::string& ColdFile::backend() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->backend_ : empty;
}

bool ColdFile::unbuffered() const noexcept {
    return impl_ && impl_->unbuffered_;
}

std::size_t ColdFile::in_flight() const noexcept {
    return impl_ ? impl_->in_flight() : 0u;
}

std::size_t ColdFile::ready_count() const noexcept {
    return impl_ ? impl_->ready_count() : 0;
}

std::size_t ColdFile::outstanding() const noexcept {
    return impl_ ? impl_->outstanding() : 0u;
}

bool ColdFile::closed() const noexcept {
    return impl_ ? impl_->closed() : true;
}

}  // namespace moe_turbo::kv
