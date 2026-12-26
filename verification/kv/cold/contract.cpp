// Unit and behavior contract for the cold-tier KV storage module.
// Standalone C++17 (no test framework). Usage: contract [work_dir]
// Default work_dir: .work/kv-cold

#include "inference/kv/cold/cold_file.hpp"
#include "inference/kv/cold/crc32c.hpp"
#include "inference/kv/cold/page_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace moe_turbo::kv;

namespace {

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

template <class Fn>
void expect_cold_error(Fn&& fn, ColdErrorCode want, const std::string& what) {
    try {
        fn();
    } catch (const ColdFileError& e) {
        if (e.code() != want) {
            throw std::runtime_error(what + ": got ColdFileError " + to_string(e.code()) +
                                     " (os_error=" + std::to_string(e.os_error()) + "), want " +
                                     to_string(want) + " [" + e.what() + "]");
        }
        return;
    } catch (const std::exception& e) {
        throw std::runtime_error(what + ": unexpected exception: " + e.what());
    }
    throw std::runtime_error(what + ": expected ColdFileError " + to_string(want));
}

template <class Ex, class Fn>
void expect_exception(Fn&& fn, const std::string& what) {
    try {
        fn();
    } catch (const Ex&) {
        return;
    } catch (const std::exception& e) {
        throw std::runtime_error(what + ": wrong exception type: " + e.what());
    }
    throw std::runtime_error(what + ": expected exception was not thrown");
}

// Deterministic content keyed by absolute payload byte offset.
std::uint8_t pattern_byte(std::uint64_t offset) noexcept {
    std::uint64_t x = offset * 0x9E3779B97F4A7C15ull;
    x ^= x >> 32;
    x *= 0xD6E8FEB86659FD93ull;
    x ^= x >> 32;
    return static_cast<std::uint8_t>(x >> 56);
}

void fill_pattern(std::uint8_t* dst, std::uint64_t offset, std::size_t len) {
    for (std::size_t i = 0; i < len; ++i) dst[i] = pattern_byte(offset + static_cast<std::uint64_t>(i));
}

void check_pattern(const std::uint8_t* src, std::uint64_t offset, std::size_t len,
                   const std::string& what) {
    for (std::size_t i = 0; i < len; ++i) {
        const std::uint8_t want = pattern_byte(offset + static_cast<std::uint64_t>(i));
        if (src[i] != want) {
            throw std::runtime_error(what + ": byte mismatch at absolute offset " +
                                     std::to_string(offset + static_cast<std::uint64_t>(i)) +
                                     " got " + std::to_string(static_cast<unsigned>(src[i])) +
                                     " want " + std::to_string(static_cast<unsigned>(want)));
        }
    }
}

// Independent table-driven CRC32C used to craft and validate file headers.
std::uint32_t ref_crc32c(const std::uint8_t* data, std::size_t len) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256u; ++i) {
            std::uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit)
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i)
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

constexpr std::size_t kHdrSize = 4096;
constexpr std::size_t kOffMagic = 0;
constexpr std::size_t kOffVersion = 8;
constexpr std::size_t kOffHeaderBytes = 12;
constexpr std::size_t kOffPageBytes = 16;
constexpr std::size_t kOffFlags = 20;
constexpr std::size_t kOffData = 24;
constexpr std::size_t kOffGeneration = 32;
constexpr std::size_t kOffCrc = 40;

std::uint32_t rd32(const std::vector<std::uint8_t>& b, std::size_t off) {
    return static_cast<std::uint32_t>(b.at(off)) |
           (static_cast<std::uint32_t>(b.at(off + 1)) << 8) |
           (static_cast<std::uint32_t>(b.at(off + 2)) << 16) |
           (static_cast<std::uint32_t>(b.at(off + 3)) << 24);
}

std::uint64_t rd64(const std::vector<std::uint8_t>& b, std::size_t off) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<std::uint64_t>(b.at(off + static_cast<std::size_t>(i))) << (8 * i);
    return v;
}

void wr32(std::vector<std::uint8_t>& b, std::size_t off, std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
        b.at(off + static_cast<std::size_t>(i)) = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

void wr64(std::vector<std::uint8_t>& b, std::size_t off, std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
        b.at(off + static_cast<std::size_t>(i)) = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

void seal_header(std::vector<std::uint8_t>& header) {
    check(header.size() == kHdrSize, "seal_header: unexpected size");
    wr32(header, kOffCrc, 0u);
    wr32(header, kOffCrc, ref_crc32c(header.data(), header.size()));
}

std::vector<std::uint8_t> read_file_prefix(const std::filesystem::path& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    check(static_cast<bool>(f), "raw open for read failed: " + path.string());
    std::vector<std::uint8_t> out(n);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    check(f.gcount() == static_cast<std::streamsize>(n), "raw short read: " + path.string());
    return out;
}

void write_file_all(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(f), "raw open for write failed: " + path.string());
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    check(static_cast<bool>(f), "raw write failed: " + path.string());
}

void patch_file(const std::filesystem::path& path, std::size_t offset,
                const std::vector<std::uint8_t>& bytes) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    check(static_cast<bool>(f), "raw open for patch failed: " + path.string());
    f.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    check(static_cast<bool>(f), "raw patch failed: " + path.string());
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::filesystem::path& base) {
        std::error_code ec;
        std::filesystem::create_directories(base, ec);
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path = base / ("contract-" + std::to_string(stamp));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
        check(std::filesystem::is_directory(path), "cannot create work dir " + path.string());
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct Submitted {
    ColdRequestId id = 0;
    std::uint64_t offset = 0;
    std::size_t size = 0;
    const std::uint8_t* ptr = nullptr;
};

Submitted submit_checked(ColdFile& file, bool is_write, std::uint64_t offset,
                         AlignedBuffer buffer, const std::string& what) {
    const std::uint8_t* ptr = buffer.data();
    const std::size_t size = buffer.size();
    ColdSubmission sub = is_write ? file.try_write(offset, std::move(buffer))
                                  : file.try_read(offset, std::move(buffer));
    check(static_cast<bool>(sub), what + ": submission rejected (" + to_string(sub.status.code) + ")");
    check(sub.status.code == ColdErrorCode::ok && sub.status.os_error == 0,
          what + ": accepted submission carried non-ok status");
    check(!sub.buffer && sub.buffer.data() == nullptr && sub.buffer.size() == 0,
          what + ": accepted submission still holds the buffer");
    check(sub.id != 0, what + ": accepted submission has zero id");
    return Submitted{sub.id, offset, size, ptr};
}

void test_layout_and_crc() {
    const std::uint8_t vec[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(ref_crc32c(vec, sizeof vec) == 0xE3069283u, "reference CRC32C known vector");
    check(crc32c(vec, sizeof vec) == 0xE3069283u, "library CRC32C known vector");
    check(crc32c(nullptr, 0) == 0u, "empty CRC32C is zero");
    const std::uint8_t zeros[37] = {};
    check(crc32c(zeros, sizeof zeros) == ref_crc32c(zeros, sizeof zeros),
          "library vs reference CRC32C on zeros");
    std::array<std::uint8_t, 257> ramp{};
    for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = static_cast<std::uint8_t>(i);
    check(crc32c(ramp.data(), ramp.size()) == ref_crc32c(ramp.data(), ramp.size()),
          "library vs reference CRC32C on ramp");

    check(is_page_aligned(0) && is_page_aligned(4096) && is_page_aligned(8192),
          "page aligned positives");
    check(!is_page_aligned(512) && !is_page_aligned(4095) && !is_page_aligned(4097),
          "page aligned negatives");
    check(is_page_multiple(4096) && is_page_multiple(8192), "page multiple positives");
    check(!is_page_multiple(0) && !is_page_multiple(4097), "page multiple negatives");

    // Q8_0 4-cell block: 4 * 1088 = 4352 bytes; 16 blocks pack into exactly 17 pages.
    BlockLocation loc = locate_packed_blocks(0, 16, 4352);
    check(loc.byte_offset == 0 && loc.byte_len == 69632 && loc.page_offset == 0 &&
              loc.page_bytes == 69632 && loc.offset_in_page == 0 && loc.page_count == 17,
          "16 packed 4352-byte blocks fill 17 pages");
    loc = locate_packed_blocks(4, 1, 4352);
    check(loc.byte_offset == 17408 && loc.byte_len == 4352 && loc.page_offset == 16384 &&
              loc.page_bytes == 8192 && loc.offset_in_page == 1024 && loc.page_count == 2,
          "block 4 crosses a page boundary");
    loc = locate_packed_blocks(15, 1, 4352);
    check(loc.byte_offset == 65280 && loc.byte_len == 4352 && loc.page_offset == 61440 &&
              loc.page_bytes == 8192 && loc.offset_in_page == 3840 && loc.page_count == 2,
          "block 15 crosses a page boundary");
    loc = locate_packed_blocks(3, 2, 1088);
    check(loc.byte_offset == 3264 && loc.byte_len == 2176 && loc.page_offset == 0 &&
              loc.page_bytes == 8192 && loc.offset_in_page == 3264 && loc.page_count == 2,
          "2 cells at block 3 of 1088-byte cells");

    AlignedPageRange cover = cover_pages(5000, 10);
    check(cover.offset == 4096 && cover.bytes == 4096, "cover_pages span inside one page");
    cover = cover_pages(5000, 4000);
    check(cover.offset == 4096 && cover.bytes == 8192, "cover_pages unaligned span across pages");
    cover = cover_pages(0, 4096);
    check(cover.offset == 0 && cover.bytes == 4096, "cover_pages exact page");
    expect_exception<std::invalid_argument>([] { (void)cover_pages(0, 0); },
                                            "cover_pages empty span");
    expect_exception<std::invalid_argument>([] { (void)locate_packed_blocks(0, 0, 4352); },
                                            "locate zero blocks");
    expect_exception<std::invalid_argument>([] { (void)locate_packed_blocks(0, 1, 0); },
                                            "locate zero block size");
    expect_exception<std::overflow_error>(
        [] {
            (void)locate_packed_blocks(std::numeric_limits<std::uint64_t>::max() / 2u, 4u, 1024u);
        },
        "locate multiplication overflow");
    expect_exception<std::overflow_error>(
        [] { (void)cover_pages(std::numeric_limits<std::uint64_t>::max() - 10u, 100u); },
        "cover_pages addition overflow");

    const std::vector<AlignedPageRange> ranges = {
        {8192, 4096}, {0, 4096}, {4096, 4096}, {12288, 4096}, {20480, 4096},
        {4096, 8192}, {36864, 4096}};
    const auto merged = coalesce_pages(ranges);
    check(merged.size() == 3, "coalesce_pages output count");
    check(merged[0] == (AlignedPageRange{0, 16384}), "coalesce overlapping cluster");
    check(merged[1] == (AlignedPageRange{20480, 4096}), "coalesce gap kept");
    check(merged[2] == (AlignedPageRange{36864, 4096}), "coalesce tail");
    expect_exception<std::invalid_argument>([] { (void)coalesce_pages({{1, 4096}}); },
                                            "coalesce unaligned offset");
    expect_exception<std::invalid_argument>([] { (void)coalesce_pages({{0, 0}}); },
                                            "coalesce empty range");
    expect_exception<std::overflow_error>(
        [] {
            (void)coalesce_pages({{0, 4096},
                                  {std::numeric_limits<std::uint64_t>::max() - 4095u, 4096}});
        },
        "coalesce range overflow");
}

void test_aligned_buffer() {
    for (std::size_t bad : {std::size_t(0), std::size_t(1), std::size_t(4095),
                            std::size_t(4097)}) {
        expect_exception<std::invalid_argument>(
            [bad] { AlignedBuffer b(bad); (void)b; }, "bad AlignedBuffer size");
    }
    AlignedBuffer a(4096);
    check(static_cast<bool>(a) && a.size() == 4096, "AlignedBuffer size");
    check(reinterpret_cast<std::uintptr_t>(a.data()) % kPageBytes == 0,
          "AlignedBuffer is 4096-aligned");
    a.data()[0] = 0xAB;
    a.data()[4095] = 0xCD;
    const std::uint8_t* const original = a.data();
    AlignedBuffer b(std::move(a));
    check(!a && a.data() == nullptr && a.size() == 0, "moved-from AlignedBuffer is empty");
    check(b.data() == original && b.data()[0] == 0xAB && b.data()[4095] == 0xCD,
          "move preserves allocation and bytes");
    AlignedBuffer c(3 * kPageBytes);
    check(reinterpret_cast<std::uintptr_t>(c.data()) % kPageBytes == 0,
          "3-page AlignedBuffer alignment");
    c = std::move(b);
    check(c.data() == original && c.size() == 4096 && !b, "move assignment transfers ownership");
    c.reset();
    check(!c && c.data() == nullptr && c.size() == 0, "reset frees and clears");
    c.reset();
}

void test_header_version_and_geometry(const std::filesystem::path& dir) {
    const auto path = dir / "version.cold";
    ColdFileOptions create_opts;
    create_opts.max_inflight = 4;
    create_opts.capacity_bytes = 8u * kPageBytes;
    create_opts.generation = 42;
    {
        ColdFile f = ColdFile::create(path, create_opts);
        std::cout << "backend=" << f.backend()
                  << " unbuffered=" << (f.unbuffered() ? "true" : "false") << "\n";
        check(f.format_version() == kColdFormatVersion, "format_version");
        check(f.capacity_bytes() == 8u * kPageBytes, "capacity_bytes");
        check(f.generation() == 42, "generation");
        check(f.max_inflight() == 4, "max_inflight");
        check(!f.backend().empty(), "backend name");
        check(!f.closed() && f.in_flight() == 0 && f.outstanding() == 0, "fresh counters");
        check(std::filesystem::file_size(path) == kColdHeaderBytes + 8u * kPageBytes,
              "created file size");
        check(f.flush().code == ColdErrorCode::ok, "flush on fresh file");
    }

    // Header page wire layout is a contract.
    const std::vector<std::uint8_t> raw = read_file_prefix(path, kHdrSize);
    check(std::memcmp(raw.data() + kOffMagic, "MFLKCOLD", 8) == 0, "header magic");
    check(rd32(raw, kOffVersion) == kColdFormatVersion, "header version field");
    check(rd32(raw, kOffHeaderBytes) == 4096, "header header_bytes field");
    check(rd32(raw, kOffPageBytes) == 4096, "header page_bytes field");
    check(rd32(raw, kOffFlags) == 0, "header flags field");
    check(rd64(raw, kOffData) == 8u * 4096u, "header data_bytes field");
    check(rd64(raw, kOffGeneration) == 42, "header generation field");
    std::vector<std::uint8_t> sealed = raw;
    wr32(sealed, kOffCrc, 0u);
    check(rd32(raw, kOffCrc) == ref_crc32c(sealed.data(), sealed.size()), "header CRC32C field");
    for (std::size_t i = 44; i < kHdrSize; ++i)
        check(raw[i] == 0, "reserved header byte must be zero at " + std::to_string(i));

    ColdFileOptions open_opts;
    open_opts.max_inflight = 3;
    open_opts.expected_generation = 42;
    {
        ColdFile f = ColdFile::open(path, open_opts);
        check(f.format_version() == 1 && f.capacity_bytes() == 8u * kPageBytes &&
                  f.generation() == 42 && f.max_inflight() == 3,
              "reopened geometry");
        check(f.flush().code == ColdErrorCode::ok, "flush after open");
    }
    {
        ColdFileOptions buffered = open_opts;
        buffered.prefer_direct = false;
        ColdFile f = ColdFile::open(path, buffered);
        check(!f.unbuffered(), "prefer_direct=false must not report unbuffered");
        check(!f.backend().empty(), "buffered backend name");
    }
    open_opts.expected_generation = 43;
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::version_mismatch, "expected_generation mismatch");
    open_opts.expected_generation.reset();

    const std::vector<std::uint8_t> original_header = raw;

    // Crafted format version 2 with a valid CRC => version_mismatch.
    {
        std::vector<std::uint8_t> h = original_header;
        wr32(h, kOffVersion, 2u);
        seal_header(h);
        patch_file(path, 0, h);
    }
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::version_mismatch, "format version mismatch");
    patch_file(path, 0, original_header);

    // Bad magic (valid CRC) => bad_header.
    {
        std::vector<std::uint8_t> h = original_header;
        h[kOffMagic] = static_cast<std::uint8_t>('X');
        seal_header(h);
        patch_file(path, 0, h);
    }
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::bad_header, "bad magic");
    patch_file(path, 0, original_header);

    // Corrupted byte without CRC update => checksum_mismatch.
    {
        std::vector<std::uint8_t> h = original_header;
        h[100] ^= 0x5Au;
        patch_file(path, 0, h);
    }
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::checksum_mismatch, "header CRC mismatch");
    patch_file(path, 0, original_header);

    // Valid-CRC header whose generation differs from expected => version_mismatch.
    {
        std::vector<std::uint8_t> h = original_header;
        wr64(h, kOffGeneration, 77u);
        seal_header(h);
        patch_file(path, 0, h);
    }
    open_opts.expected_generation = 42;
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::version_mismatch, "sealed generation mismatch");
    open_opts.expected_generation.reset();
    patch_file(path, 0, original_header);

    // Bad header geometry => bad_header.
    {
        std::vector<std::uint8_t> h = original_header;
        wr32(h, kOffHeaderBytes, 2048u);
        seal_header(h);
        patch_file(path, 0, h);
    }
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::bad_header, "bad header_bytes geometry");
    patch_file(path, 0, original_header);

    // Truncated payload => size_mismatch; restored file opens again.
    const std::uintmax_t full_size = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, full_size - kPageBytes);
    expect_cold_error([&] { (void)ColdFile::open(path, open_opts); },
                      ColdErrorCode::size_mismatch, "truncated payload size");
    std::filesystem::resize_file(path, full_size);
    patch_file(path, 0, original_header);
    {
        ColdFile f = ColdFile::open(path, open_opts);
        check(f.capacity_bytes() == 8u * kPageBytes, "reopen after restore");
    }

    // Tiny / non-cold files => bad_header; missing file => io_error.
    const auto tiny = dir / "tiny.cold";
    write_file_all(tiny, std::vector<std::uint8_t>{'n', 'o', 't'});
    expect_cold_error([&] { (void)ColdFile::open(tiny, open_opts); },
                      ColdErrorCode::bad_header, "tiny file");
    const auto zeros = dir / "zeros.cold";
    write_file_all(zeros, std::vector<std::uint8_t>(kHdrSize, 0u));
    expect_cold_error([&] { (void)ColdFile::open(zeros, open_opts); },
                      ColdErrorCode::bad_header, "zero header");
    expect_cold_error([&] { (void)ColdFile::open(dir / "missing.cold", open_opts); },
                      ColdErrorCode::io_error, "missing file");

    // Invalid options.
    ColdFileOptions bad = create_opts;
    bad.capacity_bytes = 0;
    expect_exception<std::invalid_argument>(
        [&] { (void)ColdFile::create(dir / "bad0.cold", bad); }, "zero capacity");
    bad.capacity_bytes = 4u * kPageBytes + 1u;
    expect_exception<std::invalid_argument>(
        [&] { (void)ColdFile::create(dir / "bad1.cold", bad); }, "unaligned capacity");
    bad = create_opts;
    bad.max_inflight = 0;
    expect_exception<std::invalid_argument>(
        [&] { (void)ColdFile::create(dir / "bad2.cold", bad); }, "zero max_inflight create");
    expect_exception<std::invalid_argument>(
        [&] { (void)ColdFile::open(path, bad); }, "zero max_inflight open");
}

void test_byte_exact_roundtrip(const std::filesystem::path& dir) {
    const auto path = dir / "exact.cold";
    ColdFileOptions opts;
    opts.max_inflight = 4;
    opts.capacity_bytes = 32u * kPageBytes;
    opts.generation = 0x1122334455667788ull;
    ColdFile f = ColdFile::create(path, opts);

    // Page 0 carries every byte value 0..255 four times over.
    AlignedBuffer all_bytes(kPageBytes);
    for (std::size_t i = 0; i < kPageBytes; ++i)
        all_bytes.data()[i] = static_cast<std::uint8_t>(i & 0xFFu);
    AlignedBuffer multi(4u * kPageBytes);
    fill_pattern(multi.data(), 2u * kPageBytes, multi.size());
    AlignedBuffer tail(kPageBytes);
    fill_pattern(tail.data(), 31u * kPageBytes, tail.size());

    const Submitted s0 = submit_checked(f, true, 0, std::move(all_bytes), "write page 0");
    const Submitted s1 =
        submit_checked(f, true, 2u * kPageBytes, std::move(multi), "write 4 pages");
    const Submitted s2 =
        submit_checked(f, true, 31u * kPageBytes, std::move(tail), "write tail page");
    check(f.outstanding() == 3 && f.in_flight() <= 3, "three writes outstanding");

    std::unordered_map<ColdRequestId, Submitted> writes;
    writes.emplace(s0.id, s0);
    writes.emplace(s1.id, s1);
    writes.emplace(s2.id, s2);
    for (int i = 0; i < 3; ++i) {
        ColdCompletion c;
        check(f.wait(c), "wait write");
        const auto it = writes.find(c.id);
        check(it != writes.end(), "unexpected write completion id");
        const Submitted expected = it->second;
        writes.erase(it);
        check(c.status.code == ColdErrorCode::ok,
              "write status " + std::string(to_string(c.status.code)) +
                  " os=" + std::to_string(c.status.os_error));
        check(c.status.bytes_transferred == expected.size && c.bytes == expected.size,
              "write transferred count");
        check(c.op == ColdOp::write && c.offset == expected.offset &&
                  c.generation == opts.generation,
              "write completion identity");
        check(c.buffer.data() == expected.ptr && c.buffer.size() == expected.size,
              "write completion returns the exact submitted buffer");
    }
    check(f.outstanding() == 0 && f.in_flight() == 0, "writes drained");
    ColdCompletion none;
    check(!f.poll(none), "poll returns nothing when drained");

    // Read back the 4-page span byte for byte.
    {
        const Submitted s =
            submit_checked(f, false, 2u * kPageBytes, AlignedBuffer(4u * kPageBytes),
                           "read 4 pages");
        ColdCompletion c;
        check(f.wait(c), "wait read 4 pages");
        check(c.id == s.id && c.op == ColdOp::read && c.offset == s.offset &&
                  c.bytes == s.size && c.status.code == ColdErrorCode::ok &&
                  c.status.bytes_transferred == s.size,
              "read 4 pages completion");
        check(c.buffer.data() == s.ptr && c.buffer.size() == s.size,
              "read returns the exact submitted buffer");
        check_pattern(c.buffer.data(), s.offset, s.size, "4-page read bytes");
    }
    // Page 0: all 256 byte values survive verbatim.
    {
        const Submitted s =
            submit_checked(f, false, 0, AlignedBuffer(kPageBytes), "read page 0");
        ColdCompletion c;
        check(f.wait(c), "wait read page 0");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok && c.bytes == kPageBytes &&
                  c.status.bytes_transferred == kPageBytes,
              "page 0 read completion");
        for (std::size_t i = 0; i < kPageBytes; ++i) {
            const std::uint8_t want = static_cast<std::uint8_t>(i & 0xFFu);
            if (c.buffer.data()[i] != want) {
                throw std::runtime_error("all-bytes round trip mismatch at byte " +
                                         std::to_string(i));
            }
        }
    }
    // Tail page.
    {
        const Submitted s =
            submit_checked(f, false, 31u * kPageBytes, AlignedBuffer(kPageBytes),
                           "read tail page");
        ColdCompletion c;
        check(f.wait(c), "wait read tail page");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "tail read ok");
        check_pattern(c.buffer.data(), 31u * kPageBytes, kPageBytes, "tail page bytes");
    }
    // Overwrite page 0 and confirm the new bytes replace the old ones exactly.
    {
        AlignedBuffer b(kPageBytes);
        for (std::size_t i = 0; i < kPageBytes; ++i)
            b.data()[i] = static_cast<std::uint8_t>(0xFFu - (i & 0xFFu));
        const Submitted s = submit_checked(f, true, 0, std::move(b), "overwrite page 0");
        ColdCompletion c;
        check(f.wait(c), "wait overwrite");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok && c.buffer.data() == s.ptr,
              "overwrite completion");
    }
    {
        const Submitted s =
            submit_checked(f, false, 0, AlignedBuffer(kPageBytes), "read overwritten page");
        ColdCompletion c;
        check(f.wait(c), "wait read overwritten");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "overwritten read ok");
        for (std::size_t i = 0; i < kPageBytes; ++i) {
            const std::uint8_t want = static_cast<std::uint8_t>(0xFFu - (i & 0xFFu));
            if (c.buffer.data()[i] != want) {
                throw std::runtime_error("overwrite round trip mismatch at byte " +
                                         std::to_string(i));
            }
        }
    }
    // Misaligned and out-of-range requests are rejected by precondition and
    // must not consume capacity.
    expect_exception<std::invalid_argument>(
        [&] { (void)f.try_read(512, AlignedBuffer(kPageBytes)); }, "misaligned read offset");
    expect_exception<std::invalid_argument>(
        [&] { (void)f.try_write(4095, AlignedBuffer(kPageBytes)); },
        "misaligned write offset");
    expect_exception<std::out_of_range>(
        [&] { (void)f.try_read(32u * kPageBytes, AlignedBuffer(kPageBytes)); },
        "read at capacity");
    expect_exception<std::out_of_range>(
        [&] { (void)f.try_read(31u * kPageBytes, AlignedBuffer(2u * kPageBytes)); },
        "read spanning past capacity");
    expect_exception<std::out_of_range>(
        [&] { (void)f.try_write(31u * kPageBytes, AlignedBuffer(2u * kPageBytes)); },
        "write spanning past capacity");
    check(f.outstanding() == 0 && f.in_flight() == 0,
          "failed preconditions do not consume capacity");
    check(f.flush().code == ColdErrorCode::ok, "flush after writes");
}

void test_bounded_concurrency(const std::filesystem::path& dir) {
    const auto path = dir / "bounded.cold";
    ColdFileOptions opts;
    opts.max_inflight = 2;
    opts.capacity_bytes = 16u * kPageBytes;
    opts.generation = 9;
    ColdFile f = ColdFile::create(path, opts);

    {
        AlignedBuffer b(kPageBytes);
        fill_pattern(b.data(), 0, kPageBytes);
        const Submitted s = submit_checked(f, true, 0, std::move(b), "seed write");
        ColdCompletion c;
        check(f.wait(c), "wait seed write");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "seed write ok");
    }
    check(f.outstanding() == 0, "seed drained");

    AlignedBuffer b1(kPageBytes);
    const std::uint8_t* const p1 = b1.data();
    const Submitted s1 = submit_checked(f, false, 0, std::move(b1), "read 1");
    AlignedBuffer b2(kPageBytes);
    const std::uint8_t* const p2 = b2.data();
    const Submitted s2 = submit_checked(f, false, 0, std::move(b2), "read 2");
    check(s1.id != s2.id, "request ids unique");
    check(f.outstanding() == 2, "two outstanding requests");
    check(f.in_flight() <= 2, "in_flight bounded by max_inflight");

    AlignedBuffer b3(kPageBytes);
    const std::uint8_t* const p3 = b3.data();
    ColdSubmission rejected = f.try_read(0, std::move(b3));
    check(!rejected && rejected.id == 0, "third submit rejected at capacity");
    check(rejected.status.code == ColdErrorCode::busy && rejected.status.os_error == 0,
          "rejected status is busy");
    check(rejected.buffer.data() == p3 && rejected.buffer.size() == kPageBytes,
          "rejected submission returns buffer intact");
    check(f.outstanding() == 2, "rejection did not change occupancy");

    ColdCompletion first;
    check(f.wait(first), "wait first completion");
    check(first.status.code == ColdErrorCode::ok && first.status.bytes_transferred == kPageBytes,
          "first completion ok");
    const std::uint8_t* const first_ptr = first.buffer.data();
    check(first_ptr == (first.id == s1.id ? p1 : p2), "first completion buffer ownership");
    check(f.outstanding() == 1, "capacity slot freed by reaping");

    ColdSubmission again = f.try_read(0, std::move(rejected.buffer));
    check(static_cast<bool>(again), "submit accepted after reaping a slot");
    check(again.id != 0 && again.id != first.id && again.id != s1.id && again.id != s2.id,
          "new unique request id");

    // Map every outstanding id to the buffer it must return.
    std::unordered_map<ColdRequestId, const std::uint8_t*> expected_ptr;
    std::size_t outstanding_expected = 0;
    for (const ColdRequestId id : {s1.id, s2.id}) {
        if (id != first.id) {
            expected_ptr.emplace(id, id == s1.id ? p1 : p2);
            ++outstanding_expected;
        }
    }
    check(expected_ptr.size() == 1, "one remaining original request");
    expected_ptr.emplace(again.id, p3);
    ++outstanding_expected;
    check(outstanding_expected == 2 && f.outstanding() == 2, "two requests outstanding again");

    std::unordered_set<ColdRequestId> seen;
    seen.insert(first.id);
    for (int i = 0; i < 2; ++i) {
        ColdCompletion c;
        check(f.wait(c), "wait remaining completion");
        check(c.status.code == ColdErrorCode::ok && c.bytes == kPageBytes && c.offset == 0,
              "remaining read ok");
        const auto it = expected_ptr.find(c.id);
        check(it != expected_ptr.end(), "unexpected remaining completion id");
        check(c.buffer.data() == it->second && c.buffer.size() == kPageBytes,
              "remaining completion buffer ownership");
        check(reinterpret_cast<std::uintptr_t>(c.buffer.data()) % kPageBytes == 0,
              "returned buffer is aligned");
        expected_ptr.erase(it);
        seen.insert(c.id);
    }
    check(seen.size() == 3 && seen.count(s1.id) && seen.count(s2.id) && seen.count(again.id),
          "exactly one completion per accepted request");
    check(f.outstanding() == 0 && f.in_flight() == 0, "all requests reclaimed");
    ColdCompletion none;
    check(!f.poll(none), "poll empty after drain");

    // poll() reaps a ready completion without blocking and frees its slot.
    {
        const Submitted s = submit_checked(f, false, 0, AlignedBuffer(kPageBytes),
                                           "poll-ready read");
        ColdCompletion c;
        bool got = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!got && std::chrono::steady_clock::now() < deadline) {
            got = f.poll(c);
            if (!got) std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        check(got, "poll did not observe a completed request before timeout");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok &&
                  c.status.bytes_transferred == kPageBytes && c.buffer.data() == s.ptr,
              "poll-returned completion identity");
        check(f.outstanding() == 0, "poll reaping frees the in-flight slot");
        check(!f.poll(c), "second poll finds nothing");
    }
}

void test_cancel_and_reclaim(const std::filesystem::path& dir) {
    const auto path = dir / "cancel.cold";
    const std::size_t big_size = 32u * 1024u * 1024u;
    ColdFileOptions opts;
    opts.max_inflight = 3;
    opts.capacity_bytes = big_size;
    opts.generation = 5;
#if !defined(_WIN32)
    // Hold the lone POSIX worker in a large pread so the two small requests stay
    // queued; cancelling them then deterministically ends them as cancelled.
    opts.worker_threads = 1;
#endif
    ColdFile f = ColdFile::create(path, opts);

    AlignedBuffer big(big_size);
    const std::uint8_t* const p_big = big.data();
    const Submitted s1 = submit_checked(f, false, 0, std::move(big), "cancel big read");
    AlignedBuffer small1(kPageBytes);
    const std::uint8_t* const p2 = small1.data();
    const Submitted s2 = submit_checked(f, false, 0, std::move(small1), "cancel queued read 2");
    AlignedBuffer small2(kPageBytes);
    const std::uint8_t* const p3 = small2.data();
    const Submitted s3 =
        submit_checked(f, false, kPageBytes, std::move(small2), "cancel queued read 3");
    check(f.outstanding() == 3, "three requests outstanding before cancel");

    const bool cancelled_big = f.cancel(s1.id);
    const bool cancelled_2 = f.cancel(s2.id);
    const bool cancelled_3 = f.cancel(s3.id);
    (void)cancelled_big;  // may legitimately race with a fast kernel completion
#if !defined(_WIN32)
    check(cancelled_2 && cancelled_3, "queued POSIX requests accept cancel intent");
#endif

    struct Expected {
        const std::uint8_t* ptr = nullptr;
        std::size_t size = 0;
    };
    std::unordered_map<ColdRequestId, Expected> expected;
    expected.emplace(s1.id, Expected{p_big, big_size});
    expected.emplace(s2.id, Expected{p2, kPageBytes});
    expected.emplace(s3.id, Expected{p3, kPageBytes});

    std::unordered_set<ColdRequestId> seen;
    for (int i = 0; i < 3; ++i) {
        ColdCompletion c;
        check(f.wait(c), "wait cancelled batch");
        const auto it = expected.find(c.id);
        check(it != expected.end() && !seen.count(c.id),
              "completion matches an outstanding cancelled request");
        seen.insert(c.id);
        check(c.status.code == ColdErrorCode::ok || c.status.code == ColdErrorCode::cancelled,
              "terminal status must be ok or cancelled, got " +
                  std::string(to_string(c.status.code)));
#if !defined(_WIN32)
        if ((c.id == s2.id && cancelled_2) || (c.id == s3.id && cancelled_3)) {
            check(c.status.code == ColdErrorCode::cancelled,
                  "queued request with recorded cancel intent must finish cancelled");
        }
#endif
        check(c.buffer.data() == it->second.ptr && c.buffer.size() == it->second.size,
              "cancelled/finished request returns its exact buffer");
        if (c.status.code == ColdErrorCode::ok)
            check(c.status.bytes_transferred == c.bytes, "ok cancellation-race transfer complete");
    }
    check(seen.size() == 3 && f.outstanding() == 0 && f.in_flight() == 0,
          "all cancelled requests reclaimed");
    check(!f.cancel(s1.id) && !f.cancel(0) &&
              !f.cancel(std::numeric_limits<ColdRequestId>::max()),
          "cancel of completed or unknown id returns false");

    {
        AlignedBuffer probe(kPageBytes);
        const std::uint8_t* const p_probe = probe.data();
        const Submitted sp =
            submit_checked(f, false, 0, std::move(probe), "read after cancellation");
        check(sp.id > s3.id, "request ids increase");
        ColdCompletion c;
        check(f.wait(c), "wait post-cancel read");
        check(c.id == sp.id && c.status.code == ColdErrorCode::ok &&
                  c.buffer.data() == p_probe,
              "file works after cancellation reclamation");
    }
    f.close();

    // cancel_all: every accepted request still yields one terminal completion.
    const auto path2 = dir / "cancel_all.cold";
    ColdFileOptions opts2 = opts;
    opts2.max_inflight = 4;
    ColdFile f2 = ColdFile::create(path2, opts2);
    std::unordered_set<ColdRequestId> ids;
    for (int i = 0; i < 4; ++i) {
        AlignedBuffer b(kPageBytes);
        const Submitted s =
            submit_checked(f2, false, static_cast<std::uint64_t>(i) * kPageBytes,
                           std::move(b), "cancel_all read");
        ids.insert(s.id);
    }
    const std::size_t asked = f2.cancel_all();
    check(asked <= 4, "cancel_all count bounded");
    std::unordered_set<ColdRequestId> got;
    while (f2.outstanding() > 0) {
        ColdCompletion c;
        check(f2.wait(c), "wait cancel_all completion");
        check(ids.count(c.id) != 0 && got.count(c.id) == 0, "cancel_all unique completion");
        check(c.status.code == ColdErrorCode::ok || c.status.code == ColdErrorCode::cancelled,
              "cancel_all terminal status");
        check(static_cast<bool>(c.buffer) && c.buffer.size() == kPageBytes,
              "cancel_all returns buffer");
        got.insert(c.id);
    }
    check(got.size() == 4 && f2.outstanding() == 0 && f2.cancel_all() == 0,
          "cancel_all drained all requests");
}

void test_short_read_failure(const std::filesystem::path& dir) {
    const auto path = dir / "short.cold";
    ColdFileOptions opts;
    opts.max_inflight = 2;
    opts.capacity_bytes = 8u * kPageBytes;
    opts.generation = 3;
    ColdFile f = ColdFile::create(path, opts);

    for (std::uint64_t page = 0; page < 2; ++page) {
        AlignedBuffer b(kPageBytes);
        fill_pattern(b.data(), page * kPageBytes, kPageBytes);
        const Submitted s = submit_checked(f, true, page * kPageBytes, std::move(b),
                                           "short-read seed write");
        ColdCompletion c;
        check(f.wait(c), "wait seed write");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "seed write ok");
    }

    // Truncate the payload to 2 pages while the handle remains open.
    std::error_code ec;
    std::filesystem::resize_file(
        path, static_cast<std::uintmax_t>(kColdHeaderBytes + 2u * kPageBytes), ec);
    check(!ec, "resize_file truncate failed: " + ec.message());

    // The surviving page still reads byte-exact.
    {
        const Submitted s = submit_checked(f, false, kPageBytes, AlignedBuffer(kPageBytes),
                                           "read surviving page");
        ColdCompletion c;
        check(f.wait(c), "wait surviving page");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok &&
                  c.status.bytes_transferred == kPageBytes,
              "surviving page read ok");
        check_pattern(c.buffer.data(), kPageBytes, kPageBytes, "surviving page bytes");
    }
    // A read starting at EOF must fail as short_read, never succeed with zeros.
    {
        const Submitted s = submit_checked(f, false, 2u * kPageBytes, AlignedBuffer(kPageBytes),
                                           "read at EOF");
        ColdCompletion c;
        check(f.wait(c), "wait read at EOF");
        check(c.id == s.id && c.op == ColdOp::read && c.offset == 2u * kPageBytes,
              "read at EOF completion identity");
        check(c.status.code == ColdErrorCode::short_read,
              "EOF read must be short_read, got " + std::string(to_string(c.status.code)) +
                  " os=" + std::to_string(c.status.os_error));
        check(c.status.bytes_transferred <= kPageBytes, "short read transfer count sane");
        check(static_cast<bool>(c.buffer) && c.buffer.size() == kPageBytes,
              "short read completion returns buffer");
    }
    // A read spanning EOF also fails as short_read.
    {
        const Submitted s =
            submit_checked(f, false, kPageBytes, AlignedBuffer(2u * kPageBytes),
                           "read spanning EOF");
        ColdCompletion c;
        check(f.wait(c), "wait read spanning EOF");
        check(c.id == s.id && c.status.code == ColdErrorCode::short_read,
              "spanning EOF read must be short_read, got " +
                  std::string(to_string(c.status.code)) + " os=" +
                  std::to_string(c.status.os_error));
        check(c.status.bytes_transferred <= 2u * kPageBytes,
              "spanning short read transfer count sane");
        check(static_cast<bool>(c.buffer) && c.buffer.size() == 2u * kPageBytes,
              "spanning short read returns buffer");
    }
    check(f.outstanding() == 0 && f.in_flight() == 0, "short-read failures release capacity");
    // The handle stays usable after short-read failures.
    {
        const Submitted s =
            submit_checked(f, false, 0, AlignedBuffer(kPageBytes), "read after short read");
        ColdCompletion c;
        check(f.wait(c), "wait read after short read");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "read after short read ok");
        check_pattern(c.buffer.data(), 0, kPageBytes, "page 0 bytes after short read");
    }
}

void test_close_and_reopen(const std::filesystem::path& dir) {
    const auto path = dir / "close.cold";
    ColdFileOptions opts;
    opts.max_inflight = 2;
    opts.capacity_bytes = 4u * kPageBytes;
    opts.generation = 11;
    {
        ColdFile f = ColdFile::create(path, opts);
        {
            AlignedBuffer b(kPageBytes);
            fill_pattern(b.data(), 0, kPageBytes);
            const Submitted s = submit_checked(f, true, 0, std::move(b), "close seed write");
            ColdCompletion c;
            check(f.wait(c), "wait close seed");
            check(c.id == s.id && c.status.code == ColdErrorCode::ok, "close seed ok");
        }
        ColdSubmission a = f.try_read(0, AlignedBuffer(kPageBytes));
        ColdSubmission b = f.try_read(0, AlignedBuffer(kPageBytes));
        check(static_cast<bool>(a) && static_cast<bool>(b), "two pending reads before close");
        check(f.outstanding() == 2, "two outstanding before close");
        f.close();
        check(f.closed() && f.outstanding() == 0 && f.in_flight() == 0,
              "close drains and discards pending completions");
        ColdCompletion c;
        check(!f.poll(c), "poll after close returns false");
        check(!f.wait(c), "wait after close returns false");
        AlignedBuffer buf(kPageBytes);
        const std::uint8_t* const p = buf.data();
        ColdSubmission rej = f.try_read(0, std::move(buf));
        check(!rej && rej.id == 0 && rej.status.code == ColdErrorCode::closed,
              "submit after close rejected as closed");
        check(rej.buffer.data() == p && rej.buffer.size() == kPageBytes,
              "closed rejection returns buffer intact");
        check(f.flush().code == ColdErrorCode::closed, "flush after close returns closed");
        check(!f.cancel(a.id) && !f.cancel(b.id), "cancel after close returns false");
        f.close();
        check(f.closed(), "close is idempotent");
    }

    ColdFileOptions reopen = opts;
    reopen.expected_generation = 11;
    ColdFile g = ColdFile::open(path, reopen);
    check(g.capacity_bytes() == 4u * kPageBytes && g.generation() == 11 && !g.closed(),
          "reopen after close");
    {
        const Submitted s =
            submit_checked(g, false, 0, AlignedBuffer(kPageBytes), "read after reopen");
        ColdCompletion c;
        check(g.wait(c), "wait read after reopen");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "read after reopen ok");
        check_pattern(c.buffer.data(), 0, kPageBytes, "bytes preserved across close/reopen");
    }

    // Destruction with a pending request must drain safely.
    {
        ColdFile h = ColdFile::open(path, reopen);
        ColdSubmission p = h.try_read(0, AlignedBuffer(kPageBytes));
        check(static_cast<bool>(p), "submit before destructor");
    }

    // Move semantics: ownership transfers, moved-from object is inert.
    ColdFile moved_from = ColdFile::open(path, reopen);
    ColdFile moved_to = std::move(moved_from);
    check(moved_to.capacity_bytes() == 4u * kPageBytes && moved_to.generation() == 11,
          "moved-to file preserves geometry");
    ColdCompletion none;
    check(moved_from.capacity_bytes() == 0 && moved_from.closed() && !moved_from.wait(none),
          "moved-from ColdFile is inert");
    moved_to.close();
}

void test_multithreaded_roundtrip(const std::filesystem::path& dir) {
    const auto path = dir / "stress.cold";
    ColdFileOptions opts;
    opts.max_inflight = 8;
    opts.capacity_bytes = 64u * kPageBytes;
    opts.generation = 21;
    ColdFile f = ColdFile::create(path, opts);

    // Pre-fill pages [0, 32) with deterministic content.
    for (std::uint64_t page = 0; page < 32; ++page) {
        for (;;) {
            AlignedBuffer b(kPageBytes);
            fill_pattern(b.data(), page * kPageBytes, kPageBytes);
            ColdSubmission s = f.try_write(page * kPageBytes, std::move(b));
            if (static_cast<bool>(s)) {
                ColdCompletion c;
                check(f.wait(c), "prefill wait");
                check(c.id == s.id && c.status.code == ColdErrorCode::ok, "prefill write ok");
                break;
            }
            check(s.status.code == ColdErrorCode::busy, "prefill unexpected rejection");
            std::this_thread::yield();
        }
    }
    check(f.outstanding() == 0, "prefill drained");

    constexpr int kThreads = 4;
    constexpr int kOpsPerThread = 48;  // 32 reads of pre-filled pages + 16 writes to owned pages
    constexpr int kTotalOps = kThreads * kOpsPerThread;
    struct Expected {
        ColdOp op = ColdOp::read;
        std::uint64_t offset = 0;
        std::size_t bytes = 0;
    };
    std::mutex mu;
    std::condition_variable pending_cv;
    std::unordered_map<ColdRequestId, Expected> pending;
    std::atomic<int> completed{0};
    std::atomic<bool> failed{false};
    std::string failure;

    auto fail = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lock(mu);
        if (!failed.exchange(true)) failure = msg;
        pending_cv.notify_all();
    };

    auto consumer = [&] {
        for (;;) {
            if (failed.load()) return;
            if (completed.load() >= kTotalOps) return;
            ColdCompletion c;
            if (!f.wait(c)) {
                fail("consumer wait returned false");
                return;
            }
            Expected exp;
            {
                std::unique_lock<std::mutex> lock(mu);
                pending_cv.wait(lock, [&] { return pending.count(c.id) != 0 || failed.load(); });
                if (failed.load()) return;
                const auto it = pending.find(c.id);
                if (it == pending.end()) {
                    fail("unknown completion id");
                    return;
                }
                exp = it->second;
                pending.erase(it);
            }
            if (c.status.code != ColdErrorCode::ok) {
                fail("stress op failed: " + std::string(to_string(c.status.code)) +
                     " os=" + std::to_string(c.status.os_error));
                return;
            }
            if (c.op != exp.op || c.offset != exp.offset || c.bytes != exp.bytes) {
                fail("stress completion identity mismatch");
                return;
            }
            if (exp.op == ColdOp::read) {
                if (!c.buffer || c.buffer.size() != exp.bytes) {
                    fail("stress read completion buffer missing or wrong size");
                    return;
                }
                for (std::size_t i = 0; i < exp.bytes; ++i) {
                    if (c.buffer.data()[i] != pattern_byte(exp.offset + i)) {
                        fail("stress read byte mismatch at " +
                             std::to_string(exp.offset + static_cast<std::uint64_t>(i)));
                        return;
                    }
                }
            }
            ++completed;
        }
    };

    std::thread consumer_thread(consumer);
    std::vector<std::thread> producers;
    producers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        producers.emplace_back([&, t] {
            for (int i = 0; i < kOpsPerThread; ++i) {
                if (failed.load()) return;
                const bool is_write = i >= 32;
                std::uint64_t offset = 0;
                if (is_write) {
                    const std::uint64_t page =
                        32u + static_cast<std::uint64_t>(t) * 8u +
                        static_cast<std::uint64_t>((i - 32) % 8);
                    offset = page * kPageBytes;
                } else {
                    const std::uint64_t seed =
                        static_cast<std::uint64_t>(t * 131 + i * 17 + 5);
                    offset = (seed % 32u) * kPageBytes;
                }
                AlignedBuffer b(kPageBytes);
                fill_pattern(b.data(), offset, kPageBytes);
                ColdSubmission s;
                for (;;) {
                    s = is_write ? f.try_write(offset, std::move(b))
                                 : f.try_read(offset, std::move(b));
                    if (s || s.status.code != ColdErrorCode::busy) break;
                    if (failed.load()) return;
                    b = std::move(s.buffer);
                    std::this_thread::yield();
                }
                if (!s) {
                    fail("stress submit rejected: " + std::string(to_string(s.status.code)));
                    return;
                }
                {
                    std::lock_guard<std::mutex> lock(mu);
                    pending.emplace(s.id,
                                    Expected{is_write ? ColdOp::write : ColdOp::read, offset,
                                             kPageBytes});
                    pending_cv.notify_all();
                }
            }
        });
    }
    for (std::thread& th : producers) th.join();
    if (failed.load()) f.close();  // unblock consumer if it is still waiting
    consumer_thread.join();
    if (failed.load()) throw std::runtime_error(failure);
    check(completed.load() == kTotalOps, "stress completed operation count");
    check(f.outstanding() == 0 && f.in_flight() == 0, "stress requests drained");
    {
        std::lock_guard<std::mutex> lock(mu);
        check(pending.empty(), "stress pending map empty");
    }

    // Verify each page written by the producers survived untouched.
    for (std::uint64_t page = 32; page < 64; ++page) {
        const Submitted s = submit_checked(f, false, page * kPageBytes, AlignedBuffer(kPageBytes),
                                           "verify written page");
        ColdCompletion c;
        check(f.wait(c), "wait verify written page");
        check(c.id == s.id && c.status.code == ColdErrorCode::ok, "verify written page ok");
        check_pattern(c.buffer.data(), page * kPageBytes, kPageBytes, "verify written page bytes");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path base =
        argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path(".work/kv-cold");
    int failures = 0;
    auto run = [&](const char* name, const std::function<void()>& fn) {
        try {
            fn();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception& e) {
            ++failures;
            std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
        }
    };

    try {
        TempDir temp(base);
        run("layout_crc_alignment", [&] { test_layout_and_crc(); });
        run("aligned_buffer_lifecycle", [&] { test_aligned_buffer(); });
        run("header_version_geometry", [&] { test_header_version_and_geometry(temp.path); });
        run("byte_exact_roundtrip", [&] { test_byte_exact_roundtrip(temp.path); });
        run("bounded_concurrency", [&] { test_bounded_concurrency(temp.path); });
        run("cancel_and_reclaim", [&] { test_cancel_and_reclaim(temp.path); });
        run("short_read_failure", [&] { test_short_read_failure(temp.path); });
        run("close_reopen_move", [&] { test_close_and_reopen(temp.path); });
        run("multithreaded_roundtrip", [&] { test_multithreaded_roundtrip(temp.path); });
    } catch (const std::exception& e) {
        std::cout << "[FAIL] harness: " << e.what() << "\n";
        return 1;
    }
    if (failures == 0) {
        std::cout << "all 9 cold-tier contract tests passed\n";
        return 0;
    }
    std::cout << failures << " cold-tier contract test(s) failed\n";
    return 1;
}
