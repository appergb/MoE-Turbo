// verification/ple/transfer/tests/ple_transfer_tests.cpp - pure + file-backed tests.
//
// No framework dependency. Synthetic fixtures are written only under --tmp
// (or $PLE_TRANSFER_TMP / the OS temp dir) and removed afterwards unless
// PLE_TRANSFER_KEEP_TMP=1. Real weight files are never touched by this test.
#include "benchmark.hpp"
#include "cli.hpp"
#include "direct_reader.hpp"
#include "native_reader.hpp"
#include "plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace plet = moe_turbo::ple::transfer;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

std::string path_utf8(const fs::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(u8.begin(), u8.end());
}

uint8_t table_row_byte(uint32_t row, uint32_t col) {
    uint64_t z = (static_cast<uint64_t>(row) + 1ull) * 0x9E3779B97F4A7C15ull;
    z ^= (static_cast<uint64_t>(col) + 0x9E3779B9ull) * 0xBF58476D1CE4E5B9ull;
    z ^= z >> 30;
    z *= 0xBF58476D1CE4E5B9ull;
    z ^= z >> 27;
    z *= 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<uint8_t>(z >> 56);
}

uint8_t file_byte(uint64_t offset) {
    uint64_t z = offset + 0xD1B54A32D192ED03ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint8_t>((z ^ (z >> 31)) >> 56);
}

fs::path make_test_dir(const fs::path& root, const std::string& name) {
    const fs::path dir = root / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    check(!ec, "cannot create test dir " + path_utf8(dir) + ": " + ec.message());
    return dir;
}

void create_table_fixture(const fs::path& path, uint32_t table_offset, uint32_t table_rows, uint32_t row_bytes,
                          uint64_t* out_size) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(f), "cannot create fixture " + path_utf8(path));
    if (table_offset != 0) {
        std::vector<uint8_t> header(table_offset, 0xAB);
        f.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    }
    std::vector<uint8_t> chunk;
    const uint32_t rows_per_chunk = 256;
    chunk.reserve(static_cast<size_t>(rows_per_chunk) * row_bytes);
    for (uint32_t r = 0; r < table_rows; ++r) {
        for (uint32_t c = 0; c < row_bytes; ++c) chunk.push_back(table_row_byte(r, c));
        if ((r + 1) % rows_per_chunk == 0 || r + 1 == table_rows) {
            f.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
            chunk.clear();
            check(static_cast<bool>(f), "fixture write failed for " + path_utf8(path));
        }
    }
    f.close();
    check(static_cast<bool>(f), "fixture close failed for " + path_utf8(path));
    if (out_size != nullptr) {
        *out_size = static_cast<uint64_t>(table_offset) + static_cast<uint64_t>(table_rows) * row_bytes;
    }
}

void create_pattern_file(const fs::path& path, uint64_t size) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(f), "cannot create pattern fixture " + path_utf8(path));
    std::vector<uint8_t> chunk(1u << 16);
    uint64_t done = 0;
    while (done < size) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), size - done));
        for (size_t i = 0; i < n; ++i) chunk[i] = file_byte(done + static_cast<uint64_t>(i));
        f.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(n));
        check(static_cast<bool>(f), "pattern fixture write failed");
        done += n;
    }
    f.close();
    check(static_cast<bool>(f), "pattern fixture close failed");
}

std::vector<uint32_t> make_fixture_rows(uint32_t table_offset, uint32_t table_rows, uint32_t row_bytes,
                                        uint64_t count, uint64_t seed) {
    plet::WorkloadSpec spec;
    spec.table_rows = table_rows;
    spec.rows = count;
    spec.seed = seed;
    spec.sort_rows = true;
    std::vector<uint32_t> rows = plet::generate_rows(spec);
    rows.push_back(0);
    rows.push_back(table_rows - 1);
    if (table_rows > 1) rows.push_back(table_rows - 2);
    rows.push_back(rows[rows.size() / 2]);
    rows.push_back(rows.front());
    uint32_t added = 0;
    for (uint32_t r = 0; r < table_rows && added < 16; ++r) {
        const uint64_t at = static_cast<uint64_t>(table_offset) + static_cast<uint64_t>(r) * row_bytes;
        if (at / plet::kPageBytes != (at + row_bytes - 1) / plet::kPageBytes) {
            rows.push_back(r);
            rows.push_back(r);
            ++added;
        }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

void verify_rows_against_pattern(const std::vector<uint32_t>& rows, uint32_t row_bytes,
                                 const std::vector<uint8_t>& out) {
    check(out.size() == rows.size() * static_cast<size_t>(row_bytes), "output size mismatch");
    for (size_t i = 0; i < rows.size(); ++i) {
        for (uint32_t c = 0; c < row_bytes; ++c) {
            const uint8_t want = table_row_byte(rows[i], c);
            const uint8_t got = out[i * row_bytes + c];
            if (got != want) {
                throw std::runtime_error("row output mismatch at input row " + std::to_string(i) + " table row " +
                                         std::to_string(rows[i]) + " column " + std::to_string(c));
            }
        }
    }
}

plet::PagePlan make_plan(const std::vector<uint32_t>& rows, uint64_t table_offset, uint32_t row_bytes) {
    plet::PagePlan plan;
    std::string err;
    check(plet::build_plan(rows, table_offset, row_bytes, plan, err), "build_plan failed: " + err);
    check(plet::validate_plan(plan, err), "validate_plan failed: " + err);
    return plan;
}

void test_deterministic_rows() {
    plet::WorkloadSpec spec;
    spec.table_rows = 1000;
    spec.rows = 5000;
    spec.seed = 12345;
    spec.sort_rows = false;
    const std::vector<uint32_t> a = plet::generate_rows(spec);
    const std::vector<uint32_t> b = plet::generate_rows(spec);
    check(a.size() == 5000, "row count");
    check(a == b, "same seed must produce identical rows");
    for (const uint32_t r : a) check(r < 1000, "row index out of range");
    std::vector<uint32_t> sorted_copy = a;
    std::sort(sorted_copy.begin(), sorted_copy.end());
    spec.sort_rows = true;
    const std::vector<uint32_t> sorted = plet::generate_rows(spec);
    check(sorted == sorted_copy, "sort_rows must sort the same generated rows");
    check(std::is_sorted(sorted.begin(), sorted.end()), "sorted rows ascending");
    bool has_duplicate = false;
    for (size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i] == sorted[i - 1]) {
            has_duplicate = true;
            break;
        }
    }
    check(has_duplicate, "5000 draws from 1000 rows should include duplicates");
    spec.seed = 54321;
    spec.sort_rows = false;
    const std::vector<uint32_t> other = plet::generate_rows(spec);
    check(other != a, "different seed should change rows");
    plet::WorkloadSpec zero_rows = spec;
    zero_rows.rows = 0;
    check(plet::generate_rows(zero_rows).empty(), "zero rows => empty");
    plet::WorkloadSpec zero_table = spec;
    zero_table.table_rows = 0;
    check(plet::generate_rows(zero_table).empty(), "zero table rows => empty");
}

void test_plan_grouping() {
    // Same aligned start page, three rows.
    {
        const plet::PagePlan p = make_plan({0, 1, 2}, 192, 90);
        check(p.jobs.size() == 1, "three rows on page 0 => one job");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 4096, "page 0 job");
        check(p.uses.size() == 3 && p.uses[0].in_page == 192 && p.uses[1].in_page == 282 &&
                  p.uses[2].in_page == 372,
              "row offsets in page");
        check(p.total_bytes == 4096 && p.dedup_rows == 2 && p.cross_page_jobs == 0, "page 0 counters");
    }
    // Row 43 starts at 192 + 43*90 = 4062 and crosses into page 1.
    {
        const plet::PagePlan p = make_plan({43}, 192, 90);
        check(p.jobs.size() == 1, "one crossing row => one job");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 8192, "crossing job reads two pages");
        check(p.uses[0].in_page == 4062, "crossing row in-page offset");
        check(p.total_bytes == 8192 && p.dedup_rows == 0 && p.cross_page_jobs == 1, "crossing counters");
    }
    // Two pages, rows given unsorted: job order sorted, uses preserve input order.
    {
        const plet::PagePlan p = make_plan({44, 43}, 192, 90);
        check(p.jobs.size() == 2, "two start pages => two jobs");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 8192, "page 0 job from row 43");
        check(p.jobs[1].offset == 4096 && p.jobs[1].length == 4096, "page 1 job from row 44");
        check(p.uses[0].input_index == 1 && p.uses[0].row == 43 && p.uses[0].in_page == 4062,
              "first use is input row 1 (row 43)");
        check(p.uses[1].input_index == 0 && p.uses[1].row == 44 && p.uses[1].in_page == 56,
              "second use is input row 0 (row 44)");
        check(p.total_bytes == 12288 && p.cross_page_jobs == 1 && p.dedup_rows == 0, "two-page counters");
    }
    // Same page, one 4 KiB row and one crossing row: merged job length is the max.
    {
        const plet::PagePlan p = make_plan({44, 45}, 0, 90);
        check(p.jobs.size() == 1 && p.jobs[0].offset == 0 && p.jobs[0].length == 8192, "merged length max");
        check(p.uses[0].in_page == 3960 && p.uses[1].in_page == 4050, "merged uses");
        check(p.dedup_rows == 1 && p.cross_page_jobs == 1, "merged counters");
    }
    // Duplicate rows share one job and one read but stay in the uses list.
    {
        const plet::PagePlan p = make_plan({43, 43}, 192, 90);
        check(p.jobs.size() == 1 && p.jobs[0].use_count == 2, "duplicate row uses");
        check(p.uses[0].input_index == 0 && p.uses[1].input_index == 1, "duplicate input indices");
        check(p.uses[0].in_page == 4062 && p.uses[1].in_page == 4062, "duplicate in-page offsets");
        check(p.dedup_rows == 1 && p.total_bytes == 8192, "duplicate counters");
    }
    // row_bytes = 4096, misaligned table offset: every row crosses a page.
    {
        const plet::PagePlan p = make_plan({0, 1}, 192, 4096);
        check(p.jobs.size() == 2, "two aligned starts");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 8192 && p.uses[0].in_page == 192, "row 0 span");
        check(p.jobs[1].offset == 4096 && p.jobs[1].length == 8192 && p.uses[1].in_page == 192, "row 1 span");
        check(p.total_bytes == 16384 && p.cross_page_jobs == 2, "wide row counters");
    }
    // row_bytes = 4096, page-aligned table offset: no cross-page jobs.
    {
        const plet::PagePlan p = make_plan({0, 1}, 0, 4096);
        check(p.jobs.size() == 2 && p.jobs[0].length == 4096 && p.jobs[1].length == 4096, "aligned wide rows");
        check(p.cross_page_jobs == 0 && p.total_bytes == 8192, "aligned wide counters");
    }
    // FP8-like width 160: row 25 at 4000 crosses; row 26 starts next page.
    {
        const plet::PagePlan p = make_plan({25, 26}, 0, 160);
        check(p.jobs.size() == 2, "160-byte rows on two pages");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 8192 && p.uses[0].in_page == 4000,
              "160-byte crossing row");
        check(p.jobs[1].offset == 4096 && p.jobs[1].length == 4096 && p.uses[1].in_page == 64,
              "160-byte next page row");
        check(p.total_bytes == 12288 && p.cross_page_jobs == 1, "160-byte counters");
    }
    // Misaligned table offset 4051 makes row 0 cross from page 0 into page 1.
    {
        const plet::PagePlan p = make_plan({0, 1}, 4051, 110);
        check(p.jobs.size() == 2, "misaligned header jobs");
        check(p.jobs[0].offset == 0 && p.jobs[0].length == 8192 && p.uses[0].in_page == 4051,
              "misaligned header row 0");
        check(p.jobs[1].offset == 4096 && p.jobs[1].length == 4096 && p.uses[1].in_page == 65,
              "misaligned header row 1");
    }
    // 64-bit file offsets above 4 GiB keep high bits.
    {
        const uint64_t base = (1ull << 32) + 192;
        const plet::PagePlan p = make_plan({0, 43}, base, 90);
        check(p.jobs.size() == 1, "both rows share start page above 4 GiB");
        check(p.jobs[0].offset == (1ull << 32), "aligned offset above 4 GiB");
        check(p.jobs[0].length == 8192, "crossing length above 4 GiB");
        check(p.uses[0].in_page == 192 && p.uses[1].in_page == 4062, "in-page above 4 GiB");
        const plet::OffsetSplit split = plet::split_offset(p.jobs[0].offset);
        check(split.low == 0 && split.high == 1, "split_offset high/low for 4 GiB");
        const plet::OffsetSplit high = plet::split_offset(0x123456789ABCDEF0ull);
        check(high.low == 0x9ABCDEF0u && high.high == 0x12345678u, "split_offset 64-bit pattern");
    }
    // Empty workload is a valid empty plan.
    {
        const plet::PagePlan p = make_plan({}, 192, 90);
        check(p.jobs.empty() && p.uses.empty() && p.requests == 0, "empty plan");
    }
    // Invalid geometry is rejected.
    {
        plet::PagePlan p;
        std::string err;
        check(!plet::build_plan({0}, 192, 0, p, err) && !err.empty(), "row_bytes 0 rejected");
        check(!plet::build_plan({0}, 192, 4097, p, err) && !err.empty(), "row_bytes 4097 rejected");
        check(!plet::build_plan({1}, std::numeric_limits<uint64_t>::max(), 90, p, err) && !err.empty(),
              "offset overflow rejected");
    }
}

void test_plan_validation() {
    const plet::PagePlan base = make_plan({44, 43}, 192, 90);
    std::string err;
    {
        plet::PagePlan bad = base;
        std::swap(bad.jobs[0], bad.jobs[1]);
        check(!plet::validate_plan(bad, err), "unsorted jobs rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.jobs[0].length = 12288;
        check(!plet::validate_plan(bad, err), "three-page length rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.jobs[0].offset = 1;
        check(!plet::validate_plan(bad, err), "unaligned job offset rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.uses[0].input_index = bad.uses[1].input_index;
        check(!plet::validate_plan(bad, err), "duplicate input index rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.uses[0].in_page = 4096;
        check(!plet::validate_plan(bad, err), "in_page beyond page rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.jobs[0].first_use = 1;
        check(!plet::validate_plan(bad, err), "non-contiguous uses rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.total_bytes += 1;
        check(!plet::validate_plan(bad, err), "total_bytes mismatch rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.dedup_rows = 5;
        check(!plet::validate_plan(bad, err), "dedup_rows mismatch rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.cross_page_jobs = 0;
        check(!plet::validate_plan(bad, err), "cross_page_jobs mismatch rejected");
    }
    {
        plet::PagePlan bad = base;
        bad.uses[1].in_page = 4096 - 89;
        check(!plet::validate_plan(bad, err), "row use past 4096 boundary inside 4 KiB job rejected");
    }

    // Direct request validation: no ordering requirement, but bounds/alignment matter.
    const std::vector<uint8_t> out(2 * 90, 0);
    check(plet::validate_direct_request(base, out.size(), err), "valid direct request: " + err);
    {
        plet::PagePlan p = base;
        std::swap(p.jobs[0], p.jobs[1]);
        check(plet::validate_direct_request(p, out.size(), err), "direct request allows unsorted jobs");
    }
    {
        plet::PagePlan p = base;
        p.jobs[0].offset = 123;
        check(!plet::validate_direct_request(p, out.size(), err), "misaligned direct job rejected");
    }
    {
        plet::PagePlan p = base;
        p.jobs[0].length = 16384;
        check(!plet::validate_direct_request(p, out.size(), err), "oversized direct job rejected");
    }
    {
        check(!plet::validate_direct_request(base, 90, err), "small direct output buffer rejected");
    }
    {
        plet::PagePlan p = base;
        p.uses[0].in_page = 4096;
        check(!plet::validate_direct_request(p, out.size(), err), "direct use beyond page rejected");
    }
    {
        plet::PagePlan p = base;
        p.row_bytes = 0;
        check(!plet::validate_direct_request(p, out.size(), err), "direct row_bytes 0 rejected");
    }
}

void test_assembly_and_helpers() {
    // Assemble rows from fake page buffers keyed by absolute file offset.
    const std::vector<uint32_t> rows = {44, 43, 0, 43};
    const plet::PagePlan plan = make_plan(rows, 192, 90);
    std::vector<uint8_t> out(rows.size() * 90, 0xCC);
    for (const plet::ReadJob& job : plan.jobs) {
        std::vector<uint8_t> page(job.length);
        for (uint32_t i = 0; i < job.length; ++i) page[i] = file_byte(job.offset + i);
        plet::assemble_job(plan, job, page.data(), out.data());
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        for (uint32_t c = 0; c < 90; ++c) {
            const uint64_t abs = 192ull + static_cast<uint64_t>(rows[i]) * 90ull + c;
            check(out[i * 90 + c] == file_byte(abs), "assembled row byte mismatch");
        }
    }

    // job_required_bytes accounts for the furthest row end in each job.
    const plet::PagePlan two = make_plan({43, 44}, 192, 90);
    check(two.jobs.size() == 2, "two jobs");
    check(plet::job_required_bytes(two, two.jobs[0]) == 4062 + 90, "job 0 required bytes");
    check(plet::job_required_bytes(two, two.jobs[1]) == 56 + 90, "job 1 required bytes");

    // expected_transfer_bytes clamps each aligned read to the file size.
    check(plet::expected_transfer_bytes(two, 0) == 0, "expected bytes at size 0");
    check(plet::expected_transfer_bytes(two, 4096) == 4096, "expected bytes at first page end");
    check(plet::expected_transfer_bytes(two, 4152) == 4152 + 56, "expected bytes across page 1");
    check(plet::expected_transfer_bytes(two, 12288) == 12288, "expected bytes full");
    check(plet::expected_transfer_bytes(two, 1ull << 40) == 12288, "expected bytes huge file");
    const plet::PagePlan last = make_plan({44}, 192, 90);
    check(plet::expected_transfer_bytes(last, 4200) == 104, "expected partial final page");

    // Latency summary + ring bound.
    plet::LatencySummary empty_summary = plet::summarize_latencies({});
    check(empty_summary.p50_us == 0 && empty_summary.p95_us == 0 && empty_summary.p99_us == 0, "empty latency");
    const std::vector<float> five = {5.f, 1.f, 4.f, 2.f, 3.f};
    const plet::LatencySummary s = plet::summarize_latencies(five);
    check(s.p50_us == 3.0 && s.p95_us == 5.0 && s.p99_us == 5.0, "latency percentiles");
    std::vector<float> ring;
    size_t pos = 0;
    for (int i = 0; i < 70000; ++i) plet::record_latency(ring, pos, static_cast<double>(i + 1));
    check(ring.size() == plet::kLatencyRing, "latency ring bounded");
    const plet::LatencySummary rs = plet::summarize_latencies(ring);
    check(rs.p50_us == 37233.0, "latency ring median after wraparound");

    // FNV-1a and split_offset.
    check(plet::fnv1a64(nullptr, 0) == 14695981039346656037ull, "FNV-1a empty basis");
    const char hello[] = "hello";
    check(plet::fnv1a64(reinterpret_cast<const uint8_t*>(hello), 5) == 0xa430d84680aabd0bull,
          "FNV-1a hello vector");
    const plet::OffsetSplit split = plet::split_offset(0xFFFFFFFF00000001ull);
    check(split.low == 1u && split.high == 0xFFFFFFFFu, "split_offset boundary");
}

plet::CliResult parse_args(const std::vector<std::string>& args) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size() + 2);
    ptrs.push_back("ple_transfer_bench");
    for (const std::string& s : args) ptrs.push_back(s.c_str());
    return plet::parse_cli(static_cast<int>(ptrs.size()), ptrs.data());
}

void test_cli() {
    {
        const plet::CliResult r = parse_args({"--file", "weights.gguf"});
        check(r.ok && !r.help, "minimal CLI should parse: " + r.error);
        check(r.config.file == "weights.gguf", "file");
        check(r.config.table_offset == 0 && r.config.table_rows == 0 && r.config.row_bytes == 72, "geometry defaults");
        check(r.config.rows == 131072 && r.config.seed == 1 && r.config.sort_rows, "workload defaults");
        check(r.config.run_native && r.config.run_direct && r.config.native_inflight == 256 &&
                  r.config.native_io_thread,
              "arm defaults");
        check(r.config.qd_list.size() == 1 && r.config.qd_list[0] == 256, "qd default");
        check(r.config.repeats == 1 && r.config.warmup == 0 && !r.config.json, "output defaults");
    }
    {
        const plet::CliResult r = parse_args({"--file=w.bin",
                                              "--table-offset", "0x1f0",
                                              "--table-rows", "320001536",
                                              "--row-bytes", "160",
                                              "--rows", "500000",
                                              "--seed", "0x2a",
                                              "--sort-rows", "off",
                                              "--arms", "direct",
                                              "--native-inflight", "64",
                                              "--native-io-thread", "off",
                                              "--qd", "1,16,512",
                                              "--repeats", "3",
                                              "--warmup", "1",
                                              "--json"});
        check(r.ok && !r.help, "full CLI should parse: " + r.error);
        check(r.config.file == "w.bin" && r.config.table_offset == 496 && r.config.table_rows == 320001536, "geometry");
        check(r.config.row_bytes == 160 && r.config.rows == 500000 && r.config.seed == 42, "values");
        check(!r.config.sort_rows, "sort off");
        check(!r.config.run_native && r.config.run_direct, "direct only");
        check(r.config.native_inflight == 64 && !r.config.native_io_thread, "native options");
        check(r.config.qd_list == std::vector<uint32_t>({1, 16, 512}), "qd list");
        check(r.config.repeats == 3 && r.config.warmup == 1 && r.config.json, "repeat/json");
    }
    {
        const plet::CliResult r = parse_args({"--file", "w.bin", "--arms", "native,direct"});
        check(r.ok && r.config.run_native && r.config.run_direct, "--arms native,direct");
    }
    {
        const plet::CliResult r = parse_args({"--help"});
        check(r.ok && r.help, "--help");
    }
    const std::vector<std::vector<std::string>> bad_cases = {
        {},
        {"--file"},
        {"--file", ""},
        {"--file", "a", "--row-bytes", "0"},
        {"--file", "a", "--row-bytes", "4097"},
        {"--file", "a", "--rows", "0"},
        {"--file", "a", "--rows", "4294967296"},
        {"--file", "a", "--table-rows", "0"},
        {"--file", "a", "--table-rows", "4294967296"},
        {"--file", "a", "--table-offset", "-1"},
        {"--file", "a", "--table-offset", "0x"},
        {"--file", "a", "--table-offset", "18446744073709551616"},
        {"--file", "a", "--qd", "0"},
        {"--file", "a", "--qd", "513"},
        {"--file", "a", "--qd", "1,1"},
        {"--file", "a", "--qd", "1,"},
        {"--file", "a", "--arms", "none"},
        {"--file", "a", "--arms", ""},
        {"--file", "a", "--native-inflight", "0"},
        {"--file", "a", "--native-inflight", "1025"},
        {"--file", "a", "--sort-rows", "maybe"},
        {"--file", "a", "--native-io-thread", "maybe"},
        {"--file", "a", "--repeats", "0"},
        {"--file", "a", "--warmup", "-1"},
        {"--file", "a", "--json=1"},
        {"--file", "a", "--help=1"},
        {"--file", "a", "extra"},
        {"--file", "a", "--unknown"},
    };
    for (const std::vector<std::string>& args : bad_cases) {
        const plet::CliResult r = parse_args(args);
        check(!r.ok && !r.help && !r.error.empty(), "bad CLI should fail");
    }
}

void test_direct_error_paths(const fs::path& root) {
    const fs::path dir = make_test_dir(root, "direct-errors");
    const fs::path file = dir / "pattern.bin";
    const uint64_t valid_pages = 16;
    const uint64_t file_size = valid_pages * plet::kPageBytes + 123;
    create_pattern_file(file, file_size);
    const std::string path = path_utf8(file);

    plet::PagePlan good;
    good.table_offset = 0;
    good.row_bytes = 64;
    good.requests = 4;
    for (uint32_t i = 0; i < 4; ++i) good.uses.push_back(plet::RowUse{i, i, 100});
    for (uint32_t i = 0; i < 4; ++i) {
        plet::ReadJob job;
        job.offset = static_cast<uint64_t>(i) * plet::kPageBytes;
        job.length = plet::kPageBytes;
        job.first_use = i;
        job.use_count = 1;
        good.jobs.push_back(job);
    }
    good.total_bytes = 4ull * plet::kPageBytes;
    {
        std::string err;
        check(plet::validate_plan(good, err), "forged good plan should validate: " + err);
        std::vector<uint8_t> tmp_out(4 * 64);
        check(plet::validate_direct_request(good, tmp_out.size(), err), "forged good direct request: " + err);
    }

    auto verify_good = [&](plet::DirectReader& reader, const std::string& label) {
        std::vector<uint8_t> out(4 * 64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(reader.run(good, out, ds, err), label + ": good run failed: " + err);
        check(ds.jobs == 4 && ds.submitted == 4 && ds.completed_ok == 4 && ds.failed == 0, label + ": good counts");
        check(ds.bytes == 4ull * plet::kPageBytes, label + ": good bytes");
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t c = 0; c < 64; ++c) {
                const uint64_t abs = static_cast<uint64_t>(i) * plet::kPageBytes + 100 + c;
                check(out[i * 64 + c] == file_byte(abs), label + ": good output bytes");
            }
        }
    };

    plet::DirectReader reader;
    {
        std::string err;
        check(!reader.open(path, 0, err) && !err.empty(), "open with qd=0 must fail");
        check(!reader.open(path, 513, err) && !err.empty(), "open with qd=513 must fail");
        check(reader.open(path, 8, err), "open qd=8 failed: " + err);
        check(reader.sector_alignment() == plet::kPageBytes, "sector alignment reported");
    }
    {
        std::vector<uint8_t> out(4 * 64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(reader.run(good, out, ds, err), "baseline run: " + err);
        verify_good(reader, "baseline");
        plet::PagePlan empty;
        empty.row_bytes = 1;
        std::vector<uint8_t> empty_out;
        plet::DirectRunStats empty_stats;
        check(reader.run(empty, empty_out, empty_stats, err), "empty plan run: " + err);
        check(empty_stats.jobs == 0 && empty_stats.completed_ok == 0 && empty_stats.failed == 0 &&
                  empty_stats.bytes == 0,
              "empty plan stats");
    }

    // Partial final page is accepted when all row uses fit; bytes is actual transferred.
    plet::PagePlan partial;
    partial.table_offset = 0;
    partial.row_bytes = 50;
    partial.requests = 1;
    partial.uses.push_back(plet::RowUse{0, 0, 40});
    partial.jobs.push_back(plet::ReadJob{valid_pages * plet::kPageBytes, plet::kPageBytes, 0, 1});
    partial.total_bytes = plet::kPageBytes;
    {
        std::vector<uint8_t> out(50, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(reader.run(partial, out, ds, err), "partial EOF run failed: " + err);
        check(ds.bytes == 123 && ds.completed_ok == 1 && ds.failed == 0, "partial EOF stats");
        for (uint32_t c = 0; c < 50; ++c) {
            check(out[c] == file_byte(valid_pages * plet::kPageBytes + 40 + c), "partial EOF output bytes");
        }
    }

    // Short read that does not cover the row uses fails and still reclaims the slot.
    {
        plet::PagePlan short_plan = partial;
        short_plan.uses[0].in_page = 100;  // 100 + 50 > 123 bytes available
        std::vector<uint8_t> out(50, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(short_plan, out, ds, err), "short read must fail");
        check(!err.empty(), "short read error message");
        check(ds.failed == 1 && ds.completed_ok == 0, "short read stats");
        verify_good(reader, "after short read failure");
    }

    // Immediate EOF error while earlier valid reads are in flight or already issued.
    {
        const uint64_t past_eof = ((file_size + plet::kPageBytes - 1) / plet::kPageBytes) * plet::kPageBytes;
        plet::PagePlan eof_plan;
        eof_plan.table_offset = 0;
        eof_plan.row_bytes = 64;
        eof_plan.requests = 3;
        for (uint32_t i = 0; i < 3; ++i) eof_plan.uses.push_back(plet::RowUse{i, i, 100});
        eof_plan.jobs.push_back(plet::ReadJob{0, plet::kPageBytes, 0, 1});
        eof_plan.jobs.push_back(plet::ReadJob{plet::kPageBytes, plet::kPageBytes, 1, 1});
        eof_plan.jobs.push_back(plet::ReadJob{past_eof, plet::kPageBytes, 2, 1});
        eof_plan.total_bytes = 3ull * plet::kPageBytes;
        std::vector<uint8_t> out(3 * 64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(eof_plan, out, ds, err), "EOF job must fail");
        check(!err.empty(), "EOF error message");
        check(ds.failed >= 1, "EOF failure counted");
#if defined(_WIN32)
        check(ds.max_inflight >= 2, "Windows issued pending reads before the EOF failure was harvested");
#endif
        verify_good(reader, "after EOF failure");
    }

    // Completion-time short read (partial EOF) alongside valid jobs must be reaped.
    {
        plet::PagePlan short_batch;
        short_batch.table_offset = 0;
        short_batch.row_bytes = 50;
        short_batch.requests = 3;
        short_batch.uses.push_back(plet::RowUse{0, 0, 100});  // requires 150 bytes > 123
        short_batch.uses.push_back(plet::RowUse{1, 1, 0});
        short_batch.uses.push_back(plet::RowUse{2, 2, 0});
        short_batch.jobs.push_back(plet::ReadJob{valid_pages * plet::kPageBytes, plet::kPageBytes, 0, 1});
        short_batch.jobs.push_back(plet::ReadJob{0, plet::kPageBytes, 1, 1});
        short_batch.jobs.push_back(plet::ReadJob{plet::kPageBytes, plet::kPageBytes, 2, 1});
        short_batch.total_bytes = 3ull * plet::kPageBytes;
        std::vector<uint8_t> out(3 * 50, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(short_batch, out, ds, err), "completion short read must fail");
        check(!err.empty() && ds.failed == 1, "completion short read counted");
        verify_good(reader, "after completion short read failure");
    }

    // Misaligned request is rejected before any I/O and leaves the reader usable.
    {
        plet::PagePlan bad = good;
        bad.jobs[0].offset = 123;
        std::vector<uint8_t> out(4 * 64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(bad, out, ds, err) && !err.empty(), "misaligned job rejected");
        check(ds.jobs == 0 && ds.submitted == 0, "misaligned job made no I/O");
        verify_good(reader, "after misaligned request");
    }

    // Output too small is rejected before I/O.
    {
        std::vector<uint8_t> small(64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(good, small, ds, err) && !err.empty(), "small output rejected");
        check(ds.submitted == 0, "small output made no I/O");
        verify_good(reader, "after small output");
    }

    reader.close();
    reader.close();
    {
        std::vector<uint8_t> out(4 * 64, 0xCC);
        plet::DirectRunStats ds;
        std::string err;
        check(!reader.run(good, out, ds, err) && !err.empty(), "run on closed reader must fail");
    }
    {
        std::string err;
        check(reader.open(path, 4, err), "reopen after close failed: " + err);
        verify_good(reader, "after reopen");
        reader.close();
    }
}

void test_fixture_roundtrip(const fs::path& root) {
    struct Geo {
        uint32_t table_offset;
        uint32_t table_rows;
        uint32_t row_bytes;
        uint64_t workload_rows;
        uint64_t seed;
        bool check_caller_thread;
    };
    const Geo geos[] = {
        {192, 40000, 72, 4096, 404, true},
        {192, 40000, 90, 4096, 101, true},
        {0, 12000, 160, 2048, 202, false},
        {4051, 6000, 110, 1024, 303, false},
    };
    int geo_index = 0;
    for (const Geo& geo : geos) {
        const fs::path dir = make_test_dir(root, "fixture-" + std::to_string(geo_index++));
        const fs::path file = dir / "table.bin";
        uint64_t file_size = 0;
        create_table_fixture(file, geo.table_offset, geo.table_rows, geo.row_bytes, &file_size);
        check(file_size % plet::kPageBytes != 0, "fixture should end in a partial page");
        const std::string path = path_utf8(file);

        const std::vector<uint32_t> rows =
            make_fixture_rows(geo.table_offset, geo.table_rows, geo.row_bytes, geo.workload_rows, geo.seed);
        const plet::PagePlan plan = make_plan(rows, geo.table_offset, geo.row_bytes);
        check(plan.cross_page_jobs > 0, "fixture workload should contain cross-page rows");
        check(plan.dedup_rows > 0, "fixture workload should contain duplicate/shared-page rows");
        const uint64_t expected_bytes = plet::expected_transfer_bytes(plan, file_size);
        check(expected_bytes < plan.total_bytes, "last aligned reads should be clipped at EOF");
        const size_t out_bytes = rows.size() * static_cast<size_t>(geo.row_bytes);

        auto run_native = [&](bool io_thread, uint32_t inflight, const std::string& label) -> std::vector<uint8_t> {
            plet::NativeReader reader;
            plet::NativeOptions options;
            options.io_thread = io_thread;
            options.max_inflight = inflight;
            std::string err;
            check(reader.open(path, geo.table_offset, geo.table_rows, geo.row_bytes, options, err),
                  label + ": native open failed: " + err);
            std::vector<uint8_t> out(out_bytes, 0xA5);
            plet::NativeRunStats ns;
            check(reader.run(rows, out, ns, err), label + ": native run failed: " + err);
            check(ns.requests == rows.size(), label + ": native requests");
            check(ns.cache_hits == 0, label + ": native row cache must be disabled");
            check(ns.keepalive_reads == 0, label + ": native keepalive must be off");
            check(ns.late_injected == 0, label + ": native injected delay must be off");
            check(ns.reads == plan.jobs.size(), label + ": native reads must equal groups");
            check(ns.dedup_rows == plan.dedup_rows, label + ": native dedup_rows must equal plan");
            check(ns.bytes == expected_bytes, label + ": native bytes must match expected transfer");
            verify_rows_against_pattern(rows, geo.row_bytes, out);
            reader.close();
            return out;
        };

        const std::vector<uint8_t> native_out = run_native(true, 16, "native threaded");
        if (geo.check_caller_thread) {
            const std::vector<uint8_t> caller_out = run_native(false, 4, "native caller");
            check(caller_out == native_out, "native caller-thread output must equal threaded output");
        }

        const uint32_t qds[] = {1, 7, 64, 512};
        for (const uint32_t qd : qds) {
            plet::DirectReader reader;
            std::string err;
            check(reader.open(path, qd, err), "direct open qd=" + std::to_string(qd) + ": " + err);
            check(reader.sector_alignment() == plet::kPageBytes, "direct sector alignment");
            std::vector<uint8_t> out(out_bytes, 0xA5);
            plet::DirectRunStats ds;
            check(reader.run(plan, out, ds, err),
                  "direct qd=" + std::to_string(qd) + " run failed: " + err);
            reader.close();
            check(ds.jobs == plan.jobs.size() && ds.submitted == plan.jobs.size() &&
                      ds.completed_ok == plan.jobs.size() && ds.failed == 0,
                  "direct qd=" + std::to_string(qd) + " counts");
            check(ds.bytes == expected_bytes, "direct qd=" + std::to_string(qd) + " bytes");
            check(ds.max_inflight >= 1 && ds.max_inflight <= qd, "direct qd=" + std::to_string(qd) + " inflight bound");
#if defined(_WIN32)
            check(ds.max_inflight == std::min<uint64_t>(qd, plan.jobs.size()),
                  "Windows direct window should reach min(qd, groups)");
#endif
            check(ds.read_us.size() == std::min<size_t>(plan.jobs.size(), plet::kLatencyRing),
                  "direct latency sample ring size");
            check(out == native_out, "direct qd=" + std::to_string(qd) + " bytes differ from native");
            verify_rows_against_pattern(rows, geo.row_bytes, out);
        }
    }
}

void test_benchmark_flow(const fs::path& root) {
    const fs::path dir = make_test_dir(root, "benchmark");
    const fs::path file = dir / "table.bin";
    uint64_t file_size = 0;
    create_table_fixture(file, 192, 2000, 90, &file_size);
    check(file_size == 192 + 2000ull * 90, "benchmark fixture size");
    check(192 + 2000ull * 90 == 180192, "fixture 180192 bytes");

    plet::BenchmarkConfig cfg;
    cfg.file = path_utf8(file);
    cfg.table_offset = 192;
    cfg.table_rows = 2000;
    cfg.row_bytes = 90;
    cfg.rows = 512;
    cfg.seed = 7;
    cfg.sort_rows = true;
    cfg.run_native = true;
    cfg.run_direct = true;
    cfg.native_inflight = 8;
    cfg.native_io_thread = true;
    cfg.qd_list = {1, 8, 64};
    cfg.repeats = 2;
    cfg.warmup = 1;
    cfg.json = false;

    auto count_substr = [](const std::string& text, const std::string& needle) {
        size_t count = 0;
        size_t pos = 0;
        while ((pos = text.find(needle, pos)) != std::string::npos) {
            ++count;
            pos += needle.size();
        }
        return count;
    };

    {
        std::ostringstream out;
        std::string err;
        check(plet::run_calibration(cfg, out, err), "benchmark failed: " + err);
        const std::string text = out.str();
        check(text.find("configuration file=\"") != std::string::npos, "configuration line");
        check(text.find("table_rows=2000") != std::string::npos, "configuration table_rows");
        check(text.find("plan requests=512") != std::string::npos, "plan requests equals workload rows");
        check(count_substr(text, "run arm=native ") == 2, "one native measurement per repeat");
        check(count_substr(text, "run arm=direct ") == 6, "one direct measurement per qd per repeat");
        check(count_substr(text, "verified=1") == 8, "all measurements verified");
        check(count_substr(text, "verify_scope=file-full") == 1, "first small output fully verified against file");
        check(count_substr(text, "verify_scope=full-cross") == 7, "later outputs full byte cross-checked");
        check(text.find("backend=strata-ple-reader-io-thread") != std::string::npos, "native backend shown");
        check(text.find(std::string("backend=") + plet::DirectReader::backend_name()) != std::string::npos,
              "direct backend shown");
        check(text.find("sector_align=4096") != std::string::npos, "sector alignment shown");
        check(text.find("iops=") != std::string::npos && text.find("mib_s=") != std::string::npos &&
                  text.find("wall_s=") != std::string::npos,
              "throughput fields shown");
    }
    {
        plet::BenchmarkConfig jcfg = cfg;
        jcfg.table_rows = 0;  // derive from file size
        jcfg.repeats = 1;
        jcfg.warmup = 0;
        jcfg.run_native = false;
        jcfg.run_direct = true;
        jcfg.qd_list = {8};
        jcfg.json = true;
        std::ostringstream out;
        std::string err;
        check(plet::run_calibration(jcfg, out, err), "JSON benchmark failed: " + err);
        const std::string text = out.str();
        check(count_substr(text, "\"type\":\"config\"") == 1, "JSON config line");
        check(count_substr(text, "\"type\":\"plan\"") == 1, "JSON plan line");
        check(count_substr(text, "\"type\":\"run\"") == 1, "JSON run line");
        check(text.find("\"table_rows\":2000") != std::string::npos, "JSON derived table_rows");
        check(text.find("\"verified\":true") != std::string::npos, "JSON verified flag");
        check(text.find(std::string("\"backend\":\"") + plet::DirectReader::backend_name() + "\"") !=
                  std::string::npos,
              "JSON backend");
        check(text.find("\"groups\":") != std::string::npos, "JSON groups");
    }
    // Invalid benchmark configurations fail cleanly.
    auto expect_benchmark_fail = [&](const plet::BenchmarkConfig& bad, const std::string& what) {
        std::ostringstream out;
        std::string err;
        check(!plet::run_calibration(bad, out, err), what + " should fail");
        check(!err.empty(), what + " should report an error");
    };
    {
        plet::BenchmarkConfig bad = cfg;
        bad.file = path_utf8(dir / "missing.bin");
        expect_benchmark_fail(bad, "missing file");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.table_rows = 3000;
        expect_benchmark_fail(bad, "table past EOF");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.table_offset = file_size + 1;
        expect_benchmark_fail(bad, "offset past EOF");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.rows = 0;
        expect_benchmark_fail(bad, "zero rows");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.row_bytes = 4097;
        expect_benchmark_fail(bad, "row bytes too large");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.run_native = false;
        bad.run_direct = false;
        expect_benchmark_fail(bad, "no arms");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.qd_list = {0};
        expect_benchmark_fail(bad, "qd zero");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.qd_list = {8, 8};
        expect_benchmark_fail(bad, "duplicate qd");
    }
    {
        plet::BenchmarkConfig bad = cfg;
        bad.native_inflight = 1025;
        expect_benchmark_fail(bad, "native inflight too large");
    }
}

struct TempRoot {
    fs::path path;
    explicit TempRoot(const fs::path& root) : path(root) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
        if (ec) throw std::runtime_error("cannot create temp root " + path_utf8(path) + ": " + ec.message());
    }
    ~TempRoot() {
        const char* keep = std::getenv("PLE_TRANSFER_KEEP_TMP");
        if (keep != nullptr && keep[0] == '1') return;
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string tmp;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tmp" && i + 1 < argc) {
            tmp = argv[++i];
        } else if (arg == "--help") {
            std::cout << "usage: ple_transfer_tests [--tmp DIR]\n";
            return 0;
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 2;
        }
    }
    if (tmp.empty()) {
        const char* env = std::getenv("PLE_TRANSFER_TMP");
        if (env != nullptr && env[0] != '\0') {
            tmp = env;
        } else {
            tmp = (fs::temp_directory_path() / "ple-transfer-tests").string();
        }
    }

    try {
        TempRoot temp{fs::path(tmp)};
        auto run = [&](const char* name, const std::function<void()>& fn) {
            try {
                fn();
                std::cout << "[PASS] " << name << "\n";
            } catch (const std::exception& e) {
                ++g_failures;
                std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
            }
        };
        run("deterministic_rows", [] { test_deterministic_rows(); });
        run("plan_grouping", [] { test_plan_grouping(); });
        run("plan_validation", [] { test_plan_validation(); });
        run("assembly_and_helpers", [] { test_assembly_and_helpers(); });
        run("cli_parsing", [] { test_cli(); });
        run("direct_error_paths", [&] { test_direct_error_paths(temp.path); });
        run("fixture_roundtrip", [&] { test_fixture_roundtrip(temp.path); });
        run("benchmark_flow", [&] { test_benchmark_flow(temp.path); });
    } catch (const std::exception& e) {
        ++g_failures;
        std::cout << "[FAIL] harness: " << e.what() << "\n";
        return 1;
    }
    if (g_failures == 0) {
        std::cout << "all PLE transfer tests passed\n";
        return 0;
    }
    std::cout << g_failures << " PLE transfer test(s) failed\n";
    return 1;
}
