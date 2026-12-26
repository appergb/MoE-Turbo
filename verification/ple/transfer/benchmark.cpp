#include "benchmark.hpp"

#include "direct_reader.hpp"
#include "native_reader.hpp"
#include "plan.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace moe_turbo::ple::transfer {

namespace {

double now_us() {
    using namespace std::chrono;
    return static_cast<double>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()) / 1000.0;
}

std::filesystem::path path_from_utf8(const std::string& text) {
    std::u8string u8;
    u8.resize(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        u8[i] = static_cast<char8_t>(static_cast<unsigned char>(text[i]));
    }
    return std::filesystem::path(u8);
}

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string fixed(double value, int precision) {
    if (!std::isfinite(value)) value = 0.0;
    std::ostringstream os;
    os.setf(std::ios::fixed, std::ios::floatfield);
    os << std::setprecision(precision) << value;
    return os.str();
}

std::string hex64(uint64_t value) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setw(16) << std::setfill('0') << value;
    return os.str();
}

std::string arms_label(bool native, bool direct) {
    if (native && direct) return "native,direct";
    if (native) return "native";
    return "direct";
}

std::string qds_text(const std::vector<uint32_t>& qds) {
    std::string out;
    for (size_t i = 0; i < qds.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += std::to_string(qds[i]);
    }
    return out;
}

std::string qds_json(const std::vector<uint32_t>& qds) {
    std::string out = "[";
    for (size_t i = 0; i < qds.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += std::to_string(qds[i]);
    }
    out.push_back(']');
    return out;
}

struct Measurement {
    std::string arm;
    std::string backend;
    std::string verify_scope;
    uint32_t repeat = 0;
    uint32_t qd = 0;
    uint32_t sector_alignment = 0;
    uint64_t rows = 0;
    uint64_t groups = 0;
    uint64_t dedup_rows = 0;
    uint64_t cross_page_groups = 0;
    uint64_t requested_bytes = 0;
    uint64_t bytes = 0;
    double wall_s = 0;
    double iops = 0;
    double mib_s = 0;
    LatencySummary latency;
    double read_mean_us = 0;
    double submit_us = 0;
    double wait_us = 0;
    double assemble_us = 0;
    double group_us = 0;
    uint64_t max_inflight = 0;
    uint64_t cache_hits = 0;
    uint64_t pending_submits = 0;
    uint64_t immediate_submits = 0;
    uint64_t immediate_failures = 0;
    uint64_t failed = 0;
    uint64_t output_hash = 0;
    bool verified = false;
};

void emit_config_plan(std::ostream& out, const BenchmarkConfig& cfg, uint64_t file_size, uint64_t table_rows,
                      const PagePlan& plan, uint64_t expected_bytes, double plan_ms) {
    const std::string arms = arms_label(cfg.run_native, cfg.run_direct);
    if (cfg.json) {
        out << "{\"type\":\"config\",\"file\":\"" << json_escape(cfg.file) << "\",\"file_size\":" << file_size
            << ",\"table_offset\":" << cfg.table_offset << ",\"table_rows\":" << table_rows
            << ",\"row_bytes\":" << cfg.row_bytes << ",\"rows\":" << cfg.rows << ",\"seed\":" << cfg.seed
            << ",\"sort_rows\":" << (cfg.sort_rows ? "true" : "false") << ",\"arms\":\"" << arms
            << "\",\"native_inflight\":" << cfg.native_inflight
            << ",\"native_io_thread\":" << (cfg.native_io_thread ? "true" : "false")
            << ",\"qd\":" << qds_json(cfg.qd_list) << ",\"repeats\":" << cfg.repeats
            << ",\"warmup\":" << cfg.warmup << "}\n";
        out << "{\"type\":\"plan\",\"requests\":" << plan.requests << ",\"groups\":" << plan.jobs.size()
            << ",\"dedup_rows\":" << plan.dedup_rows << ",\"cross_page_groups\":" << plan.cross_page_jobs
            << ",\"requested_bytes\":" << plan.total_bytes << ",\"expected_bytes\":" << expected_bytes
            << ",\"plan_ms\":" << fixed(plan_ms, 3) << "}\n";
    } else {
        out << "configuration file=\"" << cfg.file << "\" file_size=" << file_size
            << " table_offset=" << cfg.table_offset << " table_rows=" << table_rows
            << " row_bytes=" << cfg.row_bytes << " rows=" << cfg.rows << " seed=" << cfg.seed
            << " sort_rows=" << (cfg.sort_rows ? 1 : 0) << " arms=" << arms
            << " native_inflight=" << cfg.native_inflight
            << " native_io_thread=" << (cfg.native_io_thread ? 1 : 0) << " qd=" << qds_text(cfg.qd_list)
            << " repeats=" << cfg.repeats << " warmup=" << cfg.warmup << "\n";
        out << "plan requests=" << plan.requests << " groups=" << plan.jobs.size()
            << " dedup_rows=" << plan.dedup_rows << " cross_page_groups=" << plan.cross_page_jobs
            << " requested_bytes=" << plan.total_bytes << " expected_bytes=" << expected_bytes
            << " plan_ms=" << fixed(plan_ms, 3) << "\n";
    }
}

void emit_measurement(std::ostream& out, bool json, const Measurement& m) {
    if (json) {
        out << "{\"type\":\"run\",\"arm\":\"" << m.arm << "\",\"backend\":\"" << json_escape(m.backend)
            << "\",\"repeat\":" << m.repeat << ",\"qd\":" << m.qd
            << ",\"sector_alignment\":" << m.sector_alignment << ",\"rows\":" << m.rows
            << ",\"groups\":" << m.groups << ",\"dedup_rows\":" << m.dedup_rows
            << ",\"cross_page_groups\":" << m.cross_page_groups << ",\"requested_bytes\":" << m.requested_bytes
            << ",\"bytes\":" << m.bytes << ",\"wall_s\":" << fixed(m.wall_s, 6)
            << ",\"iops\":" << fixed(m.iops, 3) << ",\"mib_s\":" << fixed(m.mib_s, 3)
            << ",\"read_p50_us\":" << fixed(m.latency.p50_us, 3)
            << ",\"read_p95_us\":" << fixed(m.latency.p95_us, 3)
            << ",\"read_p99_us\":" << fixed(m.latency.p99_us, 3)
            << ",\"read_mean_us\":" << fixed(m.read_mean_us, 3)
            << ",\"submit_us\":" << fixed(m.submit_us, 3) << ",\"wait_us\":" << fixed(m.wait_us, 3)
            << ",\"assemble_us\":" << fixed(m.assemble_us, 3) << ",\"group_us\":" << fixed(m.group_us, 3)
            << ",\"max_inflight\":" << m.max_inflight
            << ",\"cache_hits\":" << m.cache_hits << ",\"pending_submits\":" << m.pending_submits
            << ",\"immediate_submits\":" << m.immediate_submits
            << ",\"immediate_failures\":" << m.immediate_failures << ",\"failed\":" << m.failed
            << ",\"verified\":" << (m.verified ? "true" : "false") << ",\"verify_scope\":\""
            << json_escape(m.verify_scope) << "\",\"output_hash\":\"" << hex64(m.output_hash) << "\"}\n";
        return;
    }
    out << "run arm=" << m.arm << " backend=" << m.backend << " repeat=" << m.repeat << " qd=" << m.qd
        << " sector_align=" << m.sector_alignment << " rows=" << m.rows << " groups=" << m.groups
        << " dedup_rows=" << m.dedup_rows << " cross_page_groups=" << m.cross_page_groups
        << " requested_bytes=" << m.requested_bytes << " bytes=" << m.bytes
        << " wall_s=" << fixed(m.wall_s, 6) << " iops=" << fixed(m.iops, 3)
        << " mib_s=" << fixed(m.mib_s, 3) << " read_p50_us=" << fixed(m.latency.p50_us, 3)
        << " read_p95_us=" << fixed(m.latency.p95_us, 3) << " read_p99_us=" << fixed(m.latency.p99_us, 3)
        << " read_mean_us=" << fixed(m.read_mean_us, 3) << " submit_us=" << fixed(m.submit_us, 3)
        << " wait_us=" << fixed(m.wait_us, 3) << " assemble_us=" << fixed(m.assemble_us, 3)
        << " group_us=" << fixed(m.group_us, 3)
        << " max_inflight=" << m.max_inflight << " cache_hits=" << m.cache_hits
        << " pending_submits=" << m.pending_submits << " immediate_submits=" << m.immediate_submits
        << " immediate_failures=" << m.immediate_failures << " failed=" << m.failed
        << " verified=" << (m.verified ? 1 : 0)
        << " verify_scope=" << m.verify_scope << " output_hash=" << hex64(m.output_hash) << "\n";
}

bool verify_native_result(const NativeRunStats& ns, const PagePlan& plan, uint64_t expected_bytes,
                          std::string& err) {
    if (ns.requests != plan.requests) {
        err = "native verification: requests " + std::to_string(ns.requests) + " != planned " +
              std::to_string(plan.requests);
        return false;
    }
    if (ns.cache_hits != 0) {
        err = "native verification: row cache hits must be 0, got " + std::to_string(ns.cache_hits);
        return false;
    }
    if (ns.keepalive_reads != 0) {
        err = "native verification: keep-alive reads must be 0, got " + std::to_string(ns.keepalive_reads);
        return false;
    }
    if (ns.late_injected != 0) {
        err = "native verification: injected delays must be 0, got " + std::to_string(ns.late_injected);
        return false;
    }
    if (ns.reads != plan.jobs.size()) {
        err = "native verification: reads " + std::to_string(ns.reads) + " != planned groups " +
              std::to_string(plan.jobs.size());
        return false;
    }
    if (ns.dedup_rows != plan.dedup_rows) {
        err = "native verification: dedup_rows " + std::to_string(ns.dedup_rows) + " != planned " +
              std::to_string(plan.dedup_rows);
        return false;
    }
    if (ns.bytes != expected_bytes) {
        err = "native verification: transferred bytes " + std::to_string(ns.bytes) + " != expected " +
              std::to_string(expected_bytes);
        return false;
    }
    return true;
}

bool verify_direct_result(const DirectRunStats& ds, const PagePlan& plan, uint32_t qd, uint64_t expected_bytes,
                          std::string& err) {
    if (ds.jobs != plan.jobs.size()) {
        err = "direct verification: jobs " + std::to_string(ds.jobs) + " != planned " +
              std::to_string(plan.jobs.size());
        return false;
    }
    if (ds.submitted != plan.jobs.size()) {
        err = "direct verification: submitted " + std::to_string(ds.submitted) + " != planned groups " +
              std::to_string(plan.jobs.size());
        return false;
    }
    if (ds.completed_ok != plan.jobs.size()) {
        err = "direct verification: completed_ok " + std::to_string(ds.completed_ok) + " != planned groups " +
              std::to_string(plan.jobs.size());
        return false;
    }
    if (ds.failed != 0) {
        err = "direct verification: failed jobs " + std::to_string(ds.failed);
        return false;
    }
    if (ds.bytes != expected_bytes) {
        err = "direct verification: transferred bytes " + std::to_string(ds.bytes) + " != expected " +
              std::to_string(expected_bytes);
        return false;
    }
    if (ds.max_inflight > qd) {
        err = "direct verification: max_inflight " + std::to_string(ds.max_inflight) + " exceeds qd " +
              std::to_string(qd);
        return false;
    }
    return true;
}

bool sample_verify_file(const std::string& file, uint64_t table_offset, uint32_t row_bytes,
                        const std::vector<uint32_t>& rows, const std::vector<uint8_t>& out, std::string& scope,
                        std::string& err) {
    scope.clear();
    const uint64_t out_bytes = static_cast<uint64_t>(rows.size()) * row_bytes;
    const bool full = rows.size() <= 200000 && out_bytes <= (16ull << 20);
    scope = full ? "file-full" : "file-sample";
    if (rows.empty()) return true;
    const std::filesystem::path path = path_from_utf8(file);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "file verification: cannot reopen '" + file + "' read-only";
        return false;
    }
    const size_t sample_count = full ? rows.size() : std::min<size_t>(rows.size(), 256);
    std::vector<uint8_t> want(row_bytes);
    for (size_t s = 0; s < sample_count; ++s) {
        size_t idx = 0;
        if (full) {
            idx = s;
        } else if (sample_count == 1) {
            idx = 0;
        } else if (s == 0) {
            idx = 0;
        } else if (s + 1 == sample_count) {
            idx = rows.size() - 1;
        } else {
            idx = static_cast<size_t>((static_cast<uint64_t>(s) * (rows.size() - 1)) / (sample_count - 1));
        }
        const uint64_t offset = table_offset + static_cast<uint64_t>(rows[idx]) * row_bytes;
        if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            err = "file verification: file offset exceeds streamoff";
            return false;
        }
        in.clear();
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in) {
            err = "file verification: seek failed for row " + std::to_string(rows[idx]);
            return false;
        }
        in.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(row_bytes));
        if (in.gcount() != static_cast<std::streamsize>(row_bytes)) {
            err = "file verification: short read for table row " + std::to_string(rows[idx]);
            return false;
        }
        const uint8_t* got = out.data() + idx * row_bytes;
        if (std::memcmp(want.data(), got, row_bytes) != 0) {
            size_t c = 0;
            while (c < row_bytes && want[c] == got[c]) ++c;
            err = "file verification: byte mismatch at input row " + std::to_string(idx) + " (table row " +
                  std::to_string(rows[idx]) + ") column " + std::to_string(c);
            return false;
        }
    }
    return true;
}

bool compare_outputs(const std::vector<uint8_t>& ref, const std::string& ref_label,
                     const std::vector<uint8_t>& cur, const std::string& cur_label, uint32_t row_bytes,
                     std::string& err) {
    if (ref.size() != cur.size()) {
        err = "output mismatch: " + ref_label + " bytes " + std::to_string(ref.size()) + " vs " + cur_label +
              " bytes " + std::to_string(cur.size());
        return false;
    }
    if (!ref.empty() && std::memcmp(ref.data(), cur.data(), ref.size()) != 0) {
        size_t pos = 0;
        while (pos < ref.size() && ref[pos] == cur[pos]) ++pos;
        const size_t row = row_bytes == 0 ? 0 : pos / row_bytes;
        const size_t col = row_bytes == 0 ? pos : pos % row_bytes;
        err = "output byte mismatch between " + ref_label + " and " + cur_label + " at input row " +
              std::to_string(row) + " column " + std::to_string(col);
        return false;
    }
    return true;
}

struct OutputReference {
    bool have = false;
    std::vector<uint8_t> bytes;
    std::string label;
};

}  // namespace

bool run_calibration(const BenchmarkConfig& cfg, std::ostream& out, std::string& err) {
    err.clear();
    if (cfg.file.empty()) {
        err = "benchmark: input file is empty";
        return false;
    }
    if (cfg.row_bytes == 0 || cfg.row_bytes > kMaxRowBytes) {
        err = "benchmark: row_bytes must be 1..4096";
        return false;
    }
    if (cfg.rows == 0 || cfg.rows > std::numeric_limits<uint32_t>::max()) {
        err = "benchmark: rows must be 1..4294967295";
        return false;
    }
    if (cfg.table_rows > std::numeric_limits<uint32_t>::max()) {
        err = "benchmark: table_rows must not exceed 4294967295";
        return false;
    }
    if (cfg.native_inflight < kMinNativeInflight || cfg.native_inflight > kMaxNativeInflight) {
        err = "benchmark: native_inflight must be 1..1024";
        return false;
    }
    if (!cfg.run_native && !cfg.run_direct) {
        err = "benchmark: no arm selected";
        return false;
    }
    if (cfg.qd_list.empty()) {
        err = "benchmark: qd list is empty";
        return false;
    }
    for (size_t i = 0; i < cfg.qd_list.size(); ++i) {
        if (cfg.qd_list[i] < kMinQd || cfg.qd_list[i] > kMaxQd) {
            err = "benchmark: qd must be 1..512";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (cfg.qd_list[j] == cfg.qd_list[i]) {
                err = "benchmark: duplicate qd " + std::to_string(cfg.qd_list[i]);
                return false;
            }
        }
    }
    if (cfg.repeats == 0) {
        err = "benchmark: repeats must be >= 1";
        return false;
    }

    const std::filesystem::path input_path = path_from_utf8(cfg.file);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(input_path, ec)) {
        err = "input is not a regular file: '" + cfg.file + "'";
        if (ec) err += " (" + ec.message() + ")";
        return false;
    }
    const std::uintmax_t size_raw = std::filesystem::file_size(input_path, ec);
    if (ec) {
        err = "cannot stat input file '" + cfg.file + "': " + ec.message();
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(size_raw);
    if (cfg.table_offset > file_size) {
        err = "table offset is past end of file";
        return false;
    }
    const uint64_t available_rows = (file_size - cfg.table_offset) / cfg.row_bytes;
    const uint64_t table_rows = cfg.table_rows != 0 ? cfg.table_rows : available_rows;
    if (table_rows == 0) {
        err = "no complete PLE rows fit in the file at the given table offset and row width";
        return false;
    }
    if (table_rows > available_rows) {
        err = "table geometry extends past end of file (table_offset + table_rows*row_bytes > file_size)";
        return false;
    }
    if (table_rows > std::numeric_limits<uint32_t>::max()) {
        err = "table_rows must not exceed 4294967295 (row indices are 32-bit)";
        return false;
    }
    const uint64_t out_bytes64 = cfg.rows * static_cast<uint64_t>(cfg.row_bytes);
    if (out_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = "workload output size does not fit address space";
        return false;
    }
    const size_t out_bytes = static_cast<size_t>(out_bytes64);

    WorkloadSpec spec;
    spec.table_rows = table_rows;
    spec.rows = cfg.rows;
    spec.seed = cfg.seed;
    spec.sort_rows = cfg.sort_rows;
    const std::vector<uint32_t> rows = generate_rows(spec);
    if (rows.size() != static_cast<size_t>(cfg.rows)) {
        err = "internal error: deterministic row generation returned the wrong count";
        return false;
    }

    const double plan_start = now_us();
    PagePlan plan;
    if (!build_plan(rows, cfg.table_offset, cfg.row_bytes, plan, err)) return false;
    const double plan_ms = (now_us() - plan_start) / 1000.0;
    if (!validate_plan(plan, err)) return false;
    const uint64_t expected_bytes = expected_transfer_bytes(plan, file_size);

    std::unique_ptr<NativeReader> native;
    if (cfg.run_native) {
        native = std::make_unique<NativeReader>();
        NativeOptions options;
        options.max_inflight = cfg.native_inflight;
        options.io_thread = cfg.native_io_thread;
        if (!native->open(cfg.file, cfg.table_offset, table_rows, cfg.row_bytes, options, err)) return false;
    }

    emit_config_plan(out, cfg, file_size, table_rows, plan, expected_bytes, plan_ms);

    std::vector<uint8_t> out_vec;
    out_vec.reserve(out_bytes);
    OutputReference reference;

    auto verify_and_attach = [&](Measurement& m, uint32_t repeat, bool emit) -> bool {
        if (!emit) return true;
        const std::string label = m.arm + " repeat " + std::to_string(repeat) +
                                  (m.arm == "direct" ? " qd=" + std::to_string(m.qd) : "");
        if (!reference.have) {
            if (!sample_verify_file(cfg.file, cfg.table_offset, cfg.row_bytes, rows, out_vec, m.verify_scope, err)) {
                return false;
            }
            reference.bytes = out_vec;
            reference.label = label;
            reference.have = true;
        } else {
            if (!compare_outputs(reference.bytes, reference.label, out_vec, label, cfg.row_bytes, err)) return false;
            m.verify_scope = "full-cross";
        }
        m.verified = true;
        return true;
    };

    auto run_native_once = [&](uint32_t repeat, bool emit) -> bool {
        out_vec.assign(out_bytes, static_cast<uint8_t>(0xA5));
        NativeRunStats ns;
        if (!native->run(rows, out_vec, ns, err)) return false;
        if (!verify_native_result(ns, plan, expected_bytes, err)) return false;
        if (!emit) return true;

        Measurement m;
        m.arm = "native";
        m.backend = NativeReader::backend_name(cfg.native_io_thread);
        m.repeat = repeat;
        m.qd = cfg.native_inflight;
        m.sector_alignment = 0;
        m.rows = rows.size();
        m.groups = plan.jobs.size();
        m.dedup_rows = plan.dedup_rows;
        m.cross_page_groups = plan.cross_page_jobs;
        m.requested_bytes = plan.total_bytes;
        m.bytes = ns.bytes;
        m.wall_s = ns.wall_s;
        m.iops = ns.wall_s > 0.0 ? static_cast<double>(m.groups) / ns.wall_s : 0.0;
        m.mib_s = ns.wall_s > 0.0 ? (static_cast<double>(m.bytes) / (1024.0 * 1024.0)) / ns.wall_s : 0.0;
        m.latency = summarize_latencies(ns.read_us);
        m.read_mean_us = ns.reads != 0 ? ns.read_us_sum / static_cast<double>(ns.reads) : 0.0;
        m.submit_us = ns.submit_us;
        m.wait_us = ns.wait_us;
        m.assemble_us = 0.0;
        m.group_us = 0.0;  // upstream issue grouping is embedded in native wall_s
        m.max_inflight = 0;
        m.cache_hits = ns.cache_hits;
        m.pending_submits = 0;
        m.immediate_submits = 0;
        m.immediate_failures = 0;
        m.failed = 0;
        m.output_hash = fnv1a64(out_vec.data(), out_vec.size());
        if (!verify_and_attach(m, repeat, true)) return false;
        emit_measurement(out, cfg.json, m);
        return true;
    };

    auto run_direct_once = [&](uint32_t qd, uint32_t repeat, bool emit) -> bool {
        DirectReader reader;
        if (!reader.open(cfg.file, qd, err)) return false;
        const uint32_t sector_alignment = reader.sector_alignment();
        out_vec.assign(out_bytes, static_cast<uint8_t>(0xA5));
        // Rebuild the grouped plan inside the measured direct wall so both arms pay
        // their grouping cost; the shared plan built earlier is only for reporting.
        PagePlan run_plan;
        const double group_start = now_us();
        if (!build_plan(rows, cfg.table_offset, cfg.row_bytes, run_plan, err)) {
            reader.close();
            return false;
        }
        const double group_us = now_us() - group_start;
        if (run_plan.jobs.size() != plan.jobs.size() || run_plan.total_bytes != plan.total_bytes ||
            run_plan.dedup_rows != plan.dedup_rows) {
            reader.close();
            err = "internal error: rebuilt direct plan differs from shared plan";
            return false;
        }
        DirectRunStats ds;
        const bool ok = reader.run(run_plan, out_vec, ds, err);
        reader.close();
        if (!ok) return false;
        if (!verify_direct_result(ds, run_plan, qd, expected_bytes, err)) return false;
        if (!emit) return true;

        Measurement m;
        m.arm = "direct";
        m.backend = DirectReader::backend_name();
        m.repeat = repeat;
        m.qd = qd;
        m.sector_alignment = sector_alignment;
        m.rows = rows.size();
        m.groups = run_plan.jobs.size();
        m.dedup_rows = run_plan.dedup_rows;
        m.cross_page_groups = run_plan.cross_page_jobs;
        m.requested_bytes = run_plan.total_bytes;
        m.bytes = ds.bytes;
        m.wall_s = ds.wall_s + group_us / 1e6;
        m.group_us = group_us;
        m.iops = m.wall_s > 0.0 ? static_cast<double>(m.groups) / m.wall_s : 0.0;
        m.mib_s = m.wall_s > 0.0 ? (static_cast<double>(m.bytes) / (1024.0 * 1024.0)) / m.wall_s : 0.0;
        m.latency = summarize_latencies(ds.read_us);
        m.read_mean_us = ds.completed_ok != 0 ? ds.read_us_sum / static_cast<double>(ds.completed_ok) : 0.0;
        m.submit_us = ds.submit_us;
        m.wait_us = ds.harvest_us;
        m.assemble_us = ds.assemble_us;
        m.max_inflight = ds.max_inflight;
        m.cache_hits = 0;
        m.pending_submits = ds.pending_submits;
        m.immediate_submits = ds.immediate_submits;
        m.immediate_failures = ds.immediate_failures;
        m.failed = ds.failed;
        m.output_hash = fnv1a64(out_vec.data(), out_vec.size());
        if (!verify_and_attach(m, repeat, true)) return false;
        emit_measurement(out, cfg.json, m);
        return true;
    };

    for (uint32_t w = 0; w < cfg.warmup; ++w) {
        if (cfg.run_native) {
            if (!run_native_once(0, false)) return false;
        }
        if (cfg.run_direct) {
            for (const uint32_t qd : cfg.qd_list) {
                if (!run_direct_once(qd, 0, false)) return false;
            }
        }
    }

    for (uint32_t repeat = 1; repeat <= cfg.repeats; ++repeat) {
        if (cfg.run_native) {
            if (!run_native_once(repeat, true)) return false;
        }
        if (cfg.run_direct) {
            for (const uint32_t qd : cfg.qd_list) {
                if (!run_direct_once(qd, repeat, true)) return false;
            }
        }
    }

    if (native) native->close();
    return true;
}

}  // namespace moe_turbo::ple::transfer
