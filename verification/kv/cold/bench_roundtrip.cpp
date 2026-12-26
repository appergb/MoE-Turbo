// Real asynchronous round-trip measurement for the cold-tier KV storage.
// Standalone C++17. Usage: bench_roundtrip [options]
// Exercises ColdFile::try_write / try_read through the bounded async engine
// (IOCP on Windows, POSIX worker pool locally), verifies every read byte
// against a deterministic pattern, and prints one JSON report.

#include "inference/kv/cold/cold_file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace moe_turbo::kv;

namespace {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Config {
    std::filesystem::path file = ".work/kv-cold/bench-roundtrip.bin";
    std::uint64_t bytes = 32ull * 1024ull * 1024ull;
    std::uint64_t ops = 2048;
    std::uint64_t inflight = 16;
    std::uint64_t block = 4096;
    bool flush = true;
    bool keep = false;
};

void print_usage() {
    std::fprintf(stderr,
                 "usage: bench_roundtrip [options]\n"
                 "  --file PATH     backing file (default .work/kv-cold/bench-roundtrip.bin)\n"
                 "  --bytes N       payload capacity, multiple of 4096 (default 32 MiB)\n"
                 "  --ops N         async read operations (default 2048)\n"
                 "  --inflight N    bounded concurrent requests (default 16)\n"
                 "  --block N       request size, 4096 multiple (default 4096)\n"
                 "  --no-flush      skip flush between write and read phases\n"
                 "  --keep          keep the backing file\n"
                 "  --help          show this text\n");
}

std::uint64_t parse_u64(const std::string& text, const char* option) {
    if (text.empty() || text[0] == '-') throw UsageError(std::string(option) + ": bad number");
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0')
        throw UsageError(std::string(option) + ": bad number '" + text + "'");
    return static_cast<std::uint64_t>(value);
}

void parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError(arg + " requires a value");
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else if (arg == "--file") {
            cfg.file = value();
        } else if (arg == "--bytes") {
            cfg.bytes = parse_u64(value(), "--bytes");
        } else if (arg == "--ops") {
            cfg.ops = parse_u64(value(), "--ops");
        } else if (arg == "--inflight") {
            cfg.inflight = parse_u64(value(), "--inflight");
        } else if (arg == "--block") {
            cfg.block = parse_u64(value(), "--block");
        } else if (arg == "--no-flush") {
            cfg.flush = false;
        } else if (arg == "--keep") {
            cfg.keep = true;
        } else {
            throw UsageError("unknown option '" + arg + "'");
        }
    }
}

void validate_config(const Config& cfg) {
    if (cfg.file.empty()) throw UsageError("--file must not be empty");
    if (cfg.block == 0 || cfg.block % kPageBytes != 0 || cfg.block > kColdMaxRequestBytes)
        throw UsageError("--block must be a nonzero 4 KiB multiple");
    if (cfg.bytes == 0 || cfg.bytes % kPageBytes != 0)
        throw UsageError("--bytes must be a nonzero 4 KiB multiple");
    if (cfg.bytes % cfg.block != 0)
        throw UsageError("--bytes must be a multiple of --block");
    if (cfg.bytes > (1ull << 40) || cfg.ops == 0 || cfg.ops > 10'000'000ull ||
        cfg.inflight == 0 || cfg.inflight > 4096ull)
        throw UsageError("--bytes/--ops/--inflight out of supported range");
}

std::int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::uint8_t pattern_byte(std::uint64_t offset) noexcept {
    std::uint64_t x = offset * 0x9E3779B97F4A7C15ull;
    x ^= x >> 32;
    x *= 0xD6E8FEB86659FD93ull;
    x ^= x >> 32;
    return static_cast<std::uint8_t>(x >> 56);
}

void fill_pattern(std::uint8_t* dst, std::uint64_t offset, std::size_t len) {
    for (std::size_t i = 0; i < len; ++i)
        dst[i] = pattern_byte(offset + static_cast<std::uint64_t>(i));
}

bool matches_pattern(const std::uint8_t* src, std::uint64_t offset, std::size_t len) {
    for (std::size_t i = 0; i < len; ++i) {
        if (src[i] != pattern_byte(offset + static_cast<std::uint64_t>(i))) return false;
    }
    return true;
}

struct LatencyStats {
    std::uint64_t count = 0;
    double min_us = 0.0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

double percentile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size());
    std::size_t idx = pos <= 1.0 ? 0u : static_cast<std::size_t>(std::ceil(pos)) - 1u;
    if (idx >= sorted.size()) idx = sorted.size() - 1u;
    return sorted[idx];
}

LatencyStats summarize(std::vector<double> samples) {
    LatencyStats s;
    s.count = static_cast<std::uint64_t>(samples.size());
    if (samples.empty()) return s;
    double sum = 0.0;
    for (const double v : samples) sum += v;
    s.mean_us = sum / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    s.min_us = samples.front();
    s.max_us = samples.back();
    s.p50_us = percentile(samples, 0.50);
    s.p95_us = percentile(samples, 0.95);
    s.p99_us = percentile(samples, 0.99);
    return s;
}

struct PhaseResult {
    std::uint64_t ops = 0;
    std::uint64_t bytes = 0;
    double seconds = 0.0;
    LatencyStats latency;
};

PhaseResult run_write_phase(ColdFile& file, const Config& cfg) {
    const std::size_t block = static_cast<std::size_t>(cfg.block);
    const std::uint64_t total_ops = cfg.bytes / cfg.block;
    const std::size_t window =
        static_cast<std::size_t>(std::min<std::uint64_t>(cfg.inflight, total_ops));
    std::unordered_map<ColdRequestId, std::int64_t> started;
    started.reserve(window * 2u + 1u);
    std::vector<double> latencies;
    latencies.reserve(static_cast<std::size_t>(total_ops));
    std::uint64_t next = 0;

    auto submit_next = [&](AlignedBuffer buffer) {
        const std::uint64_t offset = next * cfg.block;
        fill_pattern(buffer.data(), offset, block);
        const std::int64_t t0 = now_ns();
        ColdSubmission sub = file.try_write(offset, std::move(buffer));
        if (!sub) {
            throw std::runtime_error(std::string("write submit rejected: ") +
                                     to_string(sub.status.code));
        }
        started.emplace(sub.id, t0);
        ++next;
    };

    const std::int64_t phase_start = now_ns();
    for (std::size_t i = 0; i < window; ++i) submit_next(AlignedBuffer(block));
    std::uint64_t done = 0;
    while (done < total_ops) {
        ColdCompletion c;
        if (!file.wait(c)) throw std::runtime_error("write wait returned false");
        const std::int64_t t1 = now_ns();
        const auto it = started.find(c.id);
        if (it == started.end()) throw std::runtime_error("unexpected write completion id");
        latencies.push_back(static_cast<double>(t1 - it->second) / 1000.0);
        started.erase(it);
        if (c.status.code != ColdErrorCode::ok || c.op != ColdOp::write ||
            c.bytes != block || static_cast<std::uint64_t>(c.bytes) != cfg.block ||
            c.status.bytes_transferred != cfg.block || !c.buffer || c.buffer.size() != block) {
            throw std::runtime_error(std::string("write completion failed: ") +
                                     to_string(c.status.code));
        }
        ++done;
        if (next < total_ops) submit_next(std::move(c.buffer));
    }
    const std::int64_t phase_end = now_ns();
    ColdCompletion extra;
    if (file.poll(extra)) throw std::runtime_error("unexpected extra write completion");

    PhaseResult result;
    result.ops = total_ops;
    result.bytes = cfg.bytes;
    result.seconds = static_cast<double>(phase_end - phase_start) / 1e9;
    result.latency = summarize(std::move(latencies));
    return result;
}

PhaseResult run_read_phase(ColdFile& file, const Config& cfg) {
    const std::size_t block = static_cast<std::size_t>(cfg.block);
    const std::uint64_t total_ops = cfg.ops;
    const std::uint64_t block_pages = cfg.block / kPageBytes;
    const std::uint64_t total_pages = cfg.bytes / kPageBytes;
    if (block_pages > total_pages) throw std::runtime_error("block larger than capacity");
    const std::uint64_t page_choices = total_pages - block_pages + 1u;

    // Deterministic scattered offsets across the whole payload.
    std::vector<std::uint64_t> offsets(static_cast<std::size_t>(total_ops));
    std::uint64_t rng = 0x243F6A8885A308D3ull ^ cfg.ops;
    for (std::uint64_t& off : offsets) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const std::uint64_t page = (rng >> 17) % page_choices;
        off = page * kPageBytes;
    }

    struct Pending {
        std::uint64_t offset = 0;
        std::int64_t start_ns = 0;
    };
    const std::size_t window =
        static_cast<std::size_t>(std::min<std::uint64_t>(cfg.inflight, total_ops));
    std::unordered_map<ColdRequestId, Pending> pending;
    pending.reserve(window * 2u + 1u);
    std::vector<double> latencies;
    latencies.reserve(static_cast<std::size_t>(total_ops));
    std::uint64_t next = 0;

    auto submit_next = [&](AlignedBuffer buffer) {
        const std::uint64_t offset = offsets[static_cast<std::size_t>(next)];
        const std::int64_t t0 = now_ns();
        ColdSubmission sub = file.try_read(offset, std::move(buffer));
        if (!sub) {
            throw std::runtime_error(std::string("read submit rejected: ") +
                                     to_string(sub.status.code));
        }
        pending.emplace(sub.id, Pending{offset, t0});
        ++next;
    };

    const std::int64_t phase_start = now_ns();
    for (std::size_t i = 0; i < window; ++i) submit_next(AlignedBuffer(block));
    std::uint64_t done = 0;
    while (done < total_ops) {
        ColdCompletion c;
        if (!file.wait(c)) throw std::runtime_error("read wait returned false");
        const std::int64_t t1 = now_ns();
        const auto it = pending.find(c.id);
        if (it == pending.end()) throw std::runtime_error("unexpected read completion id");
        const Pending p = it->second;
        pending.erase(it);
        latencies.push_back(static_cast<double>(t1 - p.start_ns) / 1000.0);
        if (c.status.code != ColdErrorCode::ok || c.op != ColdOp::read ||
            c.offset != p.offset || c.bytes != block ||
            static_cast<std::uint64_t>(c.bytes) != cfg.block ||
            c.status.bytes_transferred != cfg.block || !c.buffer ||
            c.buffer.size() != block) {
            throw std::runtime_error(std::string("read completion failed: ") +
                                     to_string(c.status.code) + " at offset " +
                                     std::to_string(p.offset));
        }
        if (!matches_pattern(c.buffer.data(), p.offset, block)) {
            throw std::runtime_error("read byte verification failed at offset " +
                                     std::to_string(p.offset));
        }
        ++done;
        if (next < total_ops) submit_next(std::move(c.buffer));
    }
    const std::int64_t phase_end = now_ns();
    ColdCompletion extra;
    if (file.poll(extra)) throw std::runtime_error("unexpected extra read completion");

    PhaseResult result;
    result.ops = total_ops;
    result.bytes = total_ops * cfg.block;
    result.seconds = static_cast<double>(phase_end - phase_start) / 1e9;
    result.latency = summarize(std::move(latencies));
    return result;
}

void print_phase(const char* name, const PhaseResult& p) {
    const double mib = static_cast<double>(p.bytes) / (1024.0 * 1024.0);
    const double mib_s = p.seconds > 0.0 ? mib / p.seconds : 0.0;
    const double ops_s = p.seconds > 0.0 ? static_cast<double>(p.ops) / p.seconds : 0.0;
    const LatencyStats& l = p.latency;
    std::printf("  \"%s\": {\n", name);
    std::printf("    \"ops\": %llu,\n", static_cast<unsigned long long>(p.ops));
    std::printf("    \"bytes\": %llu,\n", static_cast<unsigned long long>(p.bytes));
    std::printf("    \"seconds\": %.6f,\n", p.seconds);
    std::printf("    \"mib_per_s\": %.3f,\n", mib_s);
    std::printf("    \"ops_per_s\": %.3f,\n", ops_s);
    std::printf("    \"latency_us\": {\"count\": %llu, \"min\": %.3f, \"mean\": %.3f, "
                "\"p50\": %.3f, \"p95\": %.3f, \"p99\": %.3f, \"max\": %.3f}\n",
                static_cast<unsigned long long>(l.count), l.min_us, l.mean_us, l.p50_us,
                l.p95_us, l.p99_us, l.max_us);
    std::printf("  },\n");
}

int run(const Config& cfg) {
    const std::filesystem::path parent = cfg.file.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
    ColdFileOptions opts;
    opts.max_inflight = static_cast<std::size_t>(cfg.inflight);
    opts.capacity_bytes = cfg.bytes;
    opts.generation = 0x4D4F45545552424Full;
    ColdFile file = ColdFile::create(cfg.file, opts);
    const std::string backend = file.backend();
    const bool unbuffered = file.unbuffered();

    const PhaseResult write = run_write_phase(file, cfg);
    double flush_ms = 0.0;
    if (cfg.flush) {
        const std::int64_t t0 = now_ns();
        const ColdStatus st = file.flush();
        const std::int64_t t1 = now_ns();
        if (!st.ok()) {
            throw std::runtime_error(std::string("flush failed: ") + to_string(st.code) +
                                     " os=" + std::to_string(st.os_error));
        }
        flush_ms = static_cast<double>(t1 - t0) / 1e6;
    }
    const PhaseResult read = run_read_phase(file, cfg);
    file.close();

    if (!cfg.keep) {
        std::error_code ec;
        std::filesystem::remove(cfg.file, ec);
    }

    std::printf("{\n");
    std::printf("  \"backend\": \"%s\",\n", backend.c_str());
    std::printf("  \"unbuffered\": %s,\n", unbuffered ? "true" : "false");
    std::printf("  \"capacity_bytes\": %llu,\n", static_cast<unsigned long long>(cfg.bytes));
    std::printf("  \"block_bytes\": %llu,\n", static_cast<unsigned long long>(cfg.block));
    std::printf("  \"inflight\": %llu,\n", static_cast<unsigned long long>(cfg.inflight));
    std::printf("  \"ops\": %llu,\n", static_cast<unsigned long long>(cfg.ops));
    std::printf("  \"flush\": %s,\n", cfg.flush ? "true" : "false");
    std::printf("  \"flush_ms\": %.3f,\n", flush_ms);
    print_phase("write", write);
    print_phase("read", read);
    std::printf("  \"verified\": true,\n");
    std::printf("  \"latency_scope\": \"submit_to_reap_caller\"\n");
    std::printf("}\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    try {
        parse_args(argc, argv, cfg);
        validate_config(cfg);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "bench_roundtrip: %s\n", e.what());
        print_usage();
        return 2;
    }
    try {
        return run(cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_roundtrip failed: %s\n", e.what());
        return 1;
    }
}
