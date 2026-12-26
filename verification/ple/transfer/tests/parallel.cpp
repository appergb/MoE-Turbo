#include "inference/prefill/ple/parallel.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace {
using Native = strata::ngram::PleReader;
using moe_turbo::prefill::ple::ParallelReader;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

void native_round_trip(const std::string& path) {
    constexpr unsigned rows = 16384;
    constexpr unsigned offset = 192;
    std::vector<uint8_t> source(rows * 160 + 4096);
    std::mt19937 rng(1459);
    for (auto& b : source) b = static_cast<uint8_t>(rng());
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(source.data()), source.size());
        check(out.good(), "writing test rows");
    }
    std::vector<uint32_t> first(rows + 2), second{54, 0, 54, rows - 1, 113, rows + 1};
    std::iota(first.begin(), first.end(), 0u);
    std::shuffle(first.begin(), first.end(), rng);
    for (unsigned width : {72u, 90u, 160u}) {
        for (unsigned lanes : {1u, 2u, 4u, 8u}) {
            ParallelReader<Native> reader(lanes);
            std::string error;
            check(reader.open(path, offset, rows, 64, 1024, error, true, width), "native open");
            check(reader.lanes() == lanes && reader.cache_capacity() == 1024, "reader budget");
            std::vector<uint8_t> a(first.size() * width + 2, 0xab), b(second.size() * width + 2, 0xba);
            auto t1 = reader.issue(first.data(), first.size(), a.data() + 1);
            auto t2 = reader.issue(second.data(), second.size(), b.data() + 1);
            check(t1.id && t2.id && t1.id != t2.id, "outstanding tickets");
            check(reader.collect(t2, error) && reader.collect(t1, error), "out of order completion");
            check(!reader.collect(t1, error), "double collection");
            auto verify = [&](const auto& ids, const auto& data, int sentinel) {
                check(data.front() == sentinel && data.back() == sentinel, "row guard overwritten");
                for (size_t i = 0; i < ids.size(); ++i) {
                    auto x = data.begin() + 1 + i * width;
                    if (ids[i] >= rows) {
                        check(std::all_of(x, x + width, [](auto v){ return v == 0; }), "invalid row padding");
                    } else {
                        check(std::equal(x, x + width, source.begin() + offset + ids[i] * width),
                              "a repeated, split or reordered row changed");
                    }
                }
            };
            verify(first, a, 0xab);
            verify(second, b, 0xba);
            auto stats = reader.snapshot();
            check(stats.requests == first.size() + second.size(), "posted rows counted twice");
            check(stats.reads && stats.dedup_rows, "expected physical I/O and deduplication");
            auto empty = reader.issue(nullptr, 0, nullptr);
            check(reader.collect(empty, error), "empty ticket");
        }
    }
}

// Pending destinations are written in the destructor on simulated cancellation.
// ASan will catch a reader that releases its scratch pages before closing workers.
struct Delayed {
    using Ticket = Native::Ticket;
    static inline unsigned opened = 0, issued = 0, closed_pending = 0, fail_open = 0, fail_worker = 0;
    static inline int fail_collect = -1, throw_issue = -1;
    unsigned ordinal = 0;
    uint8_t* landing = nullptr;
    uint32_t depth = 0;
    uint64_t cache = 0;
    static inline unsigned allocated_depth = 0;
    bool open(const std::string&, uint64_t, uint64_t, uint32_t limit, uint64_t size,
              std::string&, bool, uint32_t) {
        ordinal = ++opened;
        if (ordinal == fail_worker)
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        if (ordinal == fail_open) return false;
        allocated_depth += limit;
        depth = limit;
        cache = size;
        return true;
    }
    uint64_t cache_capacity() const { return cache; }
    bool is_open() const { return depth != 0; }
    Ticket issue(const uint32_t*, size_t, uint8_t* dst) {
        ++issued;
        landing = dst;
        if (int(ordinal) == throw_issue) throw std::runtime_error("simulated issue failure");
        return {1};
    }
    bool collect(Ticket, std::string& error) {
        if (int(ordinal) == fail_collect) {
            error = "simulated collect failure";
            return false;
        }
        *landing = static_cast<uint8_t>(ordinal);
        landing = nullptr;
        return true;
    }
    ~Delayed() {
        if (landing) {
            *landing = 0xcc;
            ++closed_pending;
        }
        allocated_depth -= depth;
    }
};

void fault_test() {
    std::string err;
    std::vector<uint32_t> ids(512);
    std::iota(ids.begin(), ids.end(), 0u);
    std::vector<uint8_t> output(ids.size() * 72, 0xcd);
    {
        Delayed::fail_open = 3;
        ParallelReader<Delayed> reader(4);
        check(reader.open("p", 0, ids.size(), 32, 120, err, true, 72), "single reader fallback");
        check(reader.lanes() == 1 && Delayed::allocated_depth == 32 && reader.cache_capacity() == 120,
              "failed multi-open leaked resources");
    }
    Delayed::fail_open = 0;
    {
        Delayed::opened = 0;
        Delayed::fail_worker = 2;
        ParallelReader<Delayed> reader(4);
        check(reader.open("p", 0, ids.size(), 32, 120, err, true, 72), "thread pool fallback");
        check(reader.lanes() == 1 && Delayed::allocated_depth == 32, "half-open reader on worker failure");
        Delayed::fail_worker = 0;
    }
    for (int scenario : {0, 1, 2}) {
        Delayed::opened = Delayed::closed_pending = Delayed::issued = 0;
        Delayed::throw_issue = scenario == 1 ? 2 : -1;
        Delayed::fail_collect = scenario == 2 ? 2 : -1;
        {
            ParallelReader<Delayed> reader(4);
            check(reader.open("p", 0, ids.size(), 33, 120, err, true, 72), "open four lanes");
            check(reader.lanes() == 4 && Delayed::allocated_depth == 33, "wrong I/O depth");
            try {
                const auto t = reader.issue(ids.data(), ids.size(), output.data());
                check(scenario != 1, "lost exception");
                if (scenario == 2) check(!reader.collect(t, err) && !err.empty(), "lost failure");
            } catch (const std::runtime_error& e) {
                check(scenario == 1 && std::string(e.what()) == "simulated issue failure", "wrong exception");
            }
        }
        check(Delayed::closed_pending > 0 && !Delayed::allocated_depth, "did not drain before destruction");
        check(std::all_of(output.begin(), output.end(), [](auto v) {return v == 0xcd;}), "partial publication");
    }
}
} // namespace

int main() {
    namespace fs = std::filesystem;
    const auto tmp = fs::current_path() / "ple-parallel-fixture";
    if (!fs::create_directory(tmp)) return 2;
    try {
        native_round_trip((tmp / "rows.bin").string());
        fault_test();
        fs::remove(tmp / "rows.bin");
        fs::remove(tmp);
        std::puts("parallel PLE row ordering, accounting and failure isolation passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        fs::remove(tmp / "rows.bin");
        fs::remove(tmp);
        return 1;
    }
}
