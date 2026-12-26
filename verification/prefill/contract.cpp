#include "inference/prefill/standby.hpp"
#include "cuda_moe_agg.hpp"
#include "ple_warmer.hpp"

#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace moe_turbo::prefill;
using namespace strata::poly;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void pages() {
    constexpr std::size_t file_bytes = 11'520'258'048;
    constexpr std::size_t ram = 32496 * MiB;
    for (const auto* input : {"", "0", "-1", "1M", "2.5", "18446744073709551616", "16385"})
        check(!standby_bytes(input, file_bytes, ram, ram), "invalid budget");
    check(standby_bytes("11264", file_bytes, ram, 4096 * MiB) == file_bytes, "tensor end");
    check(standby_bytes("1", file_bytes, ram, ram) == MiB, "explicit budget");
    check(standby_bytes("8192", file_bytes, 8192 * MiB, ram) == 3072 * MiB, "memory cap");
    check(!standby_bytes("11264", file_bytes, ram, 2047 * MiB), "low memory");

    // Deliberately misalign a subrange. Only its interior pages may be released.
    std::vector<std::uint8_t> file(257 * 4096 + 193, 17);
    const auto before = file;
    const auto* base = file.data() + 192;
    const auto bytes = file.size() - 192;
    const auto range = ple_interior_pages(base, bytes, 4096);
    PleWarmer reader;
    std::size_t released = 0;
    bool aligned = true;
    auto release = [&](const std::uint8_t* start, std::size_t n) {
        aligned &= reinterpret_cast<std::uintptr_t>(start) == range.begin + released;
        aligned &= n != 0 && n % 4096 == 0;
        released += n;
    };
    check(!before_ready(reader, base, 0, 4096, release), "zero requests must be ignored");
    check(before_ready(reader, base, bytes, 4096, release), "reader startup");
    check(!reader.active() && aligned && released == range.bytes(), "incomplete warm-up");
    check(before == file, "weight changes");
}

void windows() {
    static_assert(parse_cuda_agg_win_outer("32768", ring_limit) == 32768);
    static_assert(parse_cuda_agg_win_outer("32769", ring_limit) == ring_limit);
    static_assert(parse_cuda_agg_win_outer("32768") == 16384);
    for (int limit : {20480, 22528, 24576, ring_limit}) {
        for (int batch : {256, 512, 1024, 2048}) {
            for (int tokens : {16384, 17745, 21166, 24576, 32767, 32768, 32769, 131071}) {
                std::vector<int> packs;
                for (int i = 0; i < tokens; i += batch) packs.push_back(std::min(batch, tokens - i));
                auto groups = partition_cuda_agg_windows_balanced(
                    packs.data(), static_cast<int>(packs.size()), limit, (limit + 255) / 256);
                if (tokens <= limit) check(groups.size() == 1, "redundant expert reload");
                int cursor = 0, consumed = 0;
                for (const auto& w : groups) {
                    check(w.p0 == cursor && w.p1 > cursor && w.p1 <= static_cast<int>(packs.size()),
                          "missing or repeated pack");
                    int count = std::accumulate(packs.begin() + cursor, packs.begin() + w.p1, 0);
                    check(count == w.tokens && count <= limit, "window token count");
                    consumed += count;
                    cursor = w.p1;
                }
                check(consumed == tokens, "incomplete forward");
            }
        }
    }
}
} // namespace

int main() {
    pages();
    windows();
    std::puts("Read-only PLE and 128 window partitions passed");
}
