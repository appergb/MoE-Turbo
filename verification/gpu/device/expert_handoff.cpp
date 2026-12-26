#include "fixture.hpp"
#include "moe_grouped.hpp"
#include "moe_turbo_handoff.hpp"
#include "strata/poly/kernels.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
using namespace moe::check;
namespace poly = strata::poly;

constexpr int hidden = 2048, intermediate = 512, routes = 8, experts = 256;

std::vector<int32_t> routing(int rows) {
    std::vector<int32_t> ids(rows * routes);
    for (int i = 0; i < rows * routes; ++i)
        ids[i] = i % routes < 4 ? (i % routes) : 4 + (i % 123);
    return ids;
}

void count_and_publish(int rows) {
    Stream stream;
    const auto ids = routing(rows);
    std::mt19937 rng(286);
    auto input = random_values(rows * hidden, rng);
    auto weights = random_values(rows * routes, rng);
    Device<int> picks(ids.size()), counts(experts);
    Device<uint32_t> seq(2);
    Device<poly::ExpertBell> bell(1);
    Device<float> x(input.size()), hx(input.size()), w(weights.size());
    Device<void*> slots(experts);
    picks.put(ids.data(), ids.size());
    x.put(input.data(), input.size());
    w.put(weights.data(), weights.size());
    for (int pattern : {0, 1, 2}) {
        std::array<void*, experts> table{};
        for (int e = 0; e < experts; ++e)
            if (pattern == 0 || (pattern == 1 && e % 3)) table[e] = x.ptr;
        slots.put(table.data(), table.size());
        check(cudaMemsetAsync(bell.ptr, 0, sizeof(poly::ExpertBell), stream.value));
        check(cudaMemsetAsync(seq.ptr, 0, 2 * sizeof(uint32_t), stream.value));
        check(cudaMemsetAsync(counts.ptr, 0, experts * sizeof(int), stream.value));
        poly::publish_and_count(slots.ptr, picks.ptr, w.ptr, experts, 21, x.ptr, hx.ptr, hidden,
                                rows, bell.ptr, seq.ptr, counts.ptr, stream.value);
        stream.sync();
        auto host = bell.get(1);
        auto& b = host.front();
        std::vector<int> expected(experts);
        int cold = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int e = ids[i];
            ++expected[e];
            if (table[e]) continue;
            if (b.e[cold] != e || b.row[cold] != int(i / routes) || b.w[cold] != weights[i])
                throw std::runtime_error("Wrong CPU job order");
            ++cold;
        }
        if (counts.get(experts) != expected || b.n != cold || (b.ring != 0) != (cold != 0))
            throw std::runtime_error("Doorbell count mismatch");
        if (cold && (b.layer != 21 || b.rows != rows || seq.get(2)[1] != b.ring ||
                     hx.get(input.size()) != input))
            throw std::runtime_error("Incomplete CPU handoff");
    }
}

size_t matrix_size(int type) {
    return (hidden * intermediate / 256) * size_t(type == 12 ? 144 : type == 13 ? 176 : 210);
}

void initialize(uint8_t* data, int type, std::mt19937& rng) {
    const size_t step = matrix_size(type) / (hidden * intermediate / 256);
    for (size_t i = 0; i < matrix_size(type); i += step) {
        for (size_t j = 0; j < step; ++j) data[i+j] = uint8_t(rng());
        const uint16_t scale = 0x1000;
        std::memcpy(data + i + (type == 14 ? 208 : 0), &scale, sizeof(scale));
        if (type != 14) std::memcpy(data + i + 2, &scale, sizeof(scale));
    }
}

void compare(int gate, int down, int n) {
    std::mt19937 rng(1009 + n);
    const size_t g = matrix_size(gate), size = 2*g + matrix_size(down);
    std::vector<uint8_t> bytes(size);
    initialize(bytes.data(), gate, rng);
    initialize(bytes.data()+g, gate, rng);
    initialize(bytes.data()+2*g, down, rng);
    Stream stream;
    Inputs input(hidden, n, rng, stream);
    Device<uint8_t> hot(size), placeholder(size), groups(poly::kPolyMoeGroupBytes);
    Device<uint8_t> hq(strata::kernels::native_q8_1_bytes(intermediate, 1) * n * routes);
    Device<float> output(n * routes * hidden);
    Device<void*> slots(experts);
    Device<int32_t> ids(n * routes);
    hot.put(bytes.data(), size);
    check(cudaMemsetAsync(placeholder.ptr, 0, size, stream.value));
    const auto route = routing(n);
    ids.put(route.data(), route.size());
    poly::PolyMoeFusedArgs a;
    a.n_tok = n;
    a.n_used = routes;
    a.n_embd = hidden;
    a.n_ff = intermediate;
    a.table = slots.ptr;
    a.ids = ids.ptr;
    a.up_off = g;
    a.down_off = 2*g;
    a.xq = input.quantized.ptr;
    a.hq = hq.ptr;
    a.out = output.ptr;
    a.grp_buf = groups.ptr;
    a.grp_bytes = groups.capacity;
    a.clamp_limit = std::numeric_limits<float>::infinity();
    auto launch = [&] {
        check(cudaMemsetAsync(hq.ptr, 0xff, hq.capacity, stream.value));
        check(cudaMemsetAsync(output.ptr, 0xff, output.capacity*sizeof(float), stream.value));
        if (!poly::poly_moe_fused_run(gate, down, a, stream.value))
            throw std::runtime_error("Missing grouped expert kernel");
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    for (int shift : {0, 1, 2}) {
        std::array<void*, experts> table{};
        for (int e = 0; e < experts; ++e)
            table[e] = ((e + shift) % 3) ? hot.ptr : placeholder.ptr;
        slots.put(table.data(), table.size());
        a.cpu_placeholder = nullptr;
        launch();
        stream.sync();
        const auto reference = output.get(output.capacity);
        if (!exec) {
            a.cpu_placeholder = placeholder.ptr;
            check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
            launch();
            check(cudaStreamEndCapture(stream.value, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));
        }
        check(cudaGraphLaunch(exec, stream.value));
        stream.sync();
        const auto candidate = output.get(output.capacity);
        if (std::memcmp(candidate.data(), reference.data(), output.capacity * sizeof(float)))
            throw std::runtime_error("Grouped results changed when CPU placeholders moved");
        for (size_t i = 0; i < route.size(); ++i) {
            bool nonzero = false;
            for (int j = 0; j < hidden; ++j) {
                const auto v = candidate[i * hidden + j];
                if (!std::isfinite(v)) throw std::runtime_error("Unwritten or invalid result");
                nonzero |= v != 0;
            }
            if (nonzero != (table[route[i]] == hot.ptr))
                throw std::runtime_error("Wrong scatter destination");
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
}
}

int main() try {
    for (int n : {1, 2, 3, 4, 7, 8, 12, 16}) {
        count_and_publish(n);
        compare(12, 12, n);
        compare(13, 13, n);
        compare(12, 14, n);
    }
    std::puts("Expert handoff passed for 8 widths, 3 CPU job patterns and 72 graph replays");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
