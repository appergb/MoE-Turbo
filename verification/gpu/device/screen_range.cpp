#include "fixture.hpp"
#include "draft_head_screen.hpp"

#include <cstring>

namespace {
using namespace moe::check;
using namespace strata::poly;

void replay(int k, int rows, int cols, int narrow) {
    constexpr int top = 16;
    const int total = (rows + 31) / 32;
    const int tail = rows == 248320 ? 7751 : total - 3;
    const int tail_end = tail + 2;
    const int hits = top * cols;
    std::mt19937 rng(4197 + rows + cols);
    Stream stream;
    Inputs x(k, cols, rng, stream);
    auto weights = random_values(static_cast<size_t>(k) * rows, rng);
    const auto v = x.values.get(x.values.capacity);
    // Make the discarded band and the control-token band both contain strong candidates.
    for (int c = 0; c < cols; ++c) {
        for (auto row : {narrow + 80 + c, tail * 32 + c}) {
            const float strength = row < tail * 32 ? 4.f : 2.f;
            for (int i = 0; i < k; ++i) weights[row*k+i] = strength * v[c*k+i];
        }
    }
    Device<float> head(weights.size());
    head.put(weights.data(), weights.size());
    std::vector<int32_t> ids;
    for (int i = 0; i < narrow; ++i) ids.push_back(i);
    for (int i = tail * 32; i < tail_end * 32; ++i) ids.push_back(i);
    Device<int32_t> subset(ids.size());
    subset.put(ids.data(), ids.size());
    Device<uint8_t> full(draft_head_screen_bytes(k, rows));
    Device<uint8_t> packed(draft_head_screen_bytes(k, ids.size()));
    Device<uint8_t> scratch(draft_head_screen_topk_scratch_bytes(rows, cols));
    Device<DraftScreenRange> range(1);
    Device<float> values(hits);
    Device<int32_t> tokens(hits);
    draft_head_screen_pack(head.ptr, 0, k, rows, nullptr, rows, full.ptr, stream.value);
    draft_head_screen_pack(head.ptr, 0, k, rows, subset.ptr, ids.size(), packed.ptr, stream.value);
    stream.sync();

    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    draft_head_screen_topk_range(full.ptr, head.ptr, 0, x.quantized.ptr, x.values.ptr, k, rows,
                                 cols, top, 1.f, nullptr, range.ptr, scratch.ptr, values.ptr,
                                 tokens.ptr, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (bool use_narrow : {false, true, true, false, true}) {
        const DraftScreenRange r = use_narrow ? DraftScreenRange{narrow, tail, tail_end, 1}
                                             : DraftScreenRange{rows, 0, 0, 0};
        range.put(&r, 1);
        check(cudaGraphLaunch(executable, stream.value));
        stream.sync();
        const auto actual = tokens.get(hits);
        const auto scores = values.get(hits);
        const auto candidates = scratch.get(scratch.capacity);
        draft_head_screen_topk(use_narrow ? packed.ptr : full.ptr, head.ptr, 0,
                               x.quantized.ptr, x.values.ptr, k, use_narrow ? ids.size() : rows,
                               cols, top, 1.f, use_narrow ? subset.ptr : nullptr, scratch.ptr,
                               values.ptr, tokens.ptr, stream.value);
        stream.sync();
        const auto expected = tokens.get(hits);
        const auto reference = values.get(hits);
        for (int i = 0; i < hits; ++i) {
            if (actual[i] != expected[i] || std::memcmp(&scores[i], &reference[i], sizeof(float))) {
                const auto baseline = scratch.get(scratch.capacity);
                const auto diff = std::mismatch(candidates.begin(), candidates.end(), baseline.begin());
                std::fprintf(stderr, "screen mismatch k=%d c=%d narrow=%d i=%d id=%d/%d value=%g/%g first_byte=%zu/%zu\n",
                             k, cols, use_narrow, i, actual[i], expected[i], scores[i], reference[i],
                             static_cast<size_t>(diff.first - candidates.begin()), candidates.size());
                throw std::runtime_error("graph and packed shortlist disagree");
            }
        }
        for (int c = 0; c < cols; ++c) {
            const int first = (use_narrow ? tail * 32 : narrow + 80) + c;
            if (actual[c * top] != first) {
                std::fprintf(stderr, "winner k=%d c=%d/%d narrow=%d id=%d/%d\n",
                             k, c, cols, use_narrow, actual[c * top], first);
                throw std::runtime_error("wrong winning band");
            }
        }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    std::printf("verified %d graph top-k scores, width=%d rows=%d columns=%d\n", hits*5, k, rows, cols);
}
}

int main() try {
    for (int columns : {1, 2, 4, 7, 8, 15, 32})
        replay(512, 8192, columns, 4096);
    replay(2048, 8303, 7, 4096);
    replay(2048, 16384, 14, 8192);
    replay(2048, 248320, 7, 65536);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
