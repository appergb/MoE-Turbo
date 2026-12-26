#pragma once

#include <concepts>
#include <cstdio>

namespace moe_turbo::residency::epoch {

template <class T>
concept DigestSink = requires(T& sink, const char* line) {
    { sink.write_line(line) } noexcept;
};

struct FileDigestSink {
    std::FILE* out = stderr;

    void write_line(const char* line) const noexcept {
        if (!out || !line) return;
        std::fputs(line, out);
        std::fputc('\n', out);
    }
};

struct NullDigestSink {
    void write_line(const char*) const noexcept {}
};

static_assert(DigestSink<FileDigestSink>);
static_assert(DigestSink<NullDigestSink>);

}  // namespace moe_turbo::residency::epoch
