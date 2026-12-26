#pragma once

#include "domain/ports.hpp"

#include <ostream>
#include <string>

namespace moe_turbo::real_weights {

// Concrete IOutputSink emitting canonical single-line JSONL records.
class JsonlSink final : public IOutputSink {
public:
    explicit JsonlSink(std::ostream& os) noexcept : os_(os) {}

    void emit_session_meta(const SessionMeta& meta) override;
    void emit_case_result(const CaseResult& result) override;
    void emit_session_summary(const SessionSummary& summary) override;

private:
    std::ostream& os_;
};

}  // namespace moe_turbo::real_weights
