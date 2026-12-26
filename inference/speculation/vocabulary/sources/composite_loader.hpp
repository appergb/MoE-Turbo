#pragma once

#include "../classification/binary_table.hpp"
#include "../domain/ports.hpp"
#include "gguf_loader.hpp"
#include "tiktoken_loader.hpp"

#include <filesystem>
#include <string>

namespace moe_turbo::speculation::vocabulary {

/// Composite IVocabSourceLoader that inspects the file signature and delegates to the matching
/// verified loader (.dvcls -> GGUF -> tiktoken.model). Always fails closed if unrecognized.
class CompositeVocabSourceLoader final : public IVocabSourceLoader {
public:
    bool supports(const std::string& path) const noexcept override {
        return binary_.supports(path) || gguf_.supports(path) || tiktoken_.supports(path);
    }

    bool load(const std::string& path,
              std::int32_t expected_vocab_size,
              VocabClassificationData& out,
              std::string& err) const override {
        if (path.empty()) {
            err = "vocab source path is empty";
            return false;
        }
        if (binary_.supports(path)) return binary_.load(path, expected_vocab_size, out, err);
        if (gguf_.supports(path)) return gguf_.load(path, expected_vocab_size, out, err);
        if (tiktoken_.supports(path)) return tiktoken_.load(path, expected_vocab_size, out, err);
        err = "unrecognized or unreadable vocabulary source '" + path + "'";
        return false;
    }

    /// Resolve an explicit source path or canonical sibling `<draft_dir>/../encoder/tiktoken.model`.
    /// Never scans arbitrary system paths or guesses hardcoded tables.
    static std::string resolve_candidate_path(const std::string& explicit_source,
                                              const std::string& draft_model_dir) {
        if (!explicit_source.empty()) return explicit_source;
        if (draft_model_dir.empty()) return {};
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path base(draft_model_dir);
        const fs::path sibling_dvcls = base.parent_path() / "encoder" / "draft_vocab_classes.dvcls";
        if (fs::is_regular_file(sibling_dvcls, ec)) return sibling_dvcls.string();
        const fs::path sibling_tiktoken = base.parent_path() / "encoder" / "tiktoken.model";
        if (fs::is_regular_file(sibling_tiktoken, ec)) return sibling_tiktoken.string();
        const fs::path local_tiktoken = base / "tiktoken.model";
        if (fs::is_regular_file(local_tiktoken, ec)) return local_tiktoken.string();
        return {};
    }

private:
    BinaryTableCodec binary_{};
    GgufSourceLoader gguf_{};
    TiktokenSourceLoader tiktoken_{};
};

}  // namespace moe_turbo::speculation::vocabulary
