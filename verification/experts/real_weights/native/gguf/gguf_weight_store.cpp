#include "gguf/gguf_weight_store.hpp"

#include "cpu_experts.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace moe_turbo::real_weights {
namespace {

bool quant_allowed(int type_id, const std::vector<int>& allowed) noexcept {
    if (allowed.empty()) return true;
    return std::find(allowed.begin(), allowed.end(), type_id) != allowed.end();
}

std::string allowed_list_str(const std::vector<int>& allowed) {
    if (allowed.empty()) return "any CPU-supported quant";
    std::string out;
    for (size_t i = 0; i < allowed.size(); ++i) {
        if (i > 0) out += "/";
        out += strata::ggml_type_name(static_cast<uint32_t>(allowed[i]));
        out += "(" + std::to_string(allowed[i]) + ")";
    }
    return out;
}

std::string shape_str(const std::vector<uint64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

bool shape_matches(const strata::TensorInfo& t, uint64_t d0, uint64_t d1, uint64_t d2) noexcept {
    return t.shape.size() == 3u && t.shape[0] == d0 && t.shape[1] == d1 && t.shape[2] == d2;
}

void check_optional_meta_int(const strata::GgufFile& meta, const std::string& key, int expected) {
    const strata::MetaValue* v = meta.get(key);
    if (!v) return;
    if (!v->is_num() || !strata::meta_is_int_type(v->type)) {
        throw std::runtime_error("GGUF metadata key '" + key + "' is not an integer");
    }
    const int64_t actual = static_cast<int64_t>(v->u);
    if (actual != static_cast<int64_t>(expected)) {
        throw std::runtime_error("GGUF metadata mismatch for '" + key + "': got " +
                                 std::to_string(actual) + ", contract requires " +
                                 std::to_string(expected));
    }
}

void validate_tensor_bounds_and_stride(const strata::GgufModel& model, const strata::TensorInfo& t,
                                       size_t shard_idx, int n_experts, int rows_per_expert,
                                       int cols_per_row, size_t& out_expert_bytes) {
    if (!model.in_bounds(t, shard_idx)) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' in shard " +
                                 std::to_string(shard_idx + 1) +
                                 " is out of file bounds or has invalid block geometry");
    }
    const size_t rb = strata::quant::row_bytes(static_cast<int>(t.type), cols_per_row);
    if (rb == 0) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' type " + std::string(t.type_name()) +
                                 " has invalid row_bytes for cols=" + std::to_string(cols_per_row));
    }
    const uint64_t r64 = static_cast<uint64_t>(rows_per_expert);
    const uint64_t rb64 = static_cast<uint64_t>(rb);
    if (r64 == 0 || rb64 > (std::numeric_limits<uint64_t>::max)() / r64) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' expert byte size overflow");
    }
    const uint64_t exp_bytes = r64 * rb64;
    const uint64_t ne64 = static_cast<uint64_t>(n_experts);
    if (ne64 == 0 || exp_bytes > (std::numeric_limits<uint64_t>::max)() / ne64) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' total byte size overflow");
    }
    const uint64_t expected_total = exp_bytes * ne64;
    const uint64_t payload = strata::tensor_payload_bytes(t);
    if (payload != expected_total) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' payload bytes (" +
                                 std::to_string(payload) + ") != expected (" +
                                 std::to_string(expected_total) + ")");
    }
    const strata::GgufFile& shard = model.shard(shard_idx);
    const uint64_t avail = shard.file_size() - shard.data_start();
    if (t.offset > avail || expected_total > avail - t.offset) {
        throw std::runtime_error("GGUF tensor '" + t.name + "' exceeds shard payload range");
    }
    out_expert_bytes = static_cast<size_t>(exp_bytes);
}

}  // namespace

GgufWeightStore::GgufWeightStore(const std::string& any_shard_path, const ModelContract& contract) {
    if (contract.num_layers <= 0 || contract.experts_per_layer <= 0 || contract.n_embd <= 0 ||
        contract.n_ff <= 0) {
        throw std::runtime_error("Invalid ModelContract: dimensions must be strictly positive");
    }

    model_ = std::make_unique<strata::GgufModel>(strata::GgufModel::open(any_shard_path));

    const strata::GgufFile& meta = model_->meta();
    const strata::MetaValue* arch = meta.get("general.architecture");
    const std::string arch_name = arch ? arch->s : std::string("unknown");

    if (arch_name == "qwen4exp" || arch_name == "qwen35moe") {
        const std::string p = arch_name + ".";
        // Gguf block_count includes the separate NextN prediction head. Only
        // trunk layers occur in the routed-expert stream used by this verifier.
        const auto* blocks = meta.get(p + "block_count");
        const auto* next = meta.get(p + "nextn_predict_layers");
        if (!blocks || !blocks->is_num() || !strata::meta_is_int_type(blocks->type) ||
            blocks->u > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            (next && (!next->is_num() || !strata::meta_is_int_type(next->type) ||
                      next->u >= blocks->u))) {
            throw std::runtime_error("Invalid GGUF block_count or nextn_predict_layers");
        }
        const auto trunk = blocks->u - (next ? next->u : 0u);
        if (trunk != static_cast<uint64_t>(contract.num_layers)) {
            throw std::runtime_error("GGUF trunk block_count mismatch: got " +
                                     std::to_string(trunk) + ", expected " +
                                     std::to_string(contract.num_layers));
        }
        check_optional_meta_int(meta, p + "expert_count", contract.experts_per_layer);
        check_optional_meta_int(meta, p + "embedding_length", contract.n_embd);
        check_optional_meta_int(meta, p + "expert_feed_forward_length", contract.n_ff);
    }

    info_.model_basename = std::filesystem::path(any_shard_path).filename().string();
    info_.architecture = arch_name;
    info_.shard_count = model_->size();
    info_.num_layers = contract.num_layers;
    info_.experts_per_layer = contract.experts_per_layer;
    info_.n_embd = contract.n_embd;
    info_.n_ff = contract.n_ff;
    info_.contract_override = !contract.is_default_qwen4();

    layers_.reserve(static_cast<size_t>(contract.num_layers));
    const uint64_t d_embd = static_cast<uint64_t>(contract.n_embd);
    const uint64_t d_ff = static_cast<uint64_t>(contract.n_ff);
    const uint64_t d_exp = static_cast<uint64_t>(contract.experts_per_layer);

    for (int l = 0; l < contract.num_layers; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        LayerWeightView lv{};
        lv.layer = l;

        size_t s_down = 0;
        const strata::TensorInfo* td = model_->find(prefix + "ffn_down_exps.weight", &s_down);
        if (!td) {
            throw std::runtime_error("GGUF missing required routed-expert tensor: " + prefix +
                                     "ffn_down_exps.weight");
        }
        if (!shape_matches(*td, d_ff, d_embd, d_exp)) {
            throw std::runtime_error("GGUF tensor '" + td->name + "' shape is " +
                                     shape_str(td->shape) + ", expected [" + std::to_string(d_ff) +
                                     ", " + std::to_string(d_embd) + ", " + std::to_string(d_exp) +
                                     "]");
        }
        if (!quant_allowed(static_cast<int>(td->type), contract.allowed_quant_types)) {
            throw std::runtime_error("GGUF tensor '" + td->name + "' quant type " +
                                     std::string(td->type_name()) + "(" + std::to_string(td->type) +
                                     ") not in allowed contract set {" +
                                     allowed_list_str(contract.allowed_quant_types) + "}");
        }
        validate_tensor_bounds_and_stride(*model_, *td, s_down, contract.experts_per_layer,
                                          contract.n_embd, contract.n_ff, lv.down_bytes);
        lv.down_type = static_cast<int>(td->type);
        lv.down_type_name = td->type_name();
        lv.down_base = model_->shard(s_down).tensor_data(*td);
        lv.down_stride = lv.down_bytes;
        lv.down_shard = s_down;

        size_t s_gu = 0;
        if (const strata::TensorInfo* tgu = model_->find(prefix + "ffn_gate_up_exps.weight", &s_gu)) {
            if (!shape_matches(*tgu, d_embd, 2u * d_ff, d_exp)) {
                throw std::runtime_error("GGUF tensor '" + tgu->name + "' shape is " +
                                         shape_str(tgu->shape) + ", expected [" +
                                         std::to_string(d_embd) + ", " +
                                         std::to_string(2u * d_ff) + ", " + std::to_string(d_exp) +
                                         "]");
            }
            if (!quant_allowed(static_cast<int>(tgu->type), contract.allowed_quant_types)) {
                throw std::runtime_error(
                    "GGUF tensor '" + tgu->name + "' quant type " + std::string(tgu->type_name()) +
                    "(" + std::to_string(tgu->type) + ") not in allowed contract set {" +
                    allowed_list_str(contract.allowed_quant_types) + "}");
            }
            size_t gu_stride = 0;
            validate_tensor_bounds_and_stride(*model_, *tgu, s_gu, contract.experts_per_layer,
                                              2 * contract.n_ff, contract.n_embd, gu_stride);
            if ((gu_stride & 1u) != 0u) {
                throw std::runtime_error("GGUF fused tensor '" + tgu->name +
                                         "' has odd expert stride");
            }
            lv.fused_gate_up = true;
            lv.gate_type = static_cast<int>(tgu->type);
            lv.up_type = static_cast<int>(tgu->type);
            lv.gate_type_name = tgu->type_name();
            lv.up_type_name = tgu->type_name();
            lv.gate_stride = gu_stride;
            lv.up_stride = gu_stride;
            lv.gate_bytes = gu_stride / 2u;
            lv.up_bytes = gu_stride / 2u;
            lv.gate_base = model_->shard(s_gu).tensor_data(*tgu);
            lv.up_base = lv.gate_base + lv.gate_bytes;
            lv.gate_shard = s_gu;
            lv.up_shard = s_gu;
        } else {
            size_t s_g = 0, s_u = 0;
            const strata::TensorInfo* tg = model_->find(prefix + "ffn_gate_exps.weight", &s_g);
            const strata::TensorInfo* tu = model_->find(prefix + "ffn_up_exps.weight", &s_u);
            if (!tg) {
                throw std::runtime_error("GGUF missing required routed-expert tensor: " + prefix +
                                         "ffn_gate_exps.weight (and no fused ffn_gate_up_exps.weight)");
            }
            if (!tu) {
                throw std::runtime_error("GGUF missing required routed-expert tensor: " + prefix +
                                         "ffn_up_exps.weight");
            }
            if (!shape_matches(*tg, d_embd, d_ff, d_exp)) {
                throw std::runtime_error("GGUF tensor '" + tg->name + "' shape is " +
                                         shape_str(tg->shape) + ", expected [" +
                                         std::to_string(d_embd) + ", " + std::to_string(d_ff) +
                                         ", " + std::to_string(d_exp) + "]");
            }
            if (!shape_matches(*tu, d_embd, d_ff, d_exp)) {
                throw std::runtime_error("GGUF tensor '" + tu->name + "' shape is " +
                                         shape_str(tu->shape) + ", expected [" +
                                         std::to_string(d_embd) + ", " + std::to_string(d_ff) +
                                         ", " + std::to_string(d_exp) + "]");
            }
            if (!quant_allowed(static_cast<int>(tg->type), contract.allowed_quant_types)) {
                throw std::runtime_error(
                    "GGUF tensor '" + tg->name + "' quant type " + std::string(tg->type_name()) +
                    "(" + std::to_string(tg->type) + ") not in allowed contract set {" +
                    allowed_list_str(contract.allowed_quant_types) + "}");
            }
            if (!quant_allowed(static_cast<int>(tu->type), contract.allowed_quant_types)) {
                throw std::runtime_error(
                    "GGUF tensor '" + tu->name + "' quant type " + std::string(tu->type_name()) +
                    "(" + std::to_string(tu->type) + ") not in allowed contract set {" +
                    allowed_list_str(contract.allowed_quant_types) + "}");
            }
            validate_tensor_bounds_and_stride(*model_, *tg, s_g, contract.experts_per_layer,
                                              contract.n_ff, contract.n_embd, lv.gate_bytes);
            validate_tensor_bounds_and_stride(*model_, *tu, s_u, contract.experts_per_layer,
                                              contract.n_ff, contract.n_embd, lv.up_bytes);
            lv.fused_gate_up = false;
            lv.gate_type = static_cast<int>(tg->type);
            lv.up_type = static_cast<int>(tu->type);
            lv.gate_type_name = tg->type_name();
            lv.up_type_name = tu->type_name();
            lv.gate_base = model_->shard(s_g).tensor_data(*tg);
            lv.up_base = model_->shard(s_u).tensor_data(*tu);
            lv.gate_stride = lv.gate_bytes;
            lv.up_stride = lv.up_bytes;
            lv.gate_shard = s_g;
            lv.up_shard = s_u;
        }

        // Refuse unexpected per-expert external scale tensors that would require NVFP4/Gemma scaling.
        for (const char* sc_suffix : {"ffn_gate_exps.scale", "ffn_up_exps.scale",
                                      "ffn_gate_up_exps.scale", "ffn_down_exps.scale"}) {
            if (model_->find(prefix + sc_suffix) != nullptr) {
                throw std::runtime_error("GGUF layer " + std::to_string(l) +
                                         " carries external expert scale tensor '" + prefix +
                                         sc_suffix + "', unsupported by Q4_K/Q5_K/Q6_K benchmark");
            }
        }

        std::string err;
        if (!strata::poly::cpu_expert_types_ok(lv.gate_type, lv.down_type, contract.n_embd,
                                               contract.n_ff, err)) {
            throw std::runtime_error("Layer " + std::to_string(l) +
                                     " gate/down unsupported by cpu_experts: " + err);
        }
        if (!strata::poly::cpu_expert_types_ok(lv.up_type, lv.down_type, contract.n_embd,
                                               contract.n_ff, err)) {
            throw std::runtime_error("Layer " + std::to_string(l) +
                                     " up/down unsupported by cpu_experts: " + err);
        }

        layers_.push_back(std::move(lv));
    }
}

GgufWeightStore::~GgufWeightStore() = default;

const LayerWeightView& GgufWeightStore::layer(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layers_.size()) {
        throw std::out_of_range("Layer index " + std::to_string(layer_idx) +
                                " out of validated range 0.." +
                                std::to_string(layers_.size() ? layers_.size() - 1 : 0));
    }
    return layers_[static_cast<size_t>(layer_idx)];
}

}  // namespace moe_turbo::real_weights
