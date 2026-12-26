#include "domain/sha256.hpp"
#include "domain/synth.hpp"
#include "domain/types.hpp"
#include "gguf/gguf_weight_store.hpp"
#include "manifest/json_manifest_reader.hpp"
#include "moe_turbo_team.hpp"
#include "moe_turbo_wave.hpp"
#include "output/jsonl_sink.hpp"
#include "runner/benchmark_service.hpp"
#include "runner/cpu_expert_kernel.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/types.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moe_turbo::real_weights;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("moe-rw-test-" + tag + "-" + std::to_string(tick));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Kv {
    std::string key;
    uint32_t type = 8;  // 8=string, 2=u16, 4=u32, 5=i32
    std::string s;
    uint64_t u = 0;
};

Kv kv_str(const std::string& k, const std::string& v) { return Kv{k, 8, v, 0}; }
Kv kv_u16(const std::string& k, uint64_t v) { return Kv{k, 2, {}, v}; }
Kv kv_u32(const std::string& k, uint64_t v) { return Kv{k, 4, {}, v}; }
Kv kv_i32(const std::string& k, uint64_t v) { return Kv{k, 5, {}, v}; }

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 12;
    uint64_t seed = 1;
};

// Generates valid finite quantized super-blocks (Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8)
// with deterministic positive FP16 scales so outputs are strictly finite and non-zero.
std::vector<uint8_t> make_quant_payload(uint32_t type, uint64_t bytes, uint64_t seed) {
    const auto* info = strata::quant::type_info(static_cast<int>(type));
    if (!info || info->bytes == 0 || (bytes % info->bytes) != 0) {
        throw std::runtime_error("make_quant_payload: invalid type/bytes");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(bytes));
    SplitMix64 rng(seed ^ (static_cast<uint64_t>(type) * 0x9e3779b97f4a7c15ull));
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }
    for (size_t off = 0; off < buf.size(); off += info->bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x2400u + (rng.next_u64() % 0x0400u));
        const size_t pos = (type == 14u) ? 208u : 0u;
        std::memcpy(buf.data() + off + pos, &scale, 2);
        if (type == 12u || type == 13u) {
            const uint16_t dmin = static_cast<uint16_t>(0x2000u + (rng.next_u64() % 0x0200u));
            std::memcpy(buf.data() + off + 2u, &dmin, 2);
        }
    }
    return buf;
}

void write_gguf_shard(const fs::path& path, const std::vector<Kv>& kvs,
                      const std::vector<SynthTensor>& tensors, uint64_t truncate_bytes = 0) {
    std::vector<uint8_t> out;
    auto put = [&](const void* p, size_t n) {
        const auto* bp = static_cast<const uint8_t*>(p);
        out.insert(out.end(), bp, bp + n);
    };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto put_str = [&](const std::string& s) {
        put64(static_cast<uint64_t>(s.size()));
        put(s.data(), s.size());
    };

    put32(0x46554747u);  // "GGUF"
    put32(3u);           // v3
    put64(static_cast<uint64_t>(tensors.size()));
    put64(static_cast<uint64_t>(kvs.size()));

    for (const auto& k : kvs) {
        put_str(k.key);
        put32(k.type);
        if (k.type == 8u) {
            put_str(k.s);
        } else if (k.type == 2u) {
            const uint16_t v = static_cast<uint16_t>(k.u);
            put(&v, 2);
        } else {
            const uint32_t v = static_cast<uint32_t>(k.u);
            put(&v, 4);
        }
    }

    std::vector<uint64_t> offsets;
    std::vector<uint64_t> sizes;
    uint64_t cursor = 0;
    for (const auto& t : tensors) {
        strata::TensorInfo ti{};
        ti.shape = t.shape;
        ti.type = t.type;
        const uint64_t n = strata::tensor_payload_bytes(ti);
        if (n == 0) throw std::runtime_error("Bad tensor byte count in test fixture");
        put_str(t.name);
        put32(static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(cursor);
        offsets.push_back(cursor);
        sizes.push_back(n);
        cursor = (cursor + n + 31u) / 32u * 32u;
    }

    const size_t data_start = (out.size() + 31u) / 32u * 32u;
    out.resize(data_start, 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
        out.resize(data_start + static_cast<size_t>(offsets[i]), 0u);
        const auto payload = make_quant_payload(tensors[i].type, sizes[i], tensors[i].seed);
        out.insert(out.end(), payload.begin(), payload.end());
    }

    if (truncate_bytes > 0u) {
        const size_t drop = static_cast<size_t>(std::min<uint64_t>(truncate_bytes, out.size()));
        out.resize(out.size() - drop);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!f) throw std::runtime_error("Failed writing synthetic GGUF shard: " + path.string());
}

std::vector<std::string> write_3shard_model(const fs::path& dir, int n_embd, int n_ff, int n_exp,
                                            uint32_t l0_down_type = 14u,
                                            uint64_t trunc_shard3 = 0u,
                                            bool add_extra_scale = false,
                                            uint32_t nextn = 0, uint32_t blocks = 3) {
    // 3 shards:
    //   shard 1: metadata only (like Unsloth UD-Q4_K_XL!)
    //   shard 2: layer 0 down, layer 1 gate+up+down
    //   shard 3: layer 0 gate+up, layer 2 fused gate_up + down
    const uint64_t de = static_cast<uint64_t>(n_embd);
    const uint64_t df = static_cast<uint64_t>(n_ff);
    const uint64_t nx = static_cast<uint64_t>(n_exp);

    std::vector<SynthTensor> s2 = {
        {"blk.0.ffn_down_exps.weight", {df, de, nx}, l0_down_type, 101},
        {"blk.1.ffn_gate_exps.weight", {de, df, nx}, 13u, 102},  // Q5_K
        {"blk.1.ffn_up_exps.weight", {de, df, nx}, 13u, 103},    // Q5_K
        {"blk.1.ffn_down_exps.weight", {df, de, nx}, 14u, 104},  // Q6_K
    };
    std::vector<SynthTensor> s3 = {
        {"blk.0.ffn_gate_exps.weight", {de, df, nx}, 12u, 201},         // Q4_K
        {"blk.0.ffn_up_exps.weight", {de, df, nx}, 12u, 202},           // Q4_K
        {"blk.2.ffn_gate_up_exps.weight", {de, 2u * df, nx}, 14u, 203}, // fused Q6_K
        {"blk.2.ffn_down_exps.weight", {df, de, nx}, 12u, 204},         // Q4_K
    };
    if (add_extra_scale) {
        s3.push_back({"blk.0.ffn_down_exps.scale", {nx, 1u}, 0u, 300});
    }
    const uint64_t total_tensors = static_cast<uint64_t>(s2.size() + s3.size());

    auto shard_path = [&](int idx1) {
        char name[64];
        std::snprintf(name, sizeof(name), "Qwen4-Synth-%05d-of-00003.gguf", idx1);
        return (dir / name).string();
    };

    std::vector<Kv> kv1 = {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", blocks),
        kv_u32("qwen4exp.expert_count", nx),
        kv_u32("qwen4exp.embedding_length", de),
        kv_u32("qwen4exp.expert_feed_forward_length", df),
        kv_u16("split.no", 0u),
        kv_u16("split.count", 3u),
        kv_i32("split.tensors.count", total_tensors),
    };
    if (nextn) kv1.push_back(kv_u32("qwen4exp.nextn_predict_layers", nextn));
    const std::vector<Kv> kv2 = {
        kv_u16("split.no", 1u),
        kv_u16("split.count", 3u),
        kv_i32("split.tensors.count", total_tensors),
    };
    const std::vector<Kv> kv3 = {
        kv_u16("split.no", 2u),
        kv_u16("split.count", 3u),
        kv_i32("split.tensors.count", total_tensors),
    };

    const std::vector<std::string> paths = {shard_path(1), shard_path(2), shard_path(3)};
    write_gguf_shard(paths[0], kv1, {});
    write_gguf_shard(paths[1], kv2, s2);
    write_gguf_shard(paths[2], kv3, s3, trunc_shard3);
    return paths;
}

void test_sha256_vectors() {
    check(Sha256::hash_bytes_hex(nullptr, 0) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty string");
    const char* abc = "abc";
    check(Sha256::hash_bytes_hex(reinterpret_cast<const uint8_t*>(abc), 3) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc'");
    const char* long_msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(Sha256::hash_bytes_hex(reinterpret_cast<const uint8_t*>(long_msg), std::strlen(long_msg)) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256 two-block vector");

    const float pos_zero = +0.0f;
    const float neg_zero = -0.0f;
    check(Sha256::hash_floats_le_hex(&pos_zero, 1) != Sha256::hash_floats_le_hex(&neg_zero, 1),
          "SHA-256 float LE distinguishes +0.0f and -0.0f");
}

void test_synth_determinism() {
    const auto x1 = synthesize_activations(20260435ull, 2, 512);
    const auto x2 = synthesize_activations(20260435ull, 2, 512);
    check(x1 == x2, "synthesize_activations is deterministic");
    const std::string h1 = Sha256::hash_floats_le_hex(x1.data(), x1.size());
    const std::string h2 = Sha256::hash_floats_le_hex(x2.data(), x2.size());
    check(h1 == h2 && h1.size() == 64u, "synthesize_activations SHA-256 stable");

    std::vector<ManifestJob> jobs = {
        {0, 2, 2}, {0, 5, 5}, {1, 2, 2}, {1, 7, 7},
    };
    const auto w = synthesize_job_weights(20260435ull, 2, 8, jobs);
    check(w.size() == jobs.size(), "job weights count matches jobs");
    for (float v : w) check(v > 0.0f && std::isfinite(v), "job weights strictly positive finite");
    check(std::abs((w[0] + w[1]) - 0.25f) < 1e-5f, "row 0 weights sum to 2/8");
    check(std::abs((w[2] + w[3]) - 0.25f) < 1e-5f, "row 1 weights sum to 2/8");
}

void test_gguf_validation_contracts() {
    TempDir dir("gguf");
    const auto paths = write_3shard_model(dir.path, 512, 256, 8);

    // 1. Default 40x256x2048x512 contract must refuse 3x8x512x256 model.
    bool refused_default = false;
    try {
        GgufWeightStore ws(paths[2], ModelContract::qwen4_35b_a3b());
    } catch (const std::exception&) {
        refused_default = true;
    }
    check(refused_default, "Default Qwen4 40x256x2048x512 contract refuses small model");

    // 2. Matching contract opens from shard 3 (metadata shard 1, cross-shard layer 0, fused layer 2).
    ModelContract c{};
    c.num_layers = 3;
    c.experts_per_layer = 8;
    c.n_embd = 512;
    c.n_ff = 256;
    GgufWeightStore ws(paths[2], c);
    check(ws.info().shard_count == 3u, "3-shard model opened from shard 3");
    check(ws.layer(0).gate_type == 12 && ws.layer(0).down_type == 14 && !ws.layer(0).fused_gate_up,
          "Layer 0 separate Q4_K/Q4_K/Q6_K across shards 2 and 3");
    check(ws.layer(0).gate_shard == 2u && ws.layer(0).down_shard == 1u,
          "Layer 0 gate in shard 3 and down in shard 2");
    check(ws.layer(1).gate_type == 13 && ws.layer(1).down_type == 14,
          "Layer 1 Q5_K/Q5_K/Q6_K");
    check(ws.layer(2).fused_gate_up && ws.layer(2).gate_type == 14 && ws.layer(2).down_type == 12,
          "Layer 2 fused Q6_K gate_up + Q4_K down");

    {
        TempDir prediction("prediction");
        const auto input = write_3shard_model(prediction.path, 512, 256, 8, 14u, 0, false, 1, 4);
        GgufWeightStore with_head(input[0], c);
        check(with_head.info().num_layers == 3, "NextN head is outside the routed trunk");
    }
    for (uint32_t nextn : {0u, 2u, 4u, 5u}) {
        TempDir wrong("bad-nextn");
        const auto input = write_3shard_model(wrong.path, 512, 256, 8, 14u, 0, false, nextn, 4);
        bool rejected = false;
        try {
            GgufWeightStore invalid(input[0], c);
        } catch (const std::runtime_error& ex) {
            rejected = std::string(ex.what()).find("block_count") != std::string::npos;
        }
        check(rejected, "Inconsistent NextN block count must be rejected");
    }

    // 3. Unsupported quant type (Q8_0=8) rejected by Q4_K/Q5_K/Q6_K contract.
    {
        TempDir d_badq("badq");
        const auto bad_paths = write_3shard_model(d_badq.path, 512, 256, 8, /*l0_down_type=*/8u);
        bool refused = false;
        try {
            GgufWeightStore bad_ws(bad_paths[0], c);
        } catch (const std::exception& ex) {
            refused = std::string(ex.what()).find("not in allowed contract set") != std::string::npos;
        }
        check(refused, "Q8_0 tensor rejected under Q4_K/Q5_K/Q6_K contract");
    }

    // 4. Truncated shard rejected cleanly.
    {
        TempDir d_trunc("trunc");
        const auto trunc_paths = write_3shard_model(d_trunc.path, 512, 256, 8, 14u, /*trunc=*/256u);
        bool refused = false;
        try {
            GgufWeightStore trunc_ws(trunc_paths[0], c);
        } catch (const std::exception& ex) {
            refused = std::string(ex.what()).find("out of file bounds") != std::string::npos;
        }
        check(refused, "Truncated shard tensor rejected by bounds check");
    }

    // 5. External expert scale tensor rejected.
    {
        TempDir d_sc("scale");
        const auto sc_paths = write_3shard_model(d_sc.path, 512, 256, 8, 14u, 0u, /*scale=*/true);
        bool refused = false;
        try {
            GgufWeightStore sc_ws(sc_paths[0], c);
        } catch (const std::exception& ex) {
            refused = std::string(ex.what()).find("scale tensor") != std::string::npos;
        }
        check(refused, "Unexpected external expert scale tensor rejected");
    }
}

void test_manifest_validation() {
    ModelContract c{};
    c.num_layers = 3;
    c.experts_per_layer = 8;
    c.n_embd = 512;
    c.n_ff = 256;

    const std::string valid_json = R"({
      "schema_version": 1,
      "kind": "cpu_cold_expert_real_weight_manifest",
      "model_contract": {"num_layers": 3, "experts_per_layer": 8, "n_embd": 512, "n_ff": 256, "top_k": 8},
      "cases": [
        {
          "case_id": "synth_r2_l0",
          "source_name": "synthetic.mthot.gz",
          "round_index": 0,
          "layer": 0,
          "rows": 2,
          "profile": "heavy",
          "activation_seed": 42,
          "unique_experts": 3,
          "total_jobs": 4,
          "max_multiplicity": 2,
          "experts": [
            {"idx": 1, "expert": 1, "multiplicity": 2},
            {"idx": 3, "expert": 3, "multiplicity": 1},
            {"idx": 6, "expert": 6, "multiplicity": 1}
          ],
          "jobs": [
            {"row": 0, "idx": 1, "expert": 1},
            {"row": 0, "idx": 3, "expert": 3},
            {"row": 1, "idx": 1, "expert": 1},
            {"row": 1, "idx": 6, "expert": 6}
          ]
        }
      ]
    })";
    const Manifest m = JsonManifestReader::parse_json_bytes(valid_json, c);
    check(m.cases.size() == 1u && m.cases[0].jobs.size() == 4u && m.manifest_sha256.size() == 64u,
          "Valid manifest parses cleanly");

    // Duplicate expert in same row must fail.
    const std::string dup_row_json = R"({
      "schema_version": 1,
      "kind": "cpu_cold_expert_real_weight_manifest",
      "model_contract": {"num_layers": 3, "experts_per_layer": 8, "n_embd": 512, "n_ff": 256, "top_k": 8},
      "cases": [{
        "case_id": "dup",
        "source_name": "s",
        "round_index": 0,
        "layer": 0,
        "rows": 2,
        "profile": "p",
        "activation_seed": 1,
        "unique_experts": 1,
        "total_jobs": 2,
        "max_multiplicity": 2,
        "experts": [{"idx": 1, "expert": 1, "multiplicity": 2}],
        "jobs": [{"row": 0, "idx": 1}, {"row": 0, "idx": 1}]
      }]
    })";
    bool dup_refused = false;
    try {
        (void)JsonManifestReader::parse_json_bytes(dup_row_json, c);
    } catch (const std::exception& ex) {
        dup_refused = std::string(ex.what()).find("duplicate expert") != std::string::npos;
    }
    check(dup_refused, "Manifest rejects duplicate expert within a single row");

    // Unsorted rows must fail.
    const std::string unsorted_json = R"({
      "schema_version": 1,
      "kind": "cpu_cold_expert_real_weight_manifest",
      "model_contract": {"num_layers": 3, "experts_per_layer": 8, "n_embd": 512, "n_ff": 256, "top_k": 8},
      "cases": [{
        "case_id": "unsorted",
        "source_name": "s",
        "round_index": 0,
        "layer": 0,
        "rows": 2,
        "profile": "p",
        "activation_seed": 1,
        "unique_experts": 1,
        "total_jobs": 2,
        "max_multiplicity": 2,
        "experts": [{"idx": 1, "expert": 1, "multiplicity": 2}],
        "jobs": [{"row": 1, "idx": 1}, {"row": 0, "idx": 1}]
      }]
    })";
    bool unsorted_refused = false;
    try {
        (void)JsonManifestReader::parse_json_bytes(unsorted_json, c);
    } catch (const std::exception& ex) {
        unsorted_refused = std::string(ex.what()).find("non-decreasing row") != std::string::npos;
    }
    check(unsorted_refused, "Manifest rejects non-monotonic job rows");
}

struct CaptureSink final : public IOutputSink {
    SessionMeta meta{};
    std::vector<CaseResult> results;
    SessionSummary summary{};
    void emit_session_meta(const SessionMeta& m) override { meta = m; }
    void emit_case_result(const CaseResult& r) override { results.push_back(r); }
    void emit_session_summary(const SessionSummary& s) override { summary = s; }
};

void test_e2e_multi_thread_and_regimes() {
    TempDir dir("e2e");
    const auto paths = write_3shard_model(dir.path, 512, 256, 8);
    ModelContract c{};
    c.num_layers = 3;
    c.experts_per_layer = 8;
    c.n_embd = 512;
    c.n_ff = 256;
    GgufWeightStore ws(paths[0], c);

    const std::string manifest_json = R"({
      "schema_version": 1,
      "kind": "cpu_cold_expert_real_weight_manifest",
      "model_contract": {"num_layers": 3, "experts_per_layer": 8, "n_embd": 512, "n_ff": 256, "top_k": 8},
      "cases": [
        {
          "case_id": "l0_r1_q4k_q6k",
          "source_name": "synth",
          "round_index": 0,
          "layer": 0,
          "rows": 1,
          "profile": "decode",
          "activation_seed": 1001,
          "unique_experts": 3,
          "total_jobs": 3,
          "max_multiplicity": 1,
          "experts": [
            {"idx": 0, "expert": 0, "multiplicity": 1},
            {"idx": 3, "expert": 3, "multiplicity": 1},
            {"idx": 7, "expert": 7, "multiplicity": 1}
          ],
          "jobs": [
            {"row": 0, "idx": 0},
            {"row": 0, "idx": 3},
            {"row": 0, "idx": 7}
          ]
        },
        {
          "case_id": "l1_r4_q5k_q6k",
          "source_name": "synth",
          "round_index": 1,
          "layer": 1,
          "rows": 4,
          "profile": "reuse",
          "activation_seed": 1002,
          "unique_experts": 4,
          "total_jobs": 9,
          "max_multiplicity": 4,
          "experts": [
            {"idx": 8, "expert": 0, "multiplicity": 4},
            {"idx": 10, "expert": 2, "multiplicity": 2},
            {"idx": 12, "expert": 4, "multiplicity": 2},
            {"idx": 15, "expert": 7, "multiplicity": 1}
          ],
          "jobs": [
            {"row": 0, "idx": 8}, {"row": 0, "idx": 10}, {"row": 0, "idx": 15},
            {"row": 1, "idx": 8}, {"row": 1, "idx": 10},
            {"row": 2, "idx": 8}, {"row": 2, "idx": 12},
            {"row": 3, "idx": 8}, {"row": 3, "idx": 12}
          ]
        },
        {
          "case_id": "l2_r8_fused_q6k_q4k",
          "source_name": "synth",
          "round_index": 2,
          "layer": 2,
          "rows": 8,
          "profile": "heavy",
          "activation_seed": 1003,
          "unique_experts": 4,
          "total_jobs": 14,
          "max_multiplicity": 6,
          "experts": [
            {"idx": 16, "expert": 0, "multiplicity": 6},
            {"idx": 17, "expert": 1, "multiplicity": 4},
            {"idx": 20, "expert": 4, "multiplicity": 2},
            {"idx": 23, "expert": 7, "multiplicity": 2}
          ],
          "jobs": [
            {"row": 0, "idx": 16}, {"row": 0, "idx": 17},
            {"row": 1, "idx": 16}, {"row": 1, "idx": 17},
            {"row": 2, "idx": 16}, {"row": 2, "idx": 17},
            {"row": 3, "idx": 16}, {"row": 3, "idx": 17},
            {"row": 4, "idx": 16}, {"row": 4, "idx": 20},
            {"row": 5, "idx": 16}, {"row": 5, "idx": 20},
            {"row": 6, "idx": 23},
            {"row": 7, "idx": 23}
          ]
        }
      ]
    })";
    const Manifest manifest = JsonManifestReader::parse_json_bytes(manifest_json, c);

    // Check max_pool_mib cap enforcement (11 experts * ~270 KiB ~ 3 MiB > 1 MiB).
    {
        CpuExpertKernel k(2, "none");
        CaptureSink sink;
        BenchmarkService svc(ws, k, sink);
        BenchConfig tight{};
        tight.threads = 2;
        tight.iters = 1;
        tight.warmup_iters = 0;
        tight.llc_flush_mib = 0;
        tight.max_pool_mib = 1;
        bool capped = false;
        try {
            (void)svc.run(manifest, tight);
        } catch (const std::exception& ex) {
            capped = std::string(ex.what()).find("--max-pool-mib") != std::string::npos;
        }
        check(capped, "max_pool_mib cap rejects oversized working set");
    }

    // Compare threads=1, threads=2, threads=4 across both page_warmed_pool and short_cache!
    std::map<std::string, std::string> ref_hashes;
    for (int threads : {1, 2, 4}) {
        CpuExpertKernel kernel(threads, "none");
        CaptureSink sink;
        BenchmarkService svc(ws, kernel, sink);
        BenchConfig cfg{};
        cfg.threads = threads;
        cfg.iters = 3;
        cfg.warmup_iters = 1;
        cfg.llc_flush_mib = 4;  // small fast flush for unit test
        cfg.max_pool_mib = 64;
        cfg.regime_mode = RegimeMode::both;
        const SessionSummary sum = svc.run(manifest, cfg);
        check(sum.total_case_records == 6u, "3 cases x 2 regimes = 6 records");
        check(sink.meta.page_warm.unique_experts == 11u, "11 unique experts page-warmed");
        check(sink.meta.page_warm.pages_touched > 0u, "page warm touched pages");

        for (const auto& r : sink.results) {
            check(r.all_finite && r.nonzero && r.iters_bitwise_identical,
                  "case output finite, nonzero, bitwise identical across iters");
            if (threads == 1 && r.regime == CacheRegime::page_warmed_pool) {
                ref_hashes[r.case_id] = r.output_sha256;
            } else {
                check(ref_hashes[r.case_id] == r.output_sha256,
                      "Bitwise SHA-256 matches threads=1 ref for " + r.case_id + " (t=" +
                          std::to_string(threads) + ", regime=" + cache_regime_name(r.regime) + ")");
            }
        }
    }

    // Also verify JSONL serialization emits valid structured lines.
    {
        CpuExpertKernel kernel(2, "none");
        std::ostringstream oss;
        JsonlSink sink(oss);
        BenchmarkService svc(ws, kernel, sink);
        BenchConfig cfg{};
        cfg.threads = 2;
        cfg.iters = 2;
        cfg.warmup_iters = 1;
        cfg.llc_flush_mib = 2;
        cfg.regime_mode = RegimeMode::both;
        (void)svc.run(manifest, cfg);
        const std::string text = oss.str();
        check(text.find("\"record\":\"session_meta\"") != std::string::npos, "JSONL has session_meta");
        check(text.find("\"is_model_tps_estimate\":false") != std::string::npos,
              "JSONL explicitly marks not model tok/s");
        check(text.find("\"cache_regime\":\"page_warmed_pool\"") != std::string::npos,
              "JSONL has page_warmed_pool");
        check(text.find("\"cache_regime\":\"short_cache\"") != std::string::npos,
              "JSONL has short_cache");
        check(text.find("\"record\":\"session_summary\"") != std::string::npos,
              "JSONL has session_summary");
    }
}

void test_qwen4_2048x512_wave_and_team_parity() {
    // Real Qwen4 matrix shape (2048 x 512) with 1 layer, 2 experts (~4 MiB) to exercise
    // wave_eligible == true and exact bitwise equality across baseline, cold_wave, cold_team.
    TempDir dir("qwen4shape");
    const std::string p = (dir.path / "qwen4_shape_single.gguf").string();
    const std::vector<Kv> kvs = {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", 1u),
        kv_u32("qwen4exp.expert_count", 2u),
        kv_u32("qwen4exp.embedding_length", 2048u),
        kv_u32("qwen4exp.expert_feed_forward_length", 512u),
    };
    const std::vector<SynthTensor> ts = {
        {"blk.0.ffn_gate_exps.weight", {2048u, 512u, 2u}, 12u, 901},  // Q4_K
        {"blk.0.ffn_up_exps.weight", {2048u, 512u, 2u}, 12u, 902},    // Q4_K
        {"blk.0.ffn_down_exps.weight", {512u, 2048u, 2u}, 14u, 903},  // Q6_K
    };
    write_gguf_shard(p, kvs, ts);

    ModelContract c{};
    c.num_layers = 1;
    c.experts_per_layer = 2;
    c.n_embd = 2048;
    c.n_ff = 512;
    GgufWeightStore ws(p, c);

    const std::string mjson = R"({
      "schema_version": 1,
      "kind": "cpu_cold_expert_real_weight_manifest",
      "model_contract": {"num_layers": 1, "experts_per_layer": 2, "n_embd": 2048, "n_ff": 512, "top_k": 2},
      "cases": [{
        "case_id": "qwen4_2048x512_r2",
        "source_name": "synth",
        "round_index": 0,
        "layer": 0,
        "rows": 2,
        "profile": "wave_check",
        "activation_seed": 20260435,
        "unique_experts": 2,
        "total_jobs": 3,
        "max_multiplicity": 2,
        "experts": [
          {"idx": 0, "expert": 0, "multiplicity": 2},
          {"idx": 1, "expert": 1, "multiplicity": 1}
        ],
        "jobs": [
          {"row": 0, "idx": 0},
          {"row": 0, "idx": 1},
          {"row": 1, "idx": 0}
        ]
      }]
    })";
    const Manifest manifest = JsonManifestReader::parse_json_bytes(mjson, c);

    auto run_mode = [&](int wave_ov, int team_ov, bool& wave_elig) -> std::string {
        moe_turbo::scheduling::wave_override.store(wave_ov);
        moe_turbo::scheduling::set_cold_team_override(team_ov);
        CpuExpertKernel kernel(4, "none");
        CaptureSink sink;
        BenchmarkService svc(ws, kernel, sink);
        BenchConfig cfg{};
        cfg.threads = 4;
        cfg.iters = 2;
        cfg.warmup_iters = 1;
        cfg.llc_flush_mib = 0;
        cfg.regime_mode = RegimeMode::short_cache;
        (void)svc.run(manifest, cfg);
        moe_turbo::scheduling::wave_override.store(-1);
        moe_turbo::scheduling::set_cold_team_override(-1);
        check(sink.results.size() == 1u, "qwen4 shape emitted 1 result");
        wave_elig = sink.results[0].wave_eligible;
        check(sink.results[0].expert_bytes == 589824u + 589824u + 860160u,
              "Qwen4 Q4_K/Q4_K/Q6_K exact expert bytes == 2,039,808");
        return sink.results[0].output_sha256;
    };

    bool elig_base = false, elig_wave = false, elig_team = false;
    const std::string h_base = run_mode(0, 0, elig_base);
    const std::string h_wave = run_mode(1, 0, elig_wave);
    const std::string h_team = run_mode(0, 1, elig_team);
    check(elig_base && elig_wave, "2048x512 Q4_K/Q4_K/Q6_K with 2 experts is wave_eligible");
    check(!elig_team, "cold_team makes wave_eligible false (matches cpu_experts.cpp)");
    check(h_base == h_wave, "cold_wave output matches baseline bit-for-bit on 2048x512 GGUF");
    check(h_base == h_team, "cold_team output matches baseline bit-for-bit on 2048x512 GGUF");
}

}  // namespace

int main() {
    try {
        test_sha256_vectors();
        test_synth_determinism();
        test_gguf_validation_contracts();
        test_manifest_validation();
        test_e2e_multi_thread_and_regimes();
        test_qwen4_2048x512_wave_and_team_parity();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", ex.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "real_weight_cpu_bench_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::puts("real_weight_cpu_bench_test: all checks passed");
    return 0;
}
