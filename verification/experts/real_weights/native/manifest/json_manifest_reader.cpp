#include "manifest/json_manifest_reader.hpp"

#include "domain/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moe_turbo::real_weights {
namespace {

struct JsonValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue& req(const std::string& key, const std::string& ctx) const {
        if (kind != Kind::Object) throw std::runtime_error(ctx + ": expected JSON object");
        const auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error(ctx + ": missing required key '" + key + "'");
        return it->second;
    }

    const JsonValue* opt(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }

    int64_t as_i64(const std::string& ctx) const {
        if (kind != Kind::Int) throw std::runtime_error(ctx + ": expected integer");
        return i;
    }

    int as_int(const std::string& ctx) const {
        const int64_t v = as_i64(ctx);
        if (v < (std::numeric_limits<int>::min)() || v > (std::numeric_limits<int>::max)()) {
            throw std::runtime_error(ctx + ": integer out of 32-bit range");
        }
        return static_cast<int>(v);
    }

    uint64_t as_u64(const std::string& ctx) const {
        const int64_t v = as_i64(ctx);
        if (v < 0) throw std::runtime_error(ctx + ": expected non-negative integer");
        return static_cast<uint64_t>(v);
    }

    const std::string& as_str(const std::string& ctx) const {
        if (kind != Kind::String) throw std::runtime_error(ctx + ": expected string");
        return s;
    }

    const std::vector<JsonValue>& as_arr(const std::string& ctx) const {
        if (kind != Kind::Array) throw std::runtime_error(ctx + ": expected array");
        return arr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : src_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("JSON: unexpected trailing character at byte " +
                                     std::to_string(pos_));
        }
        return v;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("JSON: unexpected end of input");
        return src_[pos_];
    }

    JsonValue parse_value(int depth) {
        if (depth > 32) throw std::runtime_error("JSON: nesting too deep");
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return parse_string();
        if (c == 't') return parse_literal("true", JsonValue::Kind::Bool, true);
        if (c == 'f') return parse_literal("false", JsonValue::Kind::Bool, false);
        if (c == 'n') return parse_literal("null", JsonValue::Kind::Null, false);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error("JSON: unexpected token at byte " + std::to_string(pos_));
    }

    JsonValue parse_literal(const char* lit, JsonValue::Kind kind, bool bval) {
        const size_t n = std::char_traits<char>::length(lit);
        if (src_.compare(pos_, n, lit) != 0) {
            throw std::runtime_error("JSON: invalid literal at byte " + std::to_string(pos_));
        }
        pos_ += n;
        JsonValue v;
        v.kind = kind;
        v.b = bval;
        return v;
    }

    static unsigned hex_digit(char c) {
        if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
        if (c >= 'a' && c <= 'f') return 10u + static_cast<unsigned>(c - 'a');
        if (c >= 'A' && c <= 'F') return 10u + static_cast<unsigned>(c - 'A');
        throw std::runtime_error("JSON: invalid \\u escape hex digit");
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    JsonValue parse_string() {
        if (peek() != '"') throw std::runtime_error("JSON: expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                JsonValue v;
                v.kind = JsonValue::Kind::String;
                v.s = std::move(out);
                return v;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::runtime_error("JSON: unescaped control character in string");
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON: unterminated escape");
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > src_.size()) {
                            throw std::runtime_error("JSON: truncated \\u escape");
                        }
                        uint32_t cp = (hex_digit(src_[pos_]) << 12) |
                                      (hex_digit(src_[pos_ + 1]) << 8) |
                                      (hex_digit(src_[pos_ + 2]) << 4) |
                                      hex_digit(src_[pos_ + 3]);
                        pos_ += 4u;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 6u <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                const uint32_t lo = (hex_digit(src_[pos_ + 2]) << 12) |
                                                    (hex_digit(src_[pos_ + 3]) << 8) |
                                                    (hex_digit(src_[pos_ + 4]) << 4) |
                                                    hex_digit(src_[pos_ + 5]);
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    pos_ += 6u;
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON: unknown escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            throw std::runtime_error("JSON: malformed number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("JSON: malformed fraction in number");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("JSON: malformed exponent in number");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        const std::string token = src_.substr(start, pos_ - start);
        JsonValue v;
        if (is_float) {
            v.kind = JsonValue::Kind::Double;
            v.d = std::stod(token);
        } else {
            v.kind = JsonValue::Kind::Int;
            v.i = std::stoll(token);
        }
        return v;
    }

    JsonValue parse_array(int depth) {
        ++pos_;  // '['
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr.push_back(parse_value(depth));
            skip_ws();
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("JSON: expected ',' or ']' in array");
            ++pos_;
        }
    }

    JsonValue parse_object(int depth) {
        ++pos_;  // '{'
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string().s;
            skip_ws();
            if (peek() != ':') throw std::runtime_error("JSON: expected ':' after object key");
            ++pos_;
            JsonValue val = parse_value(depth);
            if (!v.obj.emplace(std::move(key), std::move(val)).second) {
                throw std::runtime_error("JSON: duplicate object key");
            }
            skip_ws();
            const char c = peek();
            if (c == '}') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("JSON: expected ',' or '}' in object");
            ++pos_;
        }
    }

    const std::string& src_;
    size_t pos_ = 0;
};

}  // namespace

Manifest JsonManifestReader::parse_json_bytes(const std::string& raw_bytes,
                                              const ModelContract& expected) {
    JsonParser parser(raw_bytes);
    const JsonValue root = parser.parse();
    if (root.kind != JsonValue::Kind::Object) {
        throw std::runtime_error("Manifest root must be a JSON object");
    }

    Manifest m{};
    m.manifest_sha256 = Sha256::hash_bytes_hex(
        reinterpret_cast<const uint8_t*>(raw_bytes.data()), raw_bytes.size());
    m.schema_version = root.req("schema_version", "manifest").as_int("schema_version");
    if (m.schema_version != 1) {
        throw std::runtime_error("Unsupported manifest schema_version: " +
                                 std::to_string(m.schema_version));
    }
    m.kind = root.req("kind", "manifest").as_str("kind");
    if (m.kind != "cpu_cold_expert_real_weight_manifest") {
        throw std::runtime_error("Unexpected manifest kind: '" + m.kind + "'");
    }

    const JsonValue& mc = root.req("model_contract", "manifest");
    m.contract.num_layers = mc.req("num_layers", "model_contract").as_int("num_layers");
    m.contract.experts_per_layer =
        mc.req("experts_per_layer", "model_contract").as_int("experts_per_layer");
    m.contract.n_embd = mc.req("n_embd", "model_contract").as_int("n_embd");
    m.contract.n_ff = mc.req("n_ff", "model_contract").as_int("n_ff");
    m.contract.top_k = mc.req("top_k", "model_contract").as_int("top_k");

    if (m.contract.num_layers != expected.num_layers ||
        m.contract.experts_per_layer != expected.experts_per_layer ||
        m.contract.n_embd != expected.n_embd || m.contract.n_ff != expected.n_ff) {
        throw std::runtime_error("Manifest model_contract (" +
                                 std::to_string(m.contract.num_layers) + "x" +
                                 std::to_string(m.contract.experts_per_layer) + ", " +
                                 std::to_string(m.contract.n_embd) + "x" +
                                 std::to_string(m.contract.n_ff) + ") does not match expected (" +
                                 std::to_string(expected.num_layers) + "x" +
                                 std::to_string(expected.experts_per_layer) + ", " +
                                 std::to_string(expected.n_embd) + "x" +
                                 std::to_string(expected.n_ff) + ")");
    }
    if (m.contract.top_k <= 0 || m.contract.top_k > m.contract.experts_per_layer) {
        throw std::runtime_error("Manifest model_contract top_k out of range");
    }

    const auto& cases_arr = root.req("cases", "manifest").as_arr("cases");
    if (cases_arr.empty()) {
        throw std::runtime_error("Manifest contains zero cases");
    }

    std::set<std::string> seen_case_ids;
    m.cases.reserve(cases_arr.size());
    for (size_t ci = 0; ci < cases_arr.size(); ++ci) {
        const std::string cctx = "cases[" + std::to_string(ci) + "]";
        const JsonValue& co = cases_arr[ci];
        ManifestCase c{};
        c.case_id = co.req("case_id", cctx).as_str(cctx + ".case_id");
        if (c.case_id.empty()) throw std::runtime_error(cctx + ": empty case_id");
        if (!seen_case_ids.insert(c.case_id).second) {
            throw std::runtime_error(cctx + ": duplicate case_id '" + c.case_id + "'");
        }
        c.source_name = co.req("source_name", cctx).as_str(cctx + ".source_name");
        c.round_index = co.req("round_index", cctx).as_int(cctx + ".round_index");
        c.layer = co.req("layer", cctx).as_int(cctx + ".layer");
        c.rows = co.req("rows", cctx).as_int(cctx + ".rows");
        c.profile = co.req("profile", cctx).as_str(cctx + ".profile");
        c.activation_seed = co.req("activation_seed", cctx).as_u64(cctx + ".activation_seed");
        c.unique_experts = co.req("unique_experts", cctx).as_int(cctx + ".unique_experts");
        c.total_jobs = co.req("total_jobs", cctx).as_int(cctx + ".total_jobs");
        c.max_multiplicity = co.req("max_multiplicity", cctx).as_int(cctx + ".max_multiplicity");

        if (c.layer < 0 || c.layer >= expected.num_layers) {
            throw std::runtime_error(cctx + ": layer " + std::to_string(c.layer) +
                                     " out of range 0.." +
                                     std::to_string(expected.num_layers - 1));
        }
        if (c.rows < 1 || c.rows > 16) {
            throw std::runtime_error(cctx + ": rows " + std::to_string(c.rows) +
                                     " out of supported cpu_experts range 1..16");
        }

        const auto& exp_arr = co.req("experts", cctx).as_arr(cctx + ".experts");
        if (exp_arr.empty()) {
            throw std::runtime_error(cctx + ": experts list must be non-empty");
        }
        std::map<int, int> expected_mult;
        int sum_mult = 0;
        int actual_max_m = 0;
        c.experts.reserve(exp_arr.size());
        for (size_t ei = 0; ei < exp_arr.size(); ++ei) {
            const std::string ectx = cctx + ".experts[" + std::to_string(ei) + "]";
            const JsonValue& eo = exp_arr[ei];
            ManifestExpert me{};
            me.idx = eo.req("idx", ectx).as_int(ectx + ".idx");
            me.multiplicity = eo.req("multiplicity", ectx).as_int(ectx + ".multiplicity");
            const int min_idx = c.layer * expected.experts_per_layer;
            const int max_idx = min_idx + expected.experts_per_layer - 1;
            if (me.idx < min_idx || me.idx > max_idx) {
                throw std::runtime_error(ectx + ": idx " + std::to_string(me.idx) +
                                         " outside layer " + std::to_string(c.layer) + " range " +
                                         std::to_string(min_idx) + ".." + std::to_string(max_idx));
            }
            me.expert = me.idx - min_idx;
            if (const JsonValue* opt_e = eo.opt("expert")) {
                if (opt_e->as_int(ectx + ".expert") != me.expert) {
                    throw std::runtime_error(ectx + ": expert field disagrees with idx");
                }
            }
            if (me.multiplicity < 1 || me.multiplicity > c.rows) {
                throw std::runtime_error(ectx + ": multiplicity " + std::to_string(me.multiplicity) +
                                         " must be in 1.." + std::to_string(c.rows));
            }
            if (!expected_mult.emplace(me.idx, me.multiplicity).second) {
                throw std::runtime_error(ectx + ": duplicate expert idx " + std::to_string(me.idx));
            }
            sum_mult += me.multiplicity;
            if (me.multiplicity > actual_max_m) actual_max_m = me.multiplicity;
            c.experts.push_back(me);
        }

        if (c.unique_experts != static_cast<int>(c.experts.size())) {
            throw std::runtime_error(cctx + ": unique_experts does not match experts.size()");
        }
        if (c.total_jobs != sum_mult) {
            throw std::runtime_error(cctx + ": total_jobs does not match sum(multiplicity)");
        }
        if (c.max_multiplicity != actual_max_m) {
            throw std::runtime_error(cctx + ": max_multiplicity does not match max(multiplicity)");
        }

        const auto& jobs_arr = co.req("jobs", cctx).as_arr(cctx + ".jobs");
        if (static_cast<int>(jobs_arr.size()) != sum_mult) {
            throw std::runtime_error(cctx + ": jobs.size() does not match sum(multiplicity)");
        }

        std::map<int, int> seen_mult;
        std::vector<std::set<int>> row_experts(static_cast<size_t>(c.rows));
        int prev_row = 0;
        c.jobs.reserve(jobs_arr.size());
        for (size_t ji = 0; ji < jobs_arr.size(); ++ji) {
            const std::string jctx = cctx + ".jobs[" + std::to_string(ji) + "]";
            const JsonValue& jo = jobs_arr[ji];
            ManifestJob job{};
            job.row = jo.req("row", jctx).as_int(jctx + ".row");
            job.idx = jo.req("idx", jctx).as_int(jctx + ".idx");
            if (job.row < 0 || job.row >= c.rows) {
                throw std::runtime_error(jctx + ": row " + std::to_string(job.row) +
                                         " out of range 0.." + std::to_string(c.rows - 1));
            }
            if (job.row < prev_row) {
                throw std::runtime_error(
                    jctx + ": jobs must be sorted by non-decreasing row for cpu_experts()");
            }
            prev_row = job.row;
            const auto it = expected_mult.find(job.idx);
            if (it == expected_mult.end()) {
                throw std::runtime_error(jctx + ": job idx " + std::to_string(job.idx) +
                                         " not declared in case experts list");
            }
            job.expert = job.idx - c.layer * expected.experts_per_layer;
            if (const JsonValue* opt_e = jo.opt("expert")) {
                if (opt_e->as_int(jctx + ".expert") != job.expert) {
                    throw std::runtime_error(jctx + ": job expert field disagrees with idx");
                }
            }
            if (!row_experts[static_cast<size_t>(job.row)].insert(job.idx).second) {
                throw std::runtime_error(jctx + ": duplicate expert idx " +
                                         std::to_string(job.idx) + " in row " +
                                         std::to_string(job.row));
            }
            if (static_cast<int>(row_experts[static_cast<size_t>(job.row)].size()) >
                m.contract.top_k) {
                throw std::runtime_error(jctx + ": row " + std::to_string(job.row) +
                                         " exceeds top_k=" + std::to_string(m.contract.top_k));
            }
            seen_mult[job.idx] += 1;
            c.jobs.push_back(job);
        }

        if (seen_mult != expected_mult) {
            throw std::runtime_error(cctx +
                                     ": job counts per expert do not match declared multiplicities");
        }

        m.cases.push_back(std::move(c));
    }

    return m;
}

Manifest JsonManifestReader::load(const std::string& path, const ModelContract& expected) const {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open manifest file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in && !in.eof()) throw std::runtime_error("Failed reading manifest file: " + path);
    return parse_json_bytes(ss.str(), expected);
}

}  // namespace moe_turbo::real_weights
