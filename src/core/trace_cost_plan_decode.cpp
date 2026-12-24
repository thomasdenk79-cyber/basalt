// src/core/trace_cost_plan_decode.cpp - bounded strict canonical decoder for the
// CBO-07 raw plan input cbo-trace-cost-plan-replay-v1 JSON.
#include "basalt/core/trace_cost_plan_decode.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr size_t kMaxJsonDepth = 16;
constexpr const char* kSchemaLiteral = "cbo-trace-cost-plan-replay-v1";
constexpr const char* kKindLiteral = "trace-cost-plan-replay-report";
constexpr const char* kScopeLiteral =
    "cpu-offline-single-phase-trace-stats-cost-plan-no-hardware-tps";
constexpr const char* kOrderingLiteral = "canonical-segment-expert-order";

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    bool is_uint = false;
    uint64_t u = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    const JsonValue* find(std::string_view key) const {
        for (const auto& entry : members) {
            if (entry.first == key) return &entry.second;
        }
        return nullptr;
    }
};

// Strict bounded JSON reader for canonical plan report bytes. Unlike the shared
// model_file parse_json (which keeps only the first 64 array items), this reader
// keeps every item up to the explicit caller cap and rejects overflow. It accepts
// standard JSON whitespace and escapes but the caller's byte re-render equality
// check finally enforces canonical layout, spelling and escaping.
class BoundedJsonReader {
public:
    BoundedJsonReader(std::string_view input, const TraceCostPlanDecodeLimits& limits,
                      std::string& err)
        : in_(input), limits_(limits), err_(err) {}

    bool parse(JsonValue& out) {
        if (in_.empty()) return fail(err_, "empty plan report input");
        if (in_.size() > limits_.max_bytes) {
            return fail(err_, "plan report input exceeds max_bytes");
        }
        skip_ws();
        if (pos_ >= in_.size()) return fail(err_, "empty plan report input");
        if (!parse_value(out, 1)) return false;
        skip_ws();
        if (pos_ != in_.size()) return fail(err_, "trailing data after JSON value");
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < in_.size()) {
            const char c = in_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    bool parse_literal(std::string_view literal, JsonValue::Type type, bool b, JsonValue& out) {
        if (in_.substr(pos_, literal.size()) != literal) {
            return fail(err_, "invalid JSON literal");
        }
        pos_ += literal.size();
        out.type = type;
        out.b = b;
        return true;
    }

    bool parse_value(JsonValue& out, size_t depth) {
        if (depth > kMaxJsonDepth) return fail(err_, "JSON nesting exceeds max depth");
        if (pos_ >= in_.size()) return fail(err_, "unexpected end of JSON input");
        const char c = in_[pos_];
        switch (c) {
            case '{': return parse_object(out, depth);
            case '[': return parse_array(out, depth);
            case '"':
                out.type = JsonValue::Type::String;
                return parse_string(out.s);
            case 't': return parse_literal("true", JsonValue::Type::Bool, true, out);
            case 'f': return parse_literal("false", JsonValue::Type::Bool, false, out);
            case 'n': return parse_literal("null", JsonValue::Type::Null, false, out);
            default:
                if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
                return fail(err_, "unexpected JSON token");
        }
    }

    bool parse_object(JsonValue& out, size_t depth) {
        ++pos_;
        out.type = JsonValue::Type::Object;
        out.members.clear();
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == '}') {
            ++pos_;
            return true;
        }
        std::unordered_set<std::string> seen_keys;
        for (;;) {
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != '"') {
                return fail(err_, "JSON object key must be a string");
            }
            std::string key;
            if (!parse_string(key)) return false;
            if (!seen_keys.insert(key).second) {
                return fail(err_, "duplicate JSON object key");
            }
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != ':') {
                return fail(err_, "expected ':' after JSON object key");
            }
            ++pos_;
            skip_ws();
            JsonValue value;
            if (!parse_value(value, depth + 1)) return false;
            out.members.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= in_.size()) return fail(err_, "unterminated JSON object");
            const char c = in_[pos_++];
            if (c == ',') continue;
            if (c == '}') return true;
            return fail(err_, "expected ',' or '}' in JSON object");
        }
    }

    bool parse_array(JsonValue& out, size_t depth) {
        ++pos_;
        out.type = JsonValue::Type::Array;
        out.items.clear();
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            if (out.items.size() >= limits_.max_array_items) {
                return fail(err_, "JSON array exceeds max_array_items");
            }
            skip_ws();
            JsonValue item;
            if (!parse_value(item, depth + 1)) return false;
            out.items.push_back(std::move(item));
            skip_ws();
            if (pos_ >= in_.size()) return fail(err_, "unterminated JSON array");
            const char c = in_[pos_++];
            if (c == ',') continue;
            if (c == ']') return true;
            return fail(err_, "expected ',' or ']' in JSON array");
        }
    }

    static bool digit(char c) { return c >= '0' && c <= '9'; }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        bool neg = false;
        size_t p = pos_;
        if (in_[p] == '-') {
            neg = true;
            ++p;
            if (p >= in_.size()) return fail(err_, "invalid JSON number");
        }
        if (p >= in_.size()) return fail(err_, "invalid JSON number");
        if (in_[p] == '0') {
            ++p;
            if (p < in_.size() && digit(in_[p])) {
                return fail(err_, "leading zero in JSON number");
            }
        } else if (in_[p] >= '1' && in_[p] <= '9') {
            ++p;
            while (p < in_.size() && digit(in_[p])) ++p;
        } else {
            return fail(err_, "invalid JSON number");
        }
        bool frac = false;
        bool exp = false;
        if (p < in_.size() && in_[p] == '.') {
            frac = true;
            ++p;
            if (p >= in_.size() || !digit(in_[p])) {
                return fail(err_, "invalid JSON number fraction");
            }
            while (p < in_.size() && digit(in_[p])) ++p;
        }
        if (p < in_.size() && (in_[p] == 'e' || in_[p] == 'E')) {
            exp = true;
            ++p;
            if (p < in_.size() && (in_[p] == '+' || in_[p] == '-')) ++p;
            if (p >= in_.size() || !digit(in_[p])) {
                return fail(err_, "invalid JSON number exponent");
            }
            while (p < in_.size() && digit(in_[p])) ++p;
        }
        pos_ = p;
        const std::string_view token = in_.substr(start, p - start);
        if (!neg && !frac && !exp) {
            uint64_t value = 0;
            for (const char ch : token) {
                const uint64_t d = static_cast<uint64_t>(ch - '0');
                if (value > (std::numeric_limits<uint64_t>::max() - d) / 10) {
                    return fail(err_, "JSON integer exceeds uint64 range");
                }
                value = value * 10 + d;
            }
            out.type = JsonValue::Type::Number;
            out.is_uint = true;
            out.u = value;
            out.d = static_cast<double>(value);
            return true;
        }
        double value = 0.0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
        if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size() ||
            !std::isfinite(value)) {
            return fail(err_, "invalid or non-finite JSON number");
        }
        out.type = JsonValue::Type::Number;
        out.is_uint = false;
        out.u = 0;
        out.d = value;
        return true;
    }

    int hex_digit(char c) const {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool read_hex4(uint32_t& out) {
        if (pos_ + 4 > in_.size()) return fail(err_, "truncated \\u escape");
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex_digit(in_[pos_ + static_cast<size_t>(i)]);
            if (h < 0) return fail(err_, "invalid \\u hex escape");
            value = (value << 4) | static_cast<uint32_t>(h);
        }
        pos_ += 4;
        out = value;
        return true;
    }

    bool parse_unicode_escape(std::string& out) {
        uint32_t cp = 0;
        if (!read_hex4(cp)) return false;
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (pos_ + 2 > in_.size() || in_[pos_] != '\\' || in_[pos_ + 1] != 'u') {
                return fail(err_, "unpaired high surrogate in string");
            }
            pos_ += 2;
            uint32_t low = 0;
            if (!read_hex4(low)) return false;
            if (low < 0xDC00 || low > 0xDFFF) {
                return fail(err_, "invalid low surrogate in string");
            }
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return fail(err_, "unpaired low surrogate in string");
        }
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return true;
    }

    bool append_utf8_raw(std::string& out, unsigned char lead) {
        const size_t start = pos_ - 1;
        size_t len = 0;
        auto cont = [&](size_t idx) {
            return idx < in_.size() &&
                   (static_cast<unsigned char>(in_[idx]) & 0xC0) == 0x80;
        };
        if (lead >= 0xC2 && lead <= 0xDF) {
            if (!cont(start + 1)) return fail(err_, "invalid UTF-8 in JSON string");
            len = 2;
        } else if (lead == 0xE0) {
            if (start + 2 >= in_.size()) return fail(err_, "invalid UTF-8 in JSON string");
            const unsigned char b1 = static_cast<unsigned char>(in_[start + 1]);
            if (b1 < 0xA0 || b1 > 0xBF || !cont(start + 2)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 3;
        } else if ((lead >= 0xE1 && lead <= 0xEC) || (lead >= 0xEE && lead <= 0xEF)) {
            if (!cont(start + 1) || !cont(start + 2)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 3;
        } else if (lead == 0xED) {
            if (start + 2 >= in_.size()) return fail(err_, "invalid UTF-8 in JSON string");
            const unsigned char b1 = static_cast<unsigned char>(in_[start + 1]);
            if (b1 < 0x80 || b1 > 0x9F || !cont(start + 2)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 3;
        } else if (lead == 0xF0) {
            if (start + 3 >= in_.size()) return fail(err_, "invalid UTF-8 in JSON string");
            const unsigned char b1 = static_cast<unsigned char>(in_[start + 1]);
            if (b1 < 0x90 || b1 > 0xBF || !cont(start + 2) || !cont(start + 3)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 4;
        } else if (lead >= 0xF1 && lead <= 0xF3) {
            if (!cont(start + 1) || !cont(start + 2) || !cont(start + 3)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 4;
        } else if (lead == 0xF4) {
            if (start + 3 >= in_.size()) return fail(err_, "invalid UTF-8 in JSON string");
            const unsigned char b1 = static_cast<unsigned char>(in_[start + 1]);
            if (b1 < 0x80 || b1 > 0x8F || !cont(start + 2) || !cont(start + 3)) {
                return fail(err_, "invalid UTF-8 in JSON string");
            }
            len = 4;
        } else {
            return fail(err_, "invalid UTF-8 lead byte in JSON string");
        }
        out.append(in_.data() + start, len);
        pos_ = start + len;
        return true;
    }

    bool parse_string(std::string& out) {
        ++pos_;
        out.clear();
        for (;;) {
            if (pos_ >= in_.size()) return fail(err_, "unterminated JSON string");
            const unsigned char ch = static_cast<unsigned char>(in_[pos_++]);
            if (ch == '"') return true;
            if (ch < 0x20) return fail(err_, "raw control character in JSON string");
            if (ch == '\\') {
                if (pos_ >= in_.size()) return fail(err_, "truncated JSON string escape");
                const char esc = in_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (!parse_unicode_escape(out)) return false;
                        break;
                    default:
                        return fail(err_, "invalid JSON string escape");
                }
            } else if (ch < 0x80) {
                out.push_back(static_cast<char>(ch));
            } else {
                if (!append_utf8_raw(out, ch)) return false;
            }
            if (out.size() > limits_.max_string_bytes) {
                return fail(err_, "JSON string exceeds max_string_bytes");
            }
        }
    }

    std::string_view in_;
    const TraceCostPlanDecodeLimits& limits_;
    std::string& err_;
    size_t pos_ = 0;
};

// --- DOM schema helpers -----------------------------------------------------

bool require_object(const JsonValue& value, const std::string& what, std::string& err) {
    if (value.type != JsonValue::Type::Object) {
        return fail(err, what + " must be an object");
    }
    return true;
}

bool require_array(const JsonValue& value, const std::string& what, std::string& err) {
    if (value.type != JsonValue::Type::Array) {
        return fail(err, what + " must be an array");
    }
    return true;
}

bool require_exact_keys(const JsonValue& object, std::initializer_list<const char*> keys,
                        const std::string& what, std::string& err) {
    if (!require_object(object, what, err)) return false;
    if (object.members.size() != keys.size()) {
        return fail(err, what + " has unexpected or missing keys");
    }
    size_t index = 0;
    for (const char* key : keys) {
        if (index >= object.members.size() || object.members[index].first != key) {
            return fail(err, what + " has unexpected key order or name");
        }
        ++index;
    }
    return true;
}

const JsonValue& member(const JsonValue& object, const char* key) {
    return *object.find(key);
}

bool read_u64_value(const JsonValue& value, uint64_t& out, const std::string& what,
                    std::string& err) {
    if (value.type != JsonValue::Type::Number || !value.is_uint) {
        return fail(err, what + " must be an unsigned integer");
    }
    out = value.u;
    return true;
}

bool read_u32_value(const JsonValue& value, uint32_t& out, const std::string& what,
                    std::string& err) {
    uint64_t raw = 0;
    if (!read_u64_value(value, raw, what, err)) return false;
    if (raw > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return fail(err, what + " exceeds uint32 range");
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_size_value(const JsonValue& value, size_t& out, const std::string& what,
                     std::string& err) {
    uint64_t raw = 0;
    if (!read_u64_value(value, raw, what, err)) return false;
    if (raw > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return fail(err, what + " exceeds size_t range");
    }
    out = static_cast<size_t>(raw);
    return true;
}

bool read_bool_value(const JsonValue& value, bool& out, const std::string& what,
                     std::string& err) {
    if (value.type != JsonValue::Type::Bool) {
        return fail(err, what + " must be a boolean");
    }
    out = value.b;
    return true;
}

bool read_double_value(const JsonValue& value, double& out, const std::string& what,
                       std::string& err) {
    if (value.type != JsonValue::Type::Number || !std::isfinite(value.d)) {
        return fail(err, what + " must be a finite number");
    }
    out = value.d;
    return true;
}

bool read_string_value(const JsonValue& value, std::string& out, const std::string& what,
                       std::string& err) {
    if (value.type != JsonValue::Type::String) {
        return fail(err, what + " must be a string");
    }
    out = value.s;
    return true;
}

bool read_u64_field(const JsonValue& object, const char* key, uint64_t& out,
                    const std::string& what, std::string& err) {
    return read_u64_value(member(object, key), out, what + "." + key, err);
}

bool read_u32_field(const JsonValue& object, const char* key, uint32_t& out,
                    const std::string& what, std::string& err) {
    return read_u32_value(member(object, key), out, what + "." + key, err);
}

bool read_size_field(const JsonValue& object, const char* key, size_t& out,
                     const std::string& what, std::string& err) {
    return read_size_value(member(object, key), out, what + "." + key, err);
}

bool read_bool_field(const JsonValue& object, const char* key, bool& out,
                     const std::string& what, std::string& err) {
    return read_bool_value(member(object, key), out, what + "." + key, err);
}

bool read_double_field(const JsonValue& object, const char* key, double& out,
                       const std::string& what, std::string& err) {
    return read_double_value(member(object, key), out, what + "." + key, err);
}

bool read_string_field(const JsonValue& object, const char* key, std::string& out,
                       const std::string& what, std::string& err) {
    return read_string_value(member(object, key), out, what + "." + key, err);
}

bool read_exact_string_field(const JsonValue& object, const char* key,
                             const char* expected, const std::string& what, std::string& err) {
    std::string value;
    if (!read_string_field(object, key, value, what, err)) return false;
    if (value != expected) {
        return fail(err, what + "." + key + " has unexpected literal value");
    }
    return true;
}

bool read_phase_field(const JsonValue& object, const char* key, ExpertPhase& out,
                      const std::string& what, std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "prefill") out = ExpertPhase::prefill;
    else if (token == "decode") out = ExpertPhase::decode;
    else if (token == "verify") out = ExpertPhase::verify;
    else if (token == "draft") out = ExpertPhase::draft;
    else return fail(err, what + "." + key + " unknown phase token");
    return true;
}

bool read_clock_field(const JsonValue& object, const char* key, TraceStatsClockMode& out,
                      const std::string& what, std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "none") out = TraceStatsClockMode::none;
    else if (token == "elapsed_ns") out = TraceStatsClockMode::elapsed_ns;
    else return fail(err, what + "." + key + " unknown clock mode token");
    return true;
}

bool read_candidate_kind_field(const JsonValue& object, const char* key,
                               CostCandidateKind& out, const std::string& what,
                               std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "local") out = CostCandidateKind::local;
    else if (token == "host_to_gpu") out = CostCandidateKind::host_to_gpu;
    else if (token == "cpu_execution") out = CostCandidateKind::cpu_execution;
    else if (token == "peer_execution") out = CostCandidateKind::peer_execution;
    else if (token == "peer_weight_copy") out = CostCandidateKind::peer_weight_copy;
    else return fail(err, what + "." + key + " unknown candidate kind token");
    return true;
}

bool read_cost_reason_field(const JsonValue& object, const char* key, CostReason& out,
                            const std::string& what, std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "ACCEPT") out = CostReason::accept;
    else if (token == "INSUFFICIENT_STATS") out = CostReason::insufficient_stats;
    else if (token == "UNSUPPORTED_LAYOUT") out = CostReason::unsupported_layout;
    else if (token == "PEER_UNAVAILABLE") out = CostReason::peer_unavailable;
    else if (token == "STALE_GENERATION") out = CostReason::stale_generation;
    else if (token == "NOT_REQUESTED") out = CostReason::not_requested;
    else return fail(err, what + "." + key + " unknown cost reason token");
    return true;
}

bool read_plan_policy_field(const JsonValue& object, const char* key, ExpertPlanPolicy& out,
                            const std::string& what, std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "NO_OP") out = ExpertPlanPolicy::no_op;
    else if (token == "LEGACY_LRU") out = ExpertPlanPolicy::legacy_lru;
    else if (token == "STATIC_PROFILE") out = ExpertPlanPolicy::static_profile;
    else if (token == "LFU") out = ExpertPlanPolicy::lfu;
    else if (token == "DECAYED_HEAT") out = ExpertPlanPolicy::decayed_heat;
    else if (token == "COST_PER_BYTE") out = ExpertPlanPolicy::cost_per_byte;
    else return fail(err, what + "." + key + " unknown plan policy token");
    return true;
}

bool read_plan_reason_field(const JsonValue& object, const char* key, ExpertPlanReason& out,
                            const std::string& what, std::string& err) {
    std::string token;
    if (!read_string_field(object, key, token, what, err)) return false;
    if (token == "LEGACY") out = ExpertPlanReason::legacy;
    else if (token == "ACCEPT") out = ExpertPlanReason::accept;
    else if (token == "NO_GAIN") out = ExpertPlanReason::no_gain;
    else if (token == "INSUFFICIENT_STATS") out = ExpertPlanReason::insufficient_stats;
    else if (token == "KV_PRESSURE") out = ExpertPlanReason::kv_pressure;
    else if (token == "LINK_PRESSURE") out = ExpertPlanReason::link_pressure;
    else if (token == "COOLDOWN") out = ExpertPlanReason::cooldown;
    else if (token == "PROTECTED") out = ExpertPlanReason::protected_expert;
    else if (token == "STALE_GENERATION") out = ExpertPlanReason::stale_generation;
    else if (token == "BUDGET") out = ExpertPlanReason::budget;
    else return fail(err, what + "." + key + " unknown plan reason token");
    return true;
}

template <typename T, typename Reader>
bool read_array_field(const JsonValue& object, const char* key, std::vector<T>& out,
                      const std::string& what, std::string& err, Reader reader) {
    const std::string ctx = what + "." + key;
    const JsonValue& array = member(object, key);
    if (!require_array(array, ctx, err)) return false;
    out.clear();
    for (const JsonValue& item : array.items) {
        T row;
        if (!reader(item, row, ctx, err)) return false;
        out.push_back(std::move(row));
    }
    return true;
}

// --- Schema readers ---------------------------------------------------------

bool read_identity(const JsonValue& value, TraceIdentity& out, const std::string& what,
                   std::string& err) {
    if (!require_exact_keys(value,
                            {"model_id", "pack_sha256", "engine_commit", "topology_hash",
                             "run_id"},
                            what, err)) {
        return false;
    }
    return read_string_field(value, "model_id", out.model_id, what, err) &&
           read_string_field(value, "pack_sha256", out.pack_sha256, what, err) &&
           read_string_field(value, "engine_commit", out.engine_commit, what, err) &&
           read_string_field(value, "topology_hash", out.topology_hash, what, err) &&
           read_string_field(value, "run_id", out.run_id, what, err);
}

bool read_replay_config(const JsonValue& value, ReplayConfig& out, const std::string& what,
                        std::string& err) {
    if (!require_exact_keys(value,
                            {"split_train_pct", "split_validation_pct", "split_holdout_pct",
                             "seed", "max_rounds", "max_events", "max_string_bytes"},
                            what, err)) {
        return false;
    }
    return read_u32_field(value, "split_train_pct", out.split.train, what, err) &&
           read_u32_field(value, "split_validation_pct", out.split.validation, what, err) &&
           read_u32_field(value, "split_holdout_pct", out.split.holdout, what, err) &&
           read_u64_field(value, "seed", out.seed, what, err) &&
           read_size_field(value, "max_rounds", out.max_rounds, what, err) &&
           read_size_field(value, "max_events", out.max_events, what, err) &&
           read_size_field(value, "max_string_bytes", out.max_string_bytes, what, err);
}

bool read_expert_stats(const JsonValue& value, ExpertStats& out, const std::string& what,
                       std::string& err) {
    if (!require_exact_keys(value,
                            {"layer_id", "expert_id", "phase", "selected_rows_total",
                             "selected_rounds_total", "compute_rows_total",
                             "last_used_round", "heat_time_fast", "heat_time_slow",
                             "heat_rounds_fast", "heat_rounds_slow", "alloc_bytes",
                             "sample_count", "confidence"},
                            what, err)) {
        return false;
    }
    return read_u32_field(value, "layer_id", out.layer_id, what, err) &&
           read_u32_field(value, "expert_id", out.expert_id, what, err) &&
           read_phase_field(value, "phase", out.phase, what, err) &&
           read_u64_field(value, "selected_rows_total", out.selected_rows_total, what, err) &&
           read_u64_field(value, "selected_rounds_total", out.selected_rounds_total, what,
                          err) &&
           read_u64_field(value, "compute_rows_total", out.compute_rows_total, what, err) &&
           read_u64_field(value, "last_used_round", out.last_used_round, what, err) &&
           read_double_field(value, "heat_time_fast", out.heat_time_fast, what, err) &&
           read_double_field(value, "heat_time_slow", out.heat_time_slow, what, err) &&
           read_double_field(value, "heat_rounds_fast", out.heat_rounds_fast, what, err) &&
           read_double_field(value, "heat_rounds_slow", out.heat_rounds_slow, what, err) &&
           read_u64_field(value, "alloc_bytes", out.alloc_bytes, what, err) &&
           read_u64_field(value, "sample_count", out.sample_count, what, err) &&
           read_double_field(value, "confidence", out.confidence, what, err);
}

bool read_round_stats(const JsonValue& value, ExpertRoundStats& out, const std::string& what,
                      std::string& err) {
    if (!require_exact_keys(value, {"layer_id", "phase", "round_id", "elapsed_ns"}, what,
                            err)) {
        return false;
    }
    if (!read_u32_field(value, "layer_id", out.layer_id, what, err) ||
        !read_phase_field(value, "phase", out.phase, what, err) ||
        !read_u64_field(value, "round_id", out.round_id, what, err)) {
        return false;
    }
    const JsonValue& elapsed = member(value, "elapsed_ns");
    if (elapsed.type == JsonValue::Type::Null) {
        out.elapsed_ns.reset();
        return true;
    }
    uint64_t raw = 0;
    if (!read_u64_value(elapsed, raw, what + ".elapsed_ns", err)) return false;
    out.elapsed_ns = raw;
    return true;
}

bool read_stats_snapshot(const JsonValue& value, TraceStatsSnapshot& out,
                         const std::string& what, std::string& err) {
    if (!require_exact_keys(value,
                            {"generation", "epoch", "overflow_count", "experts", "rounds"},
                            what, err)) {
        return false;
    }
    if (!read_u64_field(value, "generation", out.generation, what, err) ||
        !read_u64_field(value, "epoch", out.epoch, what, err) ||
        !read_u64_field(value, "overflow_count", out.overflow_count, what, err)) {
        return false;
    }
    return read_array_field(value, "experts", out.experts, what, err, read_expert_stats) &&
           read_array_field(value, "rounds", out.rounds, what, err, read_round_stats);
}

bool read_stats_segment(const JsonValue& value, TraceStatsSegment& out,
                        const std::string& what, std::string& err) {
    if (!require_exact_keys(value,
                            {"snapshot", "round_count", "empty_round_count",
                             "route_event_count", "routed_rows_total"},
                            what, err)) {
        return false;
    }
    if (!read_stats_snapshot(member(value, "snapshot"), out.snapshot, what + ".snapshot",
                             err)) {
        return false;
    }
    return read_u64_field(value, "round_count", out.round_count, what, err) &&
           read_u64_field(value, "empty_round_count", out.empty_round_count, what, err) &&
           read_u64_field(value, "route_event_count", out.route_event_count, what, err) &&
           read_u64_field(value, "routed_rows_total", out.routed_rows_total, what, err);
}

bool read_stats_report(const JsonValue& value, TraceStatsReplayReport& out,
                       const std::string& what, std::string& err) {
    if (!require_exact_keys(value,
                            {"identity", "stats_epoch", "placement_generation", "source",
                             "synthetic_fixture", "trace_dropped_events", "trace_complete",
                             "replay_config", "clock_mode", "catalog_size", "segments"},
                            what, err)) {
        return false;
    }
    if (!read_identity(member(value, "identity"), out.identity, what + ".identity", err) ||
        !read_u64_field(value, "stats_epoch", out.stats_epoch, what, err) ||
        !read_u64_field(value, "placement_generation", out.placement_generation, what, err) ||
        !read_string_field(value, "source", out.source_label, what, err) ||
        !read_bool_field(value, "synthetic_fixture", out.synthetic_fixture, what, err) ||
        !read_u64_field(value, "trace_dropped_events", out.trace_dropped_events, what, err) ||
        !read_bool_field(value, "trace_complete", out.trace_complete, what, err) ||
        !read_replay_config(member(value, "replay_config"), out.replay_config,
                            what + ".replay_config", err) ||
        !read_clock_field(value, "clock_mode", out.clock_mode, what, err) ||
        !read_size_field(value, "catalog_size", out.catalog_size, what, err)) {
        return false;
    }
    const JsonValue& segments = member(value, "segments");
    const std::string seg_what = what + ".segments";
    if (!require_exact_keys(segments, {"train", "validation", "holdout", "total"}, seg_what,
                            err)) {
        return false;
    }
    return read_stats_segment(member(segments, "train"), out.train, seg_what + ".train", err) &&
           read_stats_segment(member(segments, "validation"), out.validation,
                              seg_what + ".validation", err) &&
           read_stats_segment(member(segments, "holdout"), out.holdout,
                              seg_what + ".holdout", err) &&
           read_stats_segment(member(segments, "total"), out.total, seg_what + ".total", err);
}

bool read_forecast(const JsonValue& value, DemandForecast& out, const std::string& what,
                   std::string& err) {
    if (!require_exact_keys(value,
                            {"weighted_heat_rows", "rate_rows_per_round",
                             "presence_per_round", "expected_routed_rows",
                             "expected_distinct_loads", "cold_presence_probability",
                             "confidence", "low_confidence", "sample_count"},
                            what, err)) {
        return false;
    }
    return read_double_field(value, "weighted_heat_rows", out.weighted_heat_rows, what,
                             err) &&
           read_double_field(value, "rate_rows_per_round", out.rate_rows_per_round, what,
                             err) &&
           read_double_field(value, "presence_per_round", out.presence_per_round, what,
                             err) &&
           read_double_field(value, "expected_routed_rows", out.expected_routed_rows, what,
                             err) &&
           read_double_field(value, "expected_distinct_loads", out.expected_distinct_loads,
                             what, err) &&
           read_double_field(value, "cold_presence_probability",
                             out.cold_presence_probability, what, err) &&
           read_double_field(value, "confidence", out.confidence, what, err) &&
           read_bool_field(value, "low_confidence", out.low_confidence, what, err) &&
           read_u64_field(value, "sample_count", out.sample_count, what, err);
}

bool read_candidate(const JsonValue& value, CandidateCost& out, const std::string& what,
                    std::string& err) {
    if (!require_exact_keys(
            value,
            {"kind", "eligible", "reason", "low_confidence_fallback", "nominal_compute_ns",
             "conservative_compute_ns", "nominal_transfer_ns", "conservative_transfer_ns",
             "fixed_overhead_ns", "nominal_ns", "conservative_ns", "selected_ns",
             "uncertainty_ns", "horizon_selected_ns", "transfer_bytes_per_load",
             "total_transfer_bytes", "workspace_bytes"},
            what, err)) {
        return false;
    }
    return read_candidate_kind_field(value, "kind", out.kind, what, err) &&
           read_bool_field(value, "eligible", out.eligible, what, err) &&
           read_cost_reason_field(value, "reason", out.reason, what, err) &&
           read_bool_field(value, "low_confidence_fallback",
                           out.low_confidence_fallback, what, err) &&
           read_double_field(value, "nominal_compute_ns", out.nominal_compute_ns, what,
                             err) &&
           read_double_field(value, "conservative_compute_ns", out.conservative_compute_ns,
                             what, err) &&
           read_double_field(value, "nominal_transfer_ns", out.nominal_transfer_ns, what,
                             err) &&
           read_double_field(value, "conservative_transfer_ns",
                             out.conservative_transfer_ns, what, err) &&
           read_u64_field(value, "fixed_overhead_ns", out.fixed_overhead_ns, what, err) &&
           read_double_field(value, "nominal_ns", out.nominal_ns, what, err) &&
           read_double_field(value, "conservative_ns", out.conservative_ns, what, err) &&
           read_double_field(value, "selected_ns", out.selected_ns, what, err) &&
           read_double_field(value, "uncertainty_ns", out.uncertainty_ns, what, err) &&
           read_double_field(value, "horizon_selected_ns", out.horizon_selected_ns, what,
                             err) &&
           read_double_field(value, "transfer_bytes_per_load",
                             out.transfer_bytes_per_load, what, err) &&
           read_double_field(value, "total_transfer_bytes", out.total_transfer_bytes, what,
                             err) &&
           read_u64_field(value, "workspace_bytes", out.workspace_bytes, what, err);
}

bool read_estimate(const JsonValue& value, RouteCostEstimate& out, const std::string& what,
                   std::string& err) {
    if (!require_exact_keys(value,
                            {"valid", "reason", "expected_distinct_loads",
                             "expected_routed_rows", "confidence",
                             "low_confidence_fallback", "candidates"},
                            what, err)) {
        return false;
    }
    return read_bool_field(value, "valid", out.valid, what, err) &&
           read_cost_reason_field(value, "reason", out.reason, what, err) &&
           read_double_field(value, "expected_distinct_loads", out.expected_distinct_loads,
                             what, err) &&
           read_double_field(value, "expected_routed_rows", out.expected_routed_rows, what,
                             err) &&
           read_double_field(value, "confidence", out.confidence, what, err) &&
           read_bool_field(value, "low_confidence_fallback",
                           out.low_confidence_fallback, what, err) &&
           read_array_field(value, "candidates", out.candidates, what, err, read_candidate);
}

bool read_plan_expert(const JsonValue& value, ExpertPlanExpert& out, const std::string& what,
                      std::string& err) {
    if (!require_exact_keys(
            value,
            {"layer_id", "expert_id", "device_id", "alloc_bytes", "resident", "pinned",
             "protected_hot", "in_use", "cooldown", "last_used_round",
             "selected_rounds_total", "static_priority", "heat_time_fast",
             "heat_time_slow", "heat_rounds_fast", "heat_rounds_slow", "benefit_ns",
             "migration_cost_ns", "uncertainty_ns", "cost_known"},
            what, err)) {
        return false;
    }
    return read_u32_field(value, "layer_id", out.layer_id, what, err) &&
           read_u32_field(value, "expert_id", out.expert_id, what, err) &&
           read_string_field(value, "device_id", out.device_id, what, err) &&
           read_u64_field(value, "alloc_bytes", out.alloc_bytes, what, err) &&
           read_bool_field(value, "resident", out.resident, what, err) &&
           read_bool_field(value, "pinned", out.pinned, what, err) &&
           read_bool_field(value, "protected_hot", out.protected_hot, what, err) &&
           read_bool_field(value, "in_use", out.in_use, what, err) &&
           read_bool_field(value, "cooldown", out.cooldown, what, err) &&
           read_u64_field(value, "last_used_round", out.last_used_round, what, err) &&
           read_u64_field(value, "selected_rounds_total", out.selected_rounds_total, what,
                          err) &&
           read_double_field(value, "static_priority", out.static_priority, what, err) &&
           read_double_field(value, "heat_time_fast", out.heat_time_fast, what, err) &&
           read_double_field(value, "heat_time_slow", out.heat_time_slow, what, err) &&
           read_double_field(value, "heat_rounds_fast", out.heat_rounds_fast, what, err) &&
           read_double_field(value, "heat_rounds_slow", out.heat_rounds_slow, what, err) &&
           read_double_field(value, "benefit_ns", out.benefit_ns, what, err) &&
           read_double_field(value, "migration_cost_ns", out.migration_cost_ns, what, err) &&
           read_double_field(value, "uncertainty_ns", out.uncertainty_ns, what, err) &&
           read_bool_field(value, "cost_known", out.cost_known, what, err);
}

bool read_plan_move(const JsonValue& value, ExpertPlanMove& out, const std::string& what,
                    std::string& err) {
    if (!require_exact_keys(value,
                            {"layer_id", "expert_id", "device_id", "alloc_bytes", "score",
                             "net_gain_ns"},
                            what, err)) {
        return false;
    }
    return read_u32_field(value, "layer_id", out.layer_id, what, err) &&
           read_u32_field(value, "expert_id", out.expert_id, what, err) &&
           read_string_field(value, "device_id", out.device_id, what, err) &&
           read_u64_field(value, "alloc_bytes", out.alloc_bytes, what, err) &&
           read_double_field(value, "score", out.score, what, err) &&
           read_double_field(value, "net_gain_ns", out.net_gain_ns, what, err);
}

bool read_plan_decision(const JsonValue& value, ExpertPlanDecision& out,
                        const std::string& what, std::string& err) {
    if (!require_exact_keys(value, {"layer_id", "expert_id", "device_id", "score", "reason"},
                            what, err)) {
        return false;
    }
    return read_u32_field(value, "layer_id", out.layer_id, what, err) &&
           read_u32_field(value, "expert_id", out.expert_id, what, err) &&
           read_string_field(value, "device_id", out.device_id, what, err) &&
           read_double_field(value, "score", out.score, what, err) &&
           read_plan_reason_field(value, "reason", out.reason, what, err);
}

bool read_plan(const JsonValue& value, ExpertPlan& out, const std::string& what,
               std::string& err) {
    if (!require_exact_keys(
            value,
            {"valid", "policy", "reason", "changed", "stats_generation",
             "budget_generation", "current_resident_bytes", "resulting_resident_bytes",
             "admitted_bytes", "evicted_bytes", "baseline_value_ns", "planned_value_ns",
             "migration_cost_ns", "net_gain_ns", "admitted_count", "evicted_count",
             "shortlist_count", "truncated_absent_count", "admits", "evicts", "shortlist"},
            what, err)) {
        return false;
    }
    if (!read_bool_field(value, "valid", out.valid, what, err) ||
        !read_plan_policy_field(value, "policy", out.policy, what, err) ||
        !read_plan_reason_field(value, "reason", out.reason, what, err) ||
        !read_bool_field(value, "changed", out.changed, what, err) ||
        !read_u64_field(value, "stats_generation", out.stats_generation, what, err) ||
        !read_u64_field(value, "budget_generation", out.budget_generation, what, err) ||
        !read_u64_field(value, "current_resident_bytes", out.current_resident_bytes, what,
                        err) ||
        !read_u64_field(value, "resulting_resident_bytes", out.resulting_resident_bytes,
                        what, err) ||
        !read_u64_field(value, "admitted_bytes", out.admitted_bytes, what, err) ||
        !read_u64_field(value, "evicted_bytes", out.evicted_bytes, what, err) ||
        !read_double_field(value, "baseline_value_ns", out.baseline_value_ns, what, err) ||
        !read_double_field(value, "planned_value_ns", out.planned_value_ns, what, err) ||
        !read_double_field(value, "migration_cost_ns", out.migration_cost_ns, what, err) ||
        !read_double_field(value, "net_gain_ns", out.net_gain_ns, what, err) ||
        !read_size_field(value, "admitted_count", out.admitted_count, what, err) ||
        !read_size_field(value, "evicted_count", out.evicted_count, what, err) ||
        !read_size_field(value, "shortlist_count", out.shortlist_count, what, err) ||
        !read_size_field(value, "truncated_absent_count", out.truncated_absent_count, what,
                         err)) {
        return false;
    }
    return read_array_field(value, "admits", out.admits, what, err, read_plan_move) &&
           read_array_field(value, "evicts", out.evicts, what, err, read_plan_move) &&
           read_array_field(value, "shortlist", out.shortlist, what, err,
                            read_plan_decision);
}

bool read_cost_expert(const JsonValue& value, TraceCostExpertResult& out,
                      const std::string& what, std::string& err) {
    if (!require_exact_keys(value,
                            {"layer_id", "expert_id", "observed_rounds", "forecast",
                             "estimate", "priced"},
                            what, err)) {
        return false;
    }
    return read_u32_field(value, "layer_id", out.layer_id, what, err) &&
           read_u32_field(value, "expert_id", out.expert_id, what, err) &&
           read_u64_field(value, "observed_rounds", out.observed_rounds, what, err) &&
           read_forecast(member(value, "forecast"), out.forecast, what + ".forecast", err) &&
           read_estimate(member(value, "estimate"), out.estimate, what + ".estimate", err) &&
           read_plan_expert(member(value, "priced"), out.priced, what + ".priced", err);
}

bool read_cost_segment(const JsonValue& value, TraceCostPlanSegment& out,
                       const std::string& what, std::string& err) {
    if (!require_exact_keys(value,
                            {"stats_generation", "stats_epoch", "experts", "plan"}, what,
                            err)) {
        return false;
    }
    return read_u64_field(value, "stats_generation", out.stats_generation, what, err) &&
           read_u64_field(value, "stats_epoch", out.stats_epoch, what, err) &&
           read_array_field(value, "experts", out.experts, what, err, read_cost_expert) &&
           read_plan(member(value, "plan"), out.plan, what + ".plan", err);
}

bool decode_document(const JsonValue& root, TraceCostPlanReplayReport& out,
                     std::string& err) {
    const std::string what = "plan report";
    if (!require_exact_keys(
            root,
            {"schema", "kind", "scope", "ordering", "source", "synthetic_fixture",
             "trace_dropped_events", "trace_complete", "identity", "stats_epoch",
             "placement_generation", "replay_config", "clock_mode", "catalog_size", "phase",
             "budget_generation", "expected_budget_generation", "stats", "segments"},
            what, err)) {
        return false;
    }
    if (!read_exact_string_field(root, "schema", kSchemaLiteral, what, err) ||
        !read_exact_string_field(root, "kind", kKindLiteral, what, err) ||
        !read_exact_string_field(root, "scope", kScopeLiteral, what, err) ||
        !read_exact_string_field(root, "ordering", kOrderingLiteral, what, err) ||
        !read_string_field(root, "source", out.source_label, what, err) ||
        !read_bool_field(root, "synthetic_fixture", out.synthetic_fixture, what, err) ||
        !read_u64_field(root, "trace_dropped_events", out.trace_dropped_events, what, err) ||
        !read_bool_field(root, "trace_complete", out.trace_complete, what, err) ||
        !read_identity(member(root, "identity"), out.identity, what + ".identity", err) ||
        !read_u64_field(root, "stats_epoch", out.stats_epoch, what, err) ||
        !read_u64_field(root, "placement_generation", out.placement_generation, what, err) ||
        !read_replay_config(member(root, "replay_config"), out.replay_config,
                            what + ".replay_config", err) ||
        !read_clock_field(root, "clock_mode", out.clock_mode, what, err) ||
        !read_size_field(root, "catalog_size", out.catalog_size, what, err) ||
        !read_phase_field(root, "phase", out.phase, what, err) ||
        !read_u64_field(root, "budget_generation", out.budget_generation, what, err) ||
        !read_u64_field(root, "expected_budget_generation", out.expected_budget_generation,
                        what, err) ||
        !read_stats_report(member(root, "stats"), out.stats, what + ".stats", err)) {
        return false;
    }
    const JsonValue& segments = member(root, "segments");
    const std::string seg_what = what + ".segments";
    if (!require_exact_keys(segments, {"train", "validation", "holdout", "total"}, seg_what,
                            err)) {
        return false;
    }
    return read_cost_segment(member(segments, "train"), out.train, seg_what + ".train",
                             err) &&
           read_cost_segment(member(segments, "validation"), out.validation,
                             seg_what + ".validation", err) &&
           read_cost_segment(member(segments, "holdout"), out.holdout,
                             seg_what + ".holdout", err) &&
           read_cost_segment(member(segments, "total"), out.total, seg_what + ".total", err);
}

}  // namespace

bool decode_trace_cost_plan_replay_report(const std::string& text,
                                          const TraceCostPlanDecodeLimits& limits,
                                          TraceCostPlanReplayReport& out,
                                          std::string& err) {
    out = TraceCostPlanReplayReport{};
    err.clear();
    if (limits.max_bytes == 0 || limits.max_array_items == 0 ||
        limits.max_string_bytes == 0) {
        err = "decode limits max_bytes/max_array_items/max_string_bytes must be non-zero";
        return false;
    }
    JsonValue root;
    BoundedJsonReader reader(text, limits, err);
    if (!reader.parse(root)) {
        if (err.empty()) err = "invalid plan report JSON";
        return false;
    }
    TraceCostPlanReplayReport decoded;
    std::string decode_err;
    if (!decode_document(root, decoded, decode_err)) {
        err = decode_err.empty() ? "invalid plan report schema" : decode_err;
        return false;
    }
    if (render_trace_cost_plan_replay_json(decoded) != text) {
        err = "non-canonical plan report bytes";
        return false;
    }
    out = std::move(decoded);
    return true;
}

}  // namespace basalt::core
