#pragma once
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Minimal zero-dependency RFC-8259 JSON parser & serializer (C++17)
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj; // preserves key order

    static Json make_null() { return Json{}; }
    static Json make_bool(bool v) { Json j; j.type = Bool; j.b = v; return j; }
    static Json make_number(double v) { Json j; j.type = Number; j.n = v; return j; }
    static Json make_string(std::string v) { Json j; j.type = String; j.s = std::move(v); return j; }
    static Json make_array() { Json j; j.type = Array; return j; }
    static Json make_object() { Json j; j.type = Object; return j; }

    bool is_null()   const { return type == Null; }
    bool is_bool()   const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array()  const { return type == Array; }
    bool is_object() const { return type == Object; }

    const Json * find(const std::string & key) const {
        if (type != Object) return nullptr;
        for (const auto & kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }

    void set(const std::string & key, Json val) {
        if (type != Object) { type = Object; obj.clear(); }
        for (auto & kv : obj) {
            if (kv.first == key) { kv.second = std::move(val); return; }
        }
        obj.emplace_back(key, std::move(val));
    }

    static std::string escape_str(const std::string & str) {
        std::string out;
        out.reserve(str.size() + 8);
        out.push_back('"');
        for (unsigned char c : str) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        switch (type) {
            case Null:   return "null";
            case Bool:   return b ? "true" : "false";
            case Number: {
                if (!std::isfinite(n)) return "null";
                double ip = 0.0;
                if (std::modf(n, &ip) == 0.0 && n >= -9007199254740992.0 && n <= 9007199254740992.0) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%lld", (long long)n);
                    return buf;
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.10g", n);
                return buf;
            }
            case String: return escape_str(s);
            case Array: {
                std::string out = "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) out.push_back(',');
                    out += arr[i].dump();
                }
                out.push_back(']');
                return out;
            }
            case Object: {
                std::string out = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) out.push_back(',');
                    out += escape_str(obj[i].first);
                    out.push_back(':');
                    out += obj[i].second.dump();
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }

    static bool try_parse(const std::string & in, Json & out) {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < in.size() && (in[pos] == ' ' || in[pos] == '\t' || in[pos] == '\n' || in[pos] == '\r')) ++pos;
        };
        auto append_utf8 = [](std::string & dst, uint32_t cp) {
            if (cp < 0x80) {
                dst.push_back((char)cp);
            } else if (cp < 0x800) {
                dst.push_back((char)(0xC0 | (cp >> 6)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                dst.push_back((char)(0xE0 | (cp >> 12)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                dst.push_back((char)(0xF0 | (cp >> 18)));
                dst.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            }
        };
        auto parse_hex4 = [&](uint32_t & v) -> bool {
            if (pos + 4 > in.size()) return false;
            v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = in[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto parse_str = [&](std::string & str) -> bool {
            if (pos >= in.size() || in[pos] != '"') return false;
            ++pos;
            str.clear();
            while (pos < in.size()) {
                char c = in[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= in.size()) return false;
                    char e = in[pos++];
                    switch (e) {
                        case '"':  str.push_back('"'); break;
                        case '\\': str.push_back('\\'); break;
                        case '/':  str.push_back('/'); break;
                        case 'b':  str.push_back('\b'); break;
                        case 'f':  str.push_back('\f'); break;
                        case 'n':  str.push_back('\n'); break;
                        case 'r':  str.push_back('\r'); break;
                        case 't':  str.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return false;
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 2 <= in.size() && in[pos] == '\\' && in[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                            append_utf8(str, cp);
                            break;
                        }
                        default: str.push_back(e); break;
                    }
                } else {
                    str.push_back(c);
                }
            }
            return false;
        };

        auto parse_val = [&](auto & self, Json & dst) -> bool {
            skip_ws();
            if (pos >= in.size()) return false;
            char c = in[pos];
            if (c == '"') {
                dst.type = String;
                return parse_str(dst.s);
            }
            if (c == '{') {
                ++pos;
                dst = Json::make_object();
                skip_ws();
                if (pos < in.size() && in[pos] == '}') { ++pos; return true; }
                while (pos < in.size()) {
                    skip_ws();
                    std::string k;
                    if (!parse_str(k)) return false;
                    skip_ws();
                    if (pos >= in.size() || in[pos] != ':') return false;
                    ++pos;
                    Json v;
                    if (!self(self, v)) return false;
                    dst.obj.emplace_back(std::move(k), std::move(v));
                    skip_ws();
                    if (pos < in.size() && in[pos] == ',') { ++pos; continue; }
                    if (pos < in.size() && in[pos] == '}') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++pos;
                dst = Json::make_array();
                skip_ws();
                if (pos < in.size() && in[pos] == ']') { ++pos; return true; }
                while (pos < in.size()) {
                    Json v;
                    if (!self(self, v)) return false;
                    dst.arr.push_back(std::move(v));
                    skip_ws();
                    if (pos < in.size() && in[pos] == ',') { ++pos; continue; }
                    if (pos < in.size() && in[pos] == ']') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == 't' && in.compare(pos, 4, "true") == 0)  { pos += 4; dst = Json::make_bool(true); return true; }
            if (c == 'f' && in.compare(pos, 5, "false") == 0) { pos += 5; dst = Json::make_bool(false); return true; }
            if (c == 'n' && in.compare(pos, 4, "null") == 0)  { pos += 4; dst = Json::make_null(); return true; }
            if (c == '-' || (c >= '0' && c <= '9')) {
                char * endp = nullptr;
                double v = std::strtod(in.c_str() + pos, &endp);
                if (endp == in.c_str() + pos) return false;
                pos = (size_t)(endp - in.c_str());
                dst = Json::make_number(v);
                return true;
            }
            return false;
        };

        if (!parse_val(parse_val, out)) return false;
        skip_ws();
        return pos == in.size();
    }
};
