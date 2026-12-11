#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// Minimal GGML type IDs matching GGUF v3 binary spec
enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q8_0    = 8,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_BF16    = 30,
};

inline void ggml_type_traits(uint32_t t, uint32_t & block_size, uint32_t & type_bytes) {
    switch (t) {
        case GGML_F32:     block_size = 1;   type_bytes = 4;   return;
        case GGML_F16:     block_size = 1;   type_bytes = 2;   return;
        case GGML_BF16:    block_size = 1;   type_bytes = 2;   return;
        case GGML_Q4_0:    block_size = 32;  type_bytes = 18;  return;
        case GGML_Q8_0:    block_size = 32;  type_bytes = 34;  return;
        case GGML_Q2_K:    block_size = 256; type_bytes = 84;  return;
        case GGML_Q3_K:    block_size = 256; type_bytes = 110; return;
        case GGML_Q4_K:    block_size = 256; type_bytes = 144; return;
        case GGML_Q5_K:    block_size = 256; type_bytes = 176; return;
        case GGML_Q6_K:    block_size = 256; type_bytes = 210; return;
        case GGML_IQ2_XXS: block_size = 256; type_bytes = 66;  return;
        case GGML_IQ2_XS:  block_size = 256; type_bytes = 74;  return;
        case GGML_IQ2_S:   block_size = 256; type_bytes = 82;  return;
        case GGML_IQ3_XXS: block_size = 256; type_bytes = 98;  return;
        case GGML_IQ3_S:   block_size = 256; type_bytes = 110; return;
        case GGML_IQ4_NL:  block_size = 32;  type_bytes = 18;  return;
        case GGML_IQ4_XS:  block_size = 256; type_bytes = 136; return;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string(t));
    }
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float res;
    std::memcpy(&res, &f, 4);
    return res;
}

inline void dequant_iq4_nl_row(const uint8_t * src, float * dst, int n) {
    static constexpr int8_t kv[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = src + i * 18;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_bits_to_f32(dh);
        const uint8_t * qs = blk + 2;
        float * y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * kv[qs[j] & 0x0F];
            y[j + 16] = d * kv[qs[j] >> 4];
        }
    }
}

struct TensorInfo {
    int file_idx = 0;
    uint64_t offset = 0; // absolute byte offset in file
    uint64_t nbytes = 0;
    uint32_t type = 0;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t row_bytes() const {
        uint32_t bs, tb;
        ggml_type_traits(type, bs, tb);
        return (dims[0] / bs) * tb;
    }
};

struct Qwen4Config {
    uint32_t n_vocab = 248320;
    uint32_t n_embd = 2048;
    uint32_t n_layer = 40;
    uint32_t n_layer_all = 41;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    uint32_t n_rot = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    uint32_t hc_mult = 4;
    uint32_t hc_low_rank = 256;

    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;

    uint32_t ssm_d_conv = 4;
    uint32_t ssm_d_inner = 4096;
    uint32_t ssm_d_state = 128;
    uint32_t ssm_dt_rank = 32;
    uint32_t ssm_n_group = 16;

    uint32_t indexer_n_head = 4;
    uint32_t indexer_head_size = 128;
    uint32_t indexer_top_k = 2048;
    uint32_t indexer_kpool = 4;

    std::vector<uint8_t> is_recr;
    std::vector<uint32_t> compress_ratios;

    int32_t ple_layer = -1;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 16;
    uint32_t ple_head_dim = 128;
    uint32_t ple_conv_kernel = 4;
    int32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    int32_t eos_token_id = 248046;
    int32_t pad_token_id = 248044;
};

struct Qwen4Tokenizer {
    std::vector<std::string> id_to_piece;
    std::vector<int32_t> token_type;
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::pair<std::string, int32_t>> special_tokens; // sorted longest first
    std::array<std::string, 256> byte_to_u8;
    std::unordered_map<std::string, uint8_t> u8_to_byte;

    void init_byte_maps() {
        auto is_direct = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) { s.push_back((char)cp); }
            else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct(b) ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string u = cp_to_utf8(cp);
            byte_to_u8[b] = u;
            u8_to_byte[u] = (uint8_t)b;
        }
    }

    void build_indexes() {
        init_byte_maps();
        piece_to_id.reserve(id_to_piece.size() * 2);
        for (size_t i = 0; i < id_to_piece.size(); ++i) {
            piece_to_id[id_to_piece[i]] = (int32_t)i;
            if (i < token_type.size() && (token_type[i] == 3 || token_type[i] == 4)) {
                if (!id_to_piece[i].empty())
                    special_tokens.emplace_back(id_to_piece[i], (int32_t)i);
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_piece.size()) return "";
        if ((size_t)id < token_type.size() && (token_type[id] == 3 || token_type[id] == 4)) {
            return id_to_piece[id];
        }
        const std::string & p = id_to_piece[id];
        std::string out;
        out.reserve(p.size());
        for (size_t i = 0; i < p.size(); ) {
            unsigned char c = (unsigned char)p[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > p.size()) len = p.size() - i;
            auto it = u8_to_byte.find(p.substr(i, len));
            if (it != u8_to_byte.end()) out.push_back((char)it->second);
            else out.append(p, i, len);
            i += len;
        }
        return out;
    }

    void bpe_encode_chunk(const std::string & raw, std::vector<int32_t> & out) const {
        if (raw.empty()) return;
        // Qwen4 uses ignore_merges=true: if the whole chunk is in the vocab, emit directly!
        std::string whole;
        whole.reserve(raw.size() * 2);
        for (unsigned char b : raw) whole += byte_to_u8[b];
        if (auto it = piece_to_id.find(whole); it != piece_to_id.end()) {
            out.push_back(it->second);
            return;
        }

        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_u8[b]);

        while (syms.size() >= 2) {
            int32_t best_rank = INT32_MAX;
            size_t best_pos = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key.append(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == syms.size()) break;
            syms[best_pos] += syms[best_pos + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_pos + 1));
        }
        for (const auto & s : syms) {
            auto it = piece_to_id.find(s);
            if (it != piece_to_id.end()) out.push_back(it->second);
        }
    }

    static bool is_cp_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
               cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x3000;
    }
    static bool is_cp_number(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0xFF10 && cp <= 0xFF19);
    }
    static bool is_cp_mark(uint32_t cp) {
        return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x20D0 && cp <= 0x20FF);
    }
    static bool is_cp_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02FF)) return true;
        if (cp >= 0x0370 && cp <= 0x1FFF && !is_cp_number(cp)) return true;
        if ((cp >= 0x2E80 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF)) return true;
        return false;
    }
    static bool is_cp_lm(uint32_t cp) { return is_cp_letter(cp) || is_cp_mark(cp); }
    static bool is_cp_punct(uint32_t cp) { return !is_cp_ws(cp) && !is_cp_lm(cp) && !is_cp_number(cp); }

    // Exact Qwen4 (LLAMA_VOCAB_PRE_TYPE_QWEN35) pre-tokenizer:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_plain(const std::string & s, std::vector<int32_t> & out) const {
        if (s.empty()) return;
        std::vector<size_t> off;
        std::vector<uint32_t> cps;
        off.reserve(s.size() + 1);
        cps.reserve(s.size());
        for (size_t p = 0; p < s.size(); ) {
            off.push_back(p);
            unsigned char c = (unsigned char)s[p];
            uint32_t cp = c;
            size_t len = 1;
            if (c < 0x80) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0 && p + 1 < s.size()) {
                cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[p + 1] & 0x3F); len = 2;
            } else if ((c & 0xF0) == 0xE0 && p + 2 < s.size()) {
                cp = ((uint32_t)(c & 0x0F) << 12) | (((uint32_t)((unsigned char)s[p + 1] & 0x3F)) << 6) | ((unsigned char)s[p + 2] & 0x3F); len = 3;
            } else if ((c & 0xF8) == 0xF0 && p + 3 < s.size()) {
                cp = ((uint32_t)(c & 0x07) << 18) | (((uint32_t)((unsigned char)s[p + 1] & 0x3F)) << 12) | (((uint32_t)((unsigned char)s[p + 2] & 0x3F)) << 6) | ((unsigned char)s[p + 3] & 0x3F); len = 4;
            }
            cps.push_back(cp);
            p += len;
        }
        off.push_back(s.size());
        const size_t M = cps.size();

        auto lc = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; };
        for (size_t i = 0; i < M; ) {
            size_t j = i;
            uint32_t c0 = cps[i];
            // 1. English contractions
            if (c0 == '\'' && i + 1 < M) {
                uint32_t c1 = lc(cps[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    j = i + 2;
                } else if (i + 2 < M) {
                    uint32_t c2 = lc(cps[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) j = i + 3;
                }
            }
            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (j == i) {
                if (is_cp_lm(c0)) {
                    j = i + 1;
                    while (j < M && is_cp_lm(cps[j])) ++j;
                } else if (c0 != '\r' && c0 != '\n' && !is_cp_letter(c0) && !is_cp_number(c0) &&
                           i + 1 < M && is_cp_lm(cps[i + 1])) {
                    j = i + 2;
                    while (j < M && is_cp_lm(cps[j])) ++j;
                }
            }
            // 3. \p{N}
            if (j == i && is_cp_number(c0)) {
                j = i + 1;
            }
            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (j == i) {
                if (is_cp_punct(c0)) {
                    j = i + 1;
                    while (j < M && is_cp_punct(cps[j])) ++j;
                    while (j < M && (cps[j] == '\r' || cps[j] == '\n')) ++j;
                } else if (c0 == ' ' && i + 1 < M && is_cp_punct(cps[i + 1])) {
                    j = i + 2;
                    while (j < M && is_cp_punct(cps[j])) ++j;
                    while (j < M && (cps[j] == '\r' || cps[j] == '\n')) ++j;
                }
            }
            // 5. \s*[\r\n]+
            if (j == i && is_cp_ws(c0)) {
                size_t k = i, last_nl = i;
                while (k < M && is_cp_ws(cps[k])) {
                    if (cps[k] == '\r' || cps[k] == '\n') last_nl = k + 1;
                    ++k;
                }
                if (last_nl > i) {
                    j = last_nl;
                } else if (k < M && k - i > 1) {
                    // 6. \s+(?!\S)
                    j = k - 1;
                } else {
                    // 7. \s+
                    j = k;
                }
            }
            if (j == i) j = i + 1;
            bpe_encode_chunk(s.substr(off[i], off[j] - off[i]), out);
            i = j;
        }
    }

    std::vector<int32_t> encode(const std::string & text, bool allow_special = true) const {
        std::vector<int32_t> out;
        if (!allow_special) {
            encode_plain(text, out);
            return out;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_idx = text.size();
            int32_t best_id = -1;
            size_t best_len = 0;
            for (const auto & sp : special_tokens) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && (f < best_idx || (f == best_idx && sp.first.size() > best_len))) {
                    best_idx = f;
                    best_id = sp.second;
                    best_len = sp.first.size();
                    if (best_idx == pos) break;
                }
            }
            if (best_id < 0) {
                encode_plain(text.substr(pos), out);
                break;
            }
            if (best_idx > pos) encode_plain(text.substr(pos, best_idx - pos), out);
            out.push_back(best_id);
            pos = best_idx + best_len;
        }
        return out;
    }
};

class GgufModelFiles {
public:
    Qwen4Config cfg;
    Qwen4Tokenizer tok;
    std::vector<std::string> paths;
    std::vector<int> fds;
    std::unordered_map<std::string, TensorInfo> tensors;

    ~GgufModelFiles() {
        for (int fd : fds) if (fd >= 0) ::close(fd);
    }

    void open_model(const std::string & first_path, bool load_tokenizer = true) {
        paths.clear();
        paths.push_back(first_path);
        // Auto-detect split GGUF sibling (e.g. -00001-of-00002.gguf -> -00002-of-00002.gguf)
        const std::string marker = "-00001-of-";
        auto p = first_path.rfind(marker);
        if (p != std::string::npos) {
            int total = std::atoi(first_path.c_str() + p + marker.size());
            for (int i = 2; i <= total; ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
                std::string sibling = first_path.substr(0, p) + buf;
                if (::access(sibling.c_str(), R_OK) == 0) paths.push_back(sibling);
            }
        }
        for (size_t i = 0; i < paths.size(); ++i) {
            int fd = ::open(paths[i].c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + paths[i]);
            fds.push_back(fd);
            parse_file((int)i, paths[i], load_tokenizer && i == 0);
        }
        if (load_tokenizer) tok.build_indexes();
        finalize_config();
    }

    const TensorInfo & get_tensor(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    bool has_tensor(const std::string & name) const {
        return tensors.find(name) != tensors.end();
    }

    void pread_exact(int file_idx, uint64_t offset, void * dst, size_t nbytes) const {
        uint8_t * ptr = (uint8_t *)dst;
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fds[file_idx], ptr + done, nbytes - done, (off_t)(offset + done));
            if (r <= 0) throw std::runtime_error("pread failed on GGUF");
            done += (size_t)r;
        }
    }

    void read_tensor_bytes(const TensorInfo & t, void * dst) const {
        pread_exact(t.file_idx, t.offset, dst, t.nbytes);
    }

    void read_iq4_nl_row_f32(const TensorInfo & t, uint64_t row, float * dst) const {
        const uint64_t rb = t.row_bytes();
        uint8_t buf[2048];
        if (rb > sizeof(buf)) throw std::runtime_error("row too large for stack buf");
        pread_exact(t.file_idx, t.offset + row * rb, buf, rb);
        dequant_iq4_nl_row(buf, dst, (int)t.dims[0]);
    }

private:
    static std::string read_str(FILE * f) {
        uint64_t len = 0;
        if (std::fread(&len, 8, 1, f) != 1) throw std::runtime_error("EOF reading str len");
        std::string s(len, '\0');
        if (len && std::fread(&s[0], 1, len, f) != len) throw std::runtime_error("EOF reading str");
        return s;
    }

    template <typename T>
    static T read_val(FILE * f) {
        T v{};
        if (std::fread(&v, sizeof(T), 1, f) != 1) throw std::runtime_error("EOF reading val");
        return v;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(t));
        }
    }

    static void skip_val(FILE * f, uint32_t t) {
        if (t == 8) {
            uint64_t len = read_val<uint64_t>(f);
            ::fseeko(f, (off_t)len, SEEK_CUR);
        } else if (t == 9) {
            uint32_t et = read_val<uint32_t>(f);
            uint64_t cnt = read_val<uint64_t>(f);
            if (et == 8) {
                for (uint64_t i = 0; i < cnt; ++i) skip_val(f, 8);
            } else {
                ::fseeko(f, (off_t)(cnt * scalar_size(et)), SEEK_CUR);
            }
        } else {
            ::fseeko(f, (off_t)scalar_size(t), SEEK_CUR);
        }
    }

    void parse_file(int file_idx, const std::string & path, bool load_tok) {
        FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("fopen failed: " + path);

        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(f);
            throw std::runtime_error("Not a GGUF file: " + path);
        }
        uint32_t ver = read_val<uint32_t>(f);
        uint64_t n_tensors = read_val<uint64_t>(f);
        uint64_t n_kv = read_val<uint64_t>(f);
        (void)ver;

        uint32_t alignment = 32;
        uint32_t nextn_layers = 0;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str(f);
            uint32_t t = read_val<uint32_t>(f);

            if (k == "general.alignment" && t == 4) { alignment = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.block_count" && t == 4) { cfg.n_layer_all = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.nextn_predict_layers" && t == 4) { nextn_layers = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.embedding_length" && t == 4) { cfg.n_embd = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.head_count" && t == 4) { cfg.n_head = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.head_count_kv" && t == 4) { cfg.n_head_kv = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.key_length" && t == 4) { cfg.head_dim = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.layer_norm_rms_epsilon" && t == 6) { cfg.rms_eps = read_val<float>(f); }
            else if (k == "qwen4exp.rope.dimension_count" && t == 4) { cfg.n_rot = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.rope.freq_base" && t == 6) { cfg.rope_freq_base = read_val<float>(f); }
            else if (k == "qwen4exp.hyper_connection.count" && t == 4) { cfg.hc_mult = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.hyper_connection.low_rank" && t == 4) { cfg.hc_low_rank = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.expert_count" && t == 4) { cfg.n_expert = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.expert_used_count" && t == 4) { cfg.n_expert_used = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.expert_feed_forward_length" && t == 4) { cfg.n_ff_exp = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.expert_shared_feed_forward_length" && t == 4) { cfg.n_ff_shexp = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ssm.conv_kernel" && t == 4) { cfg.ssm_d_conv = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ssm.inner_size" && t == 4) { cfg.ssm_d_inner = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ssm.state_size" && t == 4) { cfg.ssm_d_state = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ssm.time_step_rank" && t == 4) { cfg.ssm_dt_rank = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ssm.group_count" && t == 4) { cfg.ssm_n_group = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.indexer.head_count" && t == 4) { cfg.indexer_n_head = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.indexer.key_length" && t == 4) { cfg.indexer_head_size = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.indexer.top_k" && t == 4) { cfg.indexer_top_k = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.attention.compress_ratios" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.compress_ratios.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.compress_ratios[j] = read_val<uint32_t>(f);
            }
            else if (k == "qwen4exp.attention.recurrent_layers" && t == 9) {
                uint32_t et = read_val<uint32_t>(f);
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.is_recr.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (et == 7) cfg.is_recr[j] = read_val<uint8_t>(f);
                    else cfg.is_recr[j] = (uint8_t)read_val<uint32_t>(f);
                }
            }
            else if (k == "qwen4exp.ple.layers" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_layer = (int32_t)read_val<uint32_t>(f);
            }
            else if (k == "qwen4exp.ple.ngram_size" && t == 4) { cfg.ple_ngram_size = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ple.heads_per_ngram" && t == 4) { cfg.ple_heads_per_ngram = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ple.conv_kernel" && t == 4) { cfg.ple_conv_kernel = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ple.eos_token_id" && t == 4) { cfg.ple_eos_token_id = (int32_t)read_val<uint32_t>(f); }
            else if (k == "qwen4exp.embedding_length_per_layer_input" && t == 4) { cfg.ple_head_dim = read_val<uint32_t>(f); }
            else if (k == "qwen4exp.ple.layer_multipliers" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.ple_multipliers.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_multipliers[j] = read_val<uint64_t>(f);
            }
            else if (k == "qwen4exp.ple.head_offsets" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.ple_head_offsets.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_head_offsets[j] = (uint32_t)read_val<uint64_t>(f);
            }
            else if (k == "qwen4exp.ple.head_vocab_sizes" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.ple_head_vocab_sizes.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) cfg.ple_head_vocab_sizes[j] = (uint32_t)read_val<uint64_t>(f);
            }
            else if (k == "tokenizer.ggml.eos_token_id" && t == 4) { cfg.eos_token_id = (int32_t)read_val<uint32_t>(f); }
            else if (k == "tokenizer.ggml.padding_token_id" && t == 4) { cfg.pad_token_id = (int32_t)read_val<uint32_t>(f); }
            else if (load_tok && k == "tokenizer.ggml.tokens" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                cfg.n_vocab = (uint32_t)cnt;
                tok.id_to_piece.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) tok.id_to_piece[j] = read_str(f);
            }
            else if (load_tok && k == "tokenizer.ggml.token_type" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                tok.token_type.resize(cnt);
                if (cnt) std::fread(tok.token_type.data(), 4, cnt, f);
            }
            else if (load_tok && k == "tokenizer.ggml.merges" && t == 9) {
                uint32_t et = read_val<uint32_t>(f); (void)et;
                uint64_t cnt = read_val<uint64_t>(f);
                tok.merge_rank.reserve(cnt * 2);
                for (uint64_t j = 0; j < cnt; ++j) {
                    tok.merge_rank[read_str(f)] = (int32_t)j;
                }
            }
            else {
                skip_val(f, t);
            }
        }
        if (file_idx == 0) cfg.n_layer = cfg.n_layer_all - nextn_layers;

        struct RawEntry { std::string name; TensorInfo info; };
        std::vector<RawEntry> entries;
        entries.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawEntry e;
            e.name = read_str(f);
            e.info.file_idx = file_idx;
            e.info.ndims = read_val<uint32_t>(f);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < e.info.ndims; ++d) {
                e.info.dims[d] = read_val<uint64_t>(f);
                ne *= e.info.dims[d];
            }
            e.info.type = read_val<uint32_t>(f);
            e.info.offset = read_val<uint64_t>(f);
            uint32_t bs, tb;
            ggml_type_traits(e.info.type, bs, tb);
            e.info.nbytes = (ne / bs) * tb;
            entries.push_back(std::move(e));
        }

        off_t cur = ::ftello(f);
        uint64_t data_base = ((uint64_t)cur + alignment - 1) / alignment * alignment;
        std::fclose(f);

        for (auto & e : entries) {
            e.info.offset += data_base;
            tensors[e.name] = e.info;
        }
    }

    void finalize_config() {
        cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        if (cfg.is_recr.empty()) {
            cfg.is_recr.resize(cfg.n_layer_all, 0);
            for (uint32_t i = 0; i < cfg.n_layer; ++i) cfg.is_recr[i] = ((i + 1) % 4 != 0) ? 1 : 0;
        }
        for (auto r : cfg.compress_ratios) {
            if (r > 0) { cfg.indexer_kpool = r; break; }
        }
    }
};
