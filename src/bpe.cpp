#include "bpe.hpp"
#include <gguf.h>
#include <algorithm>
#include <cwctype>
#include <functional>
#include <locale>
#include <queue>
#include <stdexcept>

namespace edge::detail {
namespace {
using View = std::string_view;

uint32_t pair_key(int32_t a, int32_t b) {
    return (uint32_t(a) << 16) | uint32_t(b);
}

uint32_t next_codepoint(View text, size_t &i) {
    const unsigned char c = text[i++];
    if (c < 128) return c;
    if (c < 0xc2 || c > 0xf4) return 0xfffd;
    int n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
    uint32_t cp = c & (0x7f >> (n + 1));
    while (n--) {
        if (i == text.size() || (text[i] & 0xc0) != 0x80) return 0xfffd;
        cp = (cp << 6) | (text[i++] & 63);
    }
    return cp;
}

char category(uint32_t c) {
    if (c == '\r' || c == '\n') return '\n';
    if (c == ' ') return ' ';
    if ((c >= 9 && c <= 12) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
        (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
        c == 0x202f || c == 0x205f || c == 0x3000) return 's';
    if (c < 128) {
        if (c >= '0' && c <= '9') return 'N';
        c |= 32;
        return c >= 'a' && c <= 'z' ? 'L' : 'P';
    }
    // UTF-8 locales often classify non-ASCII decimal digits as alphabetic.
    for (uint32_t zero : {0x660, 0x6f0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6,
                          0xc66, 0xce6, 0xd66, 0xe50, 0xed0, 0xf20, 0x1040, 0xff10})
        if (c - zero < 10) return 'N';
#ifdef __ANDROID__
    return std::iswalpha(c) ? 'L' : 'P';
#else
    static const std::locale utf8("C.UTF-8");
    return std::isalpha(wchar_t(c), utf8) ? 'L' : 'P';
#endif
}

// LFM2 Split regex, operating on one category per codepoint.
size_t split(View kinds, View text) {
    if (text.front() == '\'') {
        for (View suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
            if (text.size() >= suffix.size() && std::equal(suffix.begin(), suffix.end(), text.begin(),
                    [](char a, char b) { return a == (b | 32); })) return suffix.size();
    }
    size_t i = 0;
    if (kinds[0] == 'N') {
        while (i < kinds.size() && i < 3 && kinds[i] == 'N') ++i;
        return i;
    }
    if (kinds[0] == 'L' || (kinds[0] != '\n' && kinds.size() > 1 && kinds[1] == 'L')) {
        i = 1;
        while (i < kinds.size() && kinds[i] == 'L') ++i;
        return i;
    }
    if (kinds[0] == 'P' || (kinds[0] == ' ' && kinds.size() > 1 && kinds[1] == 'P')) {
        i = 1;
        while (i < kinds.size() && kinds[i] == 'P') ++i;
        while (i < kinds.size() && kinds[i] == '\n') ++i;
        return i;
    }
    size_t newline = 0;
    while (i < kinds.size() && (kinds[i] == 's' || kinds[i] == ' ' || kinds[i] == '\n')) {
        if (kinds[i++] == '\n') newline = i;
    }
    if (newline) return newline;
    return i > 1 && i < kinds.size() ? i - 1 : i;
}
}

Bpe::Bpe(gguf_context *meta) {
    auto key = [&](const char *name, gguf_type type, gguf_type elem = GGUF_TYPE_COUNT) {
        auto k = meta ? gguf_find_key(meta, name) : -1;
        if (k < 0 || gguf_get_kv_type(meta, k) != type ||
            (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(meta, k) != elem))
            throw std::runtime_error(std::string("Invalid tokenizer metadata: ") + name);
        return k;
    };
    if (View(gguf_get_val_str(meta, key("tokenizer.ggml.model", GGUF_TYPE_STRING))) != "gpt2" ||
        View(gguf_get_val_str(meta, key("tokenizer.ggml.pre", GGUF_TYPE_STRING))) != "lfm2")
        throw std::runtime_error("Expected LFM2 byte-level BPE");
    auto tokens = key("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING);
    auto types = key("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32);
    auto merges = key("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING);
    auto bos = gguf_get_val_u32(meta, key("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32));
    size_t count = gguf_get_arr_n(meta, tokens), rules = gguf_get_arr_n(meta, merges);
    if (count != 65536 || count != gguf_get_arr_n(meta, types) || bos >= count || !rules || rules > INT32_MAX)
        throw std::runtime_error("Invalid LFM2 vocabulary");
    bos_ = int32_t(bos);

    // Invert GPT-2 bytes_to_unicode: non-printing bytes start at U+0100.
    std::array<int, 324> alphabet;
    alphabet.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        alphabet[direct ? b : extra++] = b;
    }
    auto type = static_cast<const int32_t *>(gguf_get_arr_data(meta, types));
    std::unordered_map<View, int32_t> ids;
    ids.reserve(count);
    pieces_.resize(count);
    bytes_.fill(-1);
    for (int32_t id = 0; id < int32_t(count); ++id) {
        View raw = gguf_get_arr_str(meta, tokens, id);
        if (raw.empty() || !ids.emplace(raw, id).second)
            throw std::runtime_error("Empty or duplicate BPE token");
        auto &piece = pieces_[id];
        if (type[id] == 3 || type[id] == 4 || type[id] == 5) {
            piece = raw;
            if (type[id] == 3) controls_[raw.front()].push_back(id);
            if (type[id] == 4) added_[raw.front()].push_back(id);
            continue;
        }
        if (type[id] != 1) throw std::runtime_error("Unsupported BPE token type");
        for (size_t i = 0; i < raw.size();) {
            auto cp = next_codepoint(raw, i);
            if (cp >= alphabet.size() || alphabet[cp] < 0) throw std::runtime_error("Invalid BPE symbol");
            piece += char(alphabet[cp]);
        }
        if (piece.size() == 1) bytes_[uint8_t(piece[0])] = id;
    }
    if (std::find(bytes_.begin(), bytes_.end(), -1) != bytes_.end())
        throw std::runtime_error("Incomplete BPE byte alphabet");

    merges_.reserve(rules);
    for (int32_t rank = 0; rank < int32_t(rules); ++rank) {
        View rule = gguf_get_arr_str(meta, merges, rank);
        auto pos = rule.find(' ');
        if (pos == View::npos) throw std::runtime_error("Invalid BPE merge");
        auto left = rule.substr(0, pos), right = rule.substr(pos + 1);
        auto a = ids.find(left), b = ids.find(right), ab = ids.find(std::string(left).append(right));
        if (a == ids.end() || b == ids.end() || ab == ids.end() ||
            !merges_.emplace(pair_key(a->second, b->second), Rule{rank, ab->second}).second)
            throw std::runtime_error("Unknown or duplicate BPE merge");
    }
}

void Bpe::merge(View word, std::vector<int32_t> &out) const {
    if (word.size() == 1) {
        out.push_back(bytes_[uint8_t(word.front())]);
        return;
    }
    struct Symbol { size_t prev, next; int32_t id; };
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    using Candidate = std::pair<int32_t, size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    auto schedule = [&](size_t i) {
        if (i >= symbols.size() || symbols[i].next >= symbols.size()) return;
        auto rule = merges_.find(pair_key(symbols[i].id, symbols[symbols[i].next].id));
        if (rule != merges_.end()) queue.emplace(rule->second.rank, i);
    };
    for (size_t i = 0; i < word.size(); ++i) {
        symbols.push_back({i - 1, i + 1, bytes_[uint8_t(word[i])]});
        schedule(i - 1);
    }
    while (!queue.empty()) {
        auto [rank, i] = queue.top();
        queue.pop();
        auto &a = symbols[i];
        if (a.next >= symbols.size()) continue;
        auto &b = symbols[a.next];
        auto rule = merges_.find(pair_key(a.id, b.id));
        if (rule == merges_.end() || rule->second.rank != rank) continue;
        a.id = rule->second.id;
        a.next = b.next;
        b.next = symbols.size();
        if (a.next < symbols.size()) symbols[a.next].prev = i;
        schedule(a.prev);
        schedule(i);
    }
    for (size_t i = 0; i < symbols.size(); i = symbols[i].next)
        out.push_back(symbols[i].id);
}

std::vector<int32_t> Bpe::encode(View text, bool bos, bool special) const {
    std::vector<int32_t> out;
    if (bos) out.push_back(bos_);
    std::string kinds;
    std::vector<size_t> ends;
    size_t start = 0;
    auto flush = [&] {
        View remaining(kinds);
        size_t pos = 0;
        while (!remaining.empty()) {
            auto n = split(remaining, text.substr(start, ends.back() - start));
            pos += n;
            size_t end = ends[pos - 1];
            merge(text.substr(start, end - start), out);
            if (out.size() > 8192) throw std::invalid_argument("U4 Mini prompt exceeds 8192 tokens");
            start = end;
            remaining.remove_prefix(n);
        }
        kinds.clear();
        ends.clear();
    };
    for (size_t i = 0; i < text.size();) {
        int32_t match = -1;
        auto check = [&](const auto &tokens) {
            auto it = tokens.find(text[i]);
            if (it == tokens.end()) return;
            for (auto id : it->second) {
                auto &piece = pieces_[id];
                if ((match < 0 || piece.size() > pieces_[match].size()) &&
                    text.substr(i, piece.size()) == piece) match = id;
            }
        };
        check(added_);
        if (special) check(controls_);
        if (match >= 0) {
            flush();
            out.push_back(match);
            i += pieces_[match].size();
            start = i;
        } else {
            kinds += category(next_codepoint(text, i));
            ends.push_back(i);
        }
    }
    flush();
    return out;
}

std::string Bpe::decode(int32_t id) const {
    return pieces_.at(id);
}
}
