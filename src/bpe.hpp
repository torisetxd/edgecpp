#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct gguf_context;

namespace edge::detail {
class Bpe {
public:
    explicit Bpe(gguf_context *meta);
    std::vector<int32_t> encode(std::string_view text, bool bos, bool special) const;
    std::string decode(int32_t id) const;

private:
    struct Rule { int32_t rank, id; };
    int32_t bos_;
    std::array<int32_t, 256> bytes_;
    std::vector<std::string> pieces_;
    std::unordered_map<uint32_t, Rule> merges_;
    std::unordered_map<char, std::vector<int32_t>> controls_, added_;

    void merge(std::string_view word, std::vector<int32_t> &out) const;
};
}
