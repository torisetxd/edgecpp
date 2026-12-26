#include "runtime.hpp"

#include <cmath>
#include <complex>
#include <numeric>
#include <string_view>

namespace edge::detail {
namespace {

using Complex = std::complex<double>;

struct FFT {
    Complex root[256];
    int reversed[512]{};

    FFT() {
        for (int i = 0; i < 256; ++i)
            root[i] = std::polar(1.0, -std::acos(-1.0) * i / 256);
        for (int i = 1; i < 512; ++i)
            reversed[i] = (reversed[i / 2] >> 1) | ((i & 1) << 8);
    }

    void power(const double *samples, const float *window, float *out) const {
        Complex x[512]{};
        for (int i = 0; i < 400; ++i)
            x[reversed[56 + i]] = samples[i] * window[i];

        for (int half = 1; half <= 256; half *= 2) {
            for (int base = 0; base < 512; base += 2 * half) {
                for (int j = 0; j < half; ++j) {
                    int k = base + j;
                    Complex odd = x[k + half] * root[j * (256 / half)];
                    x[k + half] = x[k] - odd;
                    x[k] += odd;
                }
            }
        }
        for (int i = 0; i <= 256; ++i)
            out[i] = static_cast<float>(std::norm(x[i]));
    }
};

int64_t vocabulary(Runtime &rt) {
    auto key = gguf_find_key(rt.meta, "tokenizer.ggml.tokens");
    if (key < 0 || gguf_get_kv_type(rt.meta, key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(rt.meta, key) != GGUF_TYPE_STRING || gguf_get_arr_n(rt.meta, key) != 16384)
        throw std::runtime_error("Invalid Nano vocabulary");
    return key;
}

int next_char(const std::string &s, size_t &i) {
    unsigned char first = s[i++];
    if (first < 128) return first;
    if (first < 0xc2 || first > 0xf4) return -1;
    int n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
    int cp = first & (0x3f >> n);
    for (int j = 0; j < n; ++j) {
        if (i == s.size()) return -1;
        unsigned char c = s[i++];
        if ((c & 0xc0) != 0x80) return -1;
        cp = cp * 64 + (c & 63);
    }
    if ((n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) ||
        (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return -1;
    return cp;
}

bool whitespace(int cp) {
    return (cp >= 9 && cp <= 13) || (cp >= 28 && cp <= 32) || cp == 0x85 ||
           cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

} // namespace

void features(Runtime &rt, const float *pcm, size_t count, std::vector<float> &mel) {
    auto *win = rt.weight("frontend.window", {400});
    auto *fb = rt.weight("frontend.mel_filterbank", {257, 128});
    if (win->type != GGML_TYPE_F32 || fb->type != GGML_TYPE_F32)
        throw std::runtime_error("Nano frontend requires F32 weights");
    float window[400];
    std::vector<float> bank(257 * 128);
    ggml_backend_tensor_get(win, window, 0, sizeof(window));
    ggml_backend_tensor_get(fb, bank.data(), 0, bank.size() * sizeof(float));

    const size_t valid = count / 160;
    mel.assign(128 * (valid + 1), 0);
    if (valid < 2) return;

    std::vector<double> padded(count + 400);
    padded[200] = pcm[0];
    for (size_t i = 1; i < count; ++i)
        padded[200 + i] = pcm[i] - double(0.97f) * pcm[i - 1];

    int low[128]{}, high[128];
    for (int m = 0; m < 128; ++m) {
        auto row = bank.data() + 257 * m;
        high[m] = 257;
        while (low[m] < 257 && !row[low[m]]) ++low[m];
        while (high[m] > low[m] && !row[high[m] - 1]) --high[m];
    }

    static const FFT fft;
    for (size_t t = 0; t < valid; ++t) {
        float power[257];
        fft.power(padded.data() + t * 160, window, power);
        for (int m = 0; m < 128; ++m) {
            double energy = 0;
            for (int k = low[m]; k < high[m]; ++k)
                energy += double(power[k]) * bank[257 * m + k];
            mel[m * (valid + 1) + t] = static_cast<float>(std::log(energy + 0x1p-24));
        }
    }

    for (int m = 0; m < 128; ++m) {
        auto row = mel.data() + m * (valid + 1);
        double mean = std::accumulate(row, row + valid, 0.0) / valid;
        double variance = 0;
        for (size_t t = 0; t < valid; ++t) {
            double centered = row[t] - mean;
            variance += centered * centered;
        }
        double scale = 1 / (std::sqrt(variance / (valid - 1)) + 1e-5f);
        for (size_t t = 0; t < valid; ++t)
            row[t] = static_cast<float>((row[t] - mean) * scale);
    }
}

std::vector<int32_t> prompt(Runtime &rt, const std::string &language, const std::string &style, int &eos) {
    static constexpr struct { const char *code; int id; } languages[] = {
        {"auto", 21}, {"ar", 28}, {"de", 76}, {"el", 77}, {"en", 62},
        {"es", 169}, {"fr", 69}, {"it", 97}, {"ja", 98}, {"ko", 110},
        {"nl", 60}, {"pl", 148}, {"pt", 149}, {"vi", 194}, {"zh", 50}
    };
    int lang = -1;
    for (auto entry : languages)
        if (language == entry.code) lang = entry.id;
    if (lang < 0) throw std::runtime_error("Unsupported Nano language: " + language);
    if (!style.empty() && style != "clean" && style != "verbatim")
        throw std::runtime_error("Unsupported Nano transcript style: " + style);

    auto key = vocabulary(rt);
    auto token = [&](int id) { return std::string_view(gguf_get_arr_str(rt.meta, key, id)); };
    if (token(3) != "<|endoftext|>" || token(13764) != "▁" || token(7) != "<|startofcontext|>" ||
        token(4) != "<|startoftranscript|>" || token(5) != "<|pnc|>" || token(221) != "<|verbatim|>" ||
        token(222) != "<|clean|>" || token(lang) != (lang == 21 ? "<|unklang|>" : "<|" + language + "|>"))
        throw std::runtime_error("Incompatible Nano prompt tokens");
    eos = 3;
    return {13764, 7, 4, 5, style == "verbatim" ? 221 : 222, lang};
}

std::string text(Runtime &rt, const std::vector<int32_t> &ids) {
    auto key = vocabulary(rt);
    std::string out, bytes;
    auto flush = [&] {
        for (size_t i = 0; i < bytes.size();) {
            if (next_char(bytes, i) < 0) {
                for (size_t j = 0; j < bytes.size(); ++j) out += "�";
                bytes.clear();
                return;
            }
        }
        out += bytes;
        bytes.clear();
    };

    for (int id : ids) {
        if (id < 255 || id >= 16384) continue;
        if (id < 511) {
            bytes += static_cast<char>(id - 255);
            continue;
        }
        flush();
        std::string_view piece = gguf_get_arr_str(rt.meta, key, id);
        while (!piece.empty()) {
            auto pos = piece.find("▁");
            out += piece.substr(0, pos);
            if (pos == std::string_view::npos) break;
            out += ' ';
            piece.remove_prefix(pos + 3);
        }
    }
    flush();

    size_t start = out.size(), end = start;
    for (size_t i = 0; i < out.size();) {
        size_t pos = i;
        if (!whitespace(next_char(out, i))) {
            if (start == out.size()) start = pos;
            end = i;
        }
    }
    return out.substr(start, end - start);
}

} // namespace edge::detail
