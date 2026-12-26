#pragma once
#include "edgecpp.hpp"
#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge::detail {
struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("Inference cancelled") {}
};

class Bpe;

struct Runtime {
    struct Storage;
    std::unique_ptr<Storage> storage;
    ggml_backend_t backend = nullptr;
    bool gpu;
    bool lfm2 = false;
    std::unique_ptr<Bpe> tokenizer;
    ggml_backend_t decoder = nullptr;
    gguf_context *meta = nullptr;
    std::vector<float> mel;
    const std::atomic<bool> *cancel;
    void check_cancel() const {
        if (cancel && cancel->load(std::memory_order_relaxed)) throw Cancelled();
    }

    Runtime(const std::string &path, int threads, bool accelerate, size_t reserve, const std::atomic<bool> *cancel);
    ~Runtime();
    ggml_tensor *weight(const std::string &name, std::initializer_list<int64_t> shape);
    ggml_context *begin();
    void allocate(ggml_cgraph *graph, bool decoding = false);
    void compute(ggml_cgraph *graph, bool decoding = false);
};

Generation generate(Runtime &, const std::string &, int);
void prefetch_file(const std::string &path);
void features(Runtime &, const float *, size_t, std::vector<float> &);
std::vector<int32_t> prompt(Runtime &, const std::string &, const std::string &, int &);
std::string text(Runtime &, const std::vector<int32_t> &);
void encode(Runtime &, const float *, int, ggml_tensor *);
std::vector<int32_t> decode(Runtime &, const float *, int, const std::vector<int32_t> &, int, Transcript &);
}
