#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>

namespace edge {
struct Options {
    int threads = 0;
    bool use_gpu = true;
    size_t gpu_headroom = 512u << 20;
    std::chrono::milliseconds keep_alive{0};
    bool persistent = false;
    const std::atomic<bool> *cancel = nullptr;
};

struct Transcript {
    std::string text;
    std::string backend;
    std::string fallback_reason;
    double mel_ms = 0;
    double encode_ms = 0;
    double decode_ms = 0;
    bool truncated = false;
};

struct Generation {
    std::string text;
    std::string backend;
    std::string fallback_reason;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    bool truncated = false;
};

class Engine {
public:
    explicit Engine(std::string model_path, Options options = {});
    ~Engine();

    Transcript transcribe(const float *mono_16khz, size_t samples,
                          const std::string &language = "auto",
                          const std::string &style = "clean");
    Generation generate(const std::string &prompt, int max_tokens = 64);
    std::string load();
    void prefetch() const;
    void unload();

private:
    struct State;
    std::unique_ptr<State> state;
};
}
