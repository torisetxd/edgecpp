#pragma once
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
};

struct Transcript {
    std::string text;
    std::string backend;
    std::string fallback_reason;
};

class Engine {
public:
    explicit Engine(std::string model_path, Options options = {});
    ~Engine();

    Transcript transcribe(const float *mono_16khz, size_t samples,
                          const std::string &language = "auto",
                          const std::string &style = "clean");
    void prefetch() const;
    void unload();

private:
    struct State;
    std::unique_ptr<State> state;
};
}
