#include "edgecpp.hpp"
#include "runtime.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

namespace edge {
namespace {
size_t chunk_size(const float *pcm, size_t remaining) {
    constexpr size_t rate = 16000, window = 1600;
    if (remaining <= 35 * rate) return remaining;
    double best = std::numeric_limits<double>::infinity();
    size_t cut = 30 * rate;
    for (size_t i = cut; i + window < 35 * rate; i += window) {
        double energy = 0;
        for (size_t j = i; j < i + window; ++j) energy += pcm[j] * pcm[j];
        if (energy < best) {
            best = energy;
            cut = i;
        }
    }
    return cut;
}

std::string backend_name(detail::Runtime &rt) {
    std::string name = ggml_backend_name(rt.backend);
    if (rt.decoder != rt.backend) name += "+CPU";
    return name;
}

Transcript run(detail::Runtime &rt, const float *pcm, size_t samples,
               const std::string &language, const std::string &style) {
    Transcript result;
    result.backend = backend_name(rt);
    int eos;
    auto prefix = detail::prompt(rt, language, style, eos);
    while (samples) {
        auto n = chunk_size(pcm, samples);
        rt.check_cancel();
        using Clock = std::chrono::steady_clock;
        using Ms = std::chrono::duration<double, std::milli>;
        auto start = Clock::now();
        detail::features(rt, pcm, n, rt.mel);
        auto ready = Clock::now();
        result.mel_ms += Ms(ready - start).count();
        double before = result.encode_ms;
        auto piece = detail::text(rt, detail::decode(rt, rt.mel.data(), n / 160, prefix, eos, result));
        result.decode_ms += Ms(Clock::now() - ready).count() - (result.encode_ms - before);
        if (!result.text.empty() && !piece.empty() && language != "ja" && language != "zh")
            result.text += ' ';
        result.text += piece;
        pcm += n;
        samples -= n;
    }
    return result;
}
}

struct Engine::State {
    using Clock = std::chrono::steady_clock;
    std::string path;
    Options options;
    std::string backend_note;
    std::unique_ptr<detail::Runtime> runtime;
    std::mutex mutex;
    std::condition_variable changed;
    Clock::time_point deadline;
    bool stop = false;
    std::thread timer;

    State(std::string model, Options config) : path(std::move(model)), options(config) {
        if (options.threads < 0 || options.threads > GGML_MAX_N_THREADS ||
            options.keep_alive.count() < 0 || options.keep_alive > std::chrono::hours(24 * 365))
            throw std::invalid_argument("Invalid thread count or residency interval");
#ifdef __ANDROID__
        char soc[PROP_VALUE_MAX]{};
        __system_property_get("ro.soc.model", soc);
        const bool elite = std::string_view(soc) == "SM8750";
        const unsigned cap = elite ? 6 : 4;
#ifdef EDGE_OPENCL
        if (!options.persistent && !options.keep_alive.count()) options.use_gpu = false;
#elif defined(EDGE_VULKAN)
        if (elite && options.use_gpu) {
            options.use_gpu = false;
            backend_note = "Adreno 830 Vulkan produced incorrect Nano results";
        }
#endif
#else
        constexpr unsigned cap = 8;
#endif
        if (!options.threads)
            options.threads = std::clamp(std::thread::hardware_concurrency(), 1u, cap);
#if !defined(EDGE_CUDA) && !defined(EDGE_VULKAN) && !defined(EDGE_OPENCL)
        options.use_gpu = false;
#endif
        if (!options.persistent && options.keep_alive.count()) {
            timer = std::thread([this] {
                std::unique_lock lock(mutex);
                while (!stop) {
                    if (!runtime) changed.wait(lock);
                    else if (Clock::now() >= deadline) runtime.reset();
                    else changed.wait_until(lock, deadline);
                }
            });
        }
    }

    void finish(bool loading) {
        if (options.persistent) return;
        if (options.keep_alive.count()) {
            deadline = Clock::now() + options.keep_alive;
            changed.notify_one();
        } else if (!loading) runtime.reset();
    }

    template<class Action>
    auto execute(bool loading, Action action) {
        std::lock_guard lock(mutex);
        bool gpu = runtime ? runtime->gpu : options.use_gpu;
        std::string reason = backend_note;
        for (;;) {
            try {
                if (!runtime)
                    runtime = std::make_unique<detail::Runtime>(path, options.threads, gpu,
                                                               options.gpu_headroom, options.cancel);
                runtime->check_cancel();
                auto result = action(*runtime);
                result.fallback_reason = std::move(reason);
                finish(loading);
                return result;
            } catch (const detail::Cancelled &) {
                finish(false);
                throw;
            } catch (const std::invalid_argument &) {
                finish(false);
                throw;
            } catch (const std::exception &e) {
                runtime.reset();
                if (!gpu) throw;
                reason = e.what();
                gpu = false;
            }
        }
    }

    ~State() {
        if (timer.joinable()) {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            changed.notify_one();
            timer.join();
        }
    }
};

Engine::Engine(std::string path, Options options)
    : state(std::make_unique<State>(std::move(path), options)) {}
Engine::~Engine() = default;

std::string Engine::load() {
    return state->execute(true, [](detail::Runtime &rt) {
        Transcript result;
        result.backend = backend_name(rt);
        return result;
    }).backend;
}

Generation Engine::generate(const std::string &prompt, int max_tokens) {
    if (max_tokens < 1 || max_tokens > 8192 || prompt.size() > 1024 * 1024)
        throw std::invalid_argument("Invalid generation budget or prompt too large");
    return state->execute(false, [&](detail::Runtime &rt) {
        if (!rt.lfm2) throw std::invalid_argument("Use transcribe() for Cohere models");
        return detail::generate(rt, prompt, max_tokens);
    });
}

void Engine::prefetch() const {
    detail::prefetch_file(state->path);
}

void Engine::unload() {
    std::lock_guard lock(state->mutex);
    state->runtime.reset();
    state->changed.notify_one();
}

Transcript Engine::transcribe(const float *pcm, size_t samples, const std::string &language,
                              const std::string &style) {
    if (!pcm || samples < 320) throw std::invalid_argument("Need at least 20 ms of 16 kHz audio");
    if (!std::all_of(pcm, pcm + samples, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Audio contains non-finite samples");

    return state->execute(false, [&](detail::Runtime &rt) {
        if (rt.lfm2) throw std::invalid_argument("Use generate() for LFM2 models");
        return run(rt, pcm, samples, language, style);
    });
}
}
