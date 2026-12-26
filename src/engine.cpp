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

Transcript run(detail::Runtime &rt, const float *pcm, size_t samples,
               const std::string &language, const std::string &style) {
    Transcript result;
    result.backend = ggml_backend_name(rt.backend);
    if (rt.decoder != rt.backend) result.backend += "+CPU";
    int eos;
    auto prefix = detail::prompt(rt, language, style, eos);
    while (samples) {
        auto n = chunk_size(pcm, samples);
        detail::features(rt, pcm, n, rt.mel);
        auto piece = detail::text(rt, detail::decode(rt, rt.mel.data(), n / 160, prefix, eos));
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

    auto &s = *state;
    std::lock_guard lock(s.mutex);
    const auto &opt = s.options;
    bool gpu = s.runtime ? s.runtime->gpu : opt.use_gpu;
    std::string reason = s.backend_note;
    for (;;) {
        try {
            if (!s.runtime)
                s.runtime = std::make_unique<detail::Runtime>(s.path, opt.threads, gpu, opt.gpu_headroom);
            Transcript result = run(*s.runtime, pcm, samples, language, style);
            result.fallback_reason = std::move(reason);
            if (!opt.persistent) {
                if (!opt.keep_alive.count()) s.runtime.reset();
                else {
                    s.deadline = State::Clock::now() + opt.keep_alive;
                    s.changed.notify_one();
                }
            }
            return result;
        } catch (const std::exception &e) {
            s.runtime.reset();
            if (!gpu) throw;
            reason = e.what();
            gpu = false;
        }
    }
}
}
