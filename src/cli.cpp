#include "edgecpp.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
uint32_t u32(const char *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

uint16_t u16(const char *p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

std::vector<float> wav(std::istream &in) {
    in.exceptions(std::ios::badbit | std::ios::failbit);
    char header[16];
    in.read(header, 12);
    if (std::memcmp(header, "RIFF", 4) || std::memcmp(header + 8, "WAVE", 4))
        throw std::runtime_error("Expected RIFF WAV input");
    int width = 0;
    for (;;) {
        in.read(header, 8);
        size_t bytes = u32(header + 4);
        if (!std::memcmp(header, "data", 4)) {
            if (!width || bytes % width || bytes / width > 16000u * 3600u * 4)
                throw std::runtime_error("Invalid WAV data or duration over 4 hours");
            std::vector<float> pcm(bytes / width);
            if (width == 4) in.read(reinterpret_cast<char *>(pcm.data()), bytes);
            else {
                int16_t block[4096];
                for (size_t i = 0; i < pcm.size(); i += 4096) {
                    auto n = std::min<size_t>(4096, pcm.size() - i);
                    in.read(reinterpret_cast<char *>(block), n * 2);
                    for (size_t j = 0; j < n; ++j) pcm[i+j] = block[j] / 32768.f;
                }
            }
            return pcm;
        }
        if (!std::memcmp(header, "fmt ", 4)) {
            if (bytes < 16) throw std::runtime_error("Bad WAV format");
            in.read(header, 16);
            bytes -= 16;
            int format = u16(header), bits = u16(header + 14);
            if (u16(header + 2) != 1 || u32(header + 4) != 16000 ||
                !((format == 1 && bits == 16) || (format == 3 && bits == 32)))
                throw std::runtime_error("Expected mono 16 kHz PCM16 or float32 WAV");
            width = bits / 8;
        }
        in.ignore(bytes + (bytes & 1));
    }
}

void memory() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
        if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmHWM:", 0) == 0)
            std::cerr << " " << line;
    std::cerr << '\n';
}
}

int main(int argc, char **argv) try {
    edge::Options options;
    std::string path, language = "auto", style = "clean";
    std::vector<std::string> files;
    int repeat = 1;
    bool stats = false, prefetch = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
            return argv[i];
        };
        if (arg == "-m") path = value();
        else if (arg == "-f") files.push_back(value());
        else if (arg == "-l") language = value();
        else if (arg == "--transcript-mode") style = value();
        else if (arg == "--threads") options.threads = std::stoi(value());
        else if (arg == "-ng") options.use_gpu = false;
        else if (arg == "--persistent") options.persistent = true;
        else if (arg == "--keep-ms") options.keep_alive = std::chrono::milliseconds(std::stoll(value()));
        else if (arg == "--headroom-mib") options.gpu_headroom = std::stoull(value()) << 20;
        else if (arg == "--repeat") repeat = std::stoi(value());
        else if (arg == "--stats") stats = true;
        else if (arg == "--prefetch") prefetch = true;
        else if (arg == "-h" || arg == "--help") {
            std::cout << "edgecpp -m MODEL --prefetch\n"
                         "edgecpp -m MODEL [-f WAV|-]... [-l auto|CODE] [--transcript-mode clean|verbatim]\n"
                         "        [-ng] [--threads N] [--headroom-mib N] [--repeat N] [--stats]\n"
                         "        [--persistent | --keep-ms N]\n";
            return 0;
        } else throw std::invalid_argument("Unknown option: " + arg);
    }
    if (path.empty() || repeat < 1) throw std::invalid_argument("Expected -m MODEL and positive repeat count");
    if (prefetch) {
        edge::Engine(path).prefetch();
        return 0;
    }
    edge::Engine engine(path, options);
    if (files.empty()) files.push_back("-");
    for (const auto &file : files) {
        std::ifstream input;
        if (file != "-") {
            input.open(file, std::ios::binary);
            if (!input) throw std::runtime_error("Cannot open WAV: " + file);
        }
        auto pcm = wav(file == "-" ? std::cin : input);
        std::string first;
        for (int i = 0; i < repeat; ++i) {
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            auto result = engine.transcribe(pcm.data(), pcm.size(), language, style);
            double sec = std::chrono::duration<double>(Clock::now() - start).count();
            if (!result.fallback_reason.empty()) std::cerr << "CPU fallback: " << result.fallback_reason << '\n';
            if (!i) {
                first = result.text;
                std::cout << first << std::endl;
            } else if (result.text != first) std::cerr << "Transcript changed on run " << i+1 << '\n';
            if (stats) {
                double rtf = sec * 16000 / pcm.size();
                std::cerr << "run=" << i+1 << " backend=" << result.backend << " ms=" << sec*1000
                          << " rtf=" << rtf << " speed=" << 1/rtf;
                memory();
            }
        }
    }
    if (stats) {
        if (options.keep_alive.count() && !options.persistent)
            std::this_thread::sleep_for(options.keep_alive + std::chrono::milliseconds(50));
        else engine.unload();
        std::cerr << "idle";
        memory();
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "edgecpp: " << e.what() << '\n';
    return 1;
}
