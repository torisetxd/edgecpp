# edgecpp

A small C++17 library and CLI for running speech and text models locally on Linux
and Android ARM64. Uses [ggml](https://github.com/ggml-org/ggml) for tensor
operations. No Python runtime or model server required.

## Models

- **[Cohere Transcribe 2 Nano](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf)** — speech to text. Download one GGUF: [Q4_K_M](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q4_K_M.gguf) (319 MiB) or [Q8_0](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf) (503 MiB).
- **U4 Mini** — text generation for tasks like titles, commit messages and transcript cleanup. The weights are private for now and may be released later.

## Build on Linux

```sh
git clone https://github.com/torisetxd/edgecpp.git
cd edgecpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
```

CPU is the default. For NVIDIA GPUs, add `-DEDGE_CUDA=ON` to the configure command.
To install just the CLI, run `cmake --install build --prefix "$HOME/.local" --component cli`
and make sure `~/.local/bin` is on `PATH`.

## Transcribe audio

Use a mono 16 kHz WAV file. Replace the model filename if you downloaded Q8_0.

```sh
build/edgecpp -m cohere-transcribe-2.0-nano-Q4_K_M.gguf -f speech.wav
```

For other audio formats, convert with FFmpeg first:

```sh
ffmpeg -i recording.m4a -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
```

## Embed in C++

Use `add_subdirectory(edgecpp)` in CMake and link the `edgecpp` target.
Pass normalized mono 16 kHz float samples to `transcribe`:

```cpp
#include <edgecpp.hpp>

std::string transcribe(const float* pcm, size_t samples) {
    edge::Engine engine("cohere-transcribe-2.0-nano-Q4_K_M.gguf");
    return engine.transcribe(pcm, samples).text;
}
```

Models load on demand and unload after each request by default. For repeated
requests, reuse the engine and set `edge::Options::keep_alive` or `persistent`.

[Native API](include/edgecpp.hpp) · [Benchmarks](BENCHMARKS.md) · `build/edgecpp --help`
