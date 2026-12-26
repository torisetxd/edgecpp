# edgecpp

A C++17 inference library and WAV runner for **Cohere Transcribe 2 Nano**. The frontend,
FastConformer graph, cached greedy decoder, GGUF loader and lifecycle are local. The only
inference dependency is [ggml](https://github.com/ggml-org/ggml) for tensor kernels,
backend allocation and activation lifetime planning. No transcribe.cpp or Python runtime.

[Benchmark results and measurement details](BENCHMARKS.md)

## Linux

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
for q in Q4_K_M Q8_0; do
  curl -fL "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-$q.gguf" -o "build/$q.gguf"
done
build/edgecpp -m build/Q4_K_M.gguf -f speech.wav --stats
```

Only one model is needed. Use **trusted**, unmodified [handy-computer GGUFs](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf);
other converters (including CrispASR) use incompatible names and metadata. Verified SHA-256:

| File | SHA-256 |
| --- | --- |
| Q4_K_M.gguf | `96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81` |
| Q8_0.gguf | `2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89` |

The runner reads mono 16 kHz PCM16 or IEEE float32 RIFF WAV from `-f PATH` or stdin
(`-f -`). Output is UTF-8 text on stdout, diagnostics on stderr. Use `-l auto` or one
of `ar de el en es fr it ja ko nl pl pt vi zh`, and `--transcript-mode clean` (default)
or `verbatim`. Clips over 35 seconds split at a quiet boundary in the last five seconds
of each window. No timestamps, streaming, translation or diarization. The decoder
has a 512-token limit per window, including the prompt.

Builds fetch a hash-pinned ggml archive. For offline builds pass
`-DFETCHCONTENT_SOURCE_DIR_GGML=/absolute/path/to/ggml` or supply a compatible existing
`ggml` CMake target. Native Linux builds optimize for the build CPU; use
`-DGGML_NATIVE=OFF` and select the GGML ISA flags for a different deployment CPU.

### Linux file cache

Unloading unmaps the file and releases backend allocations. Clean file pages normally
stay in the kernel page cache, shared across processes and reclaimable under memory
pressure. No extra model copy or `mlock` is needed. The GPU uploader’s `MADV_DONTNEED`
releases mapping residency, not the underlying file cache.

To hint that a model will be used soon, call `Engine::prefetch()` or run
`build/edgecpp -m build/Q4_K_M.gguf --prefetch`. This submits `MADV_WILLNEED` for
the file and unmaps it, without initializing a backend or waiting for inference.
It is a hint, not a guarantee of residency. Check with `fincore build/*.gguf`.
Prefetch does not avoid CUDA initialization or the host-to-device transfer.

### RTX 4080 Super

```sh
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEDGE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda -j 5
build/cuda/edgecpp -m build/Q4_K_M.gguf -f speech.wav --stats --repeat 8 --persistent
```

Use a host compiler supported by nvcc (here `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`).
An accelerated binary needs the matching runtime libraries to start. `-ng` forces CPU.
`--headroom-mib` reserves a safety margin beyond model size (default 512 MiB);
it does not allocate that memory. CUDA is preferred over Vulkan when both are built.
The engine retries the original immutable input on CPU when a backend is unavailable,
lacks headroom, rejects an operation or reports an allocation/compute failure. A driver
or kernel that aborts the process cannot be caught inside the library.

### Android ARM64

```sh
cmake -S . -B build/android -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28
cmake --build build/android -j 4
```

The ARM64 default targets `armv8.2-a+dotprod+fp16` for modern devices such as the S25;
override `GGML_CPU_ARM_ARCH` for older cores. The model must be a regular file, not a
compressed APK asset. On Snapdragon 8 Elite (SM8750) the runtime defaults to six CPU
threads and skips Vulkan even in accelerated builds: the tested Adreno 830 driver
returned incorrect results. Use the smaller CPU-only binary for one-shot S25 requests or OpenCL for warm sessions.
Other Android devices default to at most four CPU threads. `--threads` overrides the
worker count.

For optional GPU acceleration on other devices add `-DEDGE_VULKAN=ON`, use a host
`glslc`, install SPIRV-Headers and provide Vulkan-Headers with **Vulkan-Hpp**. For
cross-compilation point `Vulkan_GLSLC_EXECUTABLE` at the host tool, `SPIRV-Headers_DIR`
at the installed CMake package and `Vulkan_INCLUDE_DIR` at an isolated header root
containing `vulkan/` and `vk_video/` (not the whole host `/usr/include`). Link against
the NDK Vulkan library. For a Linux Vulkan build use `build/vulkan` and the same option.

### Adreno OpenCL (optional, experimental)

On the Galaxy S25 the hybrid backend runs the encoder on OpenCL and the autoregressive
decoder on CPU. Only the projected frames cross the boundary. The decoder uses mapped
weights because the pinned OpenCL backend cannot look up rows in the quantized
embedding table. The first call compiles or loads kernels and uploads weights, so
**Android uses OpenCL only with `keep_alive` or `persistent`**. One-shot requests
still use CPU. `-ng` forces CPU in a warm session too.

Build in a separate directory from CUDA/Vulkan. Supply Khronos OpenCL headers (the
directory containing `CL/cl.h`) and a matching ARM64 `libOpenCL.so` for linking.
On the tested phone the latter was available at `/vendor/lib64/libOpenCL.so`.
Do not bundle the phone's driver library in your application. Python is used by ggml
on the build host to embed the OpenCL kernels, not by the runtime.

```sh
uv venv build/cl-python
cmake -S . -B build/android-cl -G Ninja -DCMAKE_BUILD_TYPE=Release \\
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \\
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DEDGE_OPENCL=ON \\
  -DPython3_EXECUTABLE="$PWD/build/cl-python/bin/python" \\
  -DOpenCL_INCLUDE_DIR="$OPENCL_HEADERS" -DOpenCL_LIBRARY="$OPENCL_ARM64_LIBRARY"
cmake --build build/android-cl -j 4
```

The device must expose `libOpenCL.so` to load this binary. Apps targeting Android 12+
should declare `<uses-native-library android:name="libOpenCL.so" android:required="false" />`
under `application` and provide a CPU-only build if the library is absent. Set
`GGML_OPENCL_KERNEL_CACHE_DIR` to an app-private writable cache directory before the
first request to reuse compiled kernels. One resident engine at a time can use the
shared OpenCL device; another engine falls back to CPU. Unload releases model and
graph buffers but the process-wide OpenCL runtime and kernels remain initialized.
On the S25 this left **about 530 MiB total PSS** after eviction. For low idle memory
use CPU, or run the accelerated engine in a separate process that exits between sessions.

Pass multiple `-f` arguments to process files sequentially through one engine.
For instance on the device, `./edgecpp -m Q8_0.gguf --persistent --stats -f first.wav -f second.wav`
prints each transcript in order and reports `OpenCL+CPU` on stderr when accelerated.

## Embedding

Add this directory via CMake `add_subdirectory` and link the `edgecpp` target. `EDGE_CLI`
defaults off as a subproject. The complete API is in [edgecpp.hpp](include/edgecpp.hpp).
Construct `edge::Engine` with a file path and optional `edge::Options`, then call
`transcribe(pcm, sample_count, language, style)` on normalized mono float audio
(at least 320 samples). The caller retains the input until return. The result carries
`text`, the actual `backend` and any `fallback_reason`. Errors throw standard exceptions.

`Engine::load()` optionally initializes the model ahead of a request and returns its
backend name. It honors the idle timer; without a timer the explicitly loaded model
stays available until inference, `unload()` or destruction. Set `Options::cancel` to
a caller-owned `std::atomic<bool>` that outlives the engine for cooperative abort.
Set the flag to cancel, then clear it before the next request. Cancellation throws
a runtime error without retrying on another backend. CPU execution checks within
graphs; accelerators check between graphs. `Transcript` includes `mel_ms`,
`encode_ms`, `decode_ms` and `truncated` (sequence limit reached).

One engine serializes requests. Loading is lazy. By default weights, scratch and backend
objects are released before return. Set `keep_alive` to a positive millisecond interval
for automatic idle eviction, or `persistent = true` until `unload()` or destruction.
A warm engine keeps the backend selected at load time, including after CPU fallback.
Driver context memory may remain in an embedding process; edgecpp never resets a shared
CUDA device. The one-shot CLI releases the entire process on exit. Use `--repeat N`
with `--stats` for request timings, RSS and high-water marks; add `--persistent` for
warm runs or `--keep-ms N` for timed eviction.

CPU weights are read-only file mappings. GPU upload skips timestamp heads and frontend
tensors, discarding uploaded mapping pages in batches. The subsampler uses overlapping
tiles; attention sees the full window. Per-window KV buffers are independent of prior
requests, and the graph allocator reuses scratch across stages.

## llmui

Keep `edgecpp` alongside `llmui`. In **Transcribe**, select edgecpp and an installed
quantization. The Go backend discovers `build/cuda/edgecpp`, `build/edgecpp` or
`build/vulkan/edgecpp` and models named as above in `build/`. Override with
`EDGECPP_BINARY` and `EDGECPP_MODELS_DIR`. The UI converts audio to 16 kHz mono WAV;
the server limits requests to 32 MiB and runs one transcription at a time. This
one-shot mode prioritizes zero idle model residency over warm latency.
