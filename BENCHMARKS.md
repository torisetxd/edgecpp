# Nano measurements

AMD Ryzen 7 7800X3D (8 inference threads), RTX 4080 Super (16 GB), Linux x86-64.
Release builds; ggml native CPU, CUDA SM 89. Comparison against
[transcribe.cpp `fcdf11ce`](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866).
The reference CUDA CLI used its own model code and registry with the same compiled
ggml CUDA kernel archive as edgecpp. `jfk.wav` is 11 s and `dots.wav` is 35.332 s
(both from the reference repository). Auto language, clean text, no timestamps.

## Latency and memory

- **Cold**: median elapsed wall time of three fresh CLI processes, including reading
  WAV, backend initialization, model load, inference and process exit. Linux file cache
  not flushed; these are not cold-disk measurements.
- **Reload**: median of requests 2–8 in the same process, unloading the model and
  backend on every request. Includes load and release but not process teardown.
- **Warm**: persistent model; median of requests 2–8 for edgecpp. The reference
  `--repeat 8` reports only its last mel + encode + decode time. Small differences
  should not be read as a ranking. RTF = inference seconds / audio seconds.
- RSS and VRAM are independent sampled maxima in the persistent run, in MiB, from
  `/proc/PID/status` and NVML per-process compute memory at approximately 5 ms
  intervals. Includes driver and library memory; short peaks may be missed.
  Speed ratios use rounded times. The numbers are local observations, not guarantees.

| Clip | Backend | Quant | Runner | Cold ms | Reload ms | Warm ms | Warm RTF | Peak RSS | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| jfk | CPU | Q4_K_M | edgecpp | 237.2 (46.4×) | 230.4 (47.7×) | 189.2 (58.1×) | 0.0172 | 320 | 0 |
| jfk | CPU | Q4_K_M | transcribe.cpp | 274.4 (40.1×) | — | 218.2 (50.4×) | 0.0198 | 374 | 0 |
| jfk | CPU | Q8_0 | edgecpp | 410.8 (26.8×) | 393.6 (27.9×) | 347.6 (31.6×) | 0.0316 | 501 | 0 |
| jfk | CPU | Q8_0 | transcribe.cpp | 385.3 (28.5×) | — | 331.0 (33.2×) | 0.0301 | 554 | 0 |
| jfk | CUDA | Q4_K_M | edgecpp | 505.8 (21.7×) | 98.5 (111.7×) | 30.1 (365.4×) | 0.0027 | 656 | 604 |
| jfk | CUDA | Q4_K_M | transcribe.cpp | 513.7 (21.4×) | — | 28.3 (388.7×) | 0.0026 | 659 | 700 |
| jfk | CUDA | Q8_0 | edgecpp | 488.0 (22.5×) | 129.2 (85.1×) | 30.7 (358.3×) | 0.0028 | 615 | 788 |
| jfk | CUDA | Q8_0 | transcribe.cpp | 548.8 (20.0×) | — | 28.0 (392.9×) | 0.0025 | 677 | 884 |
| dots | CUDA | Q4_K_M | edgecpp | 566.7 (62.3×) | 181.8 (194.3×) | 112.0 (315.5×) | 0.0032 | 641 | 620 |
| dots | CUDA | Q4_K_M | transcribe.cpp | 593.0 (59.6×) | — | 102.8 (343.7×) | 0.0029 | 728 | 852 |
| dots | CUDA | Q8_0 | edgecpp | 590.1 (59.9×) | 217.7 (162.3×) | 117.1 (301.7×) | 0.0033 | 619 | 804 |
| dots | CUDA | Q8_0 | transcribe.cpp | 638.2 (55.4×) | — | 104.4 (338.4×) | 0.0030 | 688 | 1036 |

On JFK, the first edgecpp CUDA call **before process teardown** took 365.6 ms
(Q4) and 355.9 ms (Q8). On dots it took 425.2 and 449.5 ms. An initialized process
can exceed 50× even with weight reload on both clips. Starting a new process for each
clip, as llmui does, cleared 50× only on the longer sample. CPU Q4 had less cold
latency on JFK than starting CUDA. No custom GPU kernels were needed.

## Residency and retries

50 consecutive JFK requests per mode, Q4_K_M. No transcript changes. For requests
11–50 the post-request RSS was:

| Mode | CPU | CUDA |
|---|---:|---:|
| Unload each time | 9.9–53.7 MiB | 613.9 MiB |
| Persistent | 320.9 MiB | 611.5 MiB |

The CPU allocator retained different amounts of heap between reloads. No sustained
increase was observed. After explicit unload in the persistent run, RSS was 19.2 MiB
CPU / 608.4 MiB CUDA. In separate timed eviction runs, NVML showed 590 → 276 MiB
(Q4) and 774 → 276 MiB (Q8) after the 300 ms timer. The remaining driver context
and library state cost real memory in a long-lived application. They disappear at
process exit. Resetting the device inside an embedded library could invalidate other
CUDA clients, so edgecpp does not do that. Mapped model pages can remain in the
reclaimable Linux file cache after exit.

In reference `--repeat 50` runs, CPU RSS sampled at 40%, 60%, 80% and 95% of the
run was 373, 373, 343 and 373 MiB. CUDA RSS was 649 MiB at all four points with
628–700 MiB VRAM. Both CLIs leave no process allocations after exit.

Forcing a 32 GiB headroom threshold and hiding CUDA devices both produced the original
JFK transcript from stdin on CPU. Forcing `ggml_gallocr_alloc_graph` to return false
under GDB after GPU weights and KV allocation hit both CUDA buffer frees and backend
destruction before the CPU retry returned the same transcript and exited normally.

## Accuracy

73 labeled clips from [LibriSpeech dummy clean validation](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy),
1,150 normalized reference words. CPU, four threads, English hint, clean, no timestamps.
Lowercased, replaced curly apostrophes, expanded `Mr.`/`Mrs.` to `mister`/`missus`,
removed punctuation except apostrophes and split on whitespace. WER uses the sum of
word-level edit distances divided by the total reference word count.

| Quant | edgecpp WER | transcribe.cpp WER | Identical raw transcripts |
|---|---:|---:|---:|
| Q4_K_M | 37 / 1150 (3.22%) | 38 / 1150 (3.30%) | 71 / 73 |
| Q8_0 | 39 / 1150 (3.39%) | 38 / 1150 (3.30%) | 72 / 73 |

Small English sanity sample, not the full LibriSpeech evaluation or a multilingual
quality claim. No full-precision baseline was measured. On the timed clips, edgecpp
text matched the corresponding reference for both quantizations and all timed backends.

## Other targets

- Linux Vulkan on the 4080 Super returned the correct Q4 JFK text. The initial
  shader/pipeline startup was expensive: 20.49 s first call versus 54.2 ms warm.

## Galaxy S25 (base SM-S931B)

Android 16, Snapdragon 8 Elite SM8750, Adreno 830. NDK r27c, API 28 ARM64 release
builds, `armv8.2-a+dotprod+fp16`. CPU-only and Vulkan-enabled stripped runners were
about 1.4 and 37.3 MiB. Commands ran on the phone via ADB, not on the host.

Six CPU threads, 11 s JFK, auto language, clean text, no timestamps. Cold here is a
single fresh process measured on-device with `/system/bin/time -v`, with cached model
files. Warm and reload are medians of requests 2–5; the reference reports only its
last warm request. Peak RSS is from the five-request persistent process. Idle RSS
is measured after explicit unload, before CLI exit. RSS includes mapped file pages.

| Quant | Runner | Cold ms | Reload ms | Warm ms | Warm RTF | Peak RSS MiB | Idle MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | edgecpp | 748 (14.7×) | 712 (15.5×) | 652 (16.9×) | 0.0593 | 314 | 4.9 |
| Q4_K_M | transcribe.cpp | 956 (11.5×) | — | 684 (16.1×) | 0.0622 | 366 | — |
| Q8_0 | edgecpp | 694 (15.8×) | 624 (17.6×) | 555 (19.8×) | 0.0504 | 499 | 4.9 |
| Q8_0 | transcribe.cpp | 701 (15.7×) | — | 509 (21.6×) | 0.0463 | 550 | — |

The thread sweep covered 2, 4, 6 and 8 workers. In a separate 6/4/6 confirmation,
warm medians were 631/849/651 ms for Q4 and 556/724/548 ms for Q8. Six workers
became the default on SM8750. The phone was USB-connected, with normal Android
scheduling and no frequency locks. These short runs do not establish sustained
performance under prolonged thermal throttling.

The CPU runs returned the desktop JFK transcript on both quantizations. On every
sixth clip of the 73-clip labeled sample (indices 0, 6, …, 72), the final Android CPU
build matched desktop edgecpp text exactly for both quants (26/26, English hint).
This checks parity rather than ground-truth accuracy.

The original
Vulkan path failed to compile `mul_mat_vec_q4_k_f32_f32` and correctly retried on
CPU. More importantly, Q8 returned repeated punctuation without reporting an error.
Forcing a different quantized matvec or moving just the decoder to CPU did not
restore correctness. SM8750 therefore skips Vulkan; both quantizations were checked
again on the final Vulkan-enabled binary and returned correct CPU transcripts.

### S25 OpenCL encoder + CPU decoder

The Adreno 830 OpenCL 3.0 driver worked with the pinned ggml kernels. The fully
offloaded graph failed at `GET_ROWS` on the quantized token embedding, so only the
encoder runs on the GPU. Unlike the failed Vulkan experiment, the hybrid produced
the correct JFK text. `--stats` identifies the device as `OpenCL+CPU`.

| Quant | First call (cached kernels) | Warm JFK | Warm RTF | CPU warm | Speedup |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 3,674 ms | 311 ms (35.3×) | 0.0283 | 652 ms | 2.10× |
| Q8_0 | 3,152 ms | 304 ms (36.2×) | 0.0276 | 555 ms | 1.83× |

JFK times are `transcribe` wall times; warm is the median of requests 2–6 in one
process, with a 650 ms idle timer. CPU baselines above were measured separately,
not in lockstep. The first call includes upload but **not** an empty kernel cache.
The first ever full-offload attempt took about 25 seconds including kernel compilation
and CPU fallback. The generated kernel cache was 8.5 MiB. In preliminary
12-request hybrid runs with unloading between calls, median reload costs were
2,191 ms Q4 and 2,066 ms Q8. This is slower than CPU for short requests, so the
Android OpenCL build uses CPU unless warm or persistent residency is requested.
The earlier hybrid also matched desktop reference text on the 35.33 s dots clip.

On the same 73 labeled LibriSpeech clips as above, one persistent process per quant,
English hint and clean style, both quants had 39 errors / 1,150 words (3.39% WER).
Each matched its desktop CPU transcript exactly on 71/73 clips. Aggregate audio
duration divided by total inference time for clips 2–73 was 25.2× Q4 and 26.2× Q8.
These are short tests, not sustained thermal or battery benchmarks.

**Memory is the main tradeoff.** The CLI's `/proc` RSS excludes much of the
graphics allocation. The figures below use `adb shell dumpsys meminfo -s PID`,
in MiB, while the same process was waiting for another WAV on stdin. The second
sample was taken 1.4 seconds later, after an 800 ms idle timeout, not after exit.
Graphics is included in total proportional set size (PSS), not additive.

| Quant | Loaded graphics | Loaded PSS | Idle graphics | Idle PSS |
|---|---:|---:|---:|---:|
| Q4_K_M | 679 | 840 | 440 | 534 |
| Q8_0 | 834 | 1,020 | 442 | 531 |

Both processes correctly transcribed the second WAV after reloading. The model
and graph allocations were released but the OpenCL device, kernel and driver state
remained substantial. Use CPU for low idle memory, or isolate warm GPU inference
in a worker process and exit it when finished. One-shot CPU routing and CPU fallback
with an intentionally impossible 32 GiB GPU headroom were verified.

## Reproduce the timing runs

Use the [build instructions](README.md) and pass a WAV from the reference samples:

```sh
build/edgecpp -m build/Q4_K_M.gguf -f jfk.wav --threads 8 --stats --repeat 8 --persistent
build/cuda/edgecpp -m build/Q4_K_M.gguf -f jfk.wav --threads 8 --stats --repeat 8
transcribe-cli -m build/Q4_K_M.gguf jfk.wav --threads 8 --backend cpu --style clean --timestamps none --repeat 8
```

Remove `--repeat` and `--persistent` and time the entire process for the cold result.
Substitute `Q8_0`, `dots.wav` and the CUDA-enabled reference with `--backend cuda` as needed.

## U4 Mini — LFM2.5 230M

Linux, same hardware as above. Warm filesystem cache, Q4_K_M, 32 input and
13 generated tokens. Elapsed time is measured inside the process, including
lazy initialization on run 1; it excludes process launch and teardown.

```sh
model=/path/to/titler-Q4_K_M.gguf
for bin in build/edgecpp build/cuda/edgecpp; do
  "$bin" -m "$model" --task title -p 'How can I split a large CSV into smaller files in Python?' --persistent --repeat 20 --stats
done
```

| Backend | Run 1 | Median runs 2–20 | Host RSS run 1 → 20 | Host RSS after unload |
| --- | ---: | ---: | ---: | ---: |
| CPU | 106 ms | 58 ms | 170.8 → 171.5 MiB | 19.9 MiB |
| CUDA | 377 ms | 19 ms | 575.6 → 575.6 MiB | 573.7 MiB |

All repeats returned `{"sensitive": false, "title": "Python CSV splitting"}`.
RSS includes retained allocator/driver memory, not GPU VRAM. Prefer CPU for
one-off short prompts. No U4 Mini phone timings have been measured.

Compared five raw prompts (two titles including multilingual input, STT cleanup,
tool summary and a 502-token run summary) on each of Q4_K_M, Q6_K, Q8_0 and
BF16. Input token counts and generated text matched CPU llama.cpp on 20/20.
Reference: `llama-completion -ngl 0 --device none --no-op-offload --no-kv-offload
--no-repack -fa on -t 8 -tb 4 -c 4096 -no-cnv --no-display-prompt --no-escape
--no-warmup --temp 0 -n 40`, using the GGUF's 1.05 repeat penalty. CUDA also
matched the CPU Docker title on all four exports. This is a parity check on a
small sample, not a measure of task quality.
