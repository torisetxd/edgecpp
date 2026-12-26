#include "runtime.hpp"
#include "bpe.hpp"
#include <ggml-cpp.h>
#include <ggml-cpu.h>
#ifdef EDGE_CUDA
#include <ggml-cuda.h>
#endif
#ifdef EDGE_VULKAN
#include <ggml-vulkan.h>
#endif
#ifdef EDGE_OPENCL
#include <ggml-opencl.h>
#include <fstream>
#include <mutex>
#endif
#include <algorithm>
#include <string_view>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace edge::detail {
namespace {
struct Mapping {
    char *data;
    size_t size;

    explicit Mapping(const std::string &path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open model: " + path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 24) {
            close(fd);
            throw std::runtime_error("Expected a GGUF model file");
        }
        size = st.st_size;
        data = static_cast<char *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("Cannot map model");
    }
    ~Mapping() { munmap(data, size); }
};

std::shared_ptr<ggml_backend> accelerator(size_t bytes, size_t reserve) {
    auto fits = [=](size_t available) {
        return available >= bytes && available - bytes >= reserve;
    };
#ifdef EDGE_CUDA
    if (ggml_backend_cuda_get_device_count() > 0) {
        size_t available, total;
        ggml_backend_cuda_get_device_memory(0, &available, &total);
        if (fits(available)) {
            if (auto b = ggml_backend_cuda_init(0)) return ggml_backend_ptr(b);
        }
    }
#endif
#ifdef EDGE_OPENCL
    auto reg = ggml_backend_opencl_reg();
    if (reg && ggml_backend_reg_dev_count(reg)) {
        auto dev = ggml_backend_reg_dev_get(reg, 0);
        size_t available = 0, total = 0;
        ggml_backend_dev_memory(dev, &available, &total);
#ifdef __ANDROID__
        std::ifstream mem("/proc/meminfo");
        std::string key, unit;
        size_t kib;
        while (mem >> key >> kib >> unit) {
            if (key == "MemAvailable:") {
                available = std::min(available, kib * 1024);
                break;
            }
        }
#endif
        if (fits(available)) {
            // ggml OpenCL shares a process-wide command queue and mutable kernel state.
            static std::mutex mutex;
            std::lock_guard lock(mutex);
            static std::shared_ptr<ggml_backend> device(ggml_backend_opencl_init(), ggml_backend_free);
            if (device.use_count() > 1) throw std::runtime_error("OpenCL device is busy");
            return device;
        }
    }
#endif
#ifdef EDGE_VULKAN
    if (ggml_backend_vk_get_device_count() > 0) {
        size_t available, total;
        ggml_backend_vk_get_device_memory(0, &available, &total);
        if (fits(available)) return ggml_backend_ptr(ggml_backend_vk_init(0));
    }
#endif
    (void)fits;
    return nullptr;
}
}

void prefetch_file(const std::string &path) {
    Mapping file(path);
    if (std::string_view(file.data, 4) != "GGUF") throw std::runtime_error("Expected a GGUF model file");
    // Linux limits readahead per hint; request bounded ranges without pinning pages.
    constexpr size_t step = 128u << 10;
    for (size_t offset = 0; offset < file.size; offset += step) {
        if (madvise(file.data + offset, std::min(step, file.size - offset), MADV_WILLNEED))
            throw std::runtime_error("Model readahead request failed");
    }
}

struct Runtime::Storage {
    explicit Storage(const std::string &path) : file(path) {}
    Mapping file;
    gguf_context_ptr metadata;
    ggml_context_ptr weights;
    std::shared_ptr<ggml_backend> device;
    ggml_backend_ptr cpu;
    ggml_backend_buffer_ptr host, uploaded;
    ggml_context_ptr arena;
    ggml_gallocr_ptr scratch, cpu_scratch;
    std::unordered_map<std::string, ggml_tensor *> index;
};

Runtime::~Runtime() = default;

Runtime::Runtime(const std::string &path, int threads, bool accelerate, size_t reserve,
                 const std::atomic<bool> *stop)
    : storage(std::make_unique<Storage>(path)), gpu(accelerate), cancel(stop) {
    check_cancel();
    auto &s = *storage;
    auto &file = s.file;
    ggml_context *ctx = nullptr;
    s.metadata.reset(gguf_init_from_buffer(file.data, file.size, {true, &ctx}));
    s.weights.reset(ctx);
    meta = s.metadata.get();
    if (!meta || !ctx) throw std::runtime_error("Malformed GGUF");
    auto arch = gguf_find_key(meta, "general.architecture");
    auto matches = [&](const char *key, uint32_t expected) {
        auto id = gguf_find_key(meta, key);
        return id >= 0 && gguf_get_kv_type(meta, id) == GGUF_TYPE_UINT32 && gguf_get_val_u32(meta, id) == expected;
    };
    if (arch < 0 || gguf_get_kv_type(meta, arch) != GGUF_TYPE_STRING)
        throw std::runtime_error("Missing GGUF architecture");
    std::string_view kind = gguf_get_val_str(meta, arch);
    if (kind == "lfm2") {
        lfm2 = true;
        auto kv = gguf_find_key(meta, "lfm2.attention.head_count_kv");
        if (kv < 0 || gguf_get_kv_type(meta, kv) != GGUF_TYPE_ARRAY ||
            (gguf_get_arr_type(meta, kv) != GGUF_TYPE_UINT32 && gguf_get_arr_type(meta, kv) != GGUF_TYPE_INT32) ||
            gguf_get_arr_n(meta, kv) != 14)
            throw std::runtime_error("Invalid LFM2 block layout");
        const auto *heads = static_cast<const uint32_t *>(gguf_get_arr_data(meta, kv));
        for (int i = 0; i < 14; ++i)
            if (heads[i] != (i == 0 || i % 2 ? 0u : 8u)) throw std::runtime_error("Unsupported LFM2 block layout");
        if (!matches("lfm2.block_count", 14) || !matches("lfm2.embedding_length", 1024) ||
            !matches("lfm2.feed_forward_length", 2560) || !matches("lfm2.attention.head_count", 16) ||
            !matches("lfm2.shortconv.l_cache", 3) || !matches("lfm2.vocab_size", 65536) ||
            !matches("tokenizer.ggml.eos_token_id", 7) || gguf_find_tensor(meta, "output.weight") >= 0)
            throw std::runtime_error("Expected a tied LFM2.5 230M model");
#if defined(EDGE_OPENCL) || (defined(EDGE_VULKAN) && !defined(EDGE_CUDA))
        if (gpu) throw std::runtime_error("LFM2 supports CPU and CUDA");
#endif
    } else if (kind != "cohere_v2" || !matches("stt.cohere_v2.encoder.n_layers", 24)) {
        throw std::runtime_error("Expected Cohere Transcribe 2 Nano or LFM2.5 230M GGUF");
    }

    if (gpu) s.device = accelerator(file.size, reserve);
    else s.device = ggml_backend_ptr(ggml_backend_cpu_init());
    backend = s.device.get();
    if (!backend) throw std::runtime_error("Backend unavailable or insufficient free memory");
    decoder = backend;
#ifdef EDGE_OPENCL
    if (gpu && ggml_backend_is_opencl(backend)) {
        s.cpu.reset(ggml_backend_cpu_init());
        if (!s.cpu) throw std::runtime_error("Cannot initialize CPU decoder");
        decoder = s.cpu.get();
        s.cpu_scratch.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(decoder)));
        if (!s.cpu_scratch) throw std::bad_alloc();
    }
#endif
    if (!gpu || s.cpu) {
        ggml_backend_cpu_set_n_threads(decoder, threads);
        if (cancel) ggml_backend_cpu_set_abort_callback(decoder, [](void *user) {
            return static_cast<Runtime *>(user)->cancel->load(std::memory_order_relaxed);
        }, this);
    }

    s.host.reset(ggml_backend_cpu_buffer_from_ptr(file.data, file.size));
    if (!s.host) throw std::bad_alloc();
    ggml_backend_buffer_set_usage(s.host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto base = gguf_get_data_offset(meta);
    if (base > file.size) throw std::runtime_error("Missing weights");
    std::vector<std::pair<ggml_tensor *, const void *>> upload;
    const auto tensors = gguf_get_n_tensors(meta);
    s.index.reserve(tensors);
    size_t hot_end = 0;
    int64_t id = 0;
    for (auto *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const std::string name = t->name;
        if (id >= tensors || name != gguf_get_tensor_name(meta, id) || !s.index.emplace(name, t).second)
            throw std::runtime_error("Invalid tensor name");
        const auto offset = gguf_get_tensor_offset(meta, id++);
        if (offset > file.size - base || ggml_nbytes(t) > file.size - base - offset)
            throw std::runtime_error("Truncated tensor: " + name);
        const bool matrix = ggml_n_dims(t) == 2;
        if (t->type != GGML_TYPE_F32 && !(matrix && (t->type == GGML_TYPE_Q4_K ||
            t->type == GGML_TYPE_Q5_K || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q8_0 ||
            (lfm2 && t->type == GGML_TYPE_BF16))))
            throw std::runtime_error("Unsupported tensor type: " + name);
        auto *ptr = file.data + base + offset;
        const bool compute_weight = name.rfind("frontend.", 0) != 0 && name.rfind("ts.", 0) != 0;
        if (compute_weight) hot_end = base + offset + ggml_nbytes(t);
        if (gpu && compute_weight && !(s.cpu && name.rfind("dec.", 0) == 0))
            upload.emplace_back(t, ptr);
        else if (ggml_backend_tensor_alloc(s.host.get(), t, ptr) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Cannot bind tensor: " + name);
    }
    if (!gpu) {
#ifdef MADV_POPULATE_READ
        // Avoid faulting each matrix into the page table from several workers at once.
        if (madvise(file.data, hot_end, MADV_POPULATE_READ) != 0)
#endif
            madvise(file.data, hot_end, MADV_WILLNEED);
    } else {
        s.uploaded.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
        if (!s.uploaded) throw std::runtime_error("GPU weight allocation failed");
        ggml_backend_buffer_set_usage(s.uploaded.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        size_t released = 0;
        const size_t page = sysconf(_SC_PAGESIZE);
        for (auto [t, ptr] : upload) {
            check_cancel();
            ggml_backend_tensor_set(t, ptr, 0, ggml_nbytes(t));
            size_t end = static_cast<const char *>(ptr) - file.data + ggml_nbytes(t);
            end -= end % page;
            if (end > released + (8u << 20)) {
                madvise(file.data + released, end - released, MADV_DONTNEED);
                released = end;
            }
        }
        madvise(file.data + released, file.size - released, MADV_DONTNEED);
    }
    const size_t nodes = lfm2 ? 4096 : 16384;
    auto bytes = nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false);
    s.arena.reset(ggml_init({bytes, nullptr, true}));
    s.scratch.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!s.arena || !s.scratch) throw std::bad_alloc();
}

ggml_tensor *Runtime::weight(const std::string &name, std::initializer_list<int64_t> shape) {
    auto it = storage->index.find(name);
    if (it == storage->index.end()) throw std::runtime_error("Missing tensor: " + name);
    auto *t = it->second;
    int i = 0;
    for (auto dim : shape)
        if (t->ne[i++] != dim) throw std::runtime_error("Wrong tensor shape: " + name);
    for (; i < GGML_MAX_DIMS; ++i)
        if (t->ne[i] != 1) throw std::runtime_error("Wrong tensor rank: " + name);
    return t;
}

ggml_context *Runtime::begin() {
    ggml_reset(storage->arena.get());
    return storage->arena.get();
}

void Runtime::allocate(ggml_cgraph *graph, bool decoding) {
    bool on_cpu = decoding && storage->cpu;
    if (gpu && !on_cpu) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend, node))
                throw std::runtime_error(std::string("GPU does not support ") + ggml_op_desc(node));
        }
    }
    if (!ggml_gallocr_alloc_graph(on_cpu ? storage->cpu_scratch.get() : storage->scratch.get(), graph))
        throw std::runtime_error("Activation allocation failed");
}

void Runtime::compute(ggml_cgraph *graph, bool decoding) {
    check_cancel();
    auto status = ggml_backend_graph_compute(decoding ? decoder : backend, graph);
    check_cancel();
    if (status != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Inference failed");
}
}
