#include "runtime.hpp"
#include "bpe.hpp"
#include <ggml-cpp.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace edge::detail {
namespace {
using Tensor = ggml_tensor *;
constexpr int width = 1024, inner = 2560, head = 64, vocab = 65536, depth = 14;
constexpr int batch = 256;

struct Block {
    Tensor norm, ffn_norm, gate, up, down, out;
    Tensor in = nullptr, kernel = nullptr, history = nullptr;
    Tensor q = nullptr, k = nullptr, v = nullptr, q_norm = nullptr, k_norm = nullptr;
    Tensor keys = nullptr, values = nullptr;
};

struct Step {
    ggml_context *ctx;
    ggml_cgraph *graph;
    Tensor pos, mask;
    int past, count;
    bool gpu;
    float eps, theta;

    Tensor norm(Tensor x, Tensor scale) const {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), scale);
    }

    Tensor conv(Tensor x, const Block &b) const {
        auto parts = ggml_mul_mat(ctx, b.in, x);
        auto part = [&](int i) {
            return ggml_view_2d(ctx, parts, width, count, parts->nb[1], i * width * sizeof(float));
        };
        auto bx = ggml_transpose(ctx, ggml_mul(ctx, part(0), part(2)));
        auto seq = ggml_concat(ctx, b.history, bx, 0);
        auto tail = ggml_view_2d(ctx, seq, 2, width, seq->nb[1], count * sizeof(float));
        ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, b.history));
        return ggml_mul(ctx, part(1), ggml_ssm_conv(ctx, seq, b.kernel));
    }

    Tensor attention(Tensor x, const Block &b) const {
        auto project = [&](Tensor w, Tensor scale) {
            auto h = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w, x), head, w->ne[1] / head, count);
            if (!scale) return h;
            return ggml_rope_ext(ctx, norm(h, scale), pos, nullptr, head, GGML_ROPE_TYPE_NEOX,
                                 128000, theta, 1, 0, 1, 0, 0);
        };
        auto append = [&](Tensor cache, Tensor current) {
            auto dst = ggml_view_3d(ctx, cache, head, 8, count, cache->nb[1], cache->nb[2], past * cache->nb[2]);
            ggml_build_forward_expand(graph, ggml_cpy(ctx, current, dst));
            auto all = ggml_view_3d(ctx, cache, head, 8, past + count, cache->nb[1], cache->nb[2], 0);
            return ggml_permute(ctx, all, 0, 2, 1, 3);
        };
        auto k = append(b.keys, project(b.k, b.k_norm));
        auto v = append(b.values, project(b.v, nullptr));
        auto q = ggml_permute(ctx, project(b.q, b.q_norm), 0, 2, 1, 3);
        Tensor y;
        // The small CUDA build omits flash-attention kernels.
        if (gpu) {
            auto scores = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 0.125f, 0);
            y = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), scores);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
        } else {
            y = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.125f, 0, 0);
        }
        return ggml_reshape_2d(ctx, y, width, count);
    }
};
}

Generation generate(Runtime &rt, const std::string &prompt, int max_tokens) {
    if (!rt.tokenizer) rt.tokenizer = std::make_unique<Bpe>(rt.meta);
    auto ids = rt.tokenizer->encode(prompt, true, true);
    if (ids.empty() || ids.size() + max_tokens > 8192)
        throw std::invalid_argument("U4 Mini needs 1–8192 tokens including the generation budget");
    Generation result;
    result.backend = ggml_backend_name(rt.backend);
    result.prompt_tokens = static_cast<int>(ids.size());
    const int capacity = result.prompt_tokens + max_tokens;
    ids.reserve(capacity);
    auto scalar = [&](const char *name) {
        auto id = gguf_find_key(rt.meta, name);
        if (id < 0 || gguf_get_kv_type(rt.meta, id) != GGUF_TYPE_FLOAT32 || !(gguf_get_val_f32(rt.meta, id) > 0) ||
            !std::isfinite(gguf_get_val_f32(rt.meta, id)))
            throw std::runtime_error(std::string("Invalid LFM2 metadata: ") + name);
        return gguf_get_val_f32(rt.meta, id);
    };
    float eps = scalar("lfm2.attention.layer_norm_rms_epsilon");
    float theta = scalar("lfm2.rope.freq_base");
    const char *key = "general.sampling.penalty_repeat";
    float penalty = gguf_find_key(rt.meta, key) < 0 ? 1.f : scalar(key);
    std::vector<float> host(rt.gpu ? vocab : 0);
    Tensor embedding = rt.weight("token_embd.weight", {width, vocab});
    Tensor final_norm = rt.weight("token_embd_norm.weight", {width});
    ggml_context_ptr cache(ggml_init({2 * depth * ggml_tensor_overhead(), nullptr, true}));
    if (!cache) throw std::bad_alloc();
    Block blocks[depth];
    for (int i = 0; i < depth; ++i) {
        auto &b = blocks[i];
        auto weight = [&](const char *name, std::initializer_list<int64_t> shape) {
            return rt.weight("blk." + std::to_string(i) + "." + name + ".weight", shape);
        };
        b.norm = weight("attn_norm", {width});
        b.ffn_norm = weight("ffn_norm", {width});
        b.up = weight("ffn_up", {width, inner});
        b.gate = weight("ffn_gate", {width, inner});
        b.down = weight("ffn_down", {inner, width});
        if (i == 0 || i % 2) {
            b.in = weight("shortconv.in_proj", {width, 3 * width});
            b.out = weight("shortconv.out_proj", {width, width});
            b.kernel = weight("shortconv.conv", {3, width});
            if (b.kernel->type != GGML_TYPE_F32) throw std::runtime_error("Expected F32 short convolution");
            b.history = ggml_new_tensor_2d(cache.get(), GGML_TYPE_F32, 2, width);
        } else {
            b.q = weight("attn_q", {width, width});
            b.k = weight("attn_k", {width, 512});
            b.v = weight("attn_v", {width, 512});
            b.q_norm = weight("attn_q_norm", {head});
            b.k_norm = weight("attn_k_norm", {head});
            b.out = weight("attn_output", {width, width});
            b.keys = ggml_new_tensor_3d(cache.get(), GGML_TYPE_F16, head, 8, capacity);
            b.values = ggml_new_tensor_3d(cache.get(), GGML_TYPE_F16, head, 8, capacity);
        }
    }
    ggml_backend_buffer_ptr state(ggml_backend_alloc_ctx_tensors(cache.get(), rt.backend));
    if (!state) throw std::runtime_error("Cannot allocate LFM2 cache");
    for (const auto &b : blocks)
        if (b.history) ggml_backend_tensor_memset(b.history, 0, 0, ggml_nbytes(b.history));

    int past = 0;
    while (result.generated_tokens < max_tokens) {
        rt.check_cancel();
        int n = std::min(batch, static_cast<int>(ids.size()) - past);
        int total = past + n;
        auto *ctx = rt.begin();
        auto *graph = ggml_new_graph(ctx);
        auto tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto mask = n > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, total, n) : nullptr;
        ggml_set_input(tokens);
        ggml_set_input(pos);
        if (mask) ggml_set_input(mask);
        Step step{ctx, graph, pos, mask, past, n, rt.gpu, eps, theta};
        auto x = ggml_get_rows(ctx, embedding, tokens);
        for (const auto &b : blocks) {
            auto h = step.norm(x, b.norm);
            auto y = b.in ? step.conv(h, b) : step.attention(h, b);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, b.out, y));
            h = step.norm(x, b.ffn_norm);
            auto ffn = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, b.gate, h), ggml_mul_mat(ctx, b.up, h));
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, b.down, ffn));
        }
        Tensor logits = nullptr;
        if (total == static_cast<int>(ids.size())) {
            auto last = ggml_view_1d(ctx, x, width, (n - 1) * x->nb[1]);
            logits = ggml_mul_mat(ctx, embedding, step.norm(last, final_norm));
            ggml_set_output(logits);
            ggml_build_forward_expand(graph, logits);
        }
        rt.allocate(graph);
        ggml_backend_tensor_set(tokens, ids.data() + past, 0, ggml_nbytes(tokens));
        int32_t positions[batch];
        std::iota(positions, positions + n, past);
        ggml_backend_tensor_set(pos, positions, 0, ggml_nbytes(pos));
        if (mask) {
            std::vector<ggml_fp16_t> causal(total * n);
            auto neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            for (int i = 0; i < n; ++i)
                std::fill(causal.begin() + i * total + past + i + 1, causal.begin() + (i + 1) * total, neg_inf);
            ggml_backend_tensor_set(mask, causal.data(), 0, ggml_nbytes(mask));
        }
        rt.compute(graph);
        past = total;
        if (!logits) continue;
        auto scores = rt.gpu ? host.data() : ggml_get_data_f32(logits);
        if (rt.gpu) ggml_backend_tensor_get(logits, scores, 0, ggml_nbytes(logits));
        auto start = ids.end() - std::min<size_t>(64, ids.size());
        for (auto it = start; it != ids.end(); ++it) {
            if (std::find(start, it, *it) != it) continue;
            float &s = scores[*it];
            s = s < 0 ? s * penalty : s / penalty;
        }
        int32_t token = static_cast<int32_t>(std::max_element(scores, scores + vocab) - scores);
        if (token == 7) return result;
        ids.push_back(token);
        result.text += rt.tokenizer->decode(token);
        ++result.generated_tokens;
    }
    result.truncated = true;
    return result;
}
}
