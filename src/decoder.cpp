#include "runtime.hpp"
#include "ggml-cpp.h"

#include <cmath>
#include <limits>
#include <numeric>

namespace edge::detail {
namespace {

using Tensor = ggml_tensor *;
constexpr int width = 1024, head = 128, heads = 8, hidden = 3072;
constexpr int vocab = 16384, limit = 512, depth = 4;

struct Attention {
    Tensor norm, q, k, v, out, q_norm, k_norm;
    Tensor keys, values;
};

struct Layer {
    Attention self, cross;
    Tensor norm, gate, up, down;
};

struct Step {
    ggml_context *ctx;
    ggml_cgraph *graph;
    Tensor positions, mask;
    int past, count;

    Tensor norm(Tensor x, Tensor scale) const {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, 2.44140625e-10f), scale);
    }

    Tensor project(Tensor w, Tensor x, Tensor scale, bool rotate) const {
        Tensor y = ggml_mul_mat(ctx, w, x);
        y = ggml_reshape_3d(ctx, y, head, w->ne[1] / head, x->ne[1]);
        if (scale) y = norm(y, scale);
        return rotate ? ggml_rope(ctx, y, positions, head, GGML_ROPE_TYPE_NEOX) : y;
    }

    Tensor attend(Tensor x, const Attention &a, Tensor audio = nullptr) const {
        const bool self = !audio;
        Tensor h = norm(x, a.norm);
        Tensor k = a.keys, v = a.values;
        if (self || past == 0) {
            Tensor source = self ? h : audio;
            Tensor key = project(a.k, source, a.k_norm, self);
            Tensor value = project(a.v, source, nullptr, false);
            Tensor kd = k, vd = v;
            if (self) {
                kd = ggml_view_3d(ctx, k, head, count, k->ne[2], k->nb[1], k->nb[2], past * k->nb[1]);
                vd = ggml_view_3d(ctx, v, count, head, v->ne[2], v->nb[1], v->nb[2], past * v->nb[0]);
                k = ggml_view_3d(ctx, k, head, past + count, k->ne[2], k->nb[1], k->nb[2], 0);
                v = ggml_view_3d(ctx, v, past + count, head, v->ne[2], v->nb[1], v->nb[2], 0);
            }
            ggml_build_forward_expand(graph, ggml_cpy(ctx, ggml_permute(ctx, key, 0, 2, 1, 3), kd));
            ggml_build_forward_expand(graph, ggml_cpy(ctx, ggml_permute(ctx, value, 1, 2, 0, 3), vd));
        }

        Tensor q = project(a.q, h, a.q_norm, self);
        Tensor scores = ggml_mul_mat(ctx, k, ggml_permute(ctx, q, 0, 2, 1, 3));
        Tensor weights = ggml_soft_max_ext(ctx, scores, self ? mask : nullptr, 1.0f / std::sqrt(float(head)), 0);
        Tensor y = ggml_mul_mat(ctx, v, weights);
        if (count > 1) y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
        return ggml_add(ctx, x, ggml_mul_mat(ctx, a.out, ggml_reshape_2d(ctx, y, width, count)));
    }
};

} // namespace

std::vector<int32_t> decode(Runtime &rt, const float *mel, int valid,
                            const std::vector<int32_t> &prompt, int eos, Transcript &metrics) {
    if (!mel || valid <= 0 || prompt.empty() || prompt.size() >= limit || eos < 0 || eos >= vocab)
        throw std::runtime_error("Invalid decoder inputs");
    for (int32_t id : prompt)
        if (id < 0 || id >= vocab) throw std::runtime_error("Invalid prompt token");

    ggml_context_ptr cache(ggml_init({(1 + 4 * depth) * ggml_tensor_overhead(), nullptr, true}));
    if (!cache) throw std::runtime_error("Cannot initialize decoder cache");
    const int frames = 1 + (valid - 1) / 8;
    Tensor audio = ggml_new_tensor_2d(cache.get(), GGML_TYPE_F32, width, frames);
    Tensor embedding = rt.weight("dec.embed.token.weight", {width, vocab});
    Tensor final_norm = rt.weight("dec.final_norm.weight", {width});
    Layer layers[depth];
    for (int i = 0; i < depth; ++i) {
        const std::string prefix = "dec.blocks." + std::to_string(i) + ".";
        auto weight = [&](const std::string &name, std::initializer_list<int64_t> shape) {
            return rt.weight(prefix + name + ".weight", shape);
        };
        auto attention = [&](const std::string &name, int n, int size) {
            const std::string path = name + "_attn.";
            return Attention{
                weight("norm_" + name, {width}),
                weight(path + "q", {width, width}),
                weight(path + "k", {width, head * n}),
                weight(path + "v", {width, head * n}),
                weight(path + "out", {width, width}),
                weight(path + "q_norm", {head}),
                weight(path + "k_norm", {head}),
                ggml_new_tensor_3d(cache.get(), GGML_TYPE_F32, head, size, n),
                ggml_new_tensor_3d(cache.get(), GGML_TYPE_F32, size, head, n)
            };
        };
        layers[i] = {attention("self", 4, limit), attention("cross", heads, frames),
                     weight("norm_ff", {width}), weight("ffn.gate_proj", {width, hidden}),
                     weight("ffn.up_proj", {width, hidden}), weight("ffn.down_proj", {hidden, width})};
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(cache.get(), rt.decoder));
    if (!buffer) throw std::runtime_error("Cannot allocate decoder cache");
    rt.check_cancel();
    auto start = std::chrono::steady_clock::now();
    encode(rt, mel, valid, audio);
    metrics.encode_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();

    std::vector<int32_t> result;
    result.reserve(limit - prompt.size());
    int32_t positions[limit];
    std::iota(positions, positions + limit, 0);
    int past = 0, count = static_cast<int>(prompt.size());
    while (past + count < limit) {
        auto *ctx = rt.begin();
        auto *graph = ggml_new_graph(ctx);
        Tensor ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        Tensor pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        Tensor mask = count > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, count, count) : nullptr;
        ggml_set_input(ids);
        ggml_set_input(pos);
        if (mask) ggml_set_input(mask);
        Step step{ctx, graph, pos, mask, past, count};

        Tensor x = ggml_get_rows(ctx, embedding, ids);
        for (const Layer &layer : layers) {
            x = step.attend(x, layer.self);
            x = step.attend(x, layer.cross, audio);
            Tensor h = step.norm(x, layer.norm);
            Tensor gate = ggml_mul_mat(ctx, layer.gate, h);
            Tensor up = ggml_mul_mat(ctx, layer.up, h);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.down, ggml_swiglu_split(ctx, gate, up)));
        }
        if (count > 1) x = ggml_view_1d(ctx, x, width, (count - 1) * x->nb[1]);
        Tensor next = ggml_argmax(ctx, ggml_mul_mat(ctx, embedding, step.norm(x, final_norm)));
        ggml_set_output(next);
        ggml_build_forward_expand(graph, next);
        rt.allocate(graph, true);

        ggml_backend_tensor_set(ids, past ? &result.back() : prompt.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(pos, positions + past, 0, ggml_nbytes(pos));
        if (mask) {
            std::vector<float> causal(count * count);
            for (int row = 0; row < count; ++row)
                for (int col = row + 1; col < count; ++col)
                    causal[row * count + col] = -std::numeric_limits<float>::infinity();
            ggml_backend_tensor_set(mask, causal.data(), 0, ggml_nbytes(mask));
        }
        rt.compute(graph, true);
        int32_t token;
        ggml_backend_tensor_get(next, &token, 0, sizeof(token));
        if (token == eos) return result;
        result.push_back(token);
        past += count;
        count = 1;
    }
    metrics.truncated = true;
    return result;
}

} // namespace edge::detail
