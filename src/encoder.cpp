#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace edge::detail {
namespace {

using Tensor = ggml_tensor *;

struct Encoder {
    Runtime &rt;
    ggml_context *ctx;
    Tensor positions;

    Tensor param(const std::string &name, std::initializer_list<int64_t> shape) {
        Tensor w = rt.weight(name, shape);
        if (w->type != GGML_TYPE_F32)
            throw std::runtime_error("Expected F32 encoder parameter: " + name);
        return w;
    }

    Tensor dense(Tensor x, const std::string &name, int width, bool bias = true) {
        Tensor w = rt.weight(name + ".weight", {x->ne[0], width});
        if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0)
            throw std::runtime_error("Unsupported Nano matrix: " + name);
        Tensor y = ggml_mul_mat(ctx, w, x);
        return bias ? ggml_add(ctx, y, param(name + ".bias", {width})) : y;
    }

    Tensor norm(Tensor x, const std::string &name) {
        Tensor scale = param(name + ".weight", {x->ne[0]});
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, 2.44140625e-10f), scale);
    }

    Tensor subsample(Tensor mel, int valid) {
        // Three stride-two 3x3 layers see seven mel frames either side.
        // Overlap by one output row so each tile keeps exact boundary context.
        constexpr int tile = 48;
        int rows = (valid + 7) / 8;
        Tensor result = nullptr;
        for (int start = 0; start < rows; start += tile) {
            int left = start ? start - 1 : 0;
            int count = std::min(tile, rows - start);
            int length = std::min(valid - left * 8, (start + count + 1 - left) * 8);
            Tensor slice = ggml_view_2d(ctx, mel, length, 128, mel->nb[1], left * 8 * mel->nb[0]);
            Tensor part = subsample_tile(slice, length);
            part = ggml_view_2d(ctx, part, 768, count, part->nb[1], (start - left) * part->nb[1]);
            result = result ? ggml_concat(ctx, result, part, 1) : part;
        }
        return result;
    }

    Tensor subsample_tile(Tensor mel, int valid) {
        const std::string prefix = "enc.pre_encode.conv.";
        auto biased = [&](Tensor x, const std::string &layer) {
            Tensor b = param(prefix + layer + ".bias", {256});
            return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, 256));
        };

        Tensor image = ggml_cont(ctx, ggml_transpose(ctx, mel));
        Tensor kernel = param(prefix + "0.weight", {3, 3, 1, 256});
        Tensor patches = ggml_im2col(ctx, kernel, image, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32);

        int time = (valid + 1) / 2;
        patches = ggml_view_2d(ctx, patches, 9, 64 * time, patches->nb[1], 0);
        Tensor x = ggml_mul_mat(ctx, patches, ggml_reshape_2d(ctx, kernel, 9, 256));
        x = ggml_silu(ctx, biased(ggml_reshape_3d(ctx, x, 64, time, 256), "0"));

        for (int i : {2, 5}) {
            const auto dw = std::to_string(i);
            const auto pw = std::to_string(i + 1);
            Tensor k = param(prefix + dw + ".weight", {3, 3, 1, 256});
            x = biased(ggml_conv_2d_dw_direct(ctx, k, x, 2, 2, 1, 1, 1, 1), dw);
            const auto freq = x->ne[0];
            time = x->ne[1];
            Tensor channels = ggml_cont_2d(ctx, ggml_permute(ctx, x, 1, 2, 0, 3), 256, freq * time);
            Tensor mix = param(prefix + pw + ".weight", {1, 1, 256, 256});
            x = ggml_mul_mat(ctx, channels, ggml_reshape_2d(ctx, mix, 256, 256));
            x = ggml_silu(ctx, biased(ggml_reshape_3d(ctx, x, freq, time, 256), pw));
        }
        x = ggml_cont_2d(ctx, ggml_permute(ctx, x, 0, 2, 1, 3), 4096, time);
        return dense(x, "enc.pre_encode.out", 768);
    }

    Tensor feed_forward(Tensor x, const std::string &block, const std::string &ff) {
        Tensor h = norm(x, block + "norm_" + ff);
        const auto prefix = block + ff + ".";
        Tensor gate = dense(h, prefix + "gate_proj", 2304);
        Tensor up = dense(h, prefix + "up_proj", 2304);
        Tensor y = dense(ggml_swiglu_split(ctx, gate, up), prefix + "down_proj", 768);
        return ggml_add(ctx, x, ggml_scale(ctx, y, 0.5f));
    }

    Tensor attention(Tensor x, const std::string &block) {
        Tensor h = norm(x, block + "norm_attn");
        const auto prefix = block + "attn.";
        const auto time = x->ne[1];
        auto heads = [&](const std::string &key) {
            Tensor y = dense(h, prefix + "linear_" + key, 768, false);
            y = ggml_reshape_3d(ctx, y, 96, 8, time);
            if (key != "v")
                y = ggml_rope(ctx, norm(y, prefix + key + "_norm"), positions, 96, GGML_ROPE_TYPE_NEOX);
            return ggml_permute(ctx, y, 0, 2, 1, 3);
        };
        Tensor q = heads("q"), k = heads("k"), v = heads("v");
        const float scale = 1.0 / std::sqrt(96.0);
        Tensor y = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0, 0);
        if (!ggml_backend_supports_op(rt.backend, y)) {
            Tensor scores = ggml_mul_mat(ctx, k, q);
            Tensor probs = ggml_soft_max_ext(ctx, scores, nullptr, scale, 0);
            y = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), probs);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
        }
        y = dense(ggml_reshape_2d(ctx, y, 768, time), prefix + "linear_out", 768);
        return ggml_add(ctx, x, y);
    }

    Tensor convolution(Tensor x, const std::string &block) {
        const auto prefix = block + "conv.";
        Tensor h = dense(norm(x, block + "norm_conv"), prefix + "pointwise1", 1536);
        const auto time = x->ne[1];
        auto half = [&](int offset) {
            return ggml_view_2d(ctx, h, 768, time, h->nb[1], offset * h->nb[0]);
        };
        Tensor y = ggml_mul(ctx, half(0), ggml_sigmoid(ctx, half(768)));
        y = ggml_cont(ctx, ggml_transpose(ctx, y));
        y = ggml_pad_ext(ctx, y, 4, 4, 0, 0, 0, 0, 0, 0);
        Tensor k = param(prefix + "depthwise.weight", {9, 1, 768});
        y = ggml_ssm_conv(ctx, y, ggml_reshape_2d(ctx, k, 9, 768));
        y = ggml_reshape_2d(ctx, y, 768, time);

        auto channel = [&](const char *key) { return param(prefix + key, {768}); };
        Tensor var = ggml_scale_bias(ctx, channel("bn.running_var"), 1, 1e-5f);
        Tensor scale = ggml_div(ctx, channel("bn.weight"), ggml_sqrt(ctx, var));
        Tensor offset = ggml_sub(ctx, channel("depthwise.bias"), channel("bn.running_mean"));
        offset = ggml_add(ctx, ggml_mul(ctx, offset, scale), channel("bn.bias"));
        y = ggml_add(ctx, ggml_mul(ctx, y, scale), offset);
        return ggml_add(ctx, x, dense(ggml_silu(ctx, y), prefix + "pointwise2", 768));
    }
};

} // namespace

void encode(Runtime &rt, const float *mel, int valid, ggml_tensor *output) {
    if (!mel || valid < 1 || valid > 5000 * 8)
        throw std::runtime_error("Invalid Nano mel length");
    const int time = (valid + 7) / 8;
    if (!output || output->type != GGML_TYPE_F32 || output->ne[0] != 1024 ||
        output->ne[1] != time || !ggml_is_matrix(output))
        throw std::runtime_error("Invalid Nano encoder output");

    auto *ctx = rt.begin();
    Tensor input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, valid + 1, 128);
    Tensor positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, time);
    ggml_set_input(input);
    ggml_set_input(positions);
    Encoder enc{rt, ctx, positions};
    Tensor x = enc.subsample(input, valid);
    for (int i = 0; i < 24; ++i) {
        const auto block = "enc.blocks." + std::to_string(i) + ".";
        x = enc.feed_forward(x, block, "ff1");
        x = enc.attention(x, block);
        x = enc.convolution(x, block);
        x = enc.feed_forward(x, block, "ff2");
    }
    x = enc.dense(enc.norm(x, "enc.final_norm"), "enc_dec_proj", 1024, false);
    auto *graph = ggml_new_graph_custom(ctx, 16384, false);
    const bool to_host = rt.decoder != rt.backend;
    if (to_host) ggml_set_output(x);
    ggml_build_forward_expand(graph, to_host ? x : ggml_cpy(ctx, x, output));
    rt.allocate(graph);
    std::vector<int32_t> indices(time);
    std::iota(indices.begin(), indices.end(), 0);
    ggml_backend_tensor_set(input, mel, 0, ggml_nbytes(input));
    ggml_backend_tensor_set(positions, indices.data(), 0, ggml_nbytes(positions));
    rt.compute(graph);
    if (to_host) ggml_backend_tensor_get(x, output->data, 0, ggml_nbytes(output));
}

} // namespace edge::detail
