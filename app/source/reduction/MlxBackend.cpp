// MlxBackend.cpp developed by Bob Tianqi Wei
#include "VirtualOrch/reduction/MlxBackend.h"

#ifdef VIRTUAL_ORCH_MLX
#include <mlx/mlx.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace StreamingKv {
namespace {
namespace mx = mlx::core;
using mx::array;
using Weights = std::unordered_map<std::string, array>;

struct Cache final : DeviceKv {
    // Each layer holds [batch, heads, rows, headDim]. Keys stay unrotated across eviction.
    std::vector<array> keys, values;

    auto keepRows(int head, int tailFrom) const -> std::shared_ptr<const DeviceKv> override {
        auto out = std::make_shared<Cache>();
        auto cut = [=](const array &a) {
            auto end = a.shape();
            end[2] = head;
            auto prefix = mx::slice(a, {0,0,0,0}, end);
            if (tailFrom == a.shape(2))
                return prefix;
            return mx::concatenate({prefix, mx::slice(a, {0,0,tailFrom,0}, a.shape())}, 2);
        };
        for (const auto &a : keys) out->keys.push_back(cut(a));
        for (const auto &a : values) out->values.push_back(cut(a));
        return out;
    }

    auto tile(int batch) const -> std::shared_ptr<const DeviceKv> override {
        auto out = std::make_shared<Cache>();
        auto expand = [batch](const array &a) {
            auto shape = a.shape();
            shape[0] = batch;
            return mx::broadcast_to(a, shape);
        };
        for (const auto &a : keys) out->keys.push_back(expand(a));
        for (const auto &a : values) out->values.push_back(expand(a));
        return out;
    }
};

class MlxBackend final : public Backend {
public:
    explicit MlxBackend(Weights w) : weights(std::move(w)) {}
    auto dims() const -> Dims override { return {}; }

    auto run(const State &past, const std::vector<int64_t> &ids, State &present,
             std::vector<float> &logits) -> bool override {
        return step(1, past, ids, present, logits);
    }

    auto runBatched(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                    std::vector<float> &logits) -> bool override {
        const int batch = past.batch;
        if (!step(batch, past, ids, present, logits)) return false;
        present.batch = batch;
        return true;
    }

private:
    Weights weights;
    auto linear(const array &x, const std::string &name) const -> array {
        return mx::addmm(weights.at(name + ".bias"), x, weights.at(name + ".weight"));
    }
    auto norm(const array &x, const std::string &name) const -> array {
        return mx::fast::layer_norm(x, weights.at(name + ".weight"), weights.at(name + ".bias"), 1e-5f);
    }

    template<class S>
    auto step(int batch, const S &past, const std::vector<int64_t> &ids, S &present,
              std::vector<float> &logits) -> bool {
        const auto *cache = dynamic_cast<const Cache *>(past.device.get());
        if (batch <= 0 || ids.empty() || ids.size() % static_cast<size_t>(batch) || (past.rows && !cache)) return false;
        try {
            const int n = static_cast<int>(ids.size() / static_cast<size_t>(batch));
            const std::string prefix = "model.transformer.";
            auto x = mx::take(weights.at(prefix + "wte.weight"), array(ids.begin(), {batch,n}, mx::int32), 0);
            auto next = std::make_shared<Cache>();
            for (size_t i = 0; i < static_cast<size_t>(dims().layers); ++i) {
                const auto name = prefix + "h." + std::to_string(i) + ".";
                auto parts = mx::split(linear(norm(x, name + "ln_1"), name + "attn.c_attn"), 3, -1);
                for (auto &p : parts)
                    p = mx::transpose(mx::reshape(p, {batch,n,16,64}), {0,2,1,3});
                auto k = parts[1], v = parts[2];
                if (past.rows) {
                    k = mx::concatenate({cache->keys.at(i), k}, 2);
                    v = mx::concatenate({cache->values.at(i), v}, 2);
                }
                next->keys.push_back(k);
                next->values.push_back(v);
                auto q = mx::fast::rope(parts[0], 64, false, 10000.f, 1.f, past.rows);
                k = mx::fast::rope(k, 64, false, 10000.f, 1.f, 0);
                auto att = mx::fast::scaled_dot_product_attention(q, k, v, 0.125f / static_cast<float>(i + 1), "causal");
                x = x + linear(mx::reshape(mx::transpose(att, {0,2,1,3}), {batch,n,1024}), name + "attn.c_proj");
                auto y = linear(norm(x, name + "ln_2"), name + "mlp.c_fc");
                y = 0.5f * y * (1.f + mx::tanh(0.7978846f * (y + 0.044715f * mx::power(y, array(3)))));
                // Keep the following projections and KV cache in the weight precision.
                x = x + linear(mx::astype(y, x.dtype()), name + "mlp.c_proj");
            }
            auto last = norm(mx::take(x, n - 1, 1), prefix + "ln_f");
            auto output = mx::astype(mx::matmul(last, weights.at("lm_head")), mx::float32);
            mx::eval(output);
            const auto *data = output.data<float>();
            logits.assign(data, data + output.size());
            const int rows = past.rows + n;
            present = {};
            present.rows = rows;
            present.device = std::move(next);
            return true;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[mlx] inference failed: %s\n", e.what());
            return false;
        }
    }
};
} // namespace

auto loadMlxModel(const char *onnxPath, size_t expectedVocab) -> std::unique_ptr<Backend> {
    const char *backend = std::getenv("VIRTUAL_ORCH_ORT_BACKEND");
    if (!onnxPath || (backend && std::string(backend) == "cpu")) return {};
    try {
        auto path = std::filesystem::path(onnxPath).replace_extension(".mlx.safetensors");
        struct stat info{};
        if (!std::filesystem::exists(path) || stat(onnxPath, &info) || !mx::is_available(mx::Device::gpu)) return {};
        auto [weights, meta] = mx::load_safetensors(path.string(), mx::Device::cpu);
        auto ns = info.st_mtimespec.tv_sec * 1000000000LL + info.st_mtimespec.tv_nsec;
        if (meta.at("format") != "hybrid-fast-v1" || meta.at("size") != std::to_string(info.st_size)
            || meta.at("mtime_ns") != std::to_string(ns)) return {};
        auto model = std::make_unique<MlxBackend>(std::move(weights));
        State state;
        std::vector<float> logits;
        if (!model->run({}, {0}, state, logits) || logits.size() != expectedVocab) return {};
        std::fprintf(stderr, "[mlx] %s: Metal GPU enabled\n", onnxPath);
        return model;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[mlx] %s: %s, using ONNX\n", onnxPath, e.what());
        return {};
    }
}
} // namespace StreamingKv
#else
auto StreamingKv::loadMlxModel(const char *, size_t) -> std::unique_ptr<Backend> { return {}; }
#endif
