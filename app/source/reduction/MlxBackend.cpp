// MlxBackend.cpp developed by Bob Tianqi Wei
#include "VirtualOrch/reduction/MlxBackend.h"

#include "VirtualOrch/reduction/R66Engine.h"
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

public:
    template<class S>
    auto step(int batch, const S &past, const std::vector<int64_t> &ids, S &present,
              std::vector<float> &logits, const std::vector<int64_t> *vel = nullptr, std::vector<float> *velocity = nullptr) -> bool {
        const auto *cache = dynamic_cast<const Cache *>(past.device.get());
        if (batch <= 0 || ids.empty() || ids.size() % static_cast<size_t>(batch) || (past.rows && !cache)) return false;
        try {
            const int n = static_cast<int>(ids.size() / static_cast<size_t>(batch));
            const std::string prefix = vel ? "m.lm." : "model.transformer.";
            const int heads = vel ? 12 : 16;
            auto x = mx::take(weights.at(prefix + "wte.weight"), array(ids.begin(), {batch,n}, mx::int32), 0);
            if (vel) {
                x = x + mx::take(weights.at("m.vel.weight"), array(vel->begin(), {batch,n}, mx::int32), 0);
                x = x + mx::take(weights.at("m.lm.wpe.weight"), mx::arange(past.rows, past.rows+n), 0);
            }
            auto next = std::make_shared<Cache>();
            for (size_t i = 0; i < static_cast<size_t>(vel ? 12 : dims().layers); ++i) {
                const auto name = prefix + "h." + std::to_string(i) + ".";
                auto parts = mx::split(linear(norm(x, name + "ln_1"), name + "attn.c_attn"), 3, -1);
                for (auto &p : parts)
                    p = mx::transpose(mx::reshape(p, {batch,n,heads,64}), {0,2,1,3});
                auto k = parts[1], v = parts[2];
                if (past.rows) {
                    k = mx::concatenate({cache->keys.at(i), k}, 2);
                    v = mx::concatenate({cache->values.at(i), v}, 2);
                }
                next->keys.push_back(k);
                next->values.push_back(v);
                auto q = vel ? parts[0] : mx::fast::rope(parts[0], 64, false, 10000.f, 1.f, past.rows);
                if (!vel) k = mx::fast::rope(k, 64, false, 10000.f, 1.f, 0);
                auto att = mx::fast::scaled_dot_product_attention(q, k, v, 0.125f / static_cast<float>(i + 1), "causal");
                x = x + linear(mx::reshape(mx::transpose(att, {0,2,1,3}), {batch,n,heads*64}), name + "attn.c_proj");
                auto y = linear(norm(x, name + "ln_2"), name + "mlp.c_fc");
                y = 0.5f * y * (1.f + mx::tanh(0.7978846f * (y + 0.044715f * mx::power(y, array(3)))));
                // Keep the following projections and KV cache in the weight precision.
                x = x + linear(mx::astype(y, x.dtype()), name + "mlp.c_proj");
            }
            auto last = norm(mx::take(x, n - 1, 1), prefix + "ln_f");
            auto output = mx::astype(mx::matmul(last, weights.at("lm_head")), mx::float32);
            if (velocity) {
                auto v = mx::astype(mx::addmm(weights.at("m.vhead.bias"), last,
                                              mx::transpose(weights.at("m.vhead.weight"))), mx::float32);
                mx::eval(output, v);
                velocity->assign(v.data<float>(), v.data<float>() + v.size());
            } else mx::eval(output);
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
class Harmony final : public R66::Model {
    MlxBackend net;
    using Kv = R66::Kv;
    using Tokens = std::vector<int64_t>;
    using Scores = std::vector<float>;
public:
    explicit Harmony(Weights w) : net(std::move(w)) {}
    int layers() const override { return 12; }
    int heads() const override { return 12; }
    int headDim() const override { return 64; }
    int vocabSize() const override { return 56075; }

    // Branches share immutable tensors. Gather only the prefix still in use after a cut.
    void cut(Kv &kv, int rows) override {
        kv.rows = std::max(0, std::min(rows, kv.rows));
        if (!kv.rows) kv.handle.reset();
    }
    bool run(const Kv &past, const Tokens &ids, const Tokens &vel, Kv &out, Scores &logits, Scores &velocity) override {
        std::vector<Kv> next;
        std::vector<Scores> l, v;
        if (!runBranches({&past}, {ids}, {vel}, &next, l, &v)) return false;
        out = std::move(next.front());
        logits = std::move(l.front());
        velocity = std::move(v.front());
        return true;
    }
    bool runBranches(const std::vector<const Kv *> &past, const std::vector<Tokens> &ids,
                     const std::vector<Tokens> &vel, std::vector<Kv> *out,
                     std::vector<Scores> &logits, std::vector<Scores> *velocity) override try {
        const auto count = past.size();
        if (!count || ids.size()!=count || vel.size()!=count || !past.front()) return false;
        State input, next;
        input.rows = past.front()->rows;
        if (input.rows < 0 || input.rows + ids.front().size() > 1024) return false;
        Tokens tokens, levels;
        for (size_t i=0; i<count; ++i) {
            if (!past[i] || past[i]->rows!=input.rows || (input.rows && !past[i]->handle)
                || ids[i].size()!=ids.front().size() || vel[i].size()!=ids[i].size()) return false;
            tokens.insert(tokens.end(), ids[i].begin(), ids[i].end());
            levels.insert(levels.end(), vel[i].begin(), vel[i].end());
        }
        if (input.rows) {
            auto cache = std::make_shared<Cache>();
            for (size_t layer=0; layer<12; ++layer) {
                auto gather = [&](auto member) {
                    std::vector<array> parts;
                    for (auto *p : past) {
                        const auto &a = (static_cast<Cache *>(p->handle.get())->*member).at(layer);
                        parts.push_back(a.shape(2)==input.rows ? a :
                            mx::slice(a,{0,0,0,0},{1,12,input.rows,64}));
                    }
                    return count==1 ? parts.front() : mx::concatenate(parts,0);
                };
                cache->keys.push_back(gather(&Cache::keys));
                cache->values.push_back(gather(&Cache::values));
            }
            input.device = cache;
        }
        Scores l,v;
        if (!net.step(static_cast<int>(count),input,tokens,next,l,&levels,velocity ? &v : nullptr)
            || l.size()!=count*56075 || (velocity && v.size()!=count*16)) return false;
        const auto &cache = static_cast<const Cache &>(*next.device);
        logits.resize(count);
        if (velocity) velocity->resize(count);
        if (out) out->assign(count,{});
        for (size_t i=0; i<count; ++i) {
            logits[i].assign(l.data()+i*56075,l.data()+(i+1)*56075);
            if (velocity) (*velocity)[i].assign(v.data()+i*16,v.data()+(i+1)*16);
            if (!out) continue;
            auto branch = std::make_shared<Cache>();
            int b = static_cast<int>(i);
            auto select = [&](const array &a) {
                return count==1 ? a : mx::slice(a,{b,0,0,0},{b+1,12,next.rows,64});
            };
            for (const auto &a : cache.keys) branch->keys.push_back(select(a));
            for (const auto &a : cache.values) branch->values.push_back(select(a));
            (*out)[i].rows = next.rows;
            (*out)[i].handle = branch;
        }
        return true;
    } catch (const std::exception &e) {
        lastError = e.what();
        return false;
    }
};

auto loadWeights(const char *onnxPath, const char *format) -> Weights {
    const char *backend = std::getenv("VIRTUAL_ORCH_ORT_BACKEND");
    if (!onnxPath || (backend && std::string(backend) == "cpu")) return {};
    try {
        auto path = std::filesystem::path(onnxPath).replace_extension(".mlx.safetensors");
        struct stat info{};
        if (!std::filesystem::exists(path) || stat(onnxPath, &info) || !mx::is_available(mx::Device::gpu)) return {};
        auto [weights, meta] = mx::load_safetensors(path.string(), mx::Device::cpu);
        auto ns = info.st_mtimespec.tv_sec * 1000000000LL + info.st_mtimespec.tv_nsec;
        if (meta.at("format") != format || meta.at("size") != std::to_string(info.st_size)
            || meta.at("mtime_ns") != std::to_string(ns)) return {};
        return std::move(weights);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[mlx] %s\n", e.what());
        return {};
    }
}
} // namespace

auto loadMlxHarmony(const char *path) -> std::unique_ptr<R66::Model> {
    auto weights = loadWeights(path, "harmony-v16");
    if (weights.empty()) return {};
    auto model = std::make_unique<Harmony>(std::move(weights));
    R66::Kv state;
    std::vector<float> logits, velocity;
    if (!model->run({}, {0}, {0}, state, logits, velocity)) return {};
    return model;
}

auto loadMlxModel(const char *onnxPath, size_t expectedVocab) -> std::unique_ptr<Backend> {
    try {
        auto weights = loadWeights(onnxPath, "hybrid-fast-v1");
        if (weights.empty()) return {};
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
auto StreamingKv::loadMlxHarmony(const char *) -> std::unique_ptr<R66::Model> { return {}; }
auto StreamingKv::loadMlxModel(const char *, size_t) -> std::unique_ptr<Backend> { return {}; }
#endif
