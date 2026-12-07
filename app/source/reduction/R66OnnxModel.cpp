#include "VirtualOrch/reduction/R66OnnxModel.h"

#include "VirtualOrch/OrtEnv.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace R66 {

/** The device KV path's context: the session (the tensors' memory comes from its CUDA arena) and cudaMemcpy2D. */
struct OnnxModel::Gpu {
    using Memcpy2D = int (*)(void *, size_t, const void *, size_t, size_t, size_t, int);
    static constexpr int kHostToDevice = 1, kDeviceToHost = 2, kDeviceToDevice = 3;
    Gpu(std::shared_ptr<Ort::Session> s, Memcpy2D fn) : session(std::move(s)), allocator(*session, memory), memcpy2D(fn) {}
    std::shared_ptr<Ort::Session> session;
    Ort::MemoryInfo memory{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    Ort::Allocator allocator;
    Memcpy2D memcpy2D;
};

namespace {

/** A call's present_key / present_value in GPU memory: [L][batch][H][rows][D]. */
struct Dev {
    std::shared_ptr<OnnxModel::Gpu> gpu; // first: the tensors go before the session they came from
    Ort::Value key{nullptr};
    Ort::Value value{nullptr};
    int32_t batch = 1, rows = 0;
};
/** Kv::handle on the device path: branch `index` of a call's present. */
struct DevRef {
    std::shared_ptr<Dev> dev;
    int32_t index = 0;
};

/** cudaMemcpy2D from the cudart the CUDA provider already loaded (no link-time CUDA dependency), as StreamingKv. */
auto findMemcpy2D() -> OnnxModel::Gpu::Memcpy2D {
#ifdef __linux__
    for (const char *name: {"libcudart.so.12", "libcudart.so"}) {
        void *lib = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
        if (lib == nullptr)
            lib = dlopen(name, RTLD_NOW);
        if (lib == nullptr)
            continue;
        if (void *fn = dlsym(lib, "cudaMemcpy2D"); fn != nullptr)
            return reinterpret_cast<OnnxModel::Gpu::Memcpy2D>(fn);
    }
#endif
    return nullptr;
}

/**
 * The GPU runs keep the CUDA arena's memory between calls and hand the unused part back every 128th call only. Handing
 * it back after every call (StreamingKv's setting) cost ~6 ms a call (9 -> 3 ms a step at 600 rows; a held chord's
 * top-8 search 69 -> 30 ms, Dec 6 2026); never handing it back lets the arena grow (the KV is a few rows longer every
 * call). VIRTUAL_ORCH_R66_ARENA_SHRINK_EVERY overrides 128 (1 = every call).
 */
auto deviceRunOptions() -> Ort::RunOptions & {
    static Ort::RunOptions keep;
    static Ort::RunOptions shrink = [] {
        Ort::RunOptions o;
        o.AddConfigEntry("memory.enable_memory_arena_shrinkage", "gpu:0");
        return o;
    }();
    static const long every = [] {
        const char *v = std::getenv("VIRTUAL_ORCH_R66_ARENA_SHRINK_EVERY");
        return v != nullptr ? std::max(1L, std::atol(v)) : 128L;
    }();
    static thread_local long calls = 0;
    return ++calls % every == 0 ? shrink : keep;
}

} // namespace

OnnxModel::OnnxModel() = default;
OnnxModel::~OnnxModel() = default;

auto OnnxModel::init(const std::string &path, std::string &error, int threads, bool allowCuda, int32_t expectedVocab) -> bool {
    gpu.reset();
    session.reset();
    onCuda = false;
    deviceNote = allowCuda ? "" : "CUDA not asked for";
#ifdef __linux__
    (void) sharedOrtEnv(); // before the CUDA provider (see StreamingKv::OnnxBackend::init)
    if (allowCuda) try {
        Ort::SessionOptions opts;
        if (threads > 0)
            opts.SetIntraOpNumThreads(threads);
        OrtCUDAProviderOptions cuda{};
        opts.AppendExecutionProvider_CUDA(cuda);
        session = std::make_shared<Ort::Session>(sharedOrtEnv(), path.c_str(), opts);
        onCuda = true;
    } catch (const Ort::Exception &ex) {
        std::fprintf(stderr, "[r66] CUDA unavailable for %s: %s (using the CPU)\n", path.c_str(), ex.what());
        deviceNote = std::string("CUDA unavailable: ") + ex.what();
        session.reset();
    }
#endif
    if (session == nullptr) {
        try {
            Ort::SessionOptions opts;
            if (threads > 0)
                opts.SetIntraOpNumThreads(threads);
            session = std::make_shared<Ort::Session>(sharedOrtEnv(), path.c_str(), opts);
        } catch (const Ort::Exception &ex) {
            error = ex.what();
            return false;
        }
    }
    const Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> in, out;
    for (size_t i = 0; i < session->GetInputCount(); ++i)
        in.emplace_back(session->GetInputNameAllocated(i, allocator).get());
    for (size_t i = 0; i < session->GetOutputCount(); ++i)
        out.emplace_back(session->GetOutputNameAllocated(i, allocator).get());
    if (in != std::vector<std::string>{"input_ids", "vel_ids", "past_key", "past_value"}
        || out != std::vector<std::string>{"logits", "vel_logits", "present_key", "present_value"}) {
        error = path + ": not an R66 export (input_ids, vel_ids, past_key, past_value -> logits, vel_logits, present_*)";
        session.reset();
        return false;
    }
    const auto past = session->GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
    if (past.size() == 5 && past[0] > 0 && past[2] > 0 && past[4] > 0) {
        L = static_cast<int32_t>(past[0]);
        H = static_cast<int32_t>(past[2]);
        D = static_cast<int32_t>(past[4]);
    }
    const auto logits = session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    V = logits.empty() ? 0 : static_cast<int32_t>(logits.back());
    const int32_t want = expectedVocab > 0 ? expectedVocab : vocab();
    if (V != want) {
        error = path + ": vocab " + std::to_string(V) + ", expected " + std::to_string(want);
        session.reset();
        return false;
    }
    gpu.reset();
    if (onCuda && std::getenv("VIRTUAL_ORCH_R66_HOST_KV") == nullptr) {
        if (const auto fn = findMemcpy2D(); fn != nullptr) {
            try {
                gpu = std::make_shared<Gpu>(session, fn);
            } catch (const Ort::Exception &ex) {
                std::fprintf(stderr, "[r66] device KV unavailable for %s: %s (host KV)\n", path.c_str(), ex.what());
            }
        }
    }
    std::fprintf(stderr, "[r66] %s: %s, %s KV\n", path.c_str(), onCuda ? "CUDA" : "CPU", gpu != nullptr ? "device" : "host");
    return true;
}

namespace {
/** A step's present_key / present_value, kept as ORT's own tensors ([L][B][H][R][D]). */
struct Tensors {
    Ort::Value key{nullptr};
    Ort::Value value{nullptr};
};
} // namespace

auto OnnxModel::runRaw(float *key, float *value, size_t count, int32_t batch, int32_t rows, std::vector<int64_t> ids,
                       std::vector<int64_t> vels, int32_t n, std::shared_ptr<void> &present, std::vector<float> &logits,
                       std::vector<float> &velLogits) -> bool {
    if (session == nullptr) {
        lastError = "no session";
        return false;
    }
    if (rows + n > maxRows()) {
        lastError = "context past " + std::to_string(maxRows()) + " rows";
        return false;
    }
    try {
        const auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 2> idShape{batch, n};
        const std::array<int64_t, 5> kvShape{L, batch, H, rows, D};
        static float empty = 0.0f;
        std::array<Ort::Value, 4> inputs{
            Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), idShape.data(), idShape.size()),
            Ort::Value::CreateTensor<int64_t>(mem, vels.data(), vels.size(), idShape.data(), idShape.size()),
            Ort::Value::CreateTensor<float>(mem, count == 0 ? &empty : key, count, kvShape.data(), kvShape.size()),
            Ort::Value::CreateTensor<float>(mem, count == 0 ? &empty : value, count, kvShape.data(), kvShape.size())};
        const std::array<const char *, 4> inNames{"input_ids", "vel_ids", "past_key", "past_value"};
        const std::array<const char *, 4> outNames{"logits", "vel_logits", "present_key", "present_value"};
        auto outputs = session->Run(Ort::RunOptions{nullptr}, inNames.data(), inputs.data(), inputs.size(),
                                    outNames.data(), outNames.size());
        const auto copy = [](Ort::Value &x, std::vector<float> &to) {
            const auto c = x.GetTensorTypeAndShapeInfo().GetElementCount();
            const float *data = x.GetTensorData<float>();
            to.assign(data, data + c);
        };
        copy(outputs[0], logits);
        copy(outputs[1], velLogits);
        auto t = std::make_shared<Tensors>();
        t->key = std::move(outputs[2]);
        t->value = std::move(outputs[3]);
        present = std::move(t);
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

auto OnnxModel::runOnGpu(const std::vector<const Kv *> &pasts, std::vector<int64_t> ids, std::vector<int64_t> vels,
                         int32_t n, std::shared_ptr<void> &out, std::vector<float> &logits,
                         std::vector<float> &velLogits) -> bool {
    const auto batch = static_cast<int32_t>(pasts.size());
    const int32_t rows = pasts.front()->rows;
    if (rows + n > maxRows()) {
        lastError = "context past " + std::to_string(maxRows()) + " rows";
        return false;
    }
    try {
        const auto cpu = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 2> idShape{batch, n};
        const std::array<int64_t, 5> kvShape{L, batch, H, rows, D};
        const size_t blk = static_cast<size_t>(H) * static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(float);
        Ort::IoBinding binding(*session);
        std::vector<Ort::Value> hostInputs;
        hostInputs.reserve(4);
        hostInputs.push_back(Ort::Value::CreateTensor<int64_t>(cpu, ids.data(), ids.size(), idShape.data(), idShape.size()));
        binding.BindInput("input_ids", hostInputs.back());
        hostInputs.push_back(Ort::Value::CreateTensor<int64_t>(cpu, vels.data(), vels.size(), idShape.data(), idShape.size()));
        binding.BindInput("vel_ids", hostInputs.back());
        Ort::Value gatheredKey{nullptr}, gatheredValue{nullptr};
        if (rows == 0) {
            static float empty = 0.0f;
            hostInputs.push_back(Ort::Value::CreateTensor<float>(cpu, &empty, 0, kvShape.data(), kvShape.size()));
            binding.BindInput("past_key", hostInputs.back());
            hostInputs.push_back(Ort::Value::CreateTensor<float>(cpu, &empty, 0, kvShape.data(), kvShape.size()));
            binding.BindInput("past_value", hostInputs.back());
        } else {
            // the pasts already one tensor, in branch order (a batched call's presents fed back): bound as they are
            const auto *first = static_cast<const DevRef *>(pasts.front()->handle.get());
            bool direct = first != nullptr && first->dev->batch == batch && first->dev->rows == rows;
            for (int32_t b = 0; b < batch && direct; ++b) {
                const auto *r = static_cast<const DevRef *>(pasts[static_cast<size_t>(b)]->handle.get());
                direct = r != nullptr && r->dev == first->dev && r->index == b;
            }
            if (direct) {
                binding.BindInput("past_key", first->dev->key);
                binding.BindInput("past_value", first->dev->value);
            } else {
                // gathered on the device: branch b's [H][R][D] block of every layer into slot b (one strided copy each)
                gatheredKey = Ort::Value::CreateTensor<float>(gpu->allocator, kvShape.data(), kvShape.size());
                gatheredValue = Ort::Value::CreateTensor<float>(gpu->allocator, kvShape.data(), kvShape.size());
                for (int32_t b = 0; b < batch; ++b) {
                    const Kv &p = *pasts[static_cast<size_t>(b)];
                    const auto *r = static_cast<const DevRef *>(p.handle.get());
                    for (const bool isKey: {true, false}) {
                        auto *to = static_cast<char *>((isKey ? gatheredKey : gatheredValue).GetTensorMutableRawData())
                                   + static_cast<size_t>(b) * blk;
                        int rc = 0;
                        if (r != nullptr) {
                            const auto &src = isKey ? r->dev->key : r->dev->value;
                            const auto *from = static_cast<const char *>(src.GetTensorRawData()) + static_cast<size_t>(r->index) * blk;
                            rc = gpu->memcpy2D(to, static_cast<size_t>(batch) * blk, from, static_cast<size_t>(r->dev->batch) * blk, blk,
                                               static_cast<size_t>(L), Gpu::kDeviceToDevice);
                        } else {
                            const auto &host = isKey ? p.key : p.value;
                            if (host.size() * sizeof(float) != static_cast<size_t>(L) * blk) {
                                lastError = "past KV has rows but no data";
                                return false;
                            }
                            rc = gpu->memcpy2D(to, static_cast<size_t>(batch) * blk, host.data(), blk, blk,
                                               static_cast<size_t>(L), Gpu::kHostToDevice);
                        }
                        if (rc != 0) {
                            lastError = "cudaMemcpy2D failed (" + std::to_string(rc) + ")";
                            return false;
                        }
                    }
                }
                binding.BindInput("past_key", gatheredKey);
                binding.BindInput("past_value", gatheredValue);
            }
        }
        binding.BindOutput("logits", cpu);
        binding.BindOutput("vel_logits", cpu);
        binding.BindOutput("present_key", gpu->memory);
        binding.BindOutput("present_value", gpu->memory);
        binding.SynchronizeInputs();
        session->Run(deviceRunOptions(), binding);
        binding.SynchronizeOutputs();
        auto outputs = binding.GetOutputValues();
        if (outputs.size() != 4) {
            lastError = "R66: unexpected outputs";
            return false;
        }
        const auto copy = [](Ort::Value &x, std::vector<float> &to) {
            const auto c = x.GetTensorTypeAndShapeInfo().GetElementCount();
            const float *data = x.GetTensorData<float>();
            to.assign(data, data + c);
        };
        copy(outputs[0], logits);
        copy(outputs[1], velLogits);
        auto dev = std::make_shared<Dev>();
        dev->gpu = gpu;
        dev->key = std::move(outputs[2]);
        dev->value = std::move(outputs[3]);
        dev->batch = batch;
        dev->rows = rows + n;
        out = std::move(dev);
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

auto OnnxModel::host(const Kv &kv, std::vector<float> &key, std::vector<float> &value) const -> void {
    if (kv.handle == nullptr) {
        key = kv.key;
        value = kv.value;
        return;
    }
    if (gpu != nullptr) { // branch `index` of a device present, downloaded
        const auto &r = *static_cast<const DevRef *>(kv.handle.get());
        const size_t blk = static_cast<size_t>(H) * static_cast<size_t>(kv.rows) * static_cast<size_t>(D) * sizeof(float);
        for (const bool isKey: {true, false}) {
            auto &to = isKey ? key : value;
            to.resize(static_cast<size_t>(L) * blk / sizeof(float));
            const auto &src = isKey ? r.dev->key : r.dev->value;
            const auto *from = static_cast<const char *>(src.GetTensorRawData()) + static_cast<size_t>(r.index) * blk;
            if (blk > 0)
                (void) gpu->memcpy2D(to.data(), blk, from, static_cast<size_t>(r.dev->batch) * blk, blk, static_cast<size_t>(L),
                                     Gpu::kDeviceToHost);
        }
        return;
    }
    auto &t = *static_cast<Tensors *>(kv.handle.get());
    const auto c = t.key.GetTensorTypeAndShapeInfo().GetElementCount();
    key.assign(t.key.GetTensorData<float>(), t.key.GetTensorData<float>() + c);
    value.assign(t.value.GetTensorData<float>(), t.value.GetTensorData<float>() + c);
}

auto OnnxModel::cut(Kv &kv, int32_t rows) -> void {
    if (rows >= kv.rows)
        return;
    rows = std::max(0, rows);
    if (kv.handle == nullptr) {
        cutRows(kv, *this, rows);
        return;
    }
    if (gpu != nullptr) {
        // the first `rows` rows of every (layer, head) block of the branch, copied on the device into a batch-1 tensor
        const auto &r = *static_cast<const DevRef *>(kv.handle.get());
        if (rows == 0) {
            kv.handle.reset();
            kv.key.clear();
            kv.value.clear();
            kv.rows = 0;
            return;
        }
        const size_t rowBytes = static_cast<size_t>(D) * sizeof(float);
        const size_t srcBlk = static_cast<size_t>(H) * static_cast<size_t>(kv.rows) * rowBytes;
        const size_t dstBlk = static_cast<size_t>(H) * static_cast<size_t>(rows) * rowBytes;
        try {
            const std::array<int64_t, 5> shape{L, 1, H, rows, D};
            auto dev = std::make_shared<Dev>();
            dev->gpu = gpu;
            dev->key = Ort::Value::CreateTensor<float>(gpu->allocator, shape.data(), shape.size());
            dev->value = Ort::Value::CreateTensor<float>(gpu->allocator, shape.data(), shape.size());
            dev->rows = rows;
            bool ok = true;
            for (const bool isKey: {true, false}) {
                const auto &src = isKey ? r.dev->key : r.dev->value;
                auto &dst = isKey ? dev->key : dev->value;
                for (int32_t l = 0; l < L && ok; ++l) {
                    const auto *from = static_cast<const char *>(src.GetTensorRawData())
                                       + (static_cast<size_t>(l) * static_cast<size_t>(r.dev->batch) + static_cast<size_t>(r.index)) * srcBlk;
                    auto *to = static_cast<char *>(dst.GetTensorMutableRawData()) + static_cast<size_t>(l) * dstBlk;
                    ok = gpu->memcpy2D(to, static_cast<size_t>(rows) * rowBytes, from, static_cast<size_t>(kv.rows) * rowBytes,
                                       static_cast<size_t>(rows) * rowBytes, static_cast<size_t>(H), Gpu::kDeviceToDevice) == 0;
                }
            }
            if (ok) {
                kv.handle = std::make_shared<DevRef>(DevRef{std::move(dev), 0});
                kv.key.clear();
                kv.value.clear();
                kv.rows = rows;
                return;
            }
        } catch (const Ort::Exception &) {
        }
        // a failed device copy: through the host
        std::vector<float> k, v;
        host(kv, k, v);
        kv.key = std::move(k);
        kv.value = std::move(v);
        kv.handle.reset();
        cutRows(kv, *this, rows);
        return;
    }
    // the first `rows` rows of every (layer, head) block, copied out of the tensors
    auto &t = *static_cast<Tensors *>(kv.handle.get());
    const auto blocks = static_cast<size_t>(L) * static_cast<size_t>(H);
    const auto d = static_cast<size_t>(D);
    for (auto [from, to]: {std::pair<Ort::Value *, std::vector<float> *>{&t.key, &kv.key}, {&t.value, &kv.value}}) {
        const float *src = from->GetTensorData<float>();
        to->resize(blocks * static_cast<size_t>(rows) * d);
        for (size_t b = 0; b < blocks; ++b)
            std::copy_n(src + b * static_cast<size_t>(kv.rows) * d, static_cast<size_t>(rows) * d,
                        to->data() + b * static_cast<size_t>(rows) * d);
    }
    kv.handle.reset();
    kv.rows = rows;
}

auto OnnxModel::run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
                    std::vector<float> &logits, std::vector<float> &velLogits) -> bool {
    if (gpu != nullptr) {
        std::shared_ptr<void> out;
        if (! runOnGpu({&past}, ids, vels, static_cast<int32_t>(ids.size()), out, logits, velLogits))
            return false;
        present.key.clear();
        present.value.clear();
        present.rows = past.rows + static_cast<int32_t>(ids.size());
        present.handle = std::make_shared<DevRef>(DevRef{std::static_pointer_cast<Dev>(out), 0});
        return true;
    }
    float *k = nullptr, *v = nullptr;
    size_t count = 0;
    if (past.handle != nullptr) { // the previous step's tensors, read in place (ORT does not write its inputs)
        auto &t = *static_cast<Tensors *>(past.handle.get());
        k = t.key.GetTensorMutableData<float>();
        v = t.value.GetTensorMutableData<float>();
        count = t.key.GetTensorTypeAndShapeInfo().GetElementCount();
    } else {
        k = const_cast<float *>(past.key.data());
        v = const_cast<float *>(past.value.data());
        count = past.key.size();
    }
    std::shared_ptr<void> out;
    if (! runRaw(k, v, past.rows > 0 ? count : 0, 1, past.rows, ids, vels, static_cast<int32_t>(ids.size()), out, logits, velLogits))
        return false;
    present.key.clear();
    present.value.clear();
    present.handle = std::move(out);
    present.rows = past.rows + static_cast<int32_t>(ids.size());
    return true;
}

auto OnnxModel::runBranches(const std::vector<const Kv *> &pasts, const std::vector<std::vector<int64_t>> &ids,
                            const std::vector<std::vector<int64_t>> &vels, std::vector<Kv> *presents,
                            std::vector<std::vector<float>> &logits, std::vector<std::vector<float>> *velLogits) -> bool {
    const auto batch = static_cast<int32_t>(pasts.size());
    if (batch == 0)
        return true;
    if (! onCuda)
        return Model::runBranches(pasts, ids, vels, presents, logits, velLogits);
    const int32_t rows = pasts.front()->rows;
    const auto n = static_cast<int32_t>(ids.front().size());
    for (size_t b = 0; b < pasts.size(); ++b)
        if (pasts[b]->rows != rows || static_cast<int32_t>(ids[b].size()) != n)
            return Model::runBranches(pasts, ids, vels, presents, logits, velLogits); // uneven: one by one
    if (gpu != nullptr) {
        std::vector<int64_t> flatIds, flatVels;
        for (int32_t b = 0; b < batch; ++b) {
            flatIds.insert(flatIds.end(), ids[static_cast<size_t>(b)].begin(), ids[static_cast<size_t>(b)].end());
            flatVels.insert(flatVels.end(), vels[static_cast<size_t>(b)].begin(), vels[static_cast<size_t>(b)].end());
        }
        std::shared_ptr<void> out;
        std::vector<float> lg, vl;
        if (! runOnGpu(pasts, std::move(flatIds), std::move(flatVels), n, out, lg, vl))
            return false;
        logits.assign(static_cast<size_t>(batch), {});
        for (int32_t b = 0; b < batch; ++b)
            logits[static_cast<size_t>(b)].assign(lg.begin() + static_cast<std::ptrdiff_t>(b) * V,
                                                  lg.begin() + static_cast<std::ptrdiff_t>(b + 1) * V);
        if (velLogits != nullptr) {
            const auto nv = vl.size() / static_cast<size_t>(batch);
            velLogits->assign(static_cast<size_t>(batch), {});
            for (int32_t b = 0; b < batch; ++b)
                (*velLogits)[static_cast<size_t>(b)].assign(vl.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * nv),
                                                            vl.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b + 1) * nv));
        }
        if (presents != nullptr) {
            const auto dev = std::static_pointer_cast<Dev>(out);
            presents->assign(static_cast<size_t>(batch), {});
            for (int32_t b = 0; b < batch; ++b) {
                auto &p = (*presents)[static_cast<size_t>(b)];
                p.rows = rows + n;
                p.handle = std::make_shared<DevRef>(DevRef{dev, b});
            }
        }
        return true;
    }
    // [L][1][H][R][D] x B -> [L][B][H][R][D]
    const size_t block = static_cast<size_t>(H) * static_cast<size_t>(rows) * static_cast<size_t>(D);
    std::vector<float> key(static_cast<size_t>(L) * static_cast<size_t>(batch) * block);
    std::vector<float> value(key.size());
    std::vector<float> hk, hv;
    for (int32_t b = 0; b < batch; ++b) {
        host(*pasts[static_cast<size_t>(b)], hk, hv);
        for (int32_t l = 0; l < L && block > 0; ++l) {
            const size_t from = static_cast<size_t>(l) * block;
            const size_t to = (static_cast<size_t>(l) * static_cast<size_t>(batch) + static_cast<size_t>(b)) * block;
            std::copy_n(hk.data() + from, block, key.data() + to);
            std::copy_n(hv.data() + from, block, value.data() + to);
        }
    }
    std::vector<int64_t> flatIds, flatVels;
    for (int32_t b = 0; b < batch; ++b) {
        flatIds.insert(flatIds.end(), ids[static_cast<size_t>(b)].begin(), ids[static_cast<size_t>(b)].end());
        flatVels.insert(flatVels.end(), vels[static_cast<size_t>(b)].begin(), vels[static_cast<size_t>(b)].end());
    }
    std::shared_ptr<void> out;
    std::vector<float> lg, vl;
    if (! runRaw(key.data(), value.data(), rows > 0 ? key.size() : 0, batch, rows, std::move(flatIds), std::move(flatVels), n, out, lg, vl))
        return false;
    logits.assign(static_cast<size_t>(batch), {});
    for (int32_t b = 0; b < batch; ++b)
        logits[static_cast<size_t>(b)].assign(lg.begin() + static_cast<std::ptrdiff_t>(b) * V,
                                              lg.begin() + static_cast<std::ptrdiff_t>(b + 1) * V);
    if (velLogits != nullptr) {
        const auto nv = vl.size() / static_cast<size_t>(batch);
        velLogits->assign(static_cast<size_t>(batch), {});
        for (int32_t b = 0; b < batch; ++b)
            (*velLogits)[static_cast<size_t>(b)].assign(vl.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * nv),
                                                        vl.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b + 1) * nv));
    }
    if (presents != nullptr) {
        auto &t = *static_cast<Tensors *>(out.get());
        const float *pk = t.key.GetTensorData<float>();
        const float *pv = t.value.GetTensorData<float>();
        const size_t outBlock = static_cast<size_t>(H) * static_cast<size_t>(rows + n) * static_cast<size_t>(D);
        presents->assign(static_cast<size_t>(batch), {});
        for (int32_t b = 0; b < batch; ++b) {
            auto &p = (*presents)[static_cast<size_t>(b)];
            p.rows = rows + n;
            p.key.resize(static_cast<size_t>(L) * outBlock);
            p.value.resize(p.key.size());
            for (int32_t l = 0; l < L; ++l) {
                const size_t from = (static_cast<size_t>(l) * static_cast<size_t>(batch) + static_cast<size_t>(b)) * outBlock;
                std::copy_n(pk + from, outBlock, p.key.data() + static_cast<size_t>(l) * outBlock);
                std::copy_n(pv + from, outBlock, p.value.data() + static_cast<size_t>(l) * outBlock);
            }
        }
    }
    return true;
}

} // namespace R66
