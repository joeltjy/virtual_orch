#include "VirtualOrch/reduction/R66OnnxModel.h"

#include "VirtualOrch/OrtEnv.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdio>

namespace R66 {

OnnxModel::OnnxModel() = default;
OnnxModel::~OnnxModel() = default;

auto OnnxModel::init(const std::string &path, std::string &error, int threads, bool allowCuda, int32_t expectedVocab) -> bool {
    session.reset();
    onCuda = false;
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

auto OnnxModel::host(const Kv &kv, std::vector<float> &key, std::vector<float> &value) const -> void {
    if (kv.handle == nullptr) {
        key = kv.key;
        value = kv.value;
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
                            std::vector<std::vector<float>> &logits) -> bool {
    const auto batch = static_cast<int32_t>(pasts.size());
    if (batch == 0)
        return true;
    if (! onCuda)
        return Model::runBranches(pasts, ids, vels, presents, logits);
    const int32_t rows = pasts.front()->rows;
    const auto n = static_cast<int32_t>(ids.front().size());
    for (size_t b = 0; b < pasts.size(); ++b)
        if (pasts[b]->rows != rows || static_cast<int32_t>(ids[b].size()) != n)
            return Model::runBranches(pasts, ids, vels, presents, logits); // uneven: one by one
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
