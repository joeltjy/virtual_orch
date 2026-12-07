#include <cstdio>
#include "VirtualOrch/reduction/StreamingKvCache.h"

#include <cstdlib>

#include "VirtualOrch/OrtEnv.h"

#include <algorithm>
#include <array>
#include <cstring>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace StreamingKv {

namespace {

/** Copy row ranges [0,head) and [from, rows) of every (layer, head) block into a new array. */
auto sliceRows(const std::vector<float> &src, int blocks, int rows, int headDim, int head,
               int tailFrom) -> std::vector<float> {
    const int tail = rows - tailFrom;
    const int newRows = head + tail;
    std::vector<float> out(static_cast<size_t>(blocks) * static_cast<size_t>(newRows)
                           * static_cast<size_t>(headDim));
    for (int b = 0; b < blocks; ++b) {
        const float *from = src.data() + static_cast<size_t>(b) * static_cast<size_t>(rows)
                                             * static_cast<size_t>(headDim);
        float *to = out.data() + static_cast<size_t>(b) * static_cast<size_t>(newRows)
                                     * static_cast<size_t>(headDim);
        std::memcpy(to, from, static_cast<size_t>(head) * static_cast<size_t>(headDim) * sizeof(float));
        std::memcpy(to + static_cast<size_t>(head) * static_cast<size_t>(headDim),
                    from + static_cast<size_t>(tailFrom) * static_cast<size_t>(headDim),
                    static_cast<size_t>(tail) * static_cast<size_t>(headDim) * sizeof(float));
    }
    return out;
}

auto keepHeadAndTail(State &state, const Dims &dims, int head, int tailFrom) -> void {
    if (state.device != nullptr) {
        // null on failure: the next run() sees rows without data and fails
        state.device = state.device->keepRows(head, tailFrom);
        state.rows = head + (state.rows - tailFrom);
        return;
    }
    const int blocks = dims.layers * dims.heads;
    state.key = sliceRows(state.key, blocks, state.rows, dims.headDim, head, tailFrom);
    state.value = sliceRows(state.value, blocks, state.rows, dims.headDim, head, tailFrom);
    state.rows = head + (state.rows - tailFrom);
}

} // namespace

auto cutRows(State &state, const Dims &dims, int keepRows) -> void {
    keepRows = std::clamp(keepRows, 0, state.rows);
    if (keepRows == state.rows)
        return;
    keepHeadAndTail(state, dims, keepRows, state.rows);
}

auto evictForIncoming(State &state, const Dims &dims, int incoming) -> void {
    if (state.rows + incoming <= dims.maxRows)
        return;
    const int keepRecent = std::max(0, dims.maxRows - dims.sinkRows - incoming);
    const int head = std::min(dims.sinkRows, state.rows);
    const int tailFrom = std::max(head, state.rows - keepRecent);
    keepHeadAndTail(state, dims, head, tailFrom);
}

auto tileState(const State &one, const Dims &dims, int batch, BatchState &out) -> bool {
    if (batch <= 0)
        return false;
    if (one.device != nullptr) {
        out.key.clear();
        out.value.clear();
        out.device = one.device->tile(batch);
        out.rows = one.rows;
        out.batch = batch;
        return out.device != nullptr;
    }
    if (one.rows > 0 && one.key.empty())
        return false;
    const size_t layerBlock = static_cast<size_t>(dims.heads) * static_cast<size_t>(one.rows)
                              * static_cast<size_t>(dims.headDim);
    const auto tile = [&](const std::vector<float> &src, std::vector<float> &dst) {
        dst.resize(layerBlock * static_cast<size_t>(dims.layers) * static_cast<size_t>(batch));
        for (int l = 0; l < dims.layers; ++l)
            for (int b = 0; b < batch; ++b)
                std::memcpy(dst.data() + (static_cast<size_t>(l) * static_cast<size_t>(batch) + static_cast<size_t>(b)) * layerBlock,
                            src.data() + static_cast<size_t>(l) * layerBlock, layerBlock * sizeof(float));
    };
    tile(one.key, out.key);
    tile(one.value, out.value);
    out.device = nullptr;
    out.rows = one.rows;
    out.batch = batch;
    return true;
}

auto evictBatchForIncoming(BatchState &state, const Dims &dims, int incoming) -> void {
    if (state.rows + incoming <= dims.maxRows)
        return;
    const int keepRecent = std::max(0, dims.maxRows - dims.sinkRows - incoming);
    const int head = std::min(dims.sinkRows, state.rows);
    const int tailFrom = std::max(head, state.rows - keepRecent);
    if (state.device != nullptr) {
        // null on failure: the next runBatched() sees rows without data and fails
        state.device = state.device->keepRows(head, tailFrom);
        state.rows = head + (state.rows - tailFrom);
        return;
    }
    const int blocks = dims.layers * state.batch * dims.heads;
    state.key = sliceRows(state.key, blocks, state.rows, dims.headDim, head, tailFrom);
    state.value = sliceRows(state.value, blocks, state.rows, dims.headDim, head, tailFrom);
    state.rows = head + (state.rows - tailFrom);
}

CommittedScratchCache::CommittedScratchCache(Backend &backendIn, int chunkTokens)
    : backend(backendIn), dims(backendIn.dims()), chunk(std::max(1, chunkTokens)) {}

auto CommittedScratchCache::reset() -> void {
    c = {};
    cFed.clear();
    cLogits.clear();
    ++cVersion;
    w = {};
    wFed.clear();
    wLogits.clear();
    wValid = false;
    failed = false;
}

auto CommittedScratchCache::feed(State &cache, std::vector<float> &logits,
                                 const std::vector<int32_t> &tokens, size_t from, size_t to)
    -> bool {
    for (size_t pos = from; pos < to;) {
        const size_t n = std::min(static_cast<size_t>(chunk), to - pos);
        evictForIncoming(cache, dims, static_cast<int>(n));
        std::vector<int64_t> ids(tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                                 tokens.begin() + static_cast<std::ptrdiff_t>(pos + n));
        State present;
        std::vector<float> last;
        ++calls;
        if (! backend.run(cache, ids, present, last))
            return false;
        fedTotal += n;
        cache = std::move(present);
        logits = std::move(last);
        pos += n;
    }
    return true;
}

auto CommittedScratchCache::logitsAfter(const std::vector<int32_t> &desired, size_t committedLen)
    -> const std::vector<float> & {
    failed = false;
    if (desired.empty())
        return empty;
    committedLen = std::min(committedLen, desired.size());

    // 1. The committed prefix must still be what C was computed from.
    const bool prefixOk =
        cFed.size() <= committedLen
        && std::equal(cFed.begin(), cFed.end(), desired.begin());
    if (! prefixOk) {
        // 1b. Roll back to the common prefix (minus one token, fed again for its logits) when the tokens to drop
        // are all among C's newest rows; else rebuild.
        bool rolled = false;
        if (rollbackOnMismatch && ! cFed.empty()) {
            size_t common = 0;
            const size_t limit = std::min(cFed.size(), committedLen);
            while (common < limit && cFed[common] == desired[common])
                ++common;
            const bool evicted = cFed.size() > static_cast<size_t>(c.rows);
            const size_t keep = common > 0 ? common - 1 : 0;
            const size_t drop = cFed.size() - keep;
            const int minRows = evicted ? std::min(dims.sinkRows, c.rows) : 0;
            const bool tailHasThem = static_cast<int64_t>(drop) <= static_cast<int64_t>(c.rows - minRows);
            const bool evictedPartIntact = ! evicted || keep >= cFed.size() - static_cast<size_t>(c.rows - minRows);
            if (keep > 0 && tailHasThem && evictedPartIntact) {
                cutRows(c, dims, c.rows - static_cast<int>(drop));
                cFed.resize(keep);
                cLogits.clear();
                ++cVersion;
                wValid = false;
                ++rollbackCount;
                rolled = true;
            }
        }
        if (! rolled) {
            ++rebuildCount;
            reset();
        }
    }

    // 2a. Newly committed tokens already in W: C = W cut to them (no feeding).
    if (reuseScratchOnCommit && cFed.size() < committedLen && wValid && wVersion == cVersion) {
        const size_t n = committedLen - cFed.size();
        const bool headMatches = n <= wFed.size()
                                 && std::equal(wFed.begin(), wFed.begin() + static_cast<std::ptrdiff_t>(n),
                                               desired.begin() + static_cast<std::ptrdiff_t>(cFed.size()));
        const bool noEviction = w.rows == c.rows + static_cast<int>(wFed.size());
        const bool logitsKnown = n == wFed.size() || desired.size() > committedLen;
        if (headMatches && noEviction && logitsKnown) {
            const bool all = n == wFed.size();
            State cut = w;
            cutRows(cut, dims, c.rows + static_cast<int>(n));
            c = std::move(cut);
            cFed.insert(cFed.end(), wFed.begin(), wFed.begin() + static_cast<std::ptrdiff_t>(n));
            wFed.erase(wFed.begin(), wFed.begin() + static_cast<std::ptrdiff_t>(n));
            if (all)
                cLogits = wLogits;
            ++cVersion;
            wVersion = cVersion; // W = C + the rest of wFed, still
            wValid = ! wFed.empty() || all;
            if (all) {
                w = c;
                wFed.clear();
            }
        }
    }

    // 2. Advance C over the newly committed tokens.
    if (cFed.size() < committedLen) {
        if (! feed(c, cLogits, desired, cFed.size(), committedLen)) {
            reset();
            failed = true;
            return empty;
        }
        cFed.insert(cFed.end(), desired.begin() + static_cast<std::ptrdiff_t>(cFed.size()),
                    desired.begin() + static_cast<std::ptrdiff_t>(committedLen));
        ++cVersion;
        wValid = false;
    }

    // 3. The scratch tail goes on top of C, into W.
    const size_t scratchLen = desired.size() - committedLen;
    if (scratchLen == 0)
        return cLogits;

    const auto scratchBegin = desired.begin() + static_cast<std::ptrdiff_t>(committedLen);
    const bool reuse = wValid && wVersion == cVersion && wFed.size() <= scratchLen
                       && std::equal(wFed.begin(), wFed.end(), scratchBegin);
    if (! reuse) {
        w = c;
        wFed.clear();
        wLogits = cLogits;
        wValid = true;
        wVersion = cVersion;
    }
    if (wFed.size() < scratchLen) {
        const size_t from = committedLen + wFed.size();
        if (! feed(w, wLogits, desired, from, desired.size())) {
            failed = true;
            wValid = false;
            return empty;
        }
        wFed.assign(scratchBegin, desired.end());
    }
    return wLogits;
}

auto CommittedScratchCache::stateAfter(const std::vector<int32_t> &desired, size_t committedLen)
    -> const State * {
    const auto &logits = logitsAfter(desired, committedLen);
    if (logits.empty())
        return nullptr;
    return desired.size() > std::min(committedLen, desired.size()) ? &w : &c;
}

// ---- ONNX backend ----

/** What the device states need: the session (their memory comes from its CUDA arena) and cudart. */
struct OnnxBackend::CudaContext {
    using Memcpy2D = int (*)(void *, size_t, const void *, size_t, size_t, size_t, int);
    static constexpr int kDeviceToDevice = 3; // cudaMemcpyDeviceToDevice

    CudaContext(std::shared_ptr<Ort::Session> sessionIn, Memcpy2D memcpy2DIn, const Dims &dimsIn)
        : session(std::move(sessionIn)), allocator(*session, memory), memcpy2D(memcpy2DIn),
          dims(dimsIn) {}

    std::shared_ptr<Ort::Session> session;
    Ort::MemoryInfo memory{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    Ort::Allocator allocator;
    Memcpy2D memcpy2D;
    Dims dims;
};

namespace {

/** present_key / present_value of one run, left in GPU memory: [layers, batch, heads, rows, dim]. */
class CudaKv final : public DeviceKv {
public:
    CudaKv(std::shared_ptr<OnnxBackend::CudaContext> contextIn, Ort::Value keyIn,
           Ort::Value valueIn, int rowsIn, int batchIn = 1)
        : context(std::move(contextIn)), key(std::move(keyIn)), value(std::move(valueIn)),
          rows(rowsIn), batch(batchIn) {}

    [[nodiscard]] auto keepRows(int head, int tailFrom) const
        -> std::shared_ptr<const DeviceKv> override {
        const auto &d = context->dims;
        const int tail = rows - tailFrom;
        const int newRows = head + tail;
        const std::array<int64_t, 5> shape{d.layers, batch, d.heads, newRows, d.headDim};
        const auto blocks = static_cast<size_t>(d.layers) * static_cast<size_t>(batch) * static_cast<size_t>(d.heads);
        const size_t rowBytes = static_cast<size_t>(d.headDim) * sizeof(float);
        try {
            auto newKey = Ort::Value::CreateTensor<float>(context->allocator, shape.data(), shape.size());
            auto newValue = Ort::Value::CreateTensor<float>(context->allocator, shape.data(), shape.size());
            // one strided copy per range: `blocks` rows of `rows` (source) / `newRows` (target)
            const auto copy = [&](const Ort::Value &src, Ort::Value &dst) {
                const auto *from = static_cast<const char *>(src.GetTensorRawData());
                auto *to = static_cast<char *>(dst.GetTensorMutableRawData());
                const size_t srcPitch = static_cast<size_t>(rows) * rowBytes;
                const size_t dstPitch = static_cast<size_t>(newRows) * rowBytes;
                bool ok = true;
                if (head > 0)
                    ok = ok && context->memcpy2D(to, dstPitch, from, srcPitch,
                                                 static_cast<size_t>(head) * rowBytes, blocks,
                                                 OnnxBackend::CudaContext::kDeviceToDevice) == 0;
                if (tail > 0)
                    ok = ok && context->memcpy2D(to + static_cast<size_t>(head) * rowBytes, dstPitch,
                                                 from + static_cast<size_t>(tailFrom) * rowBytes, srcPitch,
                                                 static_cast<size_t>(tail) * rowBytes, blocks,
                                                 OnnxBackend::CudaContext::kDeviceToDevice) == 0;
                return ok;
            };
            if (! copy(key, newKey) || ! copy(value, newValue))
                return nullptr;
            return std::make_shared<CudaKv>(context, std::move(newKey), std::move(newValue), newRows, batch);
        } catch (const Ort::Exception &) {
            return nullptr;
        }
    }

    [[nodiscard]] auto tile(int n) const -> std::shared_ptr<const DeviceKv> override {
        if (batch != 1 || n <= 0)
            return nullptr;
        const auto &d = context->dims;
        const std::array<int64_t, 5> shape{d.layers, n, d.heads, rows, d.headDim};
        // one layer's [heads][rows][dim] block, copied to branch b of every layer in one strided copy
        const size_t blockBytes = static_cast<size_t>(d.heads) * static_cast<size_t>(rows)
                                  * static_cast<size_t>(d.headDim) * sizeof(float);
        try {
            auto newKey = Ort::Value::CreateTensor<float>(context->allocator, shape.data(), shape.size());
            auto newValue = Ort::Value::CreateTensor<float>(context->allocator, shape.data(), shape.size());
            const auto copy = [&](const Ort::Value &src, Ort::Value &dst) {
                if (blockBytes == 0)
                    return true;
                const auto *from = static_cast<const char *>(src.GetTensorRawData());
                auto *to = static_cast<char *>(dst.GetTensorMutableRawData());
                for (int b = 0; b < n; ++b)
                    if (context->memcpy2D(to + static_cast<size_t>(b) * blockBytes, static_cast<size_t>(n) * blockBytes,
                                          from, blockBytes, blockBytes, static_cast<size_t>(d.layers),
                                          OnnxBackend::CudaContext::kDeviceToDevice) != 0)
                        return false;
                return true;
            };
            if (! copy(key, newKey) || ! copy(value, newValue))
                return nullptr;
            return std::make_shared<CudaKv>(context, std::move(newKey), std::move(newValue), rows, n);
        } catch (const Ort::Exception &) {
            return nullptr;
        }
    }

    // context first: the tensors are freed before the session they came from
    std::shared_ptr<OnnxBackend::CudaContext> context;
    Ort::Value key;
    Ort::Value value;
    int rows;
    int batch;
};

/** cudaMemcpy2D from the cudart the CUDA provider already loaded (no link-time CUDA dependency). */
auto findMemcpy2D() -> OnnxBackend::CudaContext::Memcpy2D {
#ifdef __linux__
    for (const char *name: {"libcudart.so.12", "libcudart.so"}) {
        void *lib = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
        if (lib == nullptr)
            lib = dlopen(name, RTLD_NOW);
        if (lib == nullptr)
            continue;
        if (void *fn = dlsym(lib, "cudaMemcpy2D"); fn != nullptr)
            return reinterpret_cast<OnnxBackend::CudaContext::Memcpy2D>(fn);
    }
#endif
    return nullptr;
}

// Keep CPU outputs alive so the next inference can borrow their storage directly.
struct HostKv final : DeviceKv {
    std::shared_ptr<Ort::Session> session;
    Ort::Value key;
    Ort::Value value;

    HostKv(std::shared_ptr<Ort::Session> owner, Ort::Value k, Ort::Value v)
        : session(std::move(owner)), key(std::move(k)), value(std::move(v)) {}

    auto keepRows(int head, int tailFrom) const -> std::shared_ptr<const DeviceKv> override {
        auto shape = key.GetTensorTypeAndShapeInfo().GetShape();
        const auto rows = shape[3];
        const auto tail = rows - tailFrom;
        const auto width = shape[4];
        const auto blocks = shape[0] * shape[1] * shape[2];
        shape[3] = head + tail;
        return transform(shape, [&](const float *src, float *dst) {
            for (int64_t block = 0; block < blocks; ++block) {
                const auto *from = src + block * rows * width;
                auto *to = dst + block * shape[3] * width;
                std::copy_n(from, head * width, to);
                std::copy_n(from + tailFrom * width, tail * width, to + head * width);
            }
        });
    }

    auto tile(int batch) const -> std::shared_ptr<const DeviceKv> override {
        auto shape = key.GetTensorTypeAndShapeInfo().GetShape();
        const auto layerSize = shape[2] * shape[3] * shape[4];
        shape[1] = batch;
        return transform(shape, [&](const float *src, float *dst) {
            for (int64_t layer = 0; layer < shape[0]; ++layer)
                for (int branch = 0; branch < batch; ++branch)
                    std::copy_n(src + layer * layerSize, layerSize,
                                dst + (layer * batch + branch) * layerSize);
        });
    }

private:
    template <typename Copy>
    auto transform(const std::vector<int64_t> &shape, Copy copy) const -> std::shared_ptr<const DeviceKv> {
        try {
            Ort::AllocatorWithDefaultOptions allocator;
            auto k = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
            auto v = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
            if (shape[3] > 0) {
                copy(key.GetTensorData<float>(), k.GetTensorMutableData<float>());
                copy(value.GetTensorData<float>(), v.GetTensorMutableData<float>());
            }
            return std::make_shared<HostKv>(session, std::move(k), std::move(v));
        } catch (const Ort::Exception &) {
            return nullptr;
        }
    }
};

auto reuseHostKv() -> bool {
#if defined(__APPLE__) && defined(__aarch64__)
    static const bool enabled = std::getenv("VIRTUAL_ORCH_COPY_HOST_KV") == nullptr;
    return enabled;
#else
    return false;
#endif
}

template <typename Kv>
auto storeHostKv(Kv &present, const std::shared_ptr<Ort::Session> &session,
                 Ort::Value key, Ort::Value value) -> void {
    if (reuseHostKv()) {
        present.key.clear();
        present.value.clear();
        present.device = std::make_shared<HostKv>(session, std::move(key), std::move(value));
        return;
    }
    present.device.reset();
    const auto copy = [](const Ort::Value &tensor, std::vector<float> &out) {
        const auto *data = tensor.GetTensorData<float>();
        out.assign(data, data + tensor.GetTensorTypeAndShapeInfo().GetElementCount());
    };
    copy(key, present.key);
    copy(value, present.value);
}

/** Rows with no data behind them (a failed device slice, or a foreign state). */
auto missingData(const State &past, const Dims &d) -> bool {
    const auto expected = static_cast<size_t>(d.layers) * static_cast<size_t>(d.heads)
                          * static_cast<size_t>(past.rows) * static_cast<size_t>(d.headDim);
    return past.device == nullptr && (past.key.size() != expected || past.value.size() != expected);
}

} // namespace

auto OnnxBackend::init(const char *modelPath, std::string &error) -> bool {
    session.reset();
    cuda.reset();
    bool onCuda = false;
    onCudaSession = false;
    deviceNote.clear();
    const auto tryCreate = [&](Ort::SessionOptions &opts) {
        session = std::make_shared<Ort::Session>(sharedOrtEnv(), modelPath, opts);
    };
#ifdef __linux__
    // The ORT environment (its default logger) must exist before the CUDA provider is appended,
    // or the first session of the process fails over to the CPU.
    (void) sharedOrtEnv();
    try {
        Ort::SessionOptions cudaOptions;
        OrtCUDAProviderOptions cudaProvider{};
        cudaOptions.AppendExecutionProvider_CUDA(cudaProvider);
        tryCreate(cudaOptions);
        onCuda = true;
    } catch (const Ort::Exception &ex) {
        std::fprintf(stderr, "[kv] CUDA unavailable for %s: %s (using the CPU)\n", modelPath, ex.what());
        deviceNote = std::string("CUDA unavailable: ") + ex.what();
        session.reset();
    }
#endif
    if (session == nullptr) {
        try {
            Ort::SessionOptions cpuOptions;
            tryCreate(cpuOptions);
        } catch (const Ort::Exception &ex) {
            error = ex.what();
            session.reset();
            return false;
        }
    }

    inputNames.clear();
    outputNames.clear();
    const Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < session->GetInputCount(); ++i)
        inputNames.emplace_back(session->GetInputNameAllocated(i, allocator).get());
    for (size_t i = 0; i < session->GetOutputCount(); ++i)
        outputNames.emplace_back(session->GetOutputNameAllocated(i, allocator).get());
    const auto has = [](const std::vector<std::string> &names, const char *name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    if (! has(inputNames, "input_ids") || ! has(inputNames, "past_key")
        || ! has(inputNames, "past_value") || ! has(outputNames, "logits")
        || ! has(outputNames, "present_key") || ! has(outputNames, "present_value")) {
        error = "not a KV export (needs input_ids, past_key, past_value -> logits, present_*)";
        session.reset();
        return false;
    }

    hasPositionIds = has(inputNames, "position_ids");

    const auto pastIndex = static_cast<size_t>(
        std::find(inputNames.begin(), inputNames.end(), "past_key") - inputNames.begin());
    const auto pastShape = session->GetInputTypeInfo(pastIndex).GetTensorTypeAndShapeInfo().GetShape();
    if (pastShape.size() == 5 && pastShape[0] > 0 && pastShape[2] > 0 && pastShape[4] > 0) {
        dimsValue.layers = static_cast<int>(pastShape[0]);
        dimsValue.heads = static_cast<int>(pastShape[2]);
        dimsValue.headDim = static_cast<int>(pastShape[4]);
    }
    const auto logitsIndex = static_cast<size_t>(
        std::find(outputNames.begin(), outputNames.end(), "logits") - outputNames.begin());
    const auto logitShape =
        session->GetOutputTypeInfo(logitsIndex).GetTensorTypeAndShapeInfo().GetShape();
    vocab = (! logitShape.empty() && logitShape.back() > 0) ? static_cast<size_t>(logitShape.back()) : 0;

    if (onCuda) {
        if (const auto memcpy2D = findMemcpy2D(); memcpy2D != nullptr) {
            try {
                cuda = std::make_shared<CudaContext>(session, memcpy2D, dimsValue);
            } catch (const Ort::Exception &ex) {
                std::fprintf(stderr, "[kv] device KV unavailable for %s: %s (host KV path)\n", modelPath, ex.what());
                cuda.reset(); // host KV path on the CUDA session
            }
        } else {
            std::fprintf(stderr, "[kv] cudaMemcpy2D not found for %s (host KV path)\n", modelPath);
        }
    }
    onCudaSession = onCuda;
#ifndef __linux__
    deviceNote = "no CUDA build on this platform";
#endif
    std::fprintf(stderr, "[kv] %s: %s, %s KV\n", modelPath, onCuda ? "CUDA" : "CPU",
                 cuda != nullptr ? "device" : "host");
    return true;
}

/**
 * Run options for the GPU runs: unless VIRTUAL_ORCH_KV_ARENA_KEEP is set, the CUDA arena hands its unused
 * memory back after each run. Its KV states are a few rows longer every call, so a freed block is just too
 * small for the next request; the arena kept growing (Hybrid v1.1's batched precompute: ~1 GB a minute,
 * 15 of 16 GB) instead of reusing it.
 */
static auto deviceRunOptions() -> Ort::RunOptions & {
    static Ort::RunOptions options = [] {
        Ort::RunOptions o;
        if (std::getenv("VIRTUAL_ORCH_KV_ARENA_KEEP") == nullptr)
            o.AddConfigEntry("memory.enable_memory_arena_shrinkage", "gpu:0");
        return o;
    }();
    return options;
}

auto OnnxBackend::run(const State &past, const std::vector<int64_t> &ids, State &present,
                      std::vector<float> &lastLogits) -> bool {
    if (session == nullptr || ids.empty())
        return false;
    if (missingData(past, dimsValue)) {
        lastError = "past KV has rows but no data";
        return false;
    }
    const bool compatible = cuda != nullptr ? dynamic_cast<const CudaKv *>(past.device.get()) != nullptr
                                            : dynamic_cast<const HostKv *>(past.device.get()) != nullptr;
    if (past.device != nullptr && ! compatible) {
        lastError = "past KV belongs to another backend";
        return false;
    }
    return cuda != nullptr ? runOnDevice(past, ids, present, lastLogits)
                           : runOnHost(past, ids, present, lastLogits);
}

/**
 * The KV state stays on the GPU: past_* are bound from the previous run's device tensors and
 * present_* are left where ORT computes them; only the ids go in and the logits come out.
 */
auto OnnxBackend::runOnDevice(const State &past, const std::vector<int64_t> &ids, State &present,
                              std::vector<float> &lastLogits) -> bool {
    try {
        std::vector<int64_t> idsCopy = ids;
        const std::array<int64_t, 2> idsShape{1, static_cast<int64_t>(idsCopy.size())};
        std::vector<int64_t> positions(idsCopy.size());
        for (size_t i = 0; i < positions.size(); ++i)
            positions[i] = static_cast<int64_t>(past.rows) + static_cast<int64_t>(i);
        const std::array<int64_t, 5> pastShape{dimsValue.layers, 1, dimsValue.heads, past.rows,
                                               dimsValue.headDim};
        static float emptyData = 0.0f;
        const auto *pastDevice = static_cast<const CudaKv *>(past.device.get());

        // host inputs (ids, positions, and a host or empty past) are copied in by ORT
        std::vector<Ort::Value> hostInputs;
        Ort::IoBinding binding(*session);
        for (const auto &name: inputNames) {
            if (name == "input_ids" || name == "position_ids") {
                auto &data = name == "input_ids" ? idsCopy : positions;
                hostInputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, data.data(), data.size(), idsShape.data(), idsShape.size()));
                binding.BindInput(name.c_str(), hostInputs.back());
            } else if (name == "past_key" || name == "past_value") {
                const bool isKey = name == "past_key";
                if (pastDevice != nullptr) {
                    binding.BindInput(name.c_str(), isKey ? pastDevice->key : pastDevice->value);
                } else {
                    const auto &host = isKey ? past.key : past.value;
                    auto *ptr = const_cast<float *>(host.empty() ? &emptyData : host.data());
                    hostInputs.push_back(Ort::Value::CreateTensor<float>(
                        memoryInfo, ptr, host.size(), pastShape.data(), pastShape.size()));
                    binding.BindInput(name.c_str(), hostInputs.back());
                }
            } else {
                lastError = "unexpected input " + name;
                return false;
            }
        }
        const std::array<const char *, 3> bound{"logits", "present_key", "present_value"};
        binding.BindOutput(bound[0], memoryInfo);
        binding.BindOutput(bound[1], cuda->memory);
        binding.BindOutput(bound[2], cuda->memory);

        binding.SynchronizeInputs();
        session->Run(deviceRunOptions(), binding);
        binding.SynchronizeOutputs();
        auto outputs = binding.GetOutputValues();
        if (outputs.size() != bound.size())
            return false;

        const auto logitShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (logitShape.size() != 3 || logitShape[2] <= 0 || logitShape[1] <= 0)
            return false;
        const auto v = static_cast<size_t>(logitShape[2]);
        const float *row = outputs[0].GetTensorData<float>() + static_cast<size_t>(logitShape[1] - 1) * v;
        lastLogits.assign(row, row + v);

        const auto kvShape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
        if (kvShape.size() != 5)
            return false;
        present.key.clear();
        present.value.clear();
        present.rows = static_cast<int>(kvShape[3]);
        present.device = std::make_shared<CudaKv>(cuda, std::move(outputs[1]), std::move(outputs[2]),
                                                  present.rows);
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

auto OnnxBackend::runOnHost(const State &past, const std::vector<int64_t> &ids, State &present,
                            std::vector<float> &lastLogits) -> bool {
    try {
        std::vector<int64_t> idsCopy = ids;
        const std::array<int64_t, 2> idsShape{1, static_cast<int64_t>(idsCopy.size())};
        std::vector<int64_t> positions(idsCopy.size());
        for (size_t i = 0; i < positions.size(); ++i)
            positions[i] = static_cast<int64_t>(past.rows) + static_cast<int64_t>(i);
        const std::array<int64_t, 5> pastShape{dimsValue.layers, 1, dimsValue.heads, past.rows,
                                               dimsValue.headDim};
        static float emptyData = 0.0f;
        auto *keyPtr = const_cast<float *>(past.key.empty() ? &emptyData : past.key.data());
        auto *valuePtr = const_cast<float *>(past.value.empty() ? &emptyData : past.value.data());

        const auto *host = static_cast<const HostKv *>(past.device.get());
        if (host != nullptr && past.rows > 0) {
            keyPtr = const_cast<float *>(host->key.GetTensorData<float>());
            valuePtr = const_cast<float *>(host->value.GetTensorData<float>());
        }
        const auto count = static_cast<size_t>(dimsValue.layers * pastShape[1] * dimsValue.heads
                                               * past.rows * dimsValue.headDim);
        std::vector<Ort::Value> inputs;
        std::vector<const char *> inputNamePtrs;
        for (const auto &name: inputNames) {
            inputNamePtrs.push_back(name.c_str());
            if (name == "input_ids")
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, idsCopy.data(), idsCopy.size(), idsShape.data(), idsShape.size()));
            else if (name == "position_ids")
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, positions.data(), positions.size(), idsShape.data(), idsShape.size()));
            else if (name == "past_key")
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memoryInfo, keyPtr, count, pastShape.data(), pastShape.size()));
            else if (name == "past_value")
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memoryInfo, valuePtr, count, pastShape.data(), pastShape.size()));
            else {
                lastError = "unexpected input " + name;
                return false;
            }
        }
        std::vector<const char *> outputNamePtrs;
        for (const auto &name: outputNames)
            outputNamePtrs.push_back(name.c_str());

        auto outputs = session->Run(Ort::RunOptions{nullptr}, inputNamePtrs.data(), inputs.data(),
                                    inputs.size(), outputNamePtrs.data(), outputNamePtrs.size());
        Ort::Value key{nullptr}, value{nullptr};
        for (size_t i = 0; i < outputNames.size(); ++i) {
            const auto &name = outputNames[i];
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            const float *data = outputs[i].GetTensorData<float>();
            if (name == "logits") {
                if (shape.size() != 3 || shape[2] <= 0 || shape[1] <= 0)
                    return false;
                const auto v = static_cast<size_t>(shape[2]);
                const float *row = data + static_cast<size_t>(shape[1] - 1) * v;
                lastLogits.assign(row, row + v);
            } else if (name == "present_key") {
                if (shape.size() != 5)
                    return false;
                present.rows = static_cast<int>(shape[3]);
                key = std::move(outputs[i]);
            } else if (name == "present_value") {
                value = std::move(outputs[i]);
            }
        }
        storeHostKv(present, session, std::move(key), std::move(value));
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

auto OnnxBackend::runBatched(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                             std::vector<float> &logits) -> bool {
    if (session == nullptr || ids.empty() || past.batch <= 0 || ids.size() % static_cast<size_t>(past.batch) != 0)
        return false;
    const auto expected = static_cast<size_t>(dimsValue.layers) * static_cast<size_t>(past.batch)
                          * static_cast<size_t>(dimsValue.heads) * static_cast<size_t>(past.rows)
                          * static_cast<size_t>(dimsValue.headDim);
    if (past.device == nullptr && (past.key.size() != expected || past.value.size() != expected)) {
        lastError = "past batch KV has rows but no data";
        return false;
    }
    if (cuda != nullptr)
        return runBatchedOnDevice(past, ids, present, logits);
    if (past.device != nullptr && dynamic_cast<const HostKv *>(past.device.get()) == nullptr) {
        lastError = "past batch KV is on a device this session cannot read";
        return false;
    }
    try {
        std::vector<int64_t> idsCopy = ids;
        const auto batch = static_cast<int64_t>(past.batch);
        const auto perBranch = static_cast<int64_t>(ids.size()) / batch;
        const std::array<int64_t, 2> idsShape{batch, perBranch};
        std::vector<int64_t> positions(ids.size());
        for (size_t i = 0; i < positions.size(); ++i)
            positions[i] = static_cast<int64_t>(past.rows) + static_cast<int64_t>(i % static_cast<size_t>(perBranch));
        const std::array<int64_t, 5> pastShape{dimsValue.layers, batch, dimsValue.heads, past.rows,
                                               dimsValue.headDim};
        static float emptyData = 0.0f;
        auto *keyPtr = const_cast<float *>(past.key.empty() ? &emptyData : past.key.data());
        auto *valuePtr = const_cast<float *>(past.value.empty() ? &emptyData : past.value.data());
        const auto *host = static_cast<const HostKv *>(past.device.get());
        if (host != nullptr && past.rows > 0) {
            keyPtr = const_cast<float *>(host->key.GetTensorData<float>());
            valuePtr = const_cast<float *>(host->value.GetTensorData<float>());
        }
        const auto count = static_cast<size_t>(dimsValue.layers * pastShape[1] * dimsValue.heads
                                               * past.rows * dimsValue.headDim);
        std::vector<Ort::Value> inputs;
        std::vector<const char *> inputNamePtrs;
        for (const auto &name: inputNames) {
            inputNamePtrs.push_back(name.c_str());
            if (name == "input_ids")
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, idsCopy.data(), idsCopy.size(), idsShape.data(), idsShape.size()));
            else if (name == "position_ids")
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, positions.data(), positions.size(), idsShape.data(), idsShape.size()));
            else if (name == "past_key")
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memoryInfo, keyPtr, count, pastShape.data(), pastShape.size()));
            else if (name == "past_value")
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memoryInfo, valuePtr, count, pastShape.data(), pastShape.size()));
            else {
                lastError = "unexpected input " + name;
                return false;
            }
        }
        std::vector<const char *> outputNamePtrs;
        for (const auto &name: outputNames)
            outputNamePtrs.push_back(name.c_str());
        auto outputs = session->Run(Ort::RunOptions{nullptr}, inputNamePtrs.data(), inputs.data(),
                                    inputs.size(), outputNamePtrs.data(), outputNamePtrs.size());
        Ort::Value key{nullptr}, value{nullptr};
        for (size_t i = 0; i < outputNames.size(); ++i) {
            const auto &name = outputNames[i];
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            const float *data = outputs[i].GetTensorData<float>();
            if (name == "logits") {
                if (shape.size() != 3 || shape[0] != batch || shape[1] <= 0 || shape[2] <= 0)
                    return false;
                const auto v = static_cast<size_t>(shape[2]);
                const auto n = static_cast<size_t>(shape[1]);
                logits.resize(static_cast<size_t>(batch) * v);
                for (size_t b = 0; b < static_cast<size_t>(batch); ++b) {
                    const float *row = data + (b * n + (n - 1)) * v;
                    std::copy(row, row + v, logits.begin() + static_cast<std::ptrdiff_t>(b * v));
                }
            } else if (name == "present_key") {
                if (shape.size() != 5 || shape[1] != batch)
                    return false;
                present.rows = static_cast<int>(shape[3]);
                present.batch = static_cast<int>(batch);
                key = std::move(outputs[i]);
            } else if (name == "present_value") {
                value = std::move(outputs[i]);
            }
        }
        storeHostKv(present, session, std::move(key), std::move(value));
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

/**
 * runBatched with the KV on the GPU (as runOnDevice): past_* bound from a tiled device state (or a
 * host one, copied in by ORT), present_* left on the GPU, only each branch's last logits come out.
 */
auto OnnxBackend::runBatchedOnDevice(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                                     std::vector<float> &logits) -> bool {
    const auto *pastDevice = dynamic_cast<const CudaKv *>(past.device.get());
    if (past.device != nullptr && (pastDevice == nullptr || pastDevice->batch != past.batch || pastDevice->rows != past.rows)) {
        lastError = "past batch KV belongs to another backend or batch";
        return false;
    }
    try {
        std::vector<int64_t> idsCopy = ids;
        const auto batch = static_cast<int64_t>(past.batch);
        const auto perBranch = static_cast<int64_t>(ids.size()) / batch;
        const std::array<int64_t, 2> idsShape{batch, perBranch};
        std::vector<int64_t> positions(ids.size());
        for (size_t i = 0; i < positions.size(); ++i)
            positions[i] = static_cast<int64_t>(past.rows) + static_cast<int64_t>(i % static_cast<size_t>(perBranch));
        const std::array<int64_t, 5> pastShape{dimsValue.layers, batch, dimsValue.heads, past.rows,
                                               dimsValue.headDim};
        static float emptyData = 0.0f;

        std::vector<Ort::Value> hostInputs;
        hostInputs.reserve(inputNames.size());
        Ort::IoBinding binding(*session);
        for (const auto &name: inputNames) {
            if (name == "input_ids" || name == "position_ids") {
                auto &data = name == "input_ids" ? idsCopy : positions;
                hostInputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    memoryInfo, data.data(), data.size(), idsShape.data(), idsShape.size()));
                binding.BindInput(name.c_str(), hostInputs.back());
            } else if (name == "past_key" || name == "past_value") {
                const bool isKey = name == "past_key";
                if (pastDevice != nullptr) {
                    binding.BindInput(name.c_str(), isKey ? pastDevice->key : pastDevice->value);
                } else {
                    const auto &host = isKey ? past.key : past.value;
                    auto *ptr = const_cast<float *>(host.empty() ? &emptyData : host.data());
                    hostInputs.push_back(Ort::Value::CreateTensor<float>(
                        memoryInfo, ptr, host.size(), pastShape.data(), pastShape.size()));
                    binding.BindInput(name.c_str(), hostInputs.back());
                }
            } else {
                lastError = "unexpected input " + name;
                return false;
            }
        }
        const std::array<const char *, 3> bound{"logits", "present_key", "present_value"};
        binding.BindOutput(bound[0], memoryInfo);
        binding.BindOutput(bound[1], cuda->memory);
        binding.BindOutput(bound[2], cuda->memory);

        binding.SynchronizeInputs();
        session->Run(deviceRunOptions(), binding);
        binding.SynchronizeOutputs();
        auto outputs = binding.GetOutputValues();
        if (outputs.size() != bound.size())
            return false;

        const auto logitShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (logitShape.size() != 3 || logitShape[0] != batch || logitShape[1] <= 0 || logitShape[2] <= 0)
            return false;
        const auto v = static_cast<size_t>(logitShape[2]);
        const auto n = static_cast<size_t>(logitShape[1]);
        const float *data = outputs[0].GetTensorData<float>();
        logits.resize(static_cast<size_t>(batch) * v);
        for (size_t b = 0; b < static_cast<size_t>(batch); ++b) {
            const float *row = data + (b * n + (n - 1)) * v;
            std::copy(row, row + v, logits.begin() + static_cast<std::ptrdiff_t>(b * v));
        }

        const auto kvShape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
        if (kvShape.size() != 5 || kvShape[1] != batch)
            return false;
        present.key.clear();
        present.value.clear();
        present.rows = static_cast<int>(kvShape[3]);
        present.batch = static_cast<int>(batch);
        present.device = std::make_shared<CudaKv>(cuda, std::move(outputs[1]), std::move(outputs[2]),
                                                  present.rows, present.batch);
        return true;
    } catch (const Ort::Exception &ex) {
        lastError = ex.what();
        return false;
    }
}

} // namespace StreamingKv
