#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * StreamingLLM KV cache for the RoPE dense models (da_rope_td_T7, maestro_rope_td_T3 exports):
 * input_ids [1, n] + past_key / past_value [layers, 1, heads, rows, dim] ->
 * logits [1, n, vocab] + present_key / present_value. The cache keeps 4 sink rows plus the
 * most recent rows, at most 512 in all; RoPE positions are the slots in the cache, so the app
 * evicts BEFORE feeding (the graph would otherwise rotate new tokens at positions > 512,
 * which the model never saw).
 *
 * CommittedScratchCache adds the "committed + scratch" paradigm: only tokens that can no
 * longer change are written into the committed cache C. Tokens after them (the scratch tail,
 * e.g. a held piano note's control and everything generated after it) are fed on top of C into
 * a working cache W that is thrown away when the tail changes.
 */
namespace StreamingKv {

struct Dims {
    int layers = 24;
    int heads = 16;
    int headDim = 64;
    int maxRows = 512;
    int sinkRows = 4;
};

/**
 * KV rows a backend keeps in its own memory (the CUDA OnnxBackend: GPU tensors), so they are not
 * copied to the host and back on every call. Immutable: slicing makes a new one, so copies of a
 * State (the scratch cache W = C) can share it.
 */
class DeviceKv {
public:
    virtual ~DeviceKv() = default;
    /** Rows [0, head) and [tailFrom, rows) of every (layer, branch, head) block; nullptr on failure. */
    [[nodiscard]] virtual auto keepRows(int head, int tailFrom) const
        -> std::shared_ptr<const DeviceKv> = 0;
    /** `batch` copies of a batch-1 state, in the same memory (BatchState::device); nullptr if unsupported. */
    [[nodiscard]] virtual auto tile(int /*batch*/) const -> std::shared_ptr<const DeviceKv> { return nullptr; }
};

/**
 * keys / values laid out [layer][head][row][dim] (batch 1), either in `key` / `value` or, when
 * `device` is set, in the backend's memory (`key` / `value` are then empty).
 */
struct State {
    std::vector<float> key;
    std::vector<float> value;
    int rows = 0;
    std::shared_ptr<const DeviceKv> device;
};

/** Keep only the first `keepRows` rows. */
auto cutRows(State &state, const Dims &dims, int keepRows) -> void;

/** Make room for `incoming` rows: keep the sink rows and the newest rows. */
auto evictForIncoming(State &state, const Dims &dims, int incoming) -> void;

/**
 * Several branches of one context (informative-WAIT anticipation): keys / values laid out
 * [layer][batch][head][row][dim], every branch with the same number of rows; in `key` / `value`, or,
 * when `device` is set, in the backend's memory (as State).
 */
struct BatchState {
    std::vector<float> key;
    std::vector<float> value;
    int rows = 0;
    int batch = 0;
    std::shared_ptr<const DeviceKv> device;
};

/**
 * `batch` copies of a batch-1 State: a host State on the host, a device State in device memory
 * (DeviceKv::tile). False when that is not possible.
 */
auto tileState(const State &one, const Dims &dims, int batch, BatchState &out) -> bool;

/** Make room for `incoming` rows in every branch (sink rows + newest rows, as evictForIncoming). */
auto evictBatchForIncoming(BatchState &state, const Dims &dims, int incoming) -> void;

class Backend {
public:
    virtual ~Backend() = default;
    [[nodiscard]] virtual auto dims() const -> Dims = 0;
    /** Run `ids` on top of `past`; fills `present` and the logits of the LAST id. */
    [[nodiscard]] virtual auto run(const State &past,
                                   const std::vector<int64_t> &ids,
                                   State &present,
                                   std::vector<float> &lastLogits) -> bool = 0;
    /**
     * n tokens per branch on top of `past` (ids = past.batch x n, branch-major): fills `present` and
     * `logits` of each branch's LAST token (batch x vocab). False when the backend cannot batch (the
     * caller then decodes branch by branch).
     */
    [[nodiscard]] virtual auto runBatched(const BatchState & /*past*/, const std::vector<int64_t> & /*ids*/,
                                          BatchState & /*present*/, std::vector<float> & /*logits*/) -> bool {
        return false;
    }
};

class CommittedScratchCache {
public:
    explicit CommittedScratchCache(Backend &backend, int chunkTokens = 64);

    /**
     * Logits for the token after `desired`. desired[0, committedLen) is final; the rest is the
     * scratch tail. Empty result: nothing to feed, or the backend failed.
     */
    [[nodiscard]] auto logitsAfter(const std::vector<int32_t> &desired, size_t committedLen)
        -> const std::vector<float> &;

    auto reset() -> void;

    /**
     * The KV state after `desired` (as logitsAfter computes it), for branching off it; nullptr when
     * the backend failed. Valid until the next call on this cache.
     */
    [[nodiscard]] auto stateAfter(const std::vector<int32_t> &desired, size_t committedLen) -> const State *;

    [[nodiscard]] auto committedFed() const -> size_t { return cFed.size(); }
    [[nodiscard]] auto scratchFed() const -> size_t { return wValid ? wFed.size() : 0; }
    [[nodiscard]] auto committedRows() const -> int { return c.rows; }
    /** Tokens the committed cache has evicted so far (rows fed minus rows kept). */
    [[nodiscard]] auto evictedTokens() const -> size_t {
        return cFed.size() - static_cast<size_t>(c.rows);
    }
    /** Sink rows that are never evicted (the first tokens of the stream). */
    [[nodiscard]] auto sinkRows() const -> size_t { return static_cast<size_t>(dims.sinkRows); }
    [[nodiscard]] auto backendCalls() const -> int { return calls; }
    /**
     * When newly committed tokens are the head of the scratch tail W was computed from (and W evicted
     * nothing), take the committed cache as W cut to those rows instead of feeding them again (causal
     * attention: the rows are the same). Off by default (W3 / T3'' keep their behaviour).
     */
    bool reuseScratchOnCommit = false;
    [[nodiscard]] auto tokensFed() const -> size_t { return fedTotal; }
    [[nodiscard]] auto lastFailed() const -> bool { return failed; }
    /**
     * Roll back instead of rebuilding (Nov 30 2026): when the committed tokens still match the start of what C was
     * fed, but C holds more than is committed now (a token that was committed became mutable again, e.g. a pending
     * WAIT with waitTopK > 1) or its last tokens changed, cut C back to the common prefix minus one token and feed
     * from there (the one token gives the logits) instead of feeding the whole context again. Without eviction the
     * rows are those a rebuild gives (causal attention). It falls back to the rebuild when the tokens to drop are not
     * all in C's newest rows (evicted, or reaching the sink rows).
     */
    bool rollbackOnMismatch = true;
    [[nodiscard]] auto rollbacks() const -> int { return rollbackCount; }
    [[nodiscard]] auto rebuilds() const -> int { return rebuildCount; }

private:
    auto feed(State &cache, std::vector<float> &logits, const std::vector<int32_t> &tokens,
              size_t from, size_t to) -> bool;

    Backend &backend;
    Dims dims;
    int chunk;

    State c;
    std::vector<int32_t> cFed;
    std::vector<float> cLogits;
    uint64_t cVersion = 0;

    State w;
    std::vector<int32_t> wFed; // scratch tokens W was computed from (on top of cFed at wVersion)
    std::vector<float> wLogits;
    bool wValid = false;
    uint64_t wVersion = 0;

    std::vector<float> empty;
    int calls = 0;
    size_t fedTotal = 0;
    bool failed = false;
    int rollbackCount = 0;
    int rebuildCount = 0;
};

/** ONNX Runtime backend for the KV exports. */
class OnnxBackend : public Backend {
public:
    /** Returns false (and fills `error`) when the model cannot be loaded. */
    auto init(const char *modelPath, std::string &error) -> bool;

    [[nodiscard]] auto isLoaded() const -> bool { return session != nullptr; }
    /** True when the cache stays in GPU memory between calls (CUDA session + libcudart). */
    [[nodiscard]] auto keepsKvOnDevice() const -> bool { return cuda != nullptr; }
    /** The session got CUDA (else it runs on the CPU; deviceNote says why). */
    [[nodiscard]] auto onGpu() const -> bool { return onCudaSession; }
    std::string deviceNote;
    /** True for the learned-position export (T8): it takes explicit position_ids. */
    [[nodiscard]] auto usesPositionIds() const -> bool { return hasPositionIds; }
    /**
     * Learned positions cannot be re-indexed: rows are never evicted from the cache (the caller
     * rebuilds it instead), so the cache may hold up to `maxRows` before the graph is fed.
     */
    auto setRowLimit(int maxRows) -> void { dimsValue.maxRows = maxRows; }
    [[nodiscard]] auto vocabSize() const -> size_t { return vocab; }
    [[nodiscard]] auto dims() const -> Dims override { return dimsValue; }
    [[nodiscard]] auto run(const State &past, const std::vector<int64_t> &ids, State &present,
                           std::vector<float> &lastLogits) -> bool override;
    /** On the host, or with the KV kept on the GPU (CUDA session: `past` / `present` device states). */
    [[nodiscard]] auto runBatched(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                                  std::vector<float> &logits) -> bool override;

    std::string lastError;
    bool onCudaSession = false;

    struct CudaContext;

private:
    auto runOnHost(const State &past, const std::vector<int64_t> &ids, State &present,
                   std::vector<float> &lastLogits) -> bool;
    auto runOnDevice(const State &past, const std::vector<int64_t> &ids, State &present,
                     std::vector<float> &lastLogits) -> bool;
    auto runBatchedOnDevice(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                            std::vector<float> &logits) -> bool;

    // Shared with the device states, which must not outlive the session that allocated them.
    std::shared_ptr<Ort::Session> session;
    std::shared_ptr<CudaContext> cuda;
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Dims dimsValue;
    size_t vocab = 0;
    bool hasPositionIds = false;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
};

} // namespace StreamingKv
