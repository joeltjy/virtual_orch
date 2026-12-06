#pragma once

#include "VirtualOrch/reduction/R66Engine.h"

#include <memory>
#include <string>
#include <vector>

namespace Ort {
struct Session;
}

namespace R66 {

/**
 * The R66 ONNX export (orchestration/overnight/export_r66_onnx.py): input_ids, vel_ids [B, n], past_key / past_value
 * [L, B, H, R, D] -> logits [B, 55793] (last position), vel_logits [B, 16], present_key / present_value. Positions come
 * from the cache rows (learned positions, at most 1024). KV on the host; the CUDA provider is tried first on Linux.
 * runBranches tiles the branches' pasts into one batch on CUDA; on the CPU it runs them one by one (ORT's CPU batch
 * of 8 at 600 rows took 1.5 s against 26 ms a single step, mobile01 Dec 5 2026).
 */
class OnnxModel : public Model {
public:
    OnnxModel();
    ~OnnxModel() override;
    /** threads: ORT intra-op threads (0 = ORT's default); allowCuda false: the CPU only (tools on shared machines). */
    /** expectedVocab 0 = v1.5's (R66::vocab(), 55,793); Hybrid v1.6's harmony-first model: R66H::kVocab (56,075). */
    auto init(const std::string &path, std::string &error, int threads = 0, bool allowCuda = true, int32_t expectedVocab = 0) -> bool;
    [[nodiscard]] auto layers() const -> int32_t override { return L; }
    [[nodiscard]] auto heads() const -> int32_t override { return H; }
    [[nodiscard]] auto headDim() const -> int32_t override { return D; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return V; }
    auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override;
    auto runBranches(const std::vector<const Kv *> &pasts, const std::vector<std::vector<int64_t>> &ids,
                     const std::vector<std::vector<int64_t>> &vels, std::vector<Kv> *presents,
                     std::vector<std::vector<float>> &logits) -> bool override;
    auto cut(Kv &kv, int32_t rows) -> void override;

private:
    /** kv's rows on the host ([L][H][R][D]), from its tensors if it has them. */
    auto host(const Kv &kv, std::vector<float> &key, std::vector<float> &value) const -> void;
    /** One call: past keys / values [L][B][H][R][D] (count floats each, may be read-only views); ids / vels B x n. Fills
     *  logits / velLogits (B rows) and keeps the present tensors in `present` (an ORT value pair). */
    auto runRaw(float *key, float *value, size_t count, int32_t batch, int32_t rows, std::vector<int64_t> ids,
                std::vector<int64_t> vels, int32_t n, std::shared_ptr<void> &present, std::vector<float> &logits,
                std::vector<float> &velLogits) -> bool;
    std::shared_ptr<Ort::Session> session;
    bool onCuda = false;
    int32_t L = 12, H = 12, D = 64, V = 0;
};

} // namespace R66
