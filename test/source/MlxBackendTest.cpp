// MlxBackendTest.cpp developed by Bob Tianqi Wei
#include "VirtualOrch/reduction/MlxBackend.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

TEST(MlxBackend, matchesOnnxAcrossStreamingAndEviction) {
    using namespace StreamingKv;
    const auto *path = std::getenv("VIRTUAL_ORCH_TEST_MLX_MODEL");
    if (!path) GTEST_SKIP() << "Set VIRTUAL_ORCH_TEST_MLX_MODEL to the prepared ONNX path";
    OnnxBackend cpu;
    std::string error;
    ASSERT_TRUE(cpu.init(path, error)) << error;
    auto gpu = loadMlxModel(path, cpu.vocabSize());
    ASSERT_TRUE(gpu);
    auto compare = [](const auto &a, const auto &b) {
        ASSERT_EQ(a.size(), b.size());
        ASSERT_FALSE(a.empty());
        float diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
            diff = std::max(diff, std::abs(a[i] - b[i]));
        }
        EXPECT_LT(diff, 0.3f);
        std::printf("Maximum logit difference %.4f\n", diff);
    };
    std::vector<int64_t> context;
    for (int i = 0; i < 32; ++i)
        context.insert(context.end(), {25*i, 10030, 11060 + i%12, 11700});
    State c, g;
    std::vector<float> a, b;
    ASSERT_TRUE(cpu.run({}, context, c, a));
    ASSERT_TRUE(gpu->run({}, context, g, b));
    compare(a, b);
    auto single = [](Backend &backend, State &base, std::vector<float> &logits) {
        State next;
        EXPECT_TRUE(backend.run(base, {900}, next, logits));
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i)
            EXPECT_TRUE(backend.run(base, {900}, next, logits));
        base = std::move(next);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 10;
    };
    const double cpuSingle = single(cpu, c, a);
    const double gpuSingle = single(*gpu, g, b);
    compare(a, b);
    std::printf("Single token: ONNX %.2f ms, MLX %.2f ms\n", cpuSingle, gpuSingle);
    BatchState cb, gb;
    ASSERT_TRUE(tileState(c, cpu.dims(), 5, cb));
    ASSERT_TRUE(tileState(g, gpu->dims(), 5, gb));
    auto dims = cpu.dims();
    dims.maxRows = 128;
    evictBatchForIncoming(cb, dims, 2);
    evictBatchForIncoming(gb, dims, 2);
    const std::vector<int64_t> ids{11061,11700,11062,11701,11063,11702,11064,11703,11065,11704};
    auto measure = [&](Backend &backend, const BatchState &past, std::vector<float> &logits) {
        BatchState next;
        EXPECT_TRUE(backend.runBatched(past, ids, next, logits));
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i)
            EXPECT_TRUE(backend.runBatched(past, ids, next, logits));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()/10;
    };
    const double cpuMs = measure(cpu, cb, a);
    const double gpuMs = measure(*gpu, gb, b);
    compare(a, b);
    std::printf("Five branches, two tokens each: ONNX %.2f ms, MLX %.2f ms\n", cpuMs, gpuMs);
}
