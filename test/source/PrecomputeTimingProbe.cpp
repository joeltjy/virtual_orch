// Temporary probe (not for commit): where the time of one precompute call goes. IW_TIMING_PROBE=1 to run.
#include <gtest/gtest.h>

#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/OrtEnv.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"
#include <VirtualOrch/orchestration-models/IodPretrained.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

using namespace StreamingKv;

namespace {
auto timeIt(const char *what, int reps, const std::function<void()> &f) -> double {
    f(); // warm-up (shape-specific kernels)
    f();
    std::vector<double> ms;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("  %-58s median %6.2f ms  (min %6.2f)\n", what, ms[ms.size() / 2], ms.front());
    return ms[ms.size() / 2];
}
} // namespace

TEST(PrecomputeTimingProbe, WhereTheTimeGoes) {
    if (std::getenv("IW_TIMING_PROBE") == nullptr)
        GTEST_SKIP();
    const auto model = std::getenv("IW_MODEL") ? juce::File(std::getenv("IW_MODEL"))
                                               : modelsDir().getChildFile("rt_simultaneous_latest.onnx");
    std::printf("model %s\n", model.getFileName().toRawUTF8());
    OnnxBackend backend;
    std::string error;
    ASSERT_TRUE(backend.init(model.getFullPathName().toRawUTF8(), error)) << error;
    const auto dims = backend.dims();
    std::printf("dims: layers %d heads %d headDim %d maxRows %d, KV on GPU: %s\n", dims.layers, dims.heads,
                dims.headDim, dims.maxRows, backend.keepsKvOnDevice() ? "yes" : "no");

    for (const int rows: {64, 256, 500}) {
        // a context of `rows` tokens: repeated piano notes
        std::vector<int64_t> ctx;
        for (int i = 0; static_cast<int>(ctx.size()) < rows; ++i) {
            const std::vector<int64_t> note{100 + 30 * (i % 20), 10040, 11060 + i % 12, 11700};
            ctx.insert(ctx.end(), note.begin(), note.end());
        }
        ctx.resize(static_cast<size_t>(rows));
        State base;
        std::vector<float> lg;
        ASSERT_TRUE(backend.run({}, ctx, base, lg)) << backend.lastError;
        std::printf("context %d rows:\n", base.rows);

        State s1;
        timeIt("batch 1, 1 token", 30, [&] { (void) backend.run(base, {200}, s1, lg); });
        timeIt("batch 1, 2 tokens (phase 0)", 30, [&] { (void) backend.run(base, {200, 10040}, s1, lg); });
        BatchState tiled;
        timeIt("tile to 5 branches", 30, [&] { (void) tileState(base, dims, 5, tiled); });
        BatchState next;
        std::vector<float> bl;
        timeIt("batch 5, 1 token each", 30, [&] {
            (void) backend.runBatched(tiled, {200, 201, 202, 203, 204}, next, bl);
        });
        std::vector<int64_t> feed3;
        for (int b = 0; b < 5; ++b)
            feed3.insert(feed3.end(), {11060 + b, 11700, 200});
        timeIt("batch 5, 3 tokens each", 30, [&] { (void) backend.runBatched(tiled, feed3, next, bl); });
        timeIt("batch 1 x5 sequential, 1 token (for comparison)", 10, [&] {
            for (int b = 0; b < 5; ++b)
                (void) backend.run(base, {200}, s1, lg);
        });
        if (base.rows + 3 > dims.maxRows - 20) {
            timeIt("evict rows (batch 5, keepRows)", 30, [&] {
                BatchState t = tiled;
                evictBatchForIncoming(t, dims, dims.maxRows);
            });
        }
    }
}

#include <onnxruntime_cxx_api.h>

// Which nodes ORT puts on the CPU, and the Memcpy nodes it adds around them. IW_PLACEMENT_PROBE=1.
TEST(PrecomputeTimingProbe, NodePlacement) {
    if (std::getenv("IW_PLACEMENT_PROBE") == nullptr)
        GTEST_SKIP();
    const auto model = modelsDir().getChildFile("rt_simultaneous_latest.onnx");
    Ort::Env env(ORT_LOGGING_LEVEL_VERBOSE, "placement");
    Ort::SessionOptions opts;
    opts.SetLogSeverityLevel(0);
    OrtCUDAProviderOptions cuda{};
    opts.AppendExecutionProvider_CUDA(cuda);
    Ort::Session session(env, model.getFullPathName().toRawUTF8(), opts);
}

// Old vs new export on the same inputs: logits after a long prompt, a batch-1 step, a batched 5-branch
// step (3 tokens each) and a second batched step from that state. IW_MODEL_A / IW_MODEL_B.
TEST(PrecomputeTimingProbe, CompareModels) {
    if (std::getenv("IW_MODEL_A") == nullptr || std::getenv("IW_MODEL_B") == nullptr)
        GTEST_SKIP();
    OnnxBackend a, b;
    std::string error;
    ASSERT_TRUE(a.init(std::getenv("IW_MODEL_A"), error)) << error;
    ASSERT_TRUE(b.init(std::getenv("IW_MODEL_B"), error)) << error;
    const auto dims = a.dims();
    const size_t V = a.vocabSize();
    auto cmp = [&](const char *what, const std::vector<float> &x, const std::vector<float> &y) {
        ASSERT_EQ(x.size(), y.size()) << what;
        float maxd = 0;
        int agree = 0, rows = static_cast<int>(x.size() / V);
        for (size_t i = 0; i < x.size(); ++i)
            maxd = std::max(maxd, std::abs(x[i] - y[i]));
        for (int r = 0; r < rows; ++r) {
            const auto *px = x.data() + static_cast<size_t>(r) * V, *py = y.data() + static_cast<size_t>(r) * V;
            agree += (std::max_element(px, px + V) - px) == (std::max_element(py, py + V) - py) ? 1 : 0;
        }
        std::printf("  %-44s max |logit diff| %.2e, argmax agrees %d/%d\n", what, maxd, agree, rows);
    };
    for (const int rows: {1, 64, 300, 505}) {
        std::vector<int64_t> ctx;
        for (int i = 0; static_cast<int>(ctx.size()) < rows; ++i) {
            const std::vector<int64_t> note{100 + 37 * (i % 23), 10040 + i % 9, 11060 + (i * 7) % 30, 11690 + i % 13};
            ctx.insert(ctx.end(), note.begin(), note.end());
        }
        ctx.resize(static_cast<size_t>(rows));
        std::printf("context %d rows:\n", rows);
        State sa, sb, ta, tb;
        std::vector<float> la, lb;
        ASSERT_TRUE(a.run({}, ctx, sa, la)) << a.lastError;
        ASSERT_TRUE(b.run({}, ctx, sb, lb)) << b.lastError;
        cmp("prompt (last position)", la, lb);
        ASSERT_TRUE(a.run(sa, {11878, 11869}, ta, la));
        ASSERT_TRUE(b.run(sb, {11878, 11869}, tb, lb));
        cmp("batch 1, 2 tokens", la, lb);
        BatchState xa, xb, ya, yb, za, zb;
        ASSERT_TRUE(tileState(sa, dims, 5, xa));
        ASSERT_TRUE(tileState(sb, dims, 5, xb));
        std::vector<int64_t> feed;
        for (int k = 0; k < 5; ++k)
            feed.insert(feed.end(), {11060 + k, 11700, 200});
        evictBatchForIncoming(xa, dims, 3);
        evictBatchForIncoming(xb, dims, 3);
        ASSERT_TRUE(a.runBatched(xa, feed, ya, la)) << a.lastError;
        ASSERT_TRUE(b.runBatched(xb, feed, yb, lb)) << b.lastError;
        cmp("batch 5, 3 tokens", la, lb);
        EXPECT_EQ(ya.rows, yb.rows);
        evictBatchForIncoming(ya, dims, 1);
        evictBatchForIncoming(yb, dims, 1);
        ASSERT_TRUE(a.runBatched(ya, {10040, 10050, 10060, 10070, 10080}, za, la));
        ASSERT_TRUE(b.runBatched(yb, {10040, 10050, 10060, 10070, 10080}, zb, lb));
        cmp("batch 5, then 1 token each", la, lb);
    }
}

// The orchestration model (ot_robust): one Run as the app does it (logits to the host) vs the same Run with the
// logits left on the GPU, to split compute from the 22 MB copy. IW_OT_PROBE=1.
TEST(PrecomputeTimingProbe, OrchestrationModelRun) {
    if (std::getenv("IW_OT_PROBE") == nullptr)
        GTEST_SKIP();
    const auto model = modelsDir().getChildFile(std::getenv("IW_OT_MODEL") ? std::getenv("IW_OT_MODEL") : "ot_robust.onnx");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "otprobe");
    Ort::SessionOptions opts;
    OrtCUDAProviderOptions cuda{};
    opts.AppendExecutionProvider_CUDA(cuda);
    Ort::Session session(env, model.getFullPathName().toRawUTF8(), opts);
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::MemoryInfo gpu("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
    std::vector<int64_t> ids(384, 0), attn(384, 1), combo(128 * 5, 0), valid(128, 1);
    for (int i = 0; i < 384; ++i)
        ids[static_cast<size_t>(i)] = (i % 3 == 0) ? 10 + i : (i % 3 == 1 ? 10010 : 11053);
    const std::array<int64_t, 2> s384{1, 384}, s128{1, 128};
    const std::array<int64_t, 3> sCombo{1, 128, 5};
    const auto bindInputs = [&](Ort::IoBinding &b) {
        b.BindInput("input_ids", Ort::Value::CreateTensor<int64_t>(cpu, ids.data(), ids.size(), s384.data(), 2));
        b.BindInput("attention_mask", Ort::Value::CreateTensor<int64_t>(cpu, attn.data(), attn.size(), s384.data(), 2));
        b.BindInput("combo_in", Ort::Value::CreateTensor<int64_t>(cpu, combo.data(), combo.size(), sCombo.data(), 3));
        b.BindInput("note_valid", Ort::Value::CreateTensor<int64_t>(cpu, valid.data(), valid.size(), s128.data(), 2));
    };
    for (const bool onGpu: {false, true}) {
        Ort::IoBinding b(session);
        bindInputs(b);
        b.BindOutput("logits", onGpu ? gpu : cpu);
        timeIt(onGpu ? "OT run, logits left on the GPU" : "OT run, logits to the host (as the app)", 20, [&] {
            session.Run(Ort::RunOptions{nullptr}, b);
            b.SynchronizeOutputs();
            if (! onGpu) {
                auto out = b.GetOutputValues();
                const float *d = out[0].GetTensorData<float>();
                std::vector<float> copy(d, d + out[0].GetTensorTypeAndShapeInfo().GetElementCount()); // the app's copy
            }
        });
    }
}

// The split orchestration model (backbone + decoder with note_index) against the original: the same
// logits for the chosen note, and the time of each part. IW_OT_SPLIT=<dir with ot_enc.onnx, ot_dec.onnx>.
TEST(PrecomputeTimingProbe, OrchestrationModelSplit) {
    if (std::getenv("IW_OT_SPLIT") == nullptr)
        GTEST_SKIP();
    const juce::File dir(std::getenv("IW_OT_SPLIT"));
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "otsplit");
    const auto open = [&](const juce::File &f) {
        Ort::SessionOptions opts;
        OrtCUDAProviderOptions cuda{};
        opts.AppendExecutionProvider_CUDA(cuda);
        return std::make_unique<Ort::Session>(env, f.getFullPathName().toRawUTF8(), opts);
    };
    auto full = open(modelsDir().getChildFile("ot_robust.onnx"));
    auto enc = open(dir.getChildFile(std::getenv("IW_OT_ENC") ? std::getenv("IW_OT_ENC") : "ot_enc.onnx"));
    auto dec = open(dir.getChildFile(std::getenv("IW_OT_DEC") ? std::getenv("IW_OT_DEC") : "ot_dec.onnx"));
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::MemoryInfo gpu("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
    // a window of 100 notes (onset, duration, pitch per note), padded to 128 notes / 384 tokens
    std::vector<int64_t> ids(384, 0), attn(384, 0), combo(128 * 5, 0), valid(128, 0);
    for (int n = 0; n < 100; ++n) {
        ids[static_cast<size_t>(3 * n)] = 20 * n % 1000;
        ids[static_cast<size_t>(3 * n + 1)] = 10010 + (n * 7) % 90;
        ids[static_cast<size_t>(3 * n + 2)] = 11000 + 40 + (n * 5) % 40;
        attn[static_cast<size_t>(3 * n)] = attn[static_cast<size_t>(3 * n + 1)] = attn[static_cast<size_t>(3 * n + 2)] = 1;
        valid[static_cast<size_t>(n)] = 1;
        for (int s = 0; s < 5; ++s)
            combo[static_cast<size_t>(n * 5 + s)] = n < 90 ? 1 + (n * 3 + s * 11) % 200 : 0; // earlier notes' choices
    }
    const std::array<int64_t, 2> s384{1, 384}, s128{1, 128};
    const std::array<int64_t, 1> s1{1};
    const std::array<int64_t, 3> sCombo{1, 128, 5};
    const auto t = [&](std::vector<int64_t> &v, const auto &shape) {
        return Ort::Value::CreateTensor<int64_t>(cpu, v.data(), v.size(), shape.data(), shape.size());
    };
    for (const int note: {0, 37, 95}) {
        std::vector<int64_t> idx{note};
        Ort::IoBinding bf(*full);
        bf.BindInput("input_ids", t(ids, s384));
        bf.BindInput("attention_mask", t(attn, s384));
        bf.BindInput("combo_in", t(combo, sCombo));
        bf.BindInput("note_valid", t(valid, s128));
        bf.BindOutput("logits", cpu);
        full->Run(Ort::RunOptions{nullptr}, bf);
        auto fo = bf.GetOutputValues();
        const float *fl = fo[0].GetTensorData<float>();
        Ort::IoBinding be(*enc);
        be.BindInput("input_ids", t(ids, s384));
        be.BindInput("attention_mask", t(attn, s384));
        be.BindOutput("/backbone/Reshape_2_output_0", gpu);
        enc->Run(Ort::RunOptions{nullptr}, be);
        auto hidden = be.GetOutputValues();
        Ort::IoBinding bd(*dec);
        bd.BindInput("hidden", hidden[0]);
        bd.BindInput("combo_in", t(combo, sCombo));
        bd.BindInput("note_valid", t(valid, s128));
        bd.BindInput("note_index", t(idx, s1));
        bd.BindOutput("logits", cpu);
        dec->Run(Ort::RunOptions{nullptr}, bd);
        auto dout = bd.GetOutputValues();
        const float *dl = dout[0].GetTensorData<float>();
        const size_t row = 5 * 8785;
        float maxd = 0.0f;
        for (size_t i = 0; i < row; ++i)
            maxd = std::max(maxd, std::abs(fl[static_cast<size_t>(note) * row + i] - dl[i]));
        std::printf("note %3d: split vs original max |logit diff| %.3g\n", note, maxd);
        if (note == 95) {
            timeIt("original run (logits to host)", 20, [&] { full->Run(Ort::RunOptions{nullptr}, bf); bf.SynchronizeOutputs(); });
            timeIt("backbone (hidden stays on the GPU)", 20, [&] { enc->Run(Ort::RunOptions{nullptr}, be); be.SynchronizeOutputs(); });
            timeIt("decoder, one note's logits to host", 20, [&] { dec->Run(Ort::RunOptions{nullptr}, bd); bd.SynchronizeOutputs(); });
        }
    }
}

// IW_OT_LATENCY=1: the app's IodPretrained::getOutput, one reduction note per call (as live), split vs full.
TEST(PrecomputeTimingProbe, OrchestrationGetOutputLatency) {
    if (std::getenv("IW_OT_LATENCY") == nullptr)
        GTEST_SKIP();
    const auto full = modelsDir().getChildFile("ot_robust.onnx");
    const auto dir = juce::File::createTempFile("ot_full_only");
    ASSERT_TRUE(dir.createDirectory());
    const auto link = dir.getChildFile("ot_robust.onnx");
    ASSERT_TRUE(full.createSymbolicLink(link, true));
    const std::vector<int32_t> instruments{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19};
    for (const bool ensemble: {false, true})
        for (const bool split: {true, false}) {
            IodPretrained iod;
            iod.init((split ? full : link).getFullPathName().toRawUTF8());
            ASSERT_TRUE(iod.isModelLoaded());
            ASSERT_EQ(iod.usesSplitModel(), split);
            iod.setVocsepEnsembleEnabled(ensemble);
            iod.currentStream = OrchestrationModel::InputStream::Reduction;
            const OrchestrationModel::ConditioningSignal signal{};
            std::vector<double> ms;
            size_t outNotes = 0;
            for (int i = 0; i < 160; ++i) {
                Token tok{i * 25, static_cast<int32_t>(Vocab::DurOffset) + 30,
                          static_cast<int32_t>(Vocab::NoteOffset) + 48 + (i * 5) % 30};
                tok.velocity = 90;
                tok.voiceId = i % 3;
                tok.noteId = i;
                const auto t0 = std::chrono::steady_clock::now();
                const auto out = iod.getOutput({tok}, instruments, signal);
                const auto t1 = std::chrono::steady_clock::now();
                outNotes += out.size();
                if (i >= 20)
                    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            std::printf("OT getOutput %-5s ensemble %-3s  median %5.1f ms  p90 %5.1f  max %5.1f  (%zu notes out)\n",
                        split ? "split" : "full", ensemble ? "on" : "off", ms[ms.size() / 2],
                        ms[ms.size() * 9 / 10], ms.back(), outNotes);
        }
    dir.deleteRecursively();
}

// IW_OT_BATCH=1: the split ot_robust with 5 windows (5 branches) in one batch vs 5 single runs: same output? time?
TEST(PrecomputeTimingProbe, OrchestrationBatchedBranches) {
    if (std::getenv("IW_OT_BATCH") == nullptr)
        GTEST_SKIP();
    auto &env = sharedOrtEnv();
    const auto open = [&](const char *name) {
        Ort::SessionOptions opts;
        OrtCUDAProviderOptions cuda{};
        opts.AppendExecutionProvider_CUDA(cuda);
        return std::make_unique<Ort::Session>(env, modelsDir().getChildFile(name).getFullPathName().toRawUTF8(), opts);
    };
    auto enc = open("ot_robust_enc.onnx");
    auto dec = open("ot_robust_dec.onnx");
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::MemoryInfo gpu("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
    constexpr int B = 5;
    constexpr size_t V = 5 * 8785;
    // 5 branches: the same 97 context notes, then each branch's own 3 notes (different pitches/onsets)
    std::vector<int64_t> ids(B * 384, 0), attn(B * 384, 0), combo(B * 128 * 5, 0), valid(B * 128, 0);
    for (int b = 0; b < B; ++b)
        for (int n = 0; n < 100; ++n) {
            const size_t o = static_cast<size_t>(b * 384 + 3 * n);
            const int br = n >= 97 ? b : 0;
            ids[o] = 20 * n % 1000 + br * 3;
            ids[o + 1] = 10010 + (n * 7 + br) % 90;
            ids[o + 2] = 11000 + 40 + (n * 5 + br * 4) % 40;
            attn[o] = attn[o + 1] = attn[o + 2] = 1;
            valid[static_cast<size_t>(b * 128 + n)] = 1;
            for (int s = 0; s < 5; ++s)
                combo[static_cast<size_t>((b * 128 + n) * 5 + s)] = n < 97 ? 1 + (n * 3 + s * 11) % 200 : 0;
        }
    const auto tensor = [&](int64_t *p, size_t count, std::vector<int64_t> shape) {
        return Ort::Value::CreateTensor<int64_t>(cpu, p, count, shape.data(), shape.size());
    };
    // runs enc then dec for windows [first, first+n) and note `note`; returns logits [n][V]
    const auto run = [&](int first, int n, int64_t note) {
        Ort::IoBinding be(*enc);
        be.BindInput("input_ids", tensor(&ids[static_cast<size_t>(first * 384)], static_cast<size_t>(n * 384), {n, 384}));
        be.BindInput("attention_mask", tensor(&attn[static_cast<size_t>(first * 384)], static_cast<size_t>(n * 384), {n, 384}));
        be.BindOutput("/backbone/Reshape_2_output_0", gpu);
        enc->Run(Ort::RunOptions{nullptr}, be);
        auto hidden = be.GetOutputValues();
        std::vector<int64_t> idx{note};
        Ort::IoBinding bd(*dec);
        bd.BindInput("hidden", hidden[0]);
        bd.BindInput("combo_in", tensor(&combo[static_cast<size_t>(first * 640)], static_cast<size_t>(n * 640), {n, 128, 5}));
        bd.BindInput("note_valid", tensor(&valid[static_cast<size_t>(first * 128)], static_cast<size_t>(n * 128), {n, 128}));
        bd.BindInput("note_index", tensor(idx.data(), 1, {1}));
        bd.BindOutput("logits", cpu);
        dec->Run(Ort::RunOptions{nullptr}, bd);
        auto out = bd.GetOutputValues();
        const float *p = out[0].GetTensorData<float>();
        return std::vector<float>(p, p + static_cast<size_t>(n) * V);
    };
    const auto timeIt = [&](const std::function<void()> &f) {
        for (int w = 0; w < 5; ++w) f();
        std::vector<double> ms;
        for (int r = 0; r < 30; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    const auto batched = run(0, B, 97);
    float maxd = 0.0f;
    for (int b = 0; b < B; ++b) {
        const auto single = run(b, 1, 97);
        for (size_t i = 0; i < V; ++i)
            maxd = std::max(maxd, std::abs(single[i] - batched[static_cast<size_t>(b) * V + i]));
    }
    std::printf("batch-5 vs 5 singles: max logit diff %.2e\n", maxd);
    // the encoder alone, and enc + one decoder step, single vs batched
    std::printf("enc+1 dec step: 1 window %.1f ms, 5 windows one by one %.1f ms, 5 windows batched %.1f ms\n",
                timeIt([&] { run(0, 1, 97); }), timeIt([&] { for (int b = 0; b < B; ++b) run(b, 1, 97); }),
                timeIt([&] { run(0, B, 97); }));
    EXPECT_LT(maxd, 1e-2f);
    {   // causal? the 5 windows share notes 0..96 and differ in 97..99: compare the backbone output by row
        Ort::IoBinding be(*enc);
        be.BindInput("input_ids", tensor(ids.data(), static_cast<size_t>(2 * 384), {2, 384}));
        be.BindInput("attention_mask", tensor(attn.data(), static_cast<size_t>(2 * 384), {2, 384}));
        be.BindOutput("/backbone/Reshape_2_output_0", cpu);
        enc->Run(Ort::RunOptions{nullptr}, be);
        auto h = be.GetOutputValues();
        const auto shape = h[0].GetTensorTypeAndShapeInfo().GetShape();
        std::printf("hidden shape");
        for (auto d: shape) std::printf(" %lld", static_cast<long long>(d));
        std::printf("\n");
        const size_t per = h[0].GetTensorTypeAndShapeInfo().GetElementCount() / 2;
        const size_t rows = static_cast<size_t>(shape[1]), width = per / rows;
        const float *p = h[0].GetTensorData<float>();
        for (const size_t r: {size_t{0}, size_t{150}, size_t{290}, size_t{291}, size_t{293}, size_t{299}, size_t{300}, size_t{383}}) {
            if (r >= rows) continue;
            float d = 0.0f;
            for (size_t c = 0; c < width; ++c) d = std::max(d, std::abs(p[r * width + c] - p[per + r * width + c]));
            std::printf("row %zu: branch 0 vs branch 1 max diff %.2e\n", r, d);
        }
    }
}
