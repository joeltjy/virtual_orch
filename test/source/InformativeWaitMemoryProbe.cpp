#include <gtest/gtest.h>

#include <JuceHeader.h>

#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/reduction/InformativeWaitEngine.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace {

// GPU memory in use (MiB), from cudart's cudaMemGetInfo (the one the CUDA provider loaded).
auto usedMiB() -> double {
#ifdef __linux__
    using MemGetInfo = int (*)(size_t *, size_t *);
    static MemGetInfo fn = [] {
        for (const char *name: {"libcudart.so.12", "libcudart.so"})
            if (void *lib = dlopen(name, RTLD_NOW | RTLD_NOLOAD))
                if (void *f = dlsym(lib, "cudaMemGetInfo"))
                    return reinterpret_cast<MemGetInfo>(f);
        return static_cast<MemGetInfo>(nullptr);
    }();
    size_t freeB = 0, totalB = 0;
    if (fn != nullptr && fn(&freeB, &totalB) == 0)
        return static_cast<double>(totalB - freeB) / (1024.0 * 1024.0);
#endif
    return -1.0;
}

auto load(const char *stem) -> std::unique_ptr<StreamingKv::OnnxBackend> {
    auto b = std::make_unique<StreamingKv::OnnxBackend>();
    std::string error;
    const auto file = modelsDir().getChildFile(juce::String(stem) + ".onnx");
    if (! b->init(file.getFullPathName().toRawUTF8(), error))
        return nullptr;
    return b;
}

// Model 2 as Hybrid v1.1 runs it, on simulated time: a 3-note chord every second, 1 cs per step,
// so the precompute gets its steps. Returns the peak GPU use seen.
auto run(StreamingKv::OnnxBackend &backend, bool precompute, int seconds, int &completed) -> double {
    InformativeWaitEngine engine;
    engine.setBackend(&backend);
    auto w = engine.settings();
    w.mode = InformativeWaitEngine::Mode::Unconstrained;
    w.precompute = precompute;
    w.seed = 5;
    w.noWaitAfterExpiry = true;
    w.fireWindowCs = 6;
    w.waitTopK = 3;
    w.maxAheadCs = 300;
    w.ascendingChords = true;
    engine.setSettings(w);
    engine.reset(0);
    double peak = usedMiB();
    const auto t0 = std::chrono::steady_clock::now();
    const int roots[] = {60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65};
    for (int32_t now = 0; now < seconds * 100; ++now) {
        if (now % 100 == 50)
            for (const int add: {0, 4, 7}) {
                engine.noteOn(now, roots[(now / 100) % 12] - 12 + add, 64);
                engine.noteOff(now, roots[(now / 100) % 12] - 12 + add, 80);
            }
        (void) engine.step(now);
        if (now % 50 == 0)
            peak = std::max(peak, usedMiB());
    }
    completed = engine.stats().precomputeCompleted;
    std::printf("  (%d steps in %.1f s of wall time)", seconds * 100,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return peak;
}

} // namespace

// Opt-in (IW_MEM_PROBE=1, the GPU otherwise free): GPU memory for Hybrid v1.1's models, the batched
// precompute, and a reload of both models.
TEST(InformativeWaitMemoryProbe, gpuMemoryOfHybridV11) {
    if (juce::SystemStats::getEnvironmentVariable("IW_MEM_PROBE", "").isEmpty())
        GTEST_SKIP() << "set IW_MEM_PROBE=1";
    auto m2 = load("rt_simultaneous_latest");
    ASSERT_NE(m2, nullptr);
    ASSERT_TRUE(m2->keepsKvOnDevice()) << "the GPU is needed for this probe";
    const double afterM2 = usedMiB();
    auto m1 = load("rt_continuation_latest");
    ASSERT_NE(m1, nullptr);
    const double afterBoth = usedMiB();
    std::printf("\nloaded model 2: %.0f MiB in use; + model 1: %.0f MiB\n", afterM2, afterBoth);

    int done = 0;
    const double peakOff = run(*m2, false, 60, done);
    std::printf("60 s, precompute OFF: peak %.0f MiB, after %.0f MiB\n", peakOff, usedMiB());
    const double peakOn = run(*m2, true, 60, done);
    std::printf("60 s, precompute ON : peak %.0f MiB, after %.0f MiB (precomputes completed %d)\n", peakOn, usedMiB(), done);
    for (int round = 2; round <= 4; ++round) {
        const double peak = run(*m2, true, 60, done);
        std::printf("60 s more (%d), precompute ON: peak %.0f MiB, after %.0f MiB (completed %d)\n", round, peak, usedMiB(), done);
    }

    // a model switch: the old pair freed, a new pair loaded
    m1.reset();
    m2.reset();
    const double freed = usedMiB();
    auto n2 = load("rt_simultaneous_latest");
    auto n1 = load("rt_continuation_latest");
    std::printf("both freed: %.0f MiB; both loaded again: %.0f MiB\n", freed, usedMiB());
}
