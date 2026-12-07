#include <gtest/gtest.h>

#include <JuceHeader.h>

#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/reduction/InformativeWaitEngine.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"

#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

// Opt-in timing probe (IW_LINE_PROBE=1): the informative-WAIT engine in line A on the real model,
// stepped in real time with slow playing (a note every second), as reduction type 9 sets it up. Prints
// how long each step takes by what it did, with the precompute on and off.
TEST(InformativeWaitLineTimingProbe, stepTimesInLineA) {
    if (juce::SystemStats::getEnvironmentVariable("IW_LINE_PROBE", "").isEmpty())
        GTEST_SKIP() << "set IW_LINE_PROBE=1";
    const auto model = modelsDir().getChildFile("rt_simultaneous_latest.onnx");
    ASSERT_TRUE(model.existsAsFile());
    StreamingKv::OnnxBackend backend;
    std::string error;
    ASSERT_TRUE(backend.init(model.getFullPathName().toRawUTF8(), error)) << error;

    for (const bool precompute: {true, false}) {
        InformativeWaitEngine engine;
        engine.setBackend(&backend);
        auto s = engine.settings();
        s.mode = InformativeWaitEngine::Mode::LineLegato;
        s.bandLow = 55;
        s.bandHigh = 84;
        s.precompute = precompute;
        s.seed = 7;
        engine.setSettings(s);
        std::vector<std::string> events;
        engine.onEvent = [&](const InformativeWaitEngine::Event &e) { events.push_back(e.what); };
        engine.reset(0);

        // the pianist: a 3-note chord every 100 cs, held 80 cs; with IW_LINE_PROBE_LATE each key reaches the
        // engine 5 cs after it was played (as live: the input window and the RT thread's turn)
        const int32_t late = juce::SystemStats::getEnvironmentVariable("IW_LINE_PROBE_LATE", "0").getIntValue();
        struct Key { int32_t on, off, pitch; bool down = false, up = false; };
        std::vector<Key> keys;
        const int roots[] = {60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65};
        for (int i = 0; i < 24; ++i)
            for (const int add: {0, 4, 7})
                keys.push_back({57 + 100 * i, 137 + 100 * i, roots[i % 12] - 12 + add});

        std::map<std::string, std::vector<double>> byWhat;
        int lagSkips = 0, slow = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const double elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto now = static_cast<int32_t>(elapsedMs / 10.0);
            if (now > keys.back().off + 300)
                break;
            for (auto &k: keys) {
                if (! k.down && now >= k.on + late) {
                    engine.noteOn(k.on, k.pitch, 64);
                    k.down = true;
                }
                if (! k.up && now >= k.off + late) {
                    engine.noteOff(k.on, k.pitch, k.off - k.on);
                    k.up = true;
                }
            }
            events.clear();
            const auto a = std::chrono::steady_clock::now();
            (void) engine.step(now);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            std::string what = events.empty() ? "(nothing)" : events.front();
            for (size_t i = 1; i < events.size(); ++i)
                what += "+" + events[i];
            if (ms > 2.0)
                byWhat[what].push_back(ms);
            if (ms > 60.0)
                ++slow;
            for (const auto &e: events)
                lagSkips += e == "lag" ? 1 : 0;
            if (events.empty())
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const auto &st = engine.stats();
        std::printf("\n=== precompute %s: steps over 60 ms %d, lag skips %d, orchestra notes %d, context rebuilds %d, early piano %d, precompute started %d completed %d (%.0f ms total)\n",
                    precompute ? "ON" : "OFF", slow, lagSkips, st.orchestraNotes, st.contextRebuilds, st.earlyPiano, st.precomputeStarted,
                    st.precomputeCompleted, st.precomputeMsTotal);
        for (auto &[what, v]: byWhat) {
            std::sort(v.begin(), v.end());
            std::printf("  %-40s n %3zu  median %6.1f ms  max %6.1f ms\n", what.c_str(), v.size(), v[v.size() / 2], v.back());
        }
    }
}
