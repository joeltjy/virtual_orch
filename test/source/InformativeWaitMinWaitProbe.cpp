#include <gtest/gtest.h>

#include <JuceHeader.h>

#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/reduction/InformativeWaitEngine.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"

#include <algorithm>
#include <map>
#include <string>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

auto median(std::vector<double> v) -> double {
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

// Opt-in (IW_MINWAIT_PROBE=1): model 2 of Hybrid v1.1 on the real model, in real time, with slow chords
// about 1 s apart (rubato +-10%) that reach the engine 5 cs after they are played. With and without a
// 250 ms minimum WAIT (a shorter one replaced by an orchestra onset): the lead time a drawn WAIT gives the precompute, and how the fires were served.
TEST(InformativeWaitMinWaitProbe, precomputeWithAndWithoutTheMinimumWait) {
    if (juce::SystemStats::getEnvironmentVariable("IW_MINWAIT_PROBE", "").isEmpty())
        GTEST_SKIP() << "set IW_MINWAIT_PROBE=1";
    const auto model = modelsDir().getChildFile("rt_simultaneous_latest.onnx");
    ASSERT_TRUE(model.existsAsFile());
    StreamingKv::OnnxBackend backend;
    std::string error;
    ASSERT_TRUE(backend.init(model.getFullPathName().toRawUTF8(), error)) << error;
    const int chords = juce::SystemStats::getEnvironmentVariable("IW_MINWAIT_PROBE_CHORDS", "40").getIntValue();

    struct Variant { int32_t minWait; bool redraw; const char *name; };
    std::vector<Variant> variants{Variant{0, false, "no minimum"}, Variant{25, false, "250 ms, note at the predicted onset"},
                                  Variant{25, true, "250 ms, onset redrawn"}};
    // IW_MINWAIT_PROBE_ONLY=<index>: one variant only
    if (const auto only = juce::SystemStats::getEnvironmentVariable("IW_MINWAIT_PROBE_ONLY", ""); only.isNotEmpty())
        variants = {variants[static_cast<size_t>(only.getIntValue())]};
    for (const auto &v: variants) {
        const int32_t minWait = v.minWait;
        InformativeWaitEngine engine;
        engine.setBackend(&backend);
        auto w = engine.settings();
        // as HybridInformativeWaitReductionTransformer::applySettings sets model 2
        w.mode = InformativeWaitEngine::Mode::Unconstrained;
        w.precompute = true;
        w.seed = 11;
        w.rewriteHeldDurations = true;
        w.holdCommitCs = 1000;
        w.minDurationCs = 10;
        w.maxDurationCs = 500;
        w.maxChordNotes = 10;
        w.chordLateCs = 0;
        w.drawAheadCs = 1 << 20;
        w.noWaitAfterExpiry = true;
        w.fireWindowCs = 6;
        w.waitTopK = 3;
        w.ascendingChords = true;
        w.maxAheadCs = 300;
        w.minWaitCs = minWait;
        w.shortWaitRedraw = v.redraw;
        w.expiryGraceCs = 20; // as Hybrid v1.1 now
        // IW_MINWAIT_PROBE_NOHOLD=1: held keys are written at once with their estimated length (not kept open)
        if (juce::SystemStats::getEnvironmentVariable("IW_MINWAIT_PROBE_NOHOLD", "").isNotEmpty())
            w.rewriteHeldDurations = false;
        engine.setSettings(w);

        int32_t now = 0;
        std::vector<double> lead, placedMs[2];
        int waits = 0, fires = 0, hits = 0, partial = 0, decoded = 0, expired = 0, early = 0;
        engine.onEvent = [&](const InformativeWaitEngine::Event &e) {
            if (e.what == "wait") {
                ++waits;
                lead.push_back(10.0 * (e.atCs + e.a - now)); // ms from the draw to the predicted onset
            } else if (e.what == "fire") {
                ++fires;
            } else if (e.what == "hit") {
                ++hits;
            } else if (e.what == "miss") {
                (e.text.find("branch had") != std::string::npos && e.text.find("had 0 of") == std::string::npos ? partial : decoded)++;
            } else if (e.what == "placed") {
                placedMs[e.text.rfind("precomputed", 0) == 0 ? 0 : 1].push_back(e.b / 1000.0);
            } else if (e.what == "expired") {
                ++expired;
            } else if (e.what == "early") {
                ++early;
            }
        };
        struct Key { int32_t on, off, pitch; bool down = false, up = false; };
        std::vector<Key> keys;
        // IW_MINWAIT_PROBE_KEYS=<file>: "onset offset pitch velocity" per line (cs), e.g. from a session log
        const juce::File keyFile(juce::SystemStats::getEnvironmentVariable("IW_MINWAIT_PROBE_KEYS", ""));
        int32_t firstKey = 0;
        if (keyFile.existsAsFile()) {
            juce::StringArray lines;
            keyFile.readLines(lines);
            for (const auto &line: lines) {
                juce::StringArray f;
                f.addTokens(line, " ", "");
                if (f.size() >= 3)
                    keys.push_back({f[0].getIntValue(), f[1].getIntValue(), f[2].getIntValue()});
            }
            firstKey = keys.empty() ? 0 : keys.front().on - 80;
        }
        engine.reset(firstKey);
        std::vector<int32_t> orchAt;
        std::vector<std::string> stepEvents;
        std::map<std::string, std::vector<double>> stepMs;
        engine.onEvent = [&, inner = engine.onEvent](const InformativeWaitEngine::Event &e) {
            inner(e);
            stepEvents.push_back(e.what);
            if (e.what == "orch")
                orchAt.push_back(now);
        };
        const int roots[] = {60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65};
        int32_t at = 80;
        uint32_t lcg = 12345;
        for (int i = 0; ! keyFile.existsAsFile() && i < chords; ++i) {
            for (const int add: {0, 4, 7})
                keys.push_back({at, at + 80, roots[i % 12] - 12 + add});
            lcg = lcg * 1664525u + 1013904223u;
            at += 100 + static_cast<int32_t>((lcg >> 16) % 21) - 10; // 0.9 .. 1.1 s
        }
        const int32_t late = 5;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            now = firstKey + static_cast<int32_t>(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0);
            if (now > keys.back().off + 200)
                break;
            for (auto &k: keys) {
                if (! k.down && now >= k.on + late) {
                    // the key landed `late` cs ago: the fire is timed from then
                    const auto landed = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch()).count()
                                        - static_cast<int64_t>(late) * 10000;
                    engine.noteOn(k.on, k.pitch, 64, landed);
                    k.down = true;
                }
                if (! k.up && now >= k.off + late) {
                    engine.noteOff(k.on, k.pitch, k.off - k.on);
                    k.up = true;
                }
            }
            stepEvents.clear();
            const auto sa = std::chrono::steady_clock::now();
            const auto out = engine.step(now);
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sa).count();
            if (sms > 2.0) {
                std::string what = stepEvents.empty() ? "(nothing logged)" : stepEvents.front();
                for (size_t i = 1; i < stepEvents.size() && i < 4; ++i)
                    what += "+" + stepEvents[i];
                stepMs[what].push_back(sms);
            }
            if (out.empty())
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        std::vector<double> lead250;
        for (const double x: lead)
            lead250.push_back(x >= 250.0 ? 1.0 : 0.0);
        std::printf("\n=== %s: WAITs %d (lead to the predicted onset: median %.0f ms, min %.0f ms, %.0f%% >= 250 ms)\n",
                    v.name, waits, median(lead),
                    lead.empty() ? 0.0 : *std::min_element(lead.begin(), lead.end()),
                    lead.empty() ? 0.0 : 100.0 * std::count(lead250.begin(), lead250.end(), 1.0) / static_cast<double>(lead.size()));
        std::printf("    fires %d: precomputed %d, partly precomputed %d, decoded on the spot %d | expired %d, early %d | short WAITs replaced %d, orchestra notes %d\n",
                    fires, hits, partial, decoded, expired, early, engine.stats().shortWaitsReplaced, engine.stats().orchestraNotes);
        std::printf("    key -> orchestra placed: precomputed median %.0f ms (n %zu), decoded median %.0f ms (n %zu)\n",
                    median(placedMs[0]), placedMs[0].size(), median(placedMs[1]), placedMs[1].size());
        const auto &st = engine.stats();
        std::printf("    precompute started %d, completed %d; context rebuilds %d\n", st.precomputeStarted,
                    st.precomputeCompleted, st.contextRebuilds);
        std::printf("    step times by what the step did (> 2 ms):\n");
        std::vector<std::pair<double, std::string>> totals;
        for (auto &[what, ms]: stepMs) {
            double sum = 0;
            for (const double x: ms)
                sum += x;
            totals.push_back({sum, what});
        }
        std::sort(totals.rbegin(), totals.rend());
        for (size_t i = 0; i < totals.size() && i < 10; ++i) {
            auto &ms = stepMs[totals[i].second];
            std::sort(ms.begin(), ms.end());
            std::printf("      %-36s n %4zu  median %6.1f ms  max %7.1f ms  total %6.1f s\n", totals[i].second.c_str(), ms.size(),
                        ms[ms.size() / 2], ms.back(), totals[i].first / 1000.0);
        }
        // orchestra notes drawn per 10 s of the run (clock s: count), to see whether it stops
        std::map<int, int> per10;
        for (const int32_t c: orchAt)
            ++per10[c / 1000 * 10];
        std::printf("    orchestra notes drawn per 10 s:");
        for (int sec = firstKey / 1000 * 10; sec <= keys.back().off / 100; sec += 10)
            std::printf(" %d:%d", sec, per10.count(sec) ? per10[sec] : 0);
        std::printf("\n");
    }
}
