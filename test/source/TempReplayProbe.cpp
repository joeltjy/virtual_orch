// TEMP (not committed): replay a session's keys through Hybrid v1.1 with the real models, in real time.
// IW_ORACLE=1: each key-down already carries its true final length (as in the training data).
#include <gtest/gtest.h>
#include <fstream>
#include <JuceHeader.h>
#include <VirtualOrch/Clock.h>
#include <VirtualOrch/SessionLog.h>
#include <VirtualOrch/OpLog.h>
#include <VirtualOrch/reduction/DenseTypes.h>
#include <VirtualOrch/reduction/HybridInformativeWaitReductionTransformer.h>
TEST(TempReplayProbe, session) {
    const auto keysFile = juce::File(std::getenv("IW_KEYS") ? std::getenv("IW_KEYS") : "/tmp/claude-1000/keys2.json");
    if (! keysFile.existsAsFile()) GTEST_SKIP();
    const bool oracle = std::getenv("IW_ORACLE") != nullptr;
    const auto j = juce::JSON::parse(keysFile.loadFileAsString());
    SessionLog::start(juce::File(std::getenv("IW_LOG") ? std::getenv("IW_LOG") : "/tmp/claude-1000/replay_session.log"));
    const auto dir = juce::File::getSpecialLocation(juce::File::userHomeDirectory).getChildFile("Documents/virtual_orch_models");
    ModelConfig config;
    HybridInformativeWaitReductionTransformer hy(config);
    ASSERT_TRUE(hy.init(dir.getChildFile("rt_continuation_latest.onnx").getFullPathName().toRawUTF8(),
                        dir.getChildFile(std::getenv("IW_M2") ? std::getenv("IW_M2") : "rt_simultaneous_latest.onnx").getFullPathName().toRawUTF8())) << hy.lastInitError;
    struct N { int on, off, p, v; };
    std::vector<N> notes;
    for (auto &n: *j["notes"].getArray()) notes.push_back({(int) n[0], (int) n[1], (int) n[2], (int) n[3]});
    std::vector<std::pair<int, bool>> pedal;
    for (auto &p: *j["pedal"].getArray()) pedal.push_back({(int) p[0], p[1].toString() == "down"});
    int end = 0;
    for (auto &n: notes) end = std::max(end, n.off + 100);
    int32_t now = 0;
    Metrics metrics;
    Clock clock(metrics);
    hy.clock = &clock;
    hy.nowCsProvider = [&] { return now; };
    hy.wallMsProvider = [&] { return static_cast<int64_t>(now) * 10; };
    hy.tdValueProvider = [] { return 4; };
    hy.pianoSilentForMs = [&]() -> int64_t {
        int32_t last = INT32_MIN;
        for (auto &n: notes) {
            if (n.on <= now && n.off > now) return 0;
            if (n.off <= now) last = std::max(last, n.off);
        }
        return last == INT32_MIN ? INT64_MAX : static_cast<int64_t>(now - last) * 10;
    };
    std::unique_ptr<std::ofstream> oplogOut;
    if (std::getenv("IW_OPLOG")) {
        oplogOut = std::make_unique<std::ofstream>(std::getenv("IW_OPLOG"));
        OpLog::setCapture([&](const std::string &line) { *oplogOut << line << "\n"; });
    }
    hy.setGenerationPause(true, "start");
    const auto noteToken = [](int on, int dur, int p, int v) {
        Token t{on, static_cast<int32_t>(DenseVocab::DurOffset) + dur, static_cast<int32_t>(DenseVocab::NoteOffset) + p};
        t.velocity = v;
        return t;
    };
    const double t0 = juce::Time::getMillisecondCounterHiRes();
    for (now = 0; now < end; ++now) {
        while (juce::Time::getMillisecondCounterHiRes() - t0 < now * 10.0)
            juce::Thread::sleep(1);
        if (now == 0) clock.startAtTime(0);
        for (auto &p: pedal)
            if (p.first == now) {
                if (! p.second) hy.requestModeCut(now, "pedal up");
                hy.setGenerationPause(! p.second, "pedal");
            }
        for (auto &n: notes) {
            const int len = std::max(1, n.off - n.on);
            if (n.on == now)
                hy.inputTokenQueue.push(noteToken(n.on, oracle ? len : config.inputDuration, n.p, n.v));
            if (n.off == now && ! oracle)
                hy.updatesFromFilter.push(TokenUpdate{noteToken(n.on, config.inputDuration, n.p, n.v), noteToken(n.on, len, n.p, n.v)});
        }
        hy.stepOnce();
    }
    OpLog::setCapture(nullptr);
    SessionLog::stop();
}
