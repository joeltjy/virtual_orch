#include <gtest/gtest.h>

#include <JuceHeader.h>

#include <atomic>
#include <memory>
#include <tuple>
#include <vector>

#include <VirtualOrch/AppSession.h>
#include <VirtualOrch/OutputPlayback.h>
#include <VirtualOrch/OutputProcessor.h>

// CC17 on every switch between a hybrid's models (Nov 30 2026): 127 when model 2 (the piano playing) takes over, 0 for
// model 1, on every orchestra channel (1-15), once per switch, so the DAW can map it (e.g. to BBC SO's Tightness).

namespace {

class RecordingOutput : public OutputProcessor {
public:
    void send(NoteOnEvent) override {}
    void send(NoteOffEvent) override {}
    void sendControl(int32_t channel, int32_t controller, int32_t value) override { controls.emplace_back(channel, controller, value); }
    std::vector<std::tuple<int32_t, int32_t, int32_t>> controls;
};

auto expectOneSweep(const std::vector<std::tuple<int32_t, int32_t, int32_t>> &c, int32_t value) -> void {
    ASSERT_EQ(c.size(), 15U);
    for (int32_t ch = 1; ch <= 15; ++ch) {
        EXPECT_EQ(std::get<0>(c[static_cast<size_t>(ch - 1)]), ch);
        EXPECT_EQ(std::get<1>(c[static_cast<size_t>(ch - 1)]), OutputPlayback::kModelSwitchCc);
        EXPECT_EQ(std::get<2>(c[static_cast<size_t>(ch - 1)]), value);
    }
}

} // namespace

TEST(ModelSwitchCc, IsSentOnEveryOrchestraChannelOncePerSwitch) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    auto out = std::make_unique<RecordingOutput>();
    auto *rec = out.get();
    session.outputProcessor = std::move(out);
    std::atomic<bool> model2{false};
    session.outputPlayback.setSimultaneousModelActive([&] { return model2.load(); });
    session.outputPlayback.beginSteps();

    session.outputPlayback.stepOnce(); // first known state: model 1 -> CC17 = 0
    expectOneSweep(rec->controls, 0);
    rec->controls.clear();
    session.outputPlayback.stepOnce(); // no change: nothing sent
    EXPECT_TRUE(rec->controls.empty());

    model2 = true; // model 2 takes over -> 127
    session.outputPlayback.stepOnce();
    expectOneSweep(rec->controls, 127);
    rec->controls.clear();
    session.outputPlayback.stepOnce();
    EXPECT_TRUE(rec->controls.empty());

    model2 = false; // back to model 1 -> 0
    session.outputPlayback.stepOnce();
    expectOneSweep(rec->controls, 0);
    rec->controls.clear();

    session.outputPlayback.setSimultaneousModelActive(nullptr); // a non-hybrid backend: nothing
    session.outputPlayback.stepOnce();
    EXPECT_TRUE(rec->controls.empty());
}

TEST(ModelSwitchCc, IsBoundForTheHybridV14AndNotForOtherBackends) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    auto out = std::make_unique<RecordingOutput>();
    auto *rec = out.get();
    session.outputProcessor = std::move(out);
    session.setMusicModelArch(MusicModelArch::DenseHybridGroup);
    session.outputPlayback.beginSteps();
    session.outputPlayback.stepOnce(); // the v1.4 hybrid starts on model 1
    expectOneSweep(rec->controls, 0);
    rec->controls.clear();
    session.setMusicModelArch(MusicModelArch::DenseAnticipatedPiano);
    session.outputPlayback.stepOnce();
    EXPECT_TRUE(rec->controls.empty());
}
