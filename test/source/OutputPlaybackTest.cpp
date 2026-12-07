// OutputPlaybackTest.cpp developed by Bob Tianqi Wei
#include <gtest/gtest.h>

#include <VirtualOrch/AppTime.h>
#include <VirtualOrch/Metrics.h>
#include <VirtualOrch/OutputPlayback.h>
#include <VirtualOrch/OSCController.h>
#include <VirtualOrch/Sympathetic.h>

namespace {

class RecordingOutput : public OutputProcessor {
public:
    void send(NoteOnEvent event) override {
        velocity = event.velocity;
        ++noteOns;
    }
    void send(NoteOffEvent) override { ++noteOffs; }

    void setExpression(int channel, int level) override {
        levels[static_cast<size_t>(channel - 1)] = level;
    }

    std::array<int, 16> levels{};
    float velocity = 0;
    int noteOns = 0;
    int noteOffs = 0;
};

TEST(OutputPlayback, ExpiredNoteCanPlayForItsOriginalDuration) {
    struct ResetTime {
        ~ResetTime() { AppTime::setSimulatedMs(-1); }
    } resetTime;
    AppTime::setSimulatedMs(1000);
    Metrics metrics;
    Clock clock(metrics);
    OrchestrationTransformer orchestra;
    std::unique_ptr<OutputProcessor> output = std::make_unique<RecordingOutput>();
    auto &recording = static_cast<RecordingOutput &>(*output);
    std::unique_ptr<OSCBufferOutputProcessor> buffer;
    int32_t bufferSize = 0;
    std::atomic source{PlaybackSource::Orchestration};
    OutputPlayback playback(clock, orchestra, output, buffer, bufferSize, source);
    playback.beginSteps();

    const OrchestrationNote note{
        .token = Token{10, static_cast<int32_t>(Vocab::DurOffset) + 20,
                       static_cast<int32_t>(Vocab::NoteOffset) + 60},
        .velocity = 100,
        .localInstrumentId = 6,
    };

    // Off: the expired note (10-30) still sounds the floor, kMinNoteCs from when it goes out (40-50; hybrid v1.6)
    clock.startAtTime(40);
    orchestra.outputTokenQueue.push(note);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOns, 1);
    EXPECT_EQ(recording.noteOffs, 0);
    clock.setTime(40 + OutputPlayback::kMinNoteCs);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 1);

    // On: it plays its original 20 cs from now (50-70)
    playback.playLateNotes = true;
    orchestra.outputTokenQueue.push(note);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOns, 2);
    EXPECT_EQ(recording.noteOffs, 1);

    clock.setTime(69);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 1);

    clock.setTime(70);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 2);
}

TEST(OutputPlayback, MarkerGesturesModulateLevelShortenNotesAndAccentAttacks) {
    auto &gestures = Sympathetic::state();
    struct Restore {
        ~Restore() {
            auto &state = Sympathetic::state();
            state.masterLevel = 127;
            state.partLevels[7] = 127;
            state.tremoloParts = 0;
            state.staccatoParts = 0;
            state.accentParts = 0;
            state.tangibleMask = Sympathetic::kTangibleInactive;
            AppTime::setSimulatedMs(-1);
        }
    } restore;
    AppTime::setSimulatedMs(1000);
    gestures.masterLevel = 100;
    gestures.setPartLevel(Sympathetic::bit(7), 80);
    gestures.setPartLevel(Sympathetic::bit(7), 64);
    gestures.tangibleMask = Sympathetic::bit(7);
    gestures.staccatoParts = Sympathetic::bit(7);
    gestures.accentParts = Sympathetic::bit(7);

    Metrics metrics;
    Clock clock(metrics);
    OrchestrationTransformer orchestra;
    std::unique_ptr<OutputProcessor> output = std::make_unique<RecordingOutput>();
    auto &recording = static_cast<RecordingOutput &>(*output);
    std::unique_ptr<OSCBufferOutputProcessor> buffer;
    int32_t bufferSize = 0;
    std::atomic source{PlaybackSource::Orchestration};
    OutputPlayback playback(clock, orchestra, output, buffer, bufferSize, source);
    playback.beginSteps();

    clock.startAtTime(10);
    orchestra.outputTokenQueue.push({
        .token = Token{10, static_cast<int32_t>(Vocab::DurOffset) + 20,
                       static_cast<int32_t>(Vocab::NoteOffset) + 72},
        .velocity = 100,
        .localInstrumentId = 7,
    });
    playback.stepOnce();
    EXPECT_EQ(recording.noteOns, 1);
    EXPECT_EQ(recording.levels[5], 50);
    EXPECT_EQ(recording.levels[6], 100);
    EXPECT_FLOAT_EQ(recording.velocity, 125.0f / 127.0f);

    gestures.tremoloParts = Sympathetic::bit(7);
    AppTime::setSimulatedMs(1040);
    playback.stepOnce();
    EXPECT_EQ(recording.levels[5], 30);
    EXPECT_EQ(recording.levels[6], 100);

    clock.setTime(19);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 0);
    clock.setTime(20);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 1);

    gestures.tangibleMask = Sympathetic::kTangibleInactive;
    playback.stepOnce();
    EXPECT_EQ(recording.levels[5], 50);
}

TEST(OutputPlayback, ConductingStopMutesWithoutClearingFutureNotesOrEnablingCues) {
    struct Restore {
        ~Restore() {
            Sympathetic::state().outputMuted = false;
            AppTime::setSimulatedMs(-1);
        }
    } restore;
    AppTime::setSimulatedMs(1000);
    auto &gestures = Sympathetic::state();
    ASSERT_FALSE(gestures.enabled.load());

    Metrics metrics;
    Clock clock(metrics);
    OrchestrationTransformer orchestra;
    std::unique_ptr<OutputProcessor> output = std::make_unique<RecordingOutput>();
    auto &recording = static_cast<RecordingOutput &>(*output);
    std::unique_ptr<OSCBufferOutputProcessor> buffer;
    int32_t bufferSize = 0;
    std::atomic source{PlaybackSource::Orchestration};
    OutputPlayback playback(clock, orchestra, output, buffer, bufferSize, source);
    playback.beginSteps();

    OrchestrationNote note{
        .token = Token{10, static_cast<int32_t>(Vocab::DurOffset) + 50,
                       static_cast<int32_t>(Vocab::NoteOffset) + 72},
        .velocity = 100,
        .localInstrumentId = 7,
    };
    clock.startAtTime(10);
    orchestra.outputTokenQueue.push(note);
    playback.stepOnce();
    ASSERT_EQ(recording.noteOns, 1);

    juce::DatagramSocket socket;
    OSCController gesturesReceiver(socket);
    gesturesReceiver.oscMessageReceived(juce::OSCMessage("/sym/stop"));
    EXPECT_FALSE(gestures.enabled.load());
    note.token.time = 20;
    orchestra.outputTokenQueue.push(note);
    note.token.time = 30;
    orchestra.outputTokenQueue.push(note);
    clock.setTime(20);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOffs, 1);
    EXPECT_EQ(recording.noteOns, 1);

    gesturesReceiver.oscMessageReceived(juce::OSCMessage("/sym/play"));
    EXPECT_FALSE(gestures.enabled.load());
    clock.setTime(30);
    playback.stepOnce();
    EXPECT_EQ(recording.noteOns, 2);
}

} // namespace
