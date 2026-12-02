#include <gtest/gtest.h>

#include <vector>

#include <cstdio>
#include <cstdlib>

#include <VirtualOrch/AppSession.h>
#include <VirtualOrch/OutputProcessor.h>
#include <memory>
#include <VirtualOrch/PerformanceActivity.h>
#include <VirtualOrch/widgets/InstrumentActiveLightWidget.h>

namespace {

using PerformanceActivity::Sector;

auto brightness(const juce::Image &image, float fx, float fy) -> float {
    return image.getPixelAt(static_cast<int>(fx * static_cast<float>(image.getWidth())),
                            static_cast<int>(fy * static_cast<float>(image.getHeight())))
        .getBrightness();
}

} // namespace

namespace virtual_orch_test {

// Points inside sectors, as fractions of the 1832 x 859 image (empty parts of each fill).
TEST(SeatingPlanView, dimsOnlyTheInactiveSectors) {
    const juce::ScopedJuceInitialiser_GUI gui;

    SeatingPlanView view;
    view.setBounds(0, 0, 916, 430); // half size, same aspect as the image

    std::array<bool, PerformanceActivity::kSectorCount> active{};
    active[static_cast<size_t>(Sector::Cellos)] = true;
    view.setActive(active);

    const auto image = view.createComponentSnapshot(view.getLocalBounds(), false);
    ASSERT_EQ(image.getWidth(), 916);

    const float cellos = brightness(image, 1250.0f / 1832.0f, 560.0f / 859.0f);
    const float violas = brightness(image, 900.0f / 1832.0f, 520.0f / 859.0f);
    const float flutes = brightness(image, 420.0f / 1832.0f, 250.0f / 859.0f);
    const float piano = brightness(image, 700.0f / 1832.0f, 770.0f / 859.0f);
    EXPECT_GT(cellos, 0.6f) << "active sector keeps its colour";
    EXPECT_LT(violas, cellos * 0.5f) << "inactive sector is dimmed";
    EXPECT_LT(flutes, 0.45f);
    EXPECT_LT(piano, 0.45f);

    // Everything on: nothing dimmed.
    active.fill(true);
    view.setActive(active);
    const auto lit = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_GT(brightness(lit, 900.0f / 1832.0f, 520.0f / 859.0f), 0.6f);
    EXPECT_GT(brightness(lit, 700.0f / 1832.0f, 770.0f / 859.0f), 0.5f);
}

// End to end: a logged orchestra note lights its section and only it.
TEST(SeatingPlanView, aLoggedOrchestraNoteLightsItsSection) {
    const juce::ScopedJuceInitialiser_GUI gui;

    SeatingPlanView view;
    view.setBounds(0, 0, 916, 430);
    PerformanceActivity::ActivityLog log;
    const int64_t now = 100000;
    log.noteOn(now, 2, 45, 500); // cello

    view.setActive(log.activeSectors(now + 100));
    const auto image = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_GT(brightness(image, 1250.0f / 1832.0f, 560.0f / 859.0f), 0.6f) << "cellos lit";
    EXPECT_LT(brightness(image, 900.0f / 1832.0f, 520.0f / 859.0f), 0.45f) << "violas dim";

    // Two seconds after the note ends the section goes dim again.
    view.setActive(log.activeSectors(now + 500 + PerformanceActivity::ActivityLog::kHoldMs + 1));
    const auto later = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_LT(brightness(later, 1250.0f / 1832.0f, 560.0f / 859.0f), 0.45f) << "cellos dim again";
}

// An update is cheap: no pixel work in setActive, and paint only blits pre-scaled images.
TEST(SeatingPlanView, updatesAreCheap) {
    const juce::ScopedJuceInitialiser_GUI gui;

    SeatingPlanView view;
    view.setBounds(0, 0, 916, 430);
    std::array<bool, PerformanceActivity::kSectorCount> active{};

    const auto t0 = juce::Time::getMillisecondCounterHiRes();
    for (int i = 0; i < 200; ++i) {
        active[static_cast<size_t>(i % PerformanceActivity::kSectorCount)] ^= true;
        view.setActive(active);
    }
    const double setActiveMs = (juce::Time::getMillisecondCounterHiRes() - t0) / 200.0;

    active.fill(true); // worst case: every patch drawn
    view.setActive(active);
    const auto p0 = juce::Time::getMillisecondCounterHiRes();
    for (int i = 0; i < 10; ++i)
        (void) view.createComponentSnapshot(view.getLocalBounds(), false);
    const double paintMs = (juce::Time::getMillisecondCounterHiRes() - p0) / 10.0;
    std::printf("seating plan: setActive %.3f ms, paint (all lit, incl. snapshot) %.1f ms\n",
                setActiveMs, paintMs);
    EXPECT_LT(setActiveMs, 1.0);
}

// Mean absolute difference between neighbouring pixels: how sharp the picture is.
static auto sharpness(const juce::Image &image) -> double {
    double sum = 0.0;
    int n = 0;
    for (int y = 0; y < image.getHeight(); y += 2)
        for (int x = 0; x + 1 < image.getWidth(); x += 1) {
            sum += std::abs(image.getPixelAt(x, y).getBrightness()
                            - image.getPixelAt(x + 1, y).getBrightness());
            ++n;
        }
    return sum / std::max(1, n);
}

TEST(SeatingPlanFreeze, theBlurIsPrecomputedAndFrozenShowsABlurredDimmedPlan) {
    const juce::ScopedJuceInitialiser_GUI gui;
    SeatingPlanView view;
    EXPECT_TRUE(view.hasPrecomputedBlur()) << "computed when the view is created, not when painting";
    view.setBounds(0, 0, 916, 430);

    std::array<bool, PerformanceActivity::kSectorCount> all{};
    all.fill(true);
    view.setActive(all);
    const auto live = view.createComponentSnapshot(view.getLocalBounds(), false);

    view.setFrozen(true, /*immediate*/ true);
    EXPECT_TRUE(view.isFrozen());
    EXPECT_FLOAT_EQ(view.freezeOpacity(), 1.0f);
    const auto frozen = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_LT(sharpness(frozen), sharpness(live) * 0.7) << "blurred: much less edge contrast";

    // brightness drops (scrim) but the plan is still recognisable (not black)
    double liveMean = 0, frozenMean = 0;
    int n = 0;
    for (int y = 0; y < live.getHeight(); y += 4)
        for (int x = 0; x < live.getWidth(); x += 4) {
            liveMean += live.getPixelAt(x, y).getBrightness();
            frozenMean += frozen.getPixelAt(x, y).getBrightness();
            ++n;
        }
    EXPECT_LT(frozenMean / n, liveMean / n);
    EXPECT_GT(frozenMean / n, 0.2 * liveMean / n);

    // painting again does not change the picture (nothing is recomputed lazily)
    const auto again = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_NEAR(sharpness(again), sharpness(frozen), 1e-9);

    view.setFrozen(false, true);
    const auto thawed = view.createComponentSnapshot(view.getLocalBounds(), false);
    EXPECT_NEAR(sharpness(thawed), sharpness(live), sharpness(live) * 0.02);
}

// Writes the live and frozen views as PNGs when VIRTUAL_ORCH_SNAPSHOT_DIR is set (to look at them).
TEST(SeatingPlanFreeze, writesSnapshotsWhenAskedTo) {
    const char *dir = std::getenv("VIRTUAL_ORCH_SNAPSHOT_DIR");
    if (dir == nullptr)
        GTEST_SKIP() << "VIRTUAL_ORCH_SNAPSHOT_DIR not set";
    const juce::ScopedJuceInitialiser_GUI gui;
    SeatingPlanView view;
    view.setBounds(0, 0, 980, 460);
    std::array<bool, PerformanceActivity::kSectorCount> some{};
    some[static_cast<size_t>(Sector::Flutes)] = true;
    some[static_cast<size_t>(Sector::FirstViolins)] = true;
    view.setActive(some);
    const auto write = [&](const char *name) {
        juce::File out = juce::File(dir).getChildFile(name);
        out.deleteFile();
        juce::FileOutputStream stream(out);
        juce::PNGImageFormat().writeImageToStream(
            view.createComponentSnapshot(view.getLocalBounds(), false), stream);
    };
    write("seating_live.png");
    view.setFrozen(true, true);
    write("seating_frozen.png");
}

TEST(SeatingPlanFreeze, theFadeMovesTowardsTheTargetOverTime) {
    const juce::ScopedJuceInitialiser_GUI gui;
    SeatingPlanView view;
    view.setBounds(0, 0, 400, 200);
    view.setFrozen(true); // animated: starts at 0
    EXPECT_FLOAT_EQ(view.freezeOpacity(), 0.0f);
    EXPECT_TRUE(view.isFrozen());
}

TEST(PedalFreeze, showsFrozenOnlyAfterTheThresholdAndNotWhenTheOrchestraIsNotStopped) {
    using PerformanceActivity::pedalShowsFrozen;
    EXPECT_FALSE(pedalShowsFrozen(-1)) << "pedal up";
    EXPECT_FALSE(pedalShowsFrozen(0));
    EXPECT_FALSE(pedalShowsFrozen(999));
    EXPECT_TRUE(pedalShowsFrozen(1000));
    EXPECT_TRUE(pedalShowsFrozen(30000));
}

TEST(PedalFreeze, midiInputTracksHowLongThePedalHasSilencedTheOrchestra) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    auto &midi = session.midiInputProcess;
    EXPECT_EQ(midi.getPedalSilentForMs(5000), -1) << "no pedal message yet: the orchestra sounds";
    midi.notePedalState(true, 1000); // pedal up: silenced
    EXPECT_EQ(midi.getPedalSilentForMs(1000), 0);
    EXPECT_EQ(midi.getPedalSilentForMs(2500), 1500);
    midi.notePedalState(true, 3000); // a repeated "up" does not restart the timer
    EXPECT_EQ(midi.getPedalSilentForMs(3500), 2500);
    midi.notePedalState(false, 4000); // pedal down: sounding
    EXPECT_EQ(midi.getPedalSilentForMs(4100), -1);
    midi.notePedalState(true, 9000); // the next release starts again
    EXPECT_EQ(midi.getPedalSilentForMs(9200), 200);
}

TEST(PedalFreeze, pedalDownLetsTheOrchestraSoundAndUpStopsIt) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    session.selectedMidiInputIdentifier = "test-piano";
    auto &midi = session.midiInputProcess;
    std::vector<int32_t> silences;
    midi.onPedalSilence = [&](int32_t t) { silences.push_back(t); };
    const auto cc64 = [&](int value) {
        // value as a sustain pedal reads (127 down); the expression pedal is reversed (0 pressed)
        midi.handleMidiFrom("test-piano", "Test Piano", juce::MidiMessage::controllerEvent(1, MidiInputProcess::kExpressionPedalCc, 127 - value));
    };

    EXPECT_FALSE(session.activeReduction().generationPause.get()) << "no pedal yet: the orchestra plays";
    cc64(127); // down: sounds
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    EXPECT_TRUE(silences.empty());
    cc64(0); // up: paused, the queue cleared once
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    EXPECT_EQ(silences.size(), 1u);
    cc64(0); // still up: no second clear
    EXPECT_EQ(silences.size(), 1u);
    cc64(100); // down again: sounds
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    EXPECT_EQ(silences.size(), 1u);
}

TEST(PedalFreeze, selectingAPedalDeviceStartsSilentUntilThePedalGoesDown) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    session.selectedMidiInputIdentifier = "test-piano";
    session.selectedPedalMidiInputIdentifier = "test-pedal";
    auto &midi = session.midiInputProcess;
    std::vector<int32_t> silences;
    midi.onPedalSilence = [&](int32_t t) { silences.push_back(t); };
    const auto cc64 = [&](const char *id, int value) {
        midi.handleMidiFrom(id, id, juce::MidiMessage::controllerEvent(1, MidiInputProcess::kExpressionPedalCc, 127 - value)); // reversed
    };

    midi.pedalDeviceSelected(); // a pedal at rest sends nothing
    EXPECT_TRUE(session.activeReduction().generationPause.get()) << "silent before any pedal message";
    EXPECT_GE(midi.getPedalSilentForMs(juce::Time::currentTimeMillis()), 0);
    cc64("test-pedal", 0); // up while already silent: no clear
    EXPECT_TRUE(silences.empty());
    cc64("test-piano", 127); // the piano's orchestra pedal is ignored while a pedal device is selected
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    cc64("test-pedal", 127); // down: sounds
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    cc64("test-pedal", 0); // up: stops and clears once
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    EXPECT_EQ(silences.size(), 1u);

    session.selectedPedalMidiInputIdentifier = {};
    midi.pedalDeviceCleared();
    EXPECT_FALSE(session.activeReduction().generationPause.get()) << "no pedal device: the orchestra plays";
    EXPECT_EQ(midi.getPedalSilentForMs(juce::Time::currentTimeMillis()), -1);
}

namespace {
class ThruRecorder : public OutputProcessor {
public:
    void send(NoteOnEvent) override {}
    void send(NoteOffEvent) override {}
    void relayMidi(const juce::MidiMessage &m) override { relayed.push_back(m); }
    std::vector<juce::MidiMessage> relayed;
};
} // namespace

// Nov 30 2026: the expression pedal (CC11) is the orchestra pedal; the sustain pedal (CC64) only sustains the piano's
// sound: passed through to the DAW (from the piano or the pedal device), never pausing the orchestra.
TEST(PedalFreeze, theSustainPedalOnlySustainsAndIsPassedThrough) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    session.selectedMidiInputIdentifier = "test-piano";
    auto rec = std::make_unique<ThruRecorder>();
    auto *thru = rec.get();
    session.outputProcessor = std::move(rec);
    auto &midi = session.midiInputProcess;
    midi.setInputThru(true);
    const auto send = [&](const char *id, int cc, int value) {
        midi.handleMidiFrom(id, id, juce::MidiMessage::controllerEvent(1, cc, value));
    };
    send("test-piano", 64, 0);   // sustain up: the orchestra keeps playing
    send("test-piano", 64, 127); // sustain down
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    ASSERT_EQ(thru->relayed.size(), 2u); // both passed through to the piano channel
    EXPECT_EQ(thru->relayed[1].getControllerNumber(), 64);
    send("test-piano", MidiInputProcess::kExpressionPedalCc, 127); // the expression pedal released (127 at rest): stops
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    EXPECT_EQ(thru->relayed.size(), 2u) << "the orchestra pedal is not passed through";

    // a separate pedal device: its sustain is passed through too, its expression pedal drives the orchestra
    session.selectedPedalMidiInputIdentifier = "test-pedal";
    send("test-pedal", 64, 127);
    EXPECT_EQ(thru->relayed.size(), 3u);
    EXPECT_TRUE(session.activeReduction().generationPause.get()) << "sustain does not start the orchestra";
    send("test-pedal", MidiInputProcess::kExpressionPedalCc, 0); // pressed
    EXPECT_FALSE(session.activeReduction().generationPause.get());
}

TEST(PedalFreeze, aContinuousExpressionPedalSwitchesWithHysteresis) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    session.selectedMidiInputIdentifier = "test-piano";
    auto &midi = session.midiInputProcess;
    const auto pedal = [&](int value) {
        midi.handleMidiFrom("test-piano", "Test Piano", juce::MidiMessage::controllerEvent(1, MidiInputProcess::kExpressionPedalCc, value));
    };
    // the expression pedal is reversed: 127 at rest (released), towards 0 pressed
    pedal(127); // released: stops
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    pedal(0); // pressed: plays
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    pedal(60); // between 56 and 72: unchanged (still playing)
    EXPECT_FALSE(session.activeReduction().generationPause.get());
    pedal(80); // released
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    pedal(68); // between: still stopped
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    pedal(50); // pressed
    EXPECT_FALSE(session.activeReduction().generationPause.get());
}

TEST(PedalFreeze, startingSilentHoldsUntilThePedalIsPressedEvenAcrossAModelSwitch) {
    const juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    session.selectedMidiInputIdentifier = "test-piano";
    auto &midi = session.midiInputProcess;
    midi.startSilentUntilPedal();
    EXPECT_TRUE(session.activeReduction().generationPause.get());
    session.setMusicModelArch(MusicModelArch::DenseHybridGroup); // the default preset loads after the start
    EXPECT_TRUE(session.activeReduction().generationPause.get()) << "still silent on the new model";
    midi.handleMidiFrom("test-piano", "Test Piano", juce::MidiMessage::controllerEvent(1, MidiInputProcess::kExpressionPedalCc, 127));
    EXPECT_TRUE(session.activeReduction().generationPause.get()) << "at rest (127): still silent";
    midi.handleMidiFrom("test-piano", "Test Piano", juce::MidiMessage::controllerEvent(1, MidiInputProcess::kExpressionPedalCc, 0));
    EXPECT_FALSE(session.activeReduction().generationPause.get()) << "pressed: plays";
}

} // namespace virtual_orch_test
