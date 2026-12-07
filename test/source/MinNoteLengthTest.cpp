#include <gtest/gtest.h>

#include <JuceHeader.h>

#include <cmath>
#include <memory>
#include <vector>

#include <VirtualOrch/AccompanimentMix.h>
#include <VirtualOrch/AppSession.h>
#include <VirtualOrch/AppTime.h>
#include <VirtualOrch/OutputPlayback.h>
#include <VirtualOrch/OutputProcessor.h>

// Every orchestra note sounds at least 100 ms (OutputPlayback::kMinNoteCs; Joel, Dec 6 2026).

namespace {

struct Ev {
    bool on;
    int32_t pitch;
    uint32_t at;
    int32_t vel = 0;
};

class Rec : public OutputProcessor {
public:
    explicit Rec(Clock &c) : clock(c) {}
    void send(NoteOnEvent e) override { evs.push_back({true, e.note, clock.getTime(), static_cast<int32_t>(std::lround(e.velocity * 127.0f))}); }
    void send(NoteOffEvent e) override { evs.push_back({false, e.note, clock.getTime()}); }
    Clock &clock;
    std::vector<Ev> evs;
};

constexpr int32_t kFlute = 7;

auto note(int32_t t, int32_t dur, int32_t pitch, int64_t id) -> OrchestrationNote {
    Token tok{t, static_cast<int32_t>(Vocab::DurOffset) + dur,
              static_cast<int32_t>(Vocab::NoteOffset) + Config::MaxPitch * kFlute + pitch};
    tok.velocity = 80;
    OrchestrationNote n;
    n.token = tok;
    n.velocity = 80;
    n.localInstrumentId = kFlute;
    n.outputId = id;
    return n;
}

// The clock runs on simulated time (AppTime): clock cs t = simulated ms 100000 + 10 t.
struct SimTime {
    SimTime() { AppTime::setSimulatedMs(100000.0); }
    ~SimTime() { AppTime::setSimulatedMs(-1.0); }
};

struct Rig {
    SimTime sim;
    juce::ScopedJuceInitialiser_GUI gui;
    AppSession session;
    Rec *rec = nullptr;
    Rig() {
        auto out = std::make_unique<Rec>(session.clock);
        rec = out.get();
        session.outputProcessor = std::move(out);
        session.clock.startAtTime(0);
        session.outputPlayback.beginSteps();
    }
    ~Rig() { session.clock.stop(); }
    auto at(uint32_t t) -> void {
        AppTime::setSimulatedMs(100000.0 + 10.0 * t);
        session.outputPlayback.stepOnce();
    }
    auto runTo(uint32_t t) -> void {
        for (uint32_t x = session.clock.getTime(); x <= t; ++x)
            at(x);
    }
};

} // namespace

TEST(MinNoteLength, AShortNoteSoundsTheMinimum) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 3, 72, 1));
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 2u);
    EXPECT_EQ(r.rec->evs[0].at, 100u);
    EXPECT_EQ(r.rec->evs[1].at, 100u + OutputPlayback::kMinNoteCs);
}

TEST(MinNoteLength, ADurationUpdateNeverCutsBelowTheMinimumAndStillFindsTheNote) {
    Rig r;
    const auto n = note(100, 50, 72, 1);
    r.session.orchestrationTransformer.outputTokenQueue.push(n);
    r.runTo(102);
    auto cut = n.token;
    cut.duration = static_cast<int32_t>(Vocab::DurOffset) + 2; // the OT's clash release at 102
    r.session.orchestrationTransformer.outputDurationUpdates.push({n.token, cut});
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 2u);
    EXPECT_EQ(r.rec->evs[1].at, 110u); // not 102, and not the old 150
}

TEST(MinNoteLength, TheSamePitchSoonAfterMergesIntoTheSoundingNote) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 6, 72, 1));
    r.session.orchestrationTransformer.outputTokenQueue.push(note(104, 30, 72, 2));
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 2u); // one note, held to the second one's end
    EXPECT_TRUE(r.rec->evs[0].on);
    EXPECT_EQ(r.rec->evs[1].at, 134u);
}

TEST(MinNoteLength, TheSamePitchLaterEndsTheOldOneAndItsNoteOffDoesNotCutTheNewOne) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 50, 72, 1));
    r.session.orchestrationTransformer.outputTokenQueue.push(note(120, 40, 72, 2));
    r.runTo(250);
    ASSERT_EQ(r.rec->evs.size(), 4u);
    EXPECT_FALSE(r.rec->evs[1].on);
    EXPECT_EQ(r.rec->evs[1].at, 120u); // the old one ends as the new one starts
    EXPECT_TRUE(r.rec->evs[2].on);
    EXPECT_EQ(r.rec->evs[3].at, 160u); // the new one plays its 40 (the old 150 is gone)
}

// A note that goes out late (its onset already past) sounds the minimum from when it starts, not to its planned end.
TEST(MinNoteLength, ALateNoteSoundsTheMinimumFromWhenItStarts) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 5, 72, 1));
    r.at(110); // the playback first sees it 10 cs after its onset (planned end 105)
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 2u);
    EXPECT_EQ(r.rec->evs[0].at, 110u);
    EXPECT_EQ(r.rec->evs[1].at, 110u + OutputPlayback::kMinNoteCs);
}

// The floor never holds a note over one a semitone away: past its own end, it ends when that note starts.
TEST(MinNoteLength, TheFloorEndsANoteWhenAClashingNoteStarts) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 3, 72, 1)); // planned end 103
    r.session.orchestrationTransformer.outputTokenQueue.push(note(105, 20, 71, 2)); // B under C, 5 cs later
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 4u);
    EXPECT_FALSE(r.rec->evs[1].on);
    EXPECT_EQ(r.rec->evs[1].pitch, 72);
    EXPECT_EQ(r.rec->evs[1].at, 105u); // not 110
}

// Within its own length a note is not cut (the plan's overlap is the model's).
TEST(MinNoteLength, ANoteWithinItsOwnLengthIsNotCutByAClash) {
    Rig r;
    r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 30, 72, 1));
    r.session.orchestrationTransformer.outputTokenQueue.push(note(105, 20, 71, 2));
    r.runTo(200);
    ASSERT_EQ(r.rec->evs.size(), 4u);
    EXPECT_EQ(r.rec->evs[2].pitch, 71); // 72 on, 71 on, then the offs
    EXPECT_EQ(r.rec->evs[3].at, 130u);
}

// n notes at one onset go out at velocity / sqrt(n); the playback's only (Joel, Dec 7 2026).
TEST(PlaybackVelocity, NotesAtOneOnsetAreScaledBySqrtN) {
    AccompanimentMix::active = false; // a global: an earlier test may have left Accompaniment mode on
    Rig r;
    for (int32_t i = 0; i < 4; ++i)
        r.session.orchestrationTransformer.outputTokenQueue.push(note(100, 30, 60 + 4 * i, 1 + i));
    r.session.orchestrationTransformer.outputTokenQueue.push(note(140, 30, 72, 9)); // alone
    r.runTo(200);
    std::vector<int32_t> at100, at140;
    for (const auto &e: r.rec->evs)
        if (e.on)
            (e.at == 100 ? at100 : at140).push_back(e.vel);
    ASSERT_EQ(at100.size(), 4u);
    for (const int32_t v: at100)
        EXPECT_EQ(v, 40); // 80 / sqrt(4)
    ASSERT_EQ(at140.size(), 1u);
    EXPECT_EQ(at140[0], 80);
}

// Accompaniment mode: the orchestra quieter at the output, the piano louder (Joel, Dec 7 2026).
TEST(PlaybackVelocity, AccompanimentModeScalesTheOutputs) {
    AccompanimentMix::active = true;
    EXPECT_EQ(AccompanimentMix::orchestra(80), 56);
    EXPECT_EQ(AccompanimentMix::piano(80), 100);
    EXPECT_EQ(AccompanimentMix::piano(120), 127);
    EXPECT_EQ(AccompanimentMix::orchestra(0), 0);
    AccompanimentMix::active = false;
    EXPECT_EQ(AccompanimentMix::orchestra(80), 80);
    EXPECT_EQ(AccompanimentMix::piano(80), 80);
}
