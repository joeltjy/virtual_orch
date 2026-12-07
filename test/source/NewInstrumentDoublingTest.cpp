#include <gtest/gtest.h>

#include <VirtualOrch/NewInstrumentDoubling.h>

namespace {

constexpr int32_t kFlute = 7;   // GM 73, C4-C8
constexpr int32_t kBassoon = 10; // GM 70, A#1-F5
constexpr int32_t kTuba = 14;    // GM 58, A#0-F4
constexpr int32_t kHorn = 12;    // GM 60, A#1-C6

auto note(int32_t instrument, int32_t time, int32_t pitch) -> OrchestrationNote {
    OrchestrationNote n;
    n.token = Token{time, static_cast<int32_t>(Vocab::DurOffset) + 50,
                    static_cast<int32_t>(Vocab::NoteOffset) + Config::MaxPitch * instrument + pitch};
    n.velocity = 70;
    n.localInstrumentId = instrument;
    return n;
}

} // namespace

TEST(NewInstrumentDoubling, IntoRangePicksTheClosestOctave) {
    const NewInstrumentDoubling::Range flute{60, 108};
    EXPECT_EQ(NewInstrumentDoubling::intoRange(43, flute), 67); // G2 -> G4
    EXPECT_EQ(NewInstrumentDoubling::intoRange(72, flute), 72); // already in range
    EXPECT_EQ(NewInstrumentDoubling::intoRange(59, flute), 71); // B3 -> B4
}

TEST(NewInstrumentDoubling, ASingleNewInstrumentDoublesTheClosestLine) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kTuba, kHorn}, 0);
    d.onInstrumentSets({}, {kTuba, kHorn, kFlute}, 10);
    ASSERT_EQ(d.watchedInstrument(), kFlute);
    std::vector<OrchestrationNote> batch{note(kTuba, 100, 36), note(kHorn, 100, 52), note(kHorn, 100, 55),
                                         note(kHorn, 150, 57)};
    EXPECT_EQ(d.process(batch, 20), 2); // the horn is closest; one note per onset
    ASSERT_EQ(batch.size(), 6u);
    EXPECT_EQ(batch[4].localInstrumentId, kFlute);
    EXPECT_EQ(batch[4].token.time, 100);
    EXPECT_EQ(batch[4].token.getPitch(), 67); // G3 (the horn's note nearest the flute) -> G4
    EXPECT_EQ(batch[4].token.getInstrument(), kFlute);
    EXPECT_EQ(batch[5].token.getPitch(), 69); // A3 -> A4
}

TEST(NewInstrumentDoubling, OwnNotesEndTheWatch) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kHorn}, 0);
    d.onInstrumentSets({}, {kHorn, kFlute}, 0);
    std::vector<OrchestrationNote> batch{note(kHorn, 100, 52), note(kFlute, 100, 76)};
    EXPECT_EQ(d.process(batch, 5), 0);
    EXPECT_FALSE(d.watchedInstrument().has_value());
    EXPECT_EQ(d.takeStop(), NewInstrumentDoubling::Stop::OwnNotes);
}

TEST(NewInstrumentDoubling, StopsAfterFourSeconds) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kHorn}, 0);
    d.onInstrumentSets({}, {kHorn, kFlute}, 1000);
    std::vector<OrchestrationNote> batch{note(kHorn, 100, 52)};
    EXPECT_EQ(d.process(batch, 1000 + NewInstrumentDoubling::kWatchMs + 1), 0);
    EXPECT_EQ(d.takeStop(), NewInstrumentDoubling::Stop::Timeout);
}

TEST(NewInstrumentDoubling, SeveralFamiliesAtOnceDoNotCount) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kTuba}, 0);
    d.onInstrumentSets({}, {kTuba, kHorn, kFlute}, 0); // brass + woodwinds: an ALL press or a preset
    EXPECT_FALSE(d.watchedInstrument().has_value());
}

constexpr int32_t kOboe = 8, kClarinet = 9, kTrumpet = 11;

TEST(NewInstrumentDoubling, AGroupAddedPlaysTheMemberWhoseRangeFits) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kTuba}, 0);
    d.onInstrumentSets({}, {kTuba, kFlute, kOboe, kClarinet, kBassoon}, 10); // the Woodwinds pad
    ASSERT_EQ(d.watchedInstruments().size(), 4u);
    std::vector<OrchestrationNote> batch{note(kTuba, 100, 36), note(kTuba, 150, 31)};
    EXPECT_EQ(d.process(batch, 20), 2); // a low line: only the bassoon reaches it
    ASSERT_EQ(batch.size(), 4u);
    EXPECT_EQ(batch[2].localInstrumentId, kBassoon);
    EXPECT_EQ(batch[2].token.getPitch(), 36);
    EXPECT_EQ(d.watchedInstrument(), kBassoon);
    // the target is kept; any member playing on its own ends the watch
    std::vector<OrchestrationNote> next{note(kTuba, 200, 36), note(kOboe, 200, 72)};
    EXPECT_EQ(d.process(next, 30), 0);
    EXPECT_FALSE(d.watchedInstrument().has_value());
    EXPECT_EQ(d.takeStop(), NewInstrumentDoubling::Stop::OwnNotes);
}

TEST(NewInstrumentDoubling, AGroupPadAddingTheRestOfAGroupCountsAndOffMembersLeave) {
    NewInstrumentDoubling d;
    d.onInstrumentSets({}, {kHorn}, 0);
    d.onInstrumentSets({}, {kHorn, kTrumpet, kTuba}, 0); // the Brass pad with the horn already on
    EXPECT_EQ(d.watchedInstruments(), (std::vector<int32_t>{kTrumpet, kTuba}));
    d.onInstrumentSets({}, {kHorn, kTuba}, 0); // the trumpet off again
    EXPECT_EQ(d.watchedInstruments(), (std::vector<int32_t>{kTuba}));
    d.onInstrumentSets({}, {kHorn}, 0);
    EXPECT_FALSE(d.watchedInstrument().has_value());
}
